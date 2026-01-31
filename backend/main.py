from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, BackgroundTasks, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
import shutil
import os
import uuid
import time
from rag.qa import answer_question
from ingestion.pdf_ingestor import load_and_split_pdf
from rag.store import add_documents
from rag.vector_store import vector_store_manager
from pydantic import BaseModel, Field
from config.settings import settings
import logging
from typing import Optional
from contextlib import asynccontextmanager

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format=settings.log_format
)
logger = logging.getLogger(__name__)

# Lazy imports to prevent blocking
from memory.conversation import memory

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    # Startup
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    os.makedirs(settings.upload_dir, exist_ok=True)
    
    yield
    
    # Shutdown
    logger.info("Shutting down application")
    try:
        memory.cleanup_old_conversations()
    except Exception as e:
        logger.error(f"Error during cleanup: {e}")

class AgentInput(BaseModel):
    input: str = Field(..., min_length=1, max_length=5000)
    session_id: Optional[str] = None

class Question(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    session_id: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    timestamp: float
    version: str
    vector_store_healthy: bool

app = FastAPI(
    title=settings.app_name,
    description="Production-grade AI study assistant with RAG capabilities",
    version=settings.app_version,
    lifespan=lifespan
)

# Security middleware
app.add_middleware(
    TrustedHostMiddleware, 
    allowed_hosts=["*"] if settings.debug else ["localhost", "127.0.0.1"]
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.debug else ["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    logger.info(
        f"{request.method} {request.url.path} - {response.status_code} - {process_time:.3f}s"
    )
    return response

# Exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "error_id": str(uuid.uuid4())}
    )

@app.get("/", response_model=dict)
def root():
    return {
        "message": f"{settings.app_name} API",
        "version": settings.app_version,
        "status": "running"
    }

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Comprehensive health check endpoint"""
    try:
        vector_store_healthy = vector_store_manager.health_check()
    except Exception:
        vector_store_healthy = False
    
    return HealthResponse(
        status="healthy" if vector_store_healthy else "degraded",
        timestamp=time.time(),
        version=settings.app_version,
        vector_store_healthy=vector_store_healthy
    )

@app.post("/upload-pdf")
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """Upload and process PDF with background processing"""
    # Validation
    if not file.filename or not file.filename.lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")
    
    if file.size and file.size > settings.max_file_size:
        raise HTTPException(
            status_code=413, 
            detail=f"File too large. Maximum size: {settings.max_file_size} bytes"
        )
    
    try:
        # Save file
        file_id = str(uuid.uuid4())
        filename = f"{file_id}_{file.filename}"
        file_path = os.path.join(settings.upload_dir, filename)
        
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Process in background
        background_tasks.add_task(process_pdf_background, file_path, filename)
        
        logger.info(f"PDF uploaded: {filename}")
        
        return {
            "file_id": file_id,
            "filename": file.filename,
            "status": "processing",
            "message": "PDF uploaded successfully and is being processed"
        }
        
    except Exception as e:
        logger.error(f"Error uploading PDF: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing PDF: {str(e)}")

async def process_pdf_background(file_path: str, filename: str):
    """Background task to process PDF"""
    try:
        chunks = load_and_split_pdf(file_path)
        add_documents(chunks)
        logger.info(f"Successfully processed {filename}: {len(chunks)} chunks")
    except Exception as e:
        logger.error(f"Background processing failed for {filename}: {e}")

@app.post("/ask")
def ask_question(question: Question):
    """Answer questions with session support"""
    try:
        # Generate session ID if not provided
        session_id = question.session_id or str(uuid.uuid4())
        
        result = answer_question(question.question)
        
        # Store in memory
        memory.add_message(session_id, "user", question.question)
        memory.add_message(session_id, "assistant", result["answer"])
        
        return {
            **result,
            "session_id": session_id,
            "timestamp": time.time()
        }
        
    except Exception as e:
        logger.error(f"Error answering question: {e}")
        raise HTTPException(status_code=500, detail=f"Error answering question: {str(e)}")

@app.post("/agent")
def run_agent(data: AgentInput):
    """Run agent with session support"""
    try:
        logger.info(f"Agent request received: {data.input[:50]}...")
        
        # Lazy import agent to prevent startup blocking
        from agent.graph import agent
        
        # Generate session ID if not provided
        session_id = data.session_id or str(uuid.uuid4())
        
        logger.info(f"Invoking agent for session: {session_id}")
        result = agent.invoke({
            "input": data.input,
            "session_id": session_id
        })
        
        logger.info(f"Agent response: {result}")
        
        return {
            **result,
            "session_id": session_id,
            "timestamp": time.time()
        }
        
    except Exception as e:
        logger.error(f"Error running agent: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error running agent: {str(e)}")

@app.get("/conversation/{session_id}")
def get_conversation_history(session_id: str, limit: Optional[int] = 10):
    """Get conversation history for a session"""
    try:
        history = memory.get_history(session_id, limit)
        return {
            "session_id": session_id,
            "history": history,
            "count": len(history)
        }
    except Exception as e:
        logger.error(f"Error retrieving conversation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/conversation/{session_id}")
def clear_conversation(session_id: str):
    """Clear conversation history for a session"""
    try:
        memory.clear_session(session_id)
        return {"message": f"Conversation {session_id} cleared successfully"}
    except Exception as e:
        logger.error(f"Error clearing conversation: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
def get_metrics():
    """Basic metrics endpoint"""
    try:
        vector_store_healthy = vector_store_manager.health_check()
    except Exception:
        vector_store_healthy = False
        
    return {
        "total_conversations": len(memory.conversations),
        "vector_store_healthy": vector_store_healthy,
        "uptime": time.time(),
        "version": settings.app_version
    }