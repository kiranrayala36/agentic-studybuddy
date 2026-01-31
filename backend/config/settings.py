from pydantic_settings import BaseSettings
from typing import Optional, List
import os

class Settings(BaseSettings):
    # API Configuration
    app_name: str = "Agentic StudyBuddy"
    app_version: str = "1.0.0"
    debug: bool = False
    
    # LLM Configuration
    openrouter_api_key: str
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_chat_model: str = "google/gemma-3-27b-it:free"
    
    # Vector Store Configuration
    chroma_path: str = "chroma_db"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # File Upload Configuration
    upload_dir: str = "uploads"
    max_file_size: int = 50 * 1024 * 1024  # 50MB
    allowed_extensions: List[str] = [".pdf"]
    
    # RAG Configuration
    chunk_size: int = 800
    chunk_overlap: int = 150
    retrieval_k: int = 4
    
    # Server Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    
    # Logging Configuration
    log_level: str = "INFO"
    log_format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

try:
    settings = Settings()
except Exception as e:
    print(f"Configuration error: {e}")
    print("Please ensure .env file exists with required variables")
    raise