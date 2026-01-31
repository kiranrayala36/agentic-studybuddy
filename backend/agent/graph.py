from typing import TypedDict, Literal, Optional
from langgraph.graph import StateGraph, END
from agent.tools import qa_tool, summary_tool, flashcard_tool
from config.llm import get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from memory.conversation import memory
import logging
import time
from functools import wraps

logger = logging.getLogger(__name__)

def log_execution_time(func):
    """Decorator to log execution time for monitoring"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            logger.info(f"{func.__name__} executed in {execution_time:.2f}s")
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"{func.__name__} failed after {execution_time:.2f}s: {e}")
            raise
    return wrapper

# ----- State definition -----
class AgentState(TypedDict):
    input: str
    intent: str
    output: str
    session_id: Optional[str]
    error: Optional[str]

llm = get_llm()

# ----- Router -----
@log_execution_time
def router(state: AgentState):
    try:
        prompt = ChatPromptTemplate.from_template(
            """Classify the user intent as one of: qa, summary, flashcards
            
            User input: {input}
            
            Return ONLY one word (qa, summary, or flashcards)."""
        )
        
        chain = prompt | llm | StrOutputParser()
        intent = chain.invoke({"input": state['input']}).strip().lower()
        
        # Ensure valid intent with fallback
        if intent not in ["qa", "summary", "flashcards"]:
            logger.warning(f"Invalid intent '{intent}', defaulting to 'qa'")
            intent = "qa"
        
        # Log conversation
        if state.get('session_id'):
            memory.add_message(
                state['session_id'], 
                "system", 
                f"Intent classified as: {intent}",
                {"intent": intent}
            )
        
        return {"intent": intent}
    except Exception as e:
        logger.error(f"Router failed: {e}")
        return {"intent": "qa", "error": str(e)}

# ----- Nodes -----
@log_execution_time
def qa_node(state: AgentState):
    try:
        result = qa_tool(state["input"])
        safe_result = safe_output(result)
        
        if state.get('session_id'):
            memory.add_message(state['session_id'], "user", state["input"])
            memory.add_message(state['session_id'], "assistant", str(safe_result))
        
        return {"output": safe_result}
    except Exception as e:
        logger.error(f"QA node failed: {e}")
        return {"output": "I encountered an error processing your question.", "error": str(e)}

@log_execution_time
def summary_node(state: AgentState):
    try:
        result = summary_tool(state["input"])
        safe_result = safe_output(result)
        
        if state.get('session_id'):
            memory.add_message(state['session_id'], "user", state["input"])
            memory.add_message(state['session_id'], "assistant", str(safe_result))
        
        return {"output": safe_result}
    except Exception as e:
        logger.error(f"Summary node failed: {e}")
        return {"output": "I encountered an error creating the summary.", "error": str(e)}

@log_execution_time
def flashcard_node(state: AgentState):
    try:
        result = flashcard_tool(state["input"])
        safe_result = safe_output(result)
        
        if state.get('session_id'):
            memory.add_message(state['session_id'], "user", state["input"])
            memory.add_message(state['session_id'], "assistant", str(safe_result))
        
        return {"output": safe_result}
    except Exception as e:
        logger.error(f"Flashcard node failed: {e}")
        return {"output": "I encountered an error creating flashcards.", "error": str(e)}

def safe_output(output):
    """Ensure output is safe and non-empty"""
    if not output or str(output).strip() == "":
        return "I couldn't find relevant information in the document."
    return output

# ----- Graph -----
graph = StateGraph(AgentState)

graph.add_node("router", router)
graph.add_node("qa", qa_node)
graph.add_node("summary", summary_node)
graph.add_node("flashcards", flashcard_node)

graph.set_entry_point("router")

# Conditional routing with error handling
graph.add_conditional_edges(
    "router",
    lambda state: state.get("intent", "qa"),
    {
        "qa": "qa",
        "summary": "summary",
        "flashcards": "flashcards",
    },
)

graph.add_edge("qa", END)
graph.add_edge("summary", END)
graph.add_edge("flashcards", END)

# Compile with error handling
try:
    agent = graph.compile()
    logger.info("Agent graph compiled successfully")
except Exception as e:
    logger.error(f"Failed to compile agent graph: {e}")
    raise
