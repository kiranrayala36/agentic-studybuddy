from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from config.settings import settings
from functools import lru_cache
import logging

logger = logging.getLogger(__name__)

@lru_cache(maxsize=1)
def get_llm():
    """Get cached LLM instance for production efficiency"""
    try:
        return ChatOpenAI(
            model=settings.openrouter_chat_model,
            base_url=settings.openrouter_base_url,
            api_key=settings.openrouter_api_key,
            temperature=0.2,
            timeout=30,
            max_retries=3,
            default_headers={
                "HTTP-Referer": "http://localhost",
                "X-Title": settings.app_name
            }
        )
    except Exception as e:
        logger.error(f"Failed to initialize LLM: {e}")
        raise

@lru_cache(maxsize=1)
def get_embeddings():
    """Get cached embeddings instance for production efficiency"""
    try:
        return HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={'device': 'cpu', 'trust_remote_code': False},
            encode_kwargs={'normalize_embeddings': True, 'batch_size': 32}
        )
    except Exception as e:
        logger.error(f"Failed to initialize embeddings: {e}")
        raise
