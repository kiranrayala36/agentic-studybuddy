import chromadb
from config.llm import get_embeddings
from config.settings import settings
from functools import lru_cache
import logging
from typing import Optional

logger = logging.getLogger(__name__)

class VectorStoreManager:
    _instance: Optional['VectorStoreManager'] = None
    _client: Optional[chromadb.PersistentClient] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def get_client(self) -> chromadb.PersistentClient:
        if self._client is None:
            try:
                self._client = chromadb.PersistentClient(
                    path=settings.chroma_path
                )
                logger.info("ChromaDB client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize ChromaDB client: {e}")
                raise
        return self._client
    
    def health_check(self) -> bool:
        try:
            client = self.get_client()
            client.heartbeat()
            return True
        except Exception as e:
            logger.error(f"Vector store health check failed: {e}")
            return False

# Singleton instance
vector_store_manager = VectorStoreManager()

def get_vector_store():
    """Get vector store client with connection management"""
    return vector_store_manager.get_client()

@lru_cache(maxsize=1)
def get_embedding_function():
    """Get cached embedding function"""
    return get_embeddings()
