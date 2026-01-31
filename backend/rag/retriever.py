from rag.vector_store import get_vector_store
from config.llm import get_embeddings
from config.settings import settings
import logging
from typing import Tuple, List

logger = logging.getLogger(__name__)

def retrieve(query: str, k: int = None) -> Tuple[List[str], List[dict]]:
    """Retrieve documents with error handling"""
    if k is None:
        k = settings.retrieval_k
    
    try:
        client = get_vector_store()
        
        # Check if collection exists
        try:
            collection = client.get_collection(name="documents")
        except Exception:
            logger.warning("Documents collection not found, returning empty results")
            return [], []
        
        embedding_fn = get_embeddings()
        query_embedding = embedding_fn.embed_query(query)
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        # Handle empty results
        if not results["documents"] or not results["documents"][0]:
            logger.info("No documents found for query")
            return [], []
        
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        
        return documents, metadatas
        
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        return [], []
