from rag.vector_store import get_vector_store, get_embedding_function
import logging
from typing import List, Dict, Any
import uuid

logger = logging.getLogger(__name__)

def add_documents(chunks: List[Dict[str, Any]]) -> bool:
    """Add documents to vector store with error handling"""
    try:
        if not chunks:
            logger.warning("No chunks provided to add_documents")
            return False
        
        client = get_vector_store()
        embedding_fn = get_embedding_function()
        
        collection = client.get_or_create_collection(name="documents")
        
        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]
        
        # Generate unique IDs to prevent conflicts
        ids = [f"doc_{uuid.uuid4().hex[:8]}_{i}" for i in range(len(texts))]
        
        # Generate embeddings with error handling
        try:
            embeddings = embedding_fn.embed_documents(texts)
        except Exception as e:
            logger.error(f"Failed to generate embeddings: {e}")
            raise
        
        # Add to collection
        collection.add(
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
            ids=ids
        )
        
        logger.info(f"Successfully added {len(chunks)} documents to vector store")
        return True
        
    except Exception as e:
        logger.error(f"Failed to add documents to vector store: {e}")
        raise
