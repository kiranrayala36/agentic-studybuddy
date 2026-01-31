import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import settings
import logging
from typing import List, Dict, Any
import hashlib
import os

logger = logging.getLogger(__name__)

class PDFIngestor:
    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )
    
    def validate_pdf(self, file_path: str) -> bool:
        """Validate PDF file before processing"""
        try:
            if not os.path.exists(file_path):
                return False
            
            file_size = os.path.getsize(file_path)
            if file_size > settings.max_file_size:
                logger.warning(f"PDF file too large: {file_size} bytes")
                return False
            
            # Try to open the PDF
            doc = fitz.open(file_path)
            if doc.page_count == 0:
                return False
            doc.close()
            
            return True
        except Exception as e:
            logger.error(f"PDF validation failed: {e}")
            return False
    
    def extract_text_from_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """Extract text from PDF with metadata"""
        if not self.validate_pdf(file_path):
            raise ValueError("Invalid PDF file")
        
        doc = fitz.open(file_path)
        pages = []
        
        try:
            for page_num, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    pages.append({
                        "text": text.strip(),
                        "metadata": {
                            "page": page_num + 1,
                            "source": os.path.basename(file_path),
                            "file_hash": self._get_file_hash(file_path)
                        }
                    })
        finally:
            doc.close()
        
        return pages
    
    def _get_file_hash(self, file_path: str) -> str:
        """Generate hash for file deduplication"""
        with open(file_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def load_and_split_pdf(self, file_path: str) -> List[Dict[str, Any]]:
        """Main method to load and split PDF into chunks"""
        try:
            pages = self.extract_text_from_pdf(file_path)
            chunks = []
            
            for page in pages:
                splits = self.splitter.split_text(page["text"])
                for i, split in enumerate(splits):
                    chunk_metadata = page["metadata"].copy()
                    chunk_metadata["chunk_id"] = f"{chunk_metadata['page']}_{i}"
                    
                    chunks.append({
                        "text": split,
                        "metadata": chunk_metadata
                    })
            
            logger.info(f"Successfully processed {file_path}: {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Failed to process PDF {file_path}: {e}")
            raise

# Global instance
pdf_ingestor = PDFIngestor()

def load_and_split_pdf(file_path: str) -> List[Dict[str, Any]]:
    """Convenience function for backward compatibility"""
    return pdf_ingestor.load_and_split_pdf(file_path)
