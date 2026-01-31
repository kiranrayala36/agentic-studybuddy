from rag.retriever import retrieve
from config.llm import get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

def answer_question(question: str) -> Dict[str, Any]:
    """Answer question with comprehensive error handling"""
    try:
        docs, metas = retrieve(question)
        
        # Handle empty retrieval
        if not docs:
            return {
                "answer": "No relevant documents found. Please upload some documents first.",
                "citations": []
            }
        
        context = "\n\n".join(docs)
        
        prompt = ChatPromptTemplate.from_template(
            """Answer the question strictly using the context below.
            If the answer is not present, say "Not found in document".
            
            Context:
            {context}
            
            Question: {question}
            
            Answer:"""
        )
        
        llm = get_llm()
        chain = prompt | llm | StrOutputParser()
        
        response = chain.invoke({
            "context": context,
            "question": question
        })
        
        citations = list(set([m["page"] for m in metas if "page" in m]))
        
        return {
            "answer": response,
            "citations": citations
        }
        
    except Exception as e:
        logger.error(f"Question answering failed: {e}")
        return {
            "answer": "I encountered an error while processing your question. Please try again.",
            "citations": [],
            "error": str(e)
        }
