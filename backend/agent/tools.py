from rag.qa import answer_question
from rag.retriever import retrieve
from config.llm import get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import logging
from typing import Any

logger = logging.getLogger(__name__)

def qa_tool(query: str) -> Any:
    """QA tool with error handling"""
    try:
        return answer_question(query)
    except Exception as e:
        logger.error(f"QA tool failed: {e}")
        return {
            "answer": "I encountered an error processing your question.",
            "citations": []
        }

def summary_tool(text: str) -> str:
    """Summary tool with document retrieval"""
    try:
        docs, _ = retrieve(text, k=6)
        
        if not docs:
            return "No documents found to summarize. Please upload some documents first."
        
        context = "\n\n".join(docs)
        llm = get_llm()
        
        prompt = ChatPromptTemplate.from_template(
            """Summarize the following text concisely:
            
            Context:
            {context}
            
            Return a concise summary."""
        )
        
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"context": context})
        
    except Exception as e:
        logger.error(f"Summary tool failed: {e}")
        return "I encountered an error creating the summary."

def flashcard_tool(text: str) -> str:
    """Flashcard tool with document retrieval"""
    try:
        docs, _ = retrieve(text, k=6)
        
        if not docs:
            return "No documents found to create flashcards. Please upload some documents first."
        
        context = "\n\n".join(docs)
        llm = get_llm()
        
        prompt = ChatPromptTemplate.from_template(
            """Create 5 flashcards in Q&A format from the text below.
            Format each as:
            Q: [Question]
            A: [Answer]
            
            Context:
            {context}"""
        )
        
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"context": context})
        
    except Exception as e:
        logger.error(f"Flashcard tool failed: {e}")
        return "I encountered an error creating flashcards."