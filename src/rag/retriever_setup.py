"""
Retriever setup and vector store configuration using Qdrant.
"""

import os
import logging
from langchain_core.documents import Document
from langchain_core.tools import create_retriever_tool
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.core.config import settings

logger = logging.getLogger(__name__)

# Initialize embeddings
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Global client for Qdrant
_qdrant_client = None

def get_qdrant_client():
    global _qdrant_client
    if _qdrant_client is None:
        _qdrant_client = QdrantClient(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
        )
    return _qdrant_client

def retriever_chain(chunks: list[Document]):
    """
    Initialize and store documents in Qdrant vector database.

    Args:
        chunks: List of document chunks to store.

    Returns:
        Boolean indicating success of the operation.
    """
    try:
        logger.info(f"Uploading {len(chunks)} chunks to Qdrant collection: {settings.CODE_COLLECTION}")
        
        QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
            collection_name=settings.CODE_COLLECTION,
            force_recreate=True  # Recreate collection to ensure it's fresh for the new upload
        )

        logger.info("Qdrant vector store initialized with documents")
        return True
    except Exception as e:
        logger.error(f"Error storing documents in Qdrant: {e}")
        return False


def get_retriever():
    """
    Get a retriever tool connected to the Qdrant vector store.

    Returns:
        A LangChain retriever tool configured for the Qdrant vector store.
    """
    try:
        # Connect to existing collection
        vectorstore = QdrantVectorStore.from_existing_collection(
            embedding=embeddings,
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
            collection_name=settings.CODE_COLLECTION,
        )
        retriever = vectorstore.as_retriever()
        logger.info(f"Using Qdrant retriever for collection: {settings.CODE_COLLECTION}")

        # Load document description for tool metadata
        if os.path.exists("description.txt"):
            with open("description.txt", "r", encoding="utf-8") as f:
                description = f.read()
        else:
            description = "uploaded documents"

        retriever_tool = create_retriever_tool(
            retriever,
            "retriever_customer_uploaded_documents",
            f"Use this tool to answer questions about: {description}\n"
            "This tool provides direct access to the content of the uploaded documents."
        )

        return retriever_tool

    except Exception as e:
        logger.warning(f"Failed to connect to Qdrant collection '{settings.CODE_COLLECTION}': {e}")
        # Fallback to a dummy retriever if collection doesn't exist yet
        logger.info("Creating temporary dummy retriever")
        
        dummy_doc = Document(
            page_content="No documents have been successfully indexed in Qdrant yet. Please upload a document.",
            metadata={"source": "initialization"}
        )
        
        # We don't want to persist the dummy in Qdrant, so we can use a local FAISS fallback 
        # or just return a tool that explains the situation.
        # For now, let's try to just return a basic tool.
        from langchain_community.vectorstores import FAISS
        vectorstore = FAISS.from_documents([dummy_doc], embeddings)
        retriever = vectorstore.as_retriever()
        
        return create_retriever_tool(
            retriever,
            "retriever_customer_uploaded_documents",
            "This tool currently has no documents. Tell the user to upload a document first."
        )
