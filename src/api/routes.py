"""
API routes for RAG operations.
"""
import logging
import traceback

from fastapi import APIRouter, UploadFile, File, Header
from langchain_core.messages import HumanMessage, AIMessage

from src.memory.chathistory_in_memory import ChatInMemoryHistory as MemoryHistory
from src.models.query_request import QueryRequest
from src.rag.document_upload import documents
from src.rag.graph_builder import builder

logger = logging.getLogger(__name__)
router = APIRouter()

# Track whether MongoDB is available (checked once at first request, cached)
_mongo_available: bool | None = None


async def _get_chat_history(session_id: str):
    """
    Return MongoDB-backed history if Atlas is reachable, else In-Memory.
    Caches the availability result after the first successful/failed attempt.
    """
    global _mongo_available

    if _mongo_available is False:
        # Already confirmed unavailable — skip straight to memory
        return MemoryHistory.get_session_history(session_id), "memory"

    try:
        from src.memory.chat_history_mongo import ChatHistory as MongoHistory
        history = MongoHistory.get_session_history(session_id)
        # Lightweight probe: try fetching messages (no write, low cost)
        await history.get_messages()
        _mongo_available = True
        return history, "mongo"
    except Exception as e:
        if _mongo_available is not False:
            logger.warning(f"MongoDB Atlas unavailable ({type(e).__name__}). Using In-Memory fallback.")
        _mongo_available = False
        return MemoryHistory.get_session_history(session_id), "memory"


@router.post("/rag/query")
async def rag_query(req: QueryRequest):
    """
    Process a RAG query.
    Primary storage: MongoDB Atlas. Auto-fallback: In-Memory.
    """
    chat_history, backend = await _get_chat_history(req.session_id)
    logger.info(f"[{req.session_id}] Using {backend} chat history")

    await chat_history.add_message(HumanMessage(content=req.query))
    messages = await chat_history.get_messages()

    result = builder.invoke({"messages": messages})
    output_text = result["messages"][-1].content
    if isinstance(output_text, list):
        output_text = " ".join(
            p if isinstance(p, str) else p.get("text", "") for p in output_text
        )

    await chat_history.add_message(AIMessage(content=output_text))
    return {"result": result["messages"][-1]}


@router.post("/rag/documents/upload")
async def upload_file(
    file: UploadFile = File(...),
    description: str = Header(..., alias="X-Description")
):
    """
    Upload a document for RAG processing.
    """
    try:
        logger.info(f"Upload request received for file: {file.filename}")
        status_upload = documents(description, file)
        logger.info(f"Upload result: {status_upload}")
        return {"status": status_upload}
    except Exception as e:
        logger.error(f"Document upload FAILED for '{file.filename}': {e}")
        logger.error(traceback.format_exc())
        return {"status": False, "error": str(e)}
