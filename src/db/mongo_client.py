"""
MongoDB client with proper TLS configuration for Atlas.
"""
import certifi
import logging
from motor.motor_asyncio import AsyncIOMotorClient

from src.core.config import settings

logger = logging.getLogger(__name__)

# tlsCAFile=certifi.where() is required for Atlas TLS handshake on most systems
client = AsyncIOMotorClient(
    settings.MONGO_URL,
    tlsCAFile=certifi.where(),
    serverSelectionTimeoutMS=5000,  # Fail fast — 5s max wait
    connectTimeoutMS=5000,
)
db = client[settings.MONGODB_DB_NAME]
