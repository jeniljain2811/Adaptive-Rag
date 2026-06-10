from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import BaseMessage
from typing import List

class AsyncInMemoryHistory(BaseChatMessageHistory):
    def __init__(self, session_id: str, store: dict):
        self.session_id = session_id
        self.store = store
        if session_id not in self.store:
            self.store[session_id] = ChatMessageHistory()

    async def add_message(self, message: BaseMessage) -> None:
        self.store[self.session_id].add_message(message)

    async def get_messages(self) -> List[BaseMessage]:
        return self.store[self.session_id].messages

    async def clear(self) -> None:
        self.store[self.session_id].clear()


class ChatInMemoryHistory:
    """In-memory chat history storage with async support."""

    store = {}

    @classmethod
    def get_session_history(
        cls,
        session_id: str,
        config: dict = None
    ) -> BaseChatMessageHistory:
        return AsyncInMemoryHistory(session_id, cls.store)

    @classmethod
    async def clear_history(cls, session_id: str):
        if session_id in cls.store:
            del cls.store[session_id]
