
from core.chat_engine import ChatEngine
from core.conversation.conversation_retriever import ConversationRetriever
from core.learning.extractor import LearningExtractor
from core.learning.learning_manager import LearningManager
from core.memory.memory_retriever import MemoryRetriever
from core.ollama_client import OllamaClient
from database.migrations import apply_migrations
from database.repositories.settings_repo import (
    get_all_settings,
    initialize_default_settings,
)
from knowledge.retriever import Retriever


class ChatService:
    """Initialize and manage the chatbot application services."""

    def __init__(self, db_path=None):
        self.db_path = db_path

        self.client = None
        self.chat_engine = None
        self.settings = {}

        self.initialize()

    def initialize(self) -> None:
        """Initialize database, settings, and chatbot components."""

        # Initialize database schema.
        apply_migrations(db_path=self.db_path)

        # Insert missing default settings.
        initialize_default_settings(db_path=self.db_path)

        # Load application settings.
        self.settings = get_all_settings(db_path=self.db_path)

        # Initialize Ollama client.
        self.client = OllamaClient(
            model=self.settings["model_name"],
        )

        # Initialize optional knowledge retriever.
        knowledge_enabled = self.settings.get(
            "knowledge_enabled",
            True,
        )

        retriever = None

        if knowledge_enabled:
            retriever = Retriever(
                top_k=self.settings.get("top_k", 5),
                db_path=self.db_path,
            )

        # Initialize conversational learning.
        learning_manager = LearningManager(
            extractor=LearningExtractor(client=self.client),
            db_path=self.db_path,
        )

        # Initialize long-term memory retrieval.
        memory_retriever = MemoryRetriever(
            db_path=self.db_path,
        )

        # Initialize cross-chat context retrieval.
        conversation_retriever = ConversationRetriever(
            db_path=self.db_path,
        )

        # Build the central chat engine.
        self.chat_engine = ChatEngine(
            client=self.client,
            db_path=self.db_path,
            retriever=retriever,
            max_context_chunks=self.settings["top_k"],
            learning_manager=learning_manager,
            memory_retriever=memory_retriever,
            conversation_retriever=conversation_retriever,
        )

    def refresh_settings(self) -> dict:
        """Reload application settings from the database."""

        if self.chat_engine is None or get_all_settings(self.db_path) != self.settings:
            previous = self.chat_engine
            self.initialize()
            if previous is not None:
                previous.close()
        return self.settings

    def close(self) -> None:
        """Close application connections."""

        if self.chat_engine is not None:
            self.chat_engine.close()
            self.chat_engine = None
            self.client = None
