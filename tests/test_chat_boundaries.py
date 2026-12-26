from unittest.mock import MagicMock

import numpy as np
import pytest

from core.dialogue import name_answer, response_language
from core.ollama_client import OllamaClient, OllamaResponseError
from database.migrations import apply_migrations
from database.repositories.embedding_repo import save_embedding
from database.repositories.knowledge_repo import (
    create_knowledge_source,
    get_knowledge_chunks,
    save_knowledge_chunks,
    update_knowledge_source_status,
)
from database.repositories.settings_repo import set_setting
from knowledge.vector_search import VectorSearch
from services.chat_service import ChatService


@pytest.fixture
def service(tmp_path):
    path = tmp_path / "isolated.db"
    apply_migrations(path)
    for key, value in {"model_name": "local-test", "memory_enabled": False, "top_k": 8}.items():
        set_setting(key, value, db_path=path)
    instance = ChatService(path)
    yield instance
    instance.close()


def test_disabled_memory_skips_analysis(service):
    engine = service.chat_engine
    engine.learning_manager.analyze_message = MagicMock()
    engine._analyze_learning(engine.create_new_conversation(), "I prefer Python")
    engine.learning_manager.analyze_message.assert_not_called()


def test_learning_uses_configured_model(service):
    assert service.chat_engine.learning_manager.extractor.client.model == "local-test"


def test_empty_library_needs_no_model(service):
    retriever = service.chat_engine.retriever
    retriever.embedding_service.embed_text = MagicMock(side_effect=OSError("offline"))
    assert retriever.retrieve("hello") == []


def test_chunk_budget_matches_slider(service):
    engine = service.chat_engine
    engine.retriever.retrieve = MagicMock(return_value=[
        {"content": f"section {index}", "chunk_id": index, "source_title": "Doc"}
        for index in range(8)
    ])
    _, chunks = engine._build_response_messages(engine.create_new_conversation(), "query")
    assert len(chunks) == 8


def test_search_only_published_documents(tmp_path):
    path = tmp_path / "search.db"
    apply_migrations(path)
    source = create_knowledge_source(title="Doc", source_type="file", db_path=path)
    save_knowledge_chunks(source, [{"content": "data", "chunk_index": 0}], db_path=path, mark_completed=False)
    chunk_id = get_knowledge_chunks(source, db_path=path)[0]["chunk_id"]
    vector = np.array([1., 0.], dtype=np.float32)
    save_embedding(chunk_id, "test", vector, db_path=path)
    search = VectorSearch("test", db_path=path)
    for status in ("processing", "failed", "completed"):
        update_knowledge_source_status(source, status, db_path=path)
        assert bool(search.search(vector)) == (status == "completed")


@pytest.mark.parametrize("payload", [None, {"message": None}, {"message": {"content": [1]}}])
@pytest.mark.parametrize("stream", [True, False])
def test_invalid_ollama_payload_is_a_handled_error(payload, stream):
    import json

    client = OllamaClient()
    client.session = MagicMock()
    response = client.session.post.return_value
    response.json.return_value = payload
    response.__enter__.return_value.iter_lines.return_value = [json.dumps(payload).encode()]
    with pytest.raises(OllamaResponseError):
        if stream:
            list(client.chat_stream([]))
        else:
            client.chat([])


def test_name_correction_in_a_single_message():
    history = [{"role": "user", "content": "My name is Ada. My name is Mina."}]
    assert name_answer("What's my name?", lambda: history) == "Your name is Mina."


@pytest.mark.parametrize(("question", "language"), [
    ("سلام، حالت چطوره؟", "Persian"),
    ("سلام", "Persian"),
    ("What’s new? 😊", "English"),
])
def test_language_with_punctuation(question, language):
    assert response_language(question) == language


def test_refresh_applies_settings_to_running_engine(service):
    set_setting("model_name", "updated-model", db_path=service.db_path)
    set_setting("knowledge_enabled", False, db_path=service.db_path)
    service.refresh_settings()
    assert service.chat_engine.client.model == "updated-model"
    assert service.chat_engine.retriever is None


def test_partial_settings_failure_rolls_back(service):
    import sqlite3

    from database.connection import database_connection
    from database.repositories.settings_repo import get_all_settings, set_settings

    with database_connection(service.db_path) as connection:
        connection.execute("""
            CREATE TRIGGER reject_temperature BEFORE UPDATE ON app_settings
            WHEN NEW.setting_key = 'temperature'
            BEGIN SELECT RAISE(ABORT, 'test failure'); END
        """)
    previous = get_all_settings(service.db_path)
    with pytest.raises(sqlite3.IntegrityError):
        set_settings({"model_name": "uncommitted", "temperature": 0.2}, db_path=service.db_path)
    assert get_all_settings(service.db_path) == previous
