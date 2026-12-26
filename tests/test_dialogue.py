from unittest.mock import MagicMock

import pytest

from core.chat_engine import ChatEngine
from core.ollama_client import OllamaClient, OllamaResponseError
from database.migrations import apply_migrations
from database.repositories.message_repo import save_turn


def test_local_recall_uses_user_only_and_current_chat(tmp_path):
    path = tmp_path / "dialogue.db"
    apply_migrations(path)
    client = MagicMock(model="test-model")
    client.chat.return_value = "Unknown"
    engine = ChatEngine(client=client, db_path=path)
    chat = engine.create_new_conversation()
    other = engine.create_new_conversation()
    save_turn(chat, "My name is Mina.", "My name is Alex.", [], path)
    assert engine.send_message(chat, "اسمم چیه؟") == "نام شما Mina است."
    assert engine.send_message(other, "What is my name?") == "Unknown"
    save_turn(chat, "سلام! نام من نیما است.", "سلام", [], path)
    assert list(engine.send_message_stream(chat, "What's my name?")) == ["Your name is نیما."]


def test_truncated_stream_does_not_commit(tmp_path):
    path = tmp_path / "stream.db"
    apply_migrations(path)
    client = OllamaClient()
    client.session = MagicMock()
    response = client.session.post.return_value.__enter__.return_value
    response.iter_lines.return_value = [b'{"message":{"content":"partial"}}']
    engine = ChatEngine(client=client, db_path=path)
    chat = engine.create_new_conversation()
    with pytest.raises(OllamaResponseError):
        list(engine.send_message_stream_with_metrics(chat, "Hi"))
    assert engine.get_history(chat) == []
