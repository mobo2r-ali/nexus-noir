from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import MagicMock

import pytest

from core.chat_engine import ChatEngine
from core.dialogue import name_answer, response_language
from core.memory.memory_retriever import MemoryRetriever
from core.ollama_client import OllamaClient, OllamaError
from database.migrations import apply_migrations
from database.repositories.memory_repo import add_memory
from knowledge.document_loader import DocumentLoader, DocumentLoadError


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "pressure.db"
    apply_migrations(path)
    return path


def test_memory_requires_overlap(database):
    add_memory("preference", "کتاب پایتون", importance=1, db_path=database)
    retriever = MemoryRetriever(db_path=database)
    assert retriever.retrieve("weather") == []
    assert retriever.retrieve("كتاب")[0]["similarity"] > 0


def test_mixed_dialogue():
    assert response_language("سلام 👋") == "Persian"
    assert response_language("چطور Python رو نصب کنم؟") == "Persian"
    history = [{"role": "user", "content": "سلام، اسم من علی هست و تهران زندگی می‌کنم."}]
    assert name_answer("What’s my name?", lambda: history) == "Your name is علی."


def test_overlapping_turns_and_cancellation(database):
    client = MagicMock(model="test")
    client.chat_stream.return_value = iter(["partial", "end"])
    client.chat.return_value = "ok"
    first = ChatEngine(client=client, db_path=database)
    second = ChatEngine(client=client, db_path=str(database))
    chat = first.create_new_conversation()
    stream = first.send_message_stream(chat, "one")
    assert next(stream) == "partial"
    with pytest.raises(RuntimeError, match="in progress"):
        second.send_message(chat, "two")
    assert second.send_message(first.create_new_conversation(), "other") == "ok"
    stream.close()
    assert second.send_message(chat, "retry") == "ok"
    assert [row["content"] for row in first.get_history(chat)] == ["retry", "ok"]


@pytest.mark.parametrize("name, data", [
    ("bad.txt", b"abc\x00xyz"), ("broken.pdf", b"%PDF-1.7\ntruncated"),
    ("large.txt", b"a" * 2_000_001),
], ids=["binary", "truncated", "too-long"])
def test_invalid_documents(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    with pytest.raises(DocumentLoadError):
        DocumentLoader().load(path)


def test_socket_cut_and_retry(database, monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"message":{"content":"ok"}}\n')
            if self.server.complete:
                self.wfile.write(b'{"done":true}\n')

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.complete = False
        monkeypatch.setattr("core.ollama_client.OLLAMA_CHAT_ENDPOINT",
                            f"http://127.0.0.1:{server.server_port}/api/chat")
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        engine = ChatEngine(client=OllamaClient(timeout=5), db_path=database)
        try:
            chat = engine.create_new_conversation()
            with pytest.raises(OllamaError):
                list(engine.send_message_stream_with_metrics(chat, "cut"))
            assert engine.get_history(chat) == []
            server.complete = True
            assert list(engine.send_message_stream(chat, "retry")) == ["ok"]
            assert len(engine.get_history(chat)) == 2
        finally:
            engine.close()
            server.shutdown()
            thread.join()
