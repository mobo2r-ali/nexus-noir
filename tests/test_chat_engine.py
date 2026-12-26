import pytest

from core.chat_engine import ChatEngine
from database.migrations import apply_migrations
from database.repositories.generation_metrics_repo import (
    get_recent_generation_metrics,
)


class FakeOllamaClient:
    """A fake Ollama client for isolated ChatEngine tests."""

    def __init__(self):
        self.model = "test-model"
        self.chat_calls = []
        self.stream_calls = []
        self.closed = False

    def chat(
        self,
        messages,
        temperature=0.7,
        max_tokens=2048,
    ):
        self.chat_calls.append(messages)
        return "This is a test response."

    def chat_stream(
        self,
        messages,
        temperature=0.7,
        max_tokens=2048,
    ):
        self.stream_calls.append(messages)
        yield "Hello"
        yield " "
        yield "world"

    def chat_stream_with_metrics(
        self,
        messages,
        temperature=0.7,
        max_tokens=2048,
    ):
        self.stream_calls.append(messages)

        yield {
            "type": "content",
            "content": "Hello",
        }
        yield {
            "type": "content",
            "content": " ",
        }
        yield {
            "type": "content",
            "content": "world",
        }
        yield {
            "type": "metrics",
            "eval_count": 3,
            "eval_duration": 1_000_000_000,
            "total_duration": 1_500_000_000,
            "prompt_eval_count": 20,
            "done_reason": "stop",
        }

    def close(self):
        self.closed = True


class FakeRetriever:
    """A fake retriever for isolated RAG tests."""

    def __init__(self, results=None):
        self.results = results or []
        self.queries = []
        self.top_k_values = []

    def retrieve(self, query, top_k=None):
        self.queries.append(query)
        self.top_k_values.append(top_k)
        return self.results


class FakeMemoryRetriever:
    """A fake memory retriever for isolated ChatEngine tests."""

    def __init__(self, results=None):
        self.results = results or []
        self.queries = []
        self.top_k_values = []

    def retrieve(self, query, top_k=None):
        self.queries.append(query)
        self.top_k_values.append(top_k)
        return self.results


class FakeConversationRetriever:
    """A fake conversation retriever for isolated ChatEngine tests."""

    def __init__(self, results=None):
        self.results = results or []
        self.queries = []
        self.exclude_conversation_ids = []
        self.top_k_values = []

    def retrieve(
        self,
        query,
        exclude_conversation_id,
        top_k=None,
    ):
        self.queries.append(query)
        self.exclude_conversation_ids.append(
            exclude_conversation_id
        )
        self.top_k_values.append(top_k)

        return self.results


class FakeLearningManager:
    """A fake LearningManager for isolated ChatEngine tests."""

    def __init__(self, suggestions=None):
        self.suggestions = suggestions or []
        self.analyze_calls = []
        self.confirm_calls = []
        self.reject_calls = []

    def analyze_message(self, message, conversation_id=None):
        self.analyze_calls.append(
            {
                "message": message,
                "conversation_id": conversation_id,
            }
        )
        return self.suggestions

    def get_pending(self, suggestion_id=None):
        if suggestion_id is None:
            return self.suggestions

        return [
            suggestion
            for suggestion in self.suggestions
            if suggestion["suggestion_id"] == suggestion_id
        ]

    def confirm(self, suggestion_id):
        self.confirm_calls.append(suggestion_id)
        return 123

    def reject(self, suggestion_id):
        self.reject_calls.append(suggestion_id)
        return True


@pytest.fixture
def engine(tmp_path):
    db_path = tmp_path / "test_chat_engine.db"
    apply_migrations(db_path)

    client = FakeOllamaClient()

    chat_engine = ChatEngine(
        client=client,
        db_path=db_path,
        system_prompt="Test system prompt.",
    )

    yield chat_engine

    chat_engine.close()


def test_create_new_conversation(engine):
    conversation_id = engine.create_new_conversation(
        "Test Conversation"
    )

    conversation = engine._get_conversation(conversation_id)

    assert conversation["title"] == "Test Conversation"
    assert conversation["model_name"] == "test-model"


def test_send_message_saves_user_and_assistant_messages(engine):
    conversation_id = engine.create_new_conversation()

    response = engine.send_message(
        conversation_id,
        "Hello chatbot",
    )

    history = engine.get_history(conversation_id)

    assert response == "This is a test response."
    assert len(history) == 2

    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello chatbot"

    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == response


def test_send_message_uses_conversation_context(engine):
    conversation_id = engine.create_new_conversation()

    engine.send_message(
        conversation_id,
        "My favorite language is Python.",
    )

    engine.send_message(
        conversation_id,
        "What is my favorite language?",
    )

    assert len(engine.client.chat_calls) == 2

    second_call = engine.client.chat_calls[1]

    assert second_call[0] == {
        "role": "system",
        "content": "Test system prompt.",
    }

    assert second_call[1]["content"] == (
        "My favorite language is Python."
    )

    assert second_call[2]["role"] == "assistant"

    assert second_call[3]["content"] == (
        "What is my favorite language?"
    )


def test_send_message_rejects_empty_content(engine):
    conversation_id = engine.create_new_conversation()

    with pytest.raises(ValueError):
        engine.send_message(conversation_id, "   ")

    assert engine.get_history(conversation_id) == []


def test_send_message_rejects_invalid_conversation(engine):
    with pytest.raises(ValueError):
        engine.send_message(
            999999,
            "Hello chatbot",
        )


def test_streaming_saves_complete_response(engine):
    conversation_id = engine.create_new_conversation()

    chunks = list(
        engine.send_message_stream(
            conversation_id,
            "Explain Python.",
        )
    )

    history = engine.get_history(conversation_id)

    assert chunks == ["Hello", " ", "world"]
    assert len(history) == 2

    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Hello world"


def test_streaming_uses_conversation_context(engine):
    conversation_id = engine.create_new_conversation()

    list(
        engine.send_message_stream(
            conversation_id,
            "Remember the number 42.",
        )
    )

    assert len(engine.client.stream_calls) == 1

    messages = engine.client.stream_calls[0]

    assert messages[0]["role"] == "system"
    assert messages[1]["content"] == "Remember the number 42."


def test_close_closes_client(engine):
    client = engine.client

    engine.close()

    assert client.closed is True


def test_send_message_uses_retrieved_context(tmp_path):
    db_path = tmp_path / "test_rag_chat.db"
    apply_migrations(db_path)

    client = FakeOllamaClient()
    retriever = FakeRetriever(
        results=[
            {
                "chunk_id": 1,
                "content": "Python is a programming language.",
                "similarity": 0.92,
                "source_title": "Python Guide",
            },
            {
                "chunk_id": 2,
                "content": "Python supports object-oriented programming.",
                "similarity": 0.87,
                "source_title": "Python Guide",
            },
        ]
    )

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        system_prompt="Test system prompt.",
        retriever=retriever,
    )

    try:
        conversation_id = engine.create_new_conversation()

        engine.send_message(
            conversation_id,
            "What is Python?",
        )

        messages = client.chat_calls[0]

        assert retriever.queries == ["What is Python?"]
        assert any(
            "Python is a programming language."
            in message["content"]
            for message in messages
        )
        assert any(
            "Python supports object-oriented programming."
            in message["content"]
            for message in messages
        )
    finally:
        engine.close()


def test_send_message_without_retriever_keeps_normal_context(engine):
    conversation_id = engine.create_new_conversation()

    engine.send_message(
        conversation_id,
        "Hello chatbot",
    )

    messages = engine.client.chat_calls[0]

    assert len(messages) == 2
    assert messages[0]["content"] == "Test system prompt."
    assert messages[1]["content"] == "Hello chatbot"


def test_send_message_stream_uses_retrieved_context(tmp_path):
    db_path = tmp_path / "test_rag_stream.db"
    apply_migrations(db_path)

    client = FakeOllamaClient()
    retriever = FakeRetriever(
        results=[
            {
                "chunk_id": 3,
                "content": "RAG combines retrieval and generation.",
                "similarity": 0.95,
                "source_title": "RAG Guide",
            }
        ]
    )

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        retriever=retriever,
    )

    try:
        conversation_id = engine.create_new_conversation()

        chunks = list(
            engine.send_message_stream(
                conversation_id,
                "Explain RAG.",
            )
        )

        messages = client.stream_calls[0]

        assert chunks == ["Hello", " ", "world"]
        assert retriever.queries == ["Explain RAG."]
        assert any(
            "RAG combines retrieval and generation."
            in message["content"]
            for message in messages
        )

        history = engine.get_history(conversation_id)

        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["role"] == "assistant"
        assert history[1]["content"] == "Hello world"
    finally:
        engine.close()


def test_send_message_with_empty_retrieval_results(tmp_path):
    db_path = tmp_path / "test_empty_rag.db"
    apply_migrations(db_path)

    client = FakeOllamaClient()
    retriever = FakeRetriever(results=[])

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        retriever=retriever,
    )

    try:
        conversation_id = engine.create_new_conversation()

        engine.send_message(
            conversation_id,
            "What is Python?",
        )

        messages = client.chat_calls[0]

        assert retriever.queries == ["What is Python?"]
        assert len(messages) == 2
        assert messages[-1]["content"] == "What is Python?"
    finally:
        engine.close()


def test_send_message_with_sources_returns_response_and_sources(tmp_path):
    db_path = tmp_path / "test_source_attribution.db"
    apply_migrations(db_path)

    client = FakeOllamaClient()
    retriever = FakeRetriever(
        results=[
            {
                "chunk_id": 1,
                "source_id": 10,
                "content": "Python is a programming language.",
                "similarity": 0.92,
                "source_title": "Python Guide",
                "file_name": "python_guide.txt",
            },
            {
                "chunk_id": 2,
                "source_id": 10,
                "content": "Python supports object-oriented programming.",
                "similarity": 0.87,
                "source_title": "Python Guide",
                "file_name": "python_guide.txt",
            },
            {
                "chunk_id": 3,
                "source_id": 20,
                "content": "RAG combines retrieval and generation.",
                "similarity": 0.85,
                "source_title": "RAG Guide",
                "file_name": "rag_guide.txt",
            },
        ]
    )

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        retriever=retriever,
    )

    try:
        conversation_id = engine.create_new_conversation()

        result = engine.send_message_with_sources(
            conversation_id,
            "Explain Python and RAG.",
        )

        assert result["response"] == "This is a test response."
        assert len(result["sources"]) == 2

        first_source = result["sources"][0]

        assert first_source["source_id"] == 10
        assert first_source["source_title"] == "Python Guide"
        assert first_source["file_name"] == "python_guide.txt"
        assert first_source["similarity"] == 0.92
        assert first_source["chunk_ids"] == [1, 2]

        second_source = result["sources"][1]

        assert second_source["source_id"] == 20
        assert second_source["source_title"] == "RAG Guide"
        assert second_source["chunk_ids"] == [3]

        history = engine.get_history(conversation_id)

        assert len(history) == 2
        assert history[0]["content"] == "Explain Python and RAG."
        assert history[1]["content"] == result["response"]

    finally:
        engine.close()


def test_send_message_with_sources_returns_empty_sources_without_retriever(
    engine,
):
    conversation_id = engine.create_new_conversation()

    result = engine.send_message_with_sources(
        conversation_id,
        "Hello chatbot",
    )

    assert result == {
        "response": "This is a test response.",
        "sources": [],
    }


def test_send_message_with_sources_empty_when_nothing_is_retrieved(
    tmp_path,
):
    db_path = tmp_path / "test_empty_sources.db"
    apply_migrations(db_path)

    client = FakeOllamaClient()
    retriever = FakeRetriever(results=[])

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        retriever=retriever,
    )

    try:
        conversation_id = engine.create_new_conversation()

        result = engine.send_message_with_sources(
            conversation_id,
            "What is Python?",
        )

        assert result["response"] == "This is a test response."
        assert result["sources"] == []

    finally:
        engine.close()


def test_select_context_chunks_respects_max_chunks():
    chunks = [
        {"content": "First chunk"},
        {"content": "Second chunk"},
        {"content": "Third chunk"},
    ]

    selected = ChatEngine._select_context_chunks(
        chunks,
        max_context_chars=100,
        max_context_chunks=2,
    )

    assert len(selected) == 2
    assert selected == chunks[:2]


def test_select_context_chunks_respects_max_chars():
    chunks = [
        {"content": "A" * 10},
        {"content": "B" * 15},
        {"content": "C" * 20},
    ]

    selected = ChatEngine._select_context_chunks(
        chunks,
        max_context_chars=25,
        max_context_chunks=5,
    )

    assert len(selected) == 2
    assert sum(len(chunk["content"]) for chunk in selected) == 25


def test_select_context_chunks_skips_oversized_chunk():
    chunks = [
        {"content": "A" * 30},
        {"content": "B" * 10},
        {"content": "C" * 15},
    ]

    selected = ChatEngine._select_context_chunks(
        chunks,
        max_context_chars=20,
        max_context_chunks=5,
    )

    assert selected == [chunks[1]]


def test_select_context_chunks_skips_invalid_content():
    chunks = [
        {"content": ""},
        {"content": None},
        {"content": 123},
        {"content": "   "},
        {"content": "Valid content"},
    ]

    selected = ChatEngine._select_context_chunks(
        chunks,
        max_context_chars=100,
        max_context_chunks=5,
    )

    assert selected == [chunks[4]]


def test_select_context_chunks_respects_both_limits():
    chunks = [
        {"content": "A" * 10},
        {"content": "B" * 10},
        {"content": "C" * 10},
    ]

    selected = ChatEngine._select_context_chunks(
        chunks,
        max_context_chars=20,
        max_context_chunks=1,
    )

    assert len(selected) == 1
    assert selected == [chunks[0]]


def test_source_attribution_only_includes_selected_context_chunks(tmp_path):
    db_path = tmp_path / "test_selected_sources.db"
    apply_migrations(db_path)

    client = FakeOllamaClient()

    retriever = FakeRetriever(
        results=[
            {
                "chunk_id": 1,
                "source_id": 10,
                "content": "Python is a programming language.",
                "similarity": 0.92,
                "source_title": "Python Guide",
                "file_name": "python_guide.txt",
            },
            {
                "chunk_id": 2,
                "source_id": 10,
                "content": "Python supports object-oriented programming.",
                "similarity": 0.87,
                "source_title": "Python Guide",
                "file_name": "python_guide.txt",
            },
            {
                "chunk_id": 3,
                "source_id": 20,
                "content": "RAG combines retrieval and generation.",
                "similarity": 0.85,
                "source_title": "RAG Guide",
                "file_name": "rag_guide.txt",
            },
        ]
    )

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        retriever=retriever,
        max_context_chars=100,
        max_context_chunks=2,
    )

    try:
        conversation_id = engine.create_new_conversation()

        result = engine.send_message_with_sources(
            conversation_id,
            "Explain Python and RAG.",
        )

        assert len(result["sources"]) == 1

        source = result["sources"][0]

        assert source["source_id"] == 10
        assert source["source_title"] == "Python Guide"
        assert source["file_name"] == "python_guide.txt"
        assert source["chunk_ids"] == [1, 2]

        assert "RAG Guide" not in str(result["sources"])

        model_messages = client.chat_calls[-1]
        context_message = model_messages[-1]["content"]

        assert "Python is a programming language." in context_message
        assert (
            "Python supports object-oriented programming." in context_message
        )
        assert "RAG combines retrieval and generation." not in context_message

    finally:
        engine.close()


def test_send_message_analyzes_learning_message(engine):
    learning_manager = FakeLearningManager()

    engine.learning_manager = learning_manager
    conversation_id = engine.create_new_conversation()

    response = engine.send_message(
        conversation_id=conversation_id,
        content="I prefer learning Python with practical projects.",
    )

    assert response == "This is a test response."
    assert len(learning_manager.analyze_calls) == 1

    assert learning_manager.analyze_calls[0] == {
        "message": "I prefer learning Python with practical projects.",
        "conversation_id": conversation_id,
    }


def test_send_message_with_sources_analyzes_learning_message(engine):
    learning_manager = FakeLearningManager()

    engine.learning_manager = learning_manager
    conversation_id = engine.create_new_conversation()

    result = engine.send_message_with_sources(
        conversation_id=conversation_id,
        content="My goal is to become a data scientist.",
    )

    assert result["response"] == "This is a test response."
    assert result["sources"] == []
    assert len(learning_manager.analyze_calls) == 1

    assert learning_manager.analyze_calls[0] == {
        "message": "My goal is to become a data scientist.",
        "conversation_id": conversation_id,
    }


def test_send_message_stream_analyzes_learning_message(engine):
    learning_manager = FakeLearningManager()

    engine.learning_manager = learning_manager
    conversation_id = engine.create_new_conversation()

    chunks = list(
        engine.send_message_stream(
            conversation_id=conversation_id,
            content="I want to improve my Python programming skills.",
        )
    )

    assert "".join(chunks) == "Hello world"

    assert len(learning_manager.analyze_calls) == 1
    assert learning_manager.analyze_calls[0] == {
        "message": "I want to improve my Python programming skills.",
        "conversation_id": conversation_id,
    }


def test_learning_helpers_delegate_to_manager(engine):
    suggestion = {
        "suggestion_id": "test-suggestion-1",
        "memory_type": "preference",
        "content": "I prefer practical Python projects.",
        "importance": 0.8,
    }

    learning_manager = FakeLearningManager(
        suggestions=[suggestion]
    )
    engine.learning_manager = learning_manager

    pending = engine.get_pending_learning_suggestions()

    assert pending == [suggestion]

    selected = engine.get_pending_learning_suggestions(
        suggestion_id="test-suggestion-1"
    )

    assert selected == [suggestion]

    memory_id = engine.confirm_learning("test-suggestion-1")

    assert memory_id == 123
    assert learning_manager.confirm_calls == ["test-suggestion-1"]

    result = engine.reject_learning("test-suggestion-1")

    assert result is True
    assert learning_manager.reject_calls == ["test-suggestion-1"]


def test_learning_helpers_without_manager_are_safe(engine):
    assert engine.learning_manager is None

    assert engine._analyze_learning(
        conversation_id=1,
        content="I prefer Python.",
    ) == []

    assert engine.get_pending_learning_suggestions() == []

    assert engine.confirm_learning("unknown-suggestion") is None

    assert engine.reject_learning("unknown-suggestion") is False


def test_send_message_uses_retrieved_long_term_memories(tmp_path):
    db_path = tmp_path / "test_memory_chat.db"
    apply_migrations(db_path)

    client = FakeOllamaClient()

    memory_retriever = FakeMemoryRetriever(
        results=[
            {
                "memory_id": 1,
                "memory_type": "preference",
                "content": (
                    "The user prefers learning Python through "
                    "practical projects."
                ),
                "importance": 0.9,
                "relevance_score": 0.95,
            },
            {
                "memory_id": 2,
                "memory_type": "goal",
                "content": "The user wants to become a data scientist.",
                "importance": 0.85,
                "relevance_score": 0.90,
            },
        ]
    )

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        system_prompt="Test system prompt.",
        memory_retriever=memory_retriever,
    )

    try:
        conversation_id = engine.create_new_conversation()

        engine.send_message(
            conversation_id,
            "How should I learn Python?",
        )

        messages = client.chat_calls[0]

        assert memory_retriever.queries == [
            "How should I learn Python?"
        ]
        assert memory_retriever.top_k_values == [5]

        memory_messages = [
            message
            for message in messages
            if "<long_term_memory>" in message["content"]
        ]

        assert len(memory_messages) == 1

        memory_context = memory_messages[0]["content"]

        assert "practical projects" in memory_context
        assert "data scientist" in memory_context
        assert messages[0]["content"] == "Test system prompt."

    finally:
        engine.close()


def test_send_message_skips_memories_when_memory_is_disabled(tmp_path):
    from database.repositories.settings_repo import set_setting

    db_path = tmp_path / "test_disabled_memory.db"
    apply_migrations(db_path)

    set_setting(
        "memory_enabled",
        False,
        db_path=db_path,
    )

    client = FakeOllamaClient()
    memory_retriever = FakeMemoryRetriever(
        results=[
            {
                "memory_id": 1,
                "memory_type": "preference",
                "content": "The user prefers Python.",
                "importance": 0.9,
            }
        ]
    )

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        memory_retriever=memory_retriever,
    )

    try:
        conversation_id = engine.create_new_conversation()

        engine.send_message(
            conversation_id,
            "What programming language should I learn?",
        )

        messages = client.chat_calls[0]

        assert memory_retriever.queries == []
        assert not any(
            "<long_term_memory>" in message["content"]
            for message in messages
        )

    finally:
        engine.close()


def test_send_message_respects_max_memory_items(tmp_path):
    from database.migrations import apply_migrations

    db_path = tmp_path / "test.db"
    apply_migrations(db_path)

    memories = [
        {
            "memory_id": i,
            "memory_type": "preference",
            "content": f"Preference memory {i}",
        }
        for i in range(1, 4)
    ]

    memory_retriever = FakeMemoryRetriever(results=memories)

    client = FakeOllamaClient()
    engine = ChatEngine(
        client=client,
        db_path=db_path,
        memory_retriever=memory_retriever,
        max_memory_items=2,
    )

    conversation_id = engine.create_new_conversation()
    engine.send_message(conversation_id, "What do I prefer?")

    system_messages = [
        message
        for message in client.chat_calls[-1]
        if message["role"] == "system"
        and "<long_term_memory>" in message["content"]
    ]
    assert len(system_messages) == 1
    assert "Preference memory 1" in system_messages[0]["content"]
    assert "Preference memory 2" in system_messages[0]["content"]
    assert "Preference memory 3" not in system_messages[0]["content"]


def test_send_message_respects_max_memory_chars(tmp_path):
    db_path = tmp_path / "test.db"
    apply_migrations(db_path)

    memories = [
        {
            "memory_id": 1,
            "memory_type": "preference",
            "content": "A" * 100,
        },
        {
            "memory_id": 2,
            "memory_type": "goal",
            "content": "B" * 100,
        },
    ]

    memory_retriever = FakeMemoryRetriever(results=memories)

    client = FakeOllamaClient()
    engine = ChatEngine(
        client=client,
        db_path=db_path,
        memory_retriever=memory_retriever,
        max_memory_chars=120,
    )

    conversation_id = engine.create_new_conversation()
    engine.send_message(conversation_id, "What do you remember?")

    system_messages = [
        message
        for message in client.chat_calls[-1]
        if message["role"] == "system"
        and "<long_term_memory>" in message["content"]
    ]

    assert len(system_messages) == 1
    assert "A" * 100 in system_messages[0]["content"]
    assert "B" * 100 not in system_messages[0]["content"]


def test_send_message_stream_uses_long_term_memories(tmp_path):
    db_path = tmp_path / "test.db"
    apply_migrations(db_path)

    memories = [
        {
            "memory_id": 1,
            "memory_type": "preference",
            "content": "I prefer practical Python projects.",
        }
    ]

    memory_retriever = FakeMemoryRetriever(results=memories)

    client = FakeOllamaClient()
    engine = ChatEngine(
        client=client,
        db_path=db_path,
        memory_retriever=memory_retriever,
    )

    conversation_id = engine.create_new_conversation()

    response = "".join(
        engine.send_message_stream(
            conversation_id,
            "Suggest a Python learning path."
        )
    )

    assert response == "Hello world"
    assert len(client.stream_calls) == 1
    assert memory_retriever.queries == [
        "Suggest a Python learning path."
    ]

    system_messages = [
        message
        for message in client.stream_calls[-1]
        if message["role"] == "system"
        and "<long_term_memory>" in message["content"]
    ]

    assert len(system_messages) == 1
    assert (
        "I prefer practical Python projects."
        in system_messages[0]["content"]
    )


def test_send_message_stream_with_metrics(engine):
    conversation_id = engine.create_new_conversation()

    events = list(
        engine.send_message_stream_with_metrics(
            conversation_id,
            "Hello chatbot",
        )
    )

    history = engine.get_history(conversation_id)

    assert [event["type"] for event in events] == [
        "content",
        "content",
        "content",
        "complete",
    ]

    assert "".join(
        event["content"]
        for event in events
        if event["type"] == "content"
    ) == "Hello world"

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Hello world"

    metrics = get_recent_generation_metrics(
        model_name="test-model",
        db_path=engine.db_path,
    )

    assert len(metrics) == 1
    assert metrics[0]["output_tokens"] == 3
    assert metrics[0]["output_chars"] == len("Hello world")
    assert metrics[0]["eval_duration_ns"] == 1_000_000_000
    assert metrics[0]["total_duration_ns"] == 1_500_000_000
    assert metrics[0]["done_reason"] == "stop"


def test_send_message_uses_previous_conversation_context(tmp_path):
    db_path = tmp_path / "test_previous_context.db"
    apply_migrations(db_path)

    previous_messages = [
        {
            "message_id": 10,
            "conversation_id": 1,
            "conversation_title": "Python Learning",
            "role": "user",
            "content": "I want to learn Python through practical projects.",
            "similarity": 0.85,
            "relevance_score": 0.85,
        },
        {
            "message_id": 11,
            "conversation_id": 1,
            "conversation_title": "Python Learning",
            "role": "assistant",
            "content": "We can build small projects step by step.",
            "similarity": 0.80,
            "relevance_score": 0.80,
        },
    ]

    conversation_retriever = FakeConversationRetriever(
        results=previous_messages
    )
    client = FakeOllamaClient()

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        system_prompt="Test system prompt.",
        conversation_retriever=conversation_retriever,
    )

    try:
        conversation_id = engine.create_new_conversation(
            "Current Conversation"
        )

        engine.send_message(
            conversation_id,
            "How should I continue learning Python?",
        )

        messages = client.chat_calls[-1]

        assert conversation_retriever.queries == [
            "How should I continue learning Python?"
        ]
        assert conversation_retriever.exclude_conversation_ids == [
            conversation_id
        ]
        assert conversation_retriever.top_k_values == [5]

        previous_context_messages = [
            message
            for message in messages
            if "<previous_conversations>" in message["content"]
        ]

        assert len(previous_context_messages) == 1

        context = previous_context_messages[0]["content"]

        assert "Python Learning" in context
        assert "practical projects" in context
        assert "small projects step by step" in context
        assert messages[0]["content"] == "Test system prompt."

    finally:
        engine.close()


def test_send_message_skips_previous_context_when_disabled(tmp_path):
    from database.repositories.settings_repo import set_setting

    db_path = tmp_path / "test_disabled_previous_context.db"
    apply_migrations(db_path)

    set_setting(
        "cross_chat_context_enabled",
        False,
        db_path=db_path,
    )

    conversation_retriever = FakeConversationRetriever(
        results=[
            {
                "message_id": 10,
                "conversation_id": 1,
                "conversation_title": "Old Conversation",
                "role": "user",
                "content": "I prefer Python projects.",
            }
        ]
    )

    client = FakeOllamaClient()

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        conversation_retriever=conversation_retriever,
    )

    try:
        conversation_id = engine.create_new_conversation()

        engine.send_message(
            conversation_id,
            "What should I learn next?",
        )

        messages = client.chat_calls[-1]

        assert conversation_retriever.queries == []

        assert not any(
            "<previous_conversations>" in message["content"]
            for message in messages
        )

    finally:
        engine.close()


def test_send_message_respects_previous_context_limits(tmp_path):
    db_path = tmp_path / "test_previous_context_limits.db"
    apply_migrations(db_path)

    previous_messages = [
        {
            "message_id": 1,
            "conversation_id": 1,
            "conversation_title": "Old Chat",
            "role": "user",
            "content": "A" * 100,
        },
        {
            "message_id": 2,
            "conversation_id": 1,
            "conversation_title": "Old Chat",
            "role": "assistant",
            "content": "B" * 100,
        },
        {
            "message_id": 3,
            "conversation_id": 2,
            "conversation_title": "Another Chat",
            "role": "user",
            "content": "C" * 100,
        },
    ]

    conversation_retriever = FakeConversationRetriever(
        results=previous_messages
    )

    client = FakeOllamaClient()

    engine = ChatEngine(
        client=client,
        db_path=db_path,
        conversation_retriever=conversation_retriever,
        max_previous_context_messages=2,
        max_previous_context_chars=120,
    )

    try:
        conversation_id = engine.create_new_conversation()

        engine.send_message(
            conversation_id,
            "Continue our previous discussion.",
        )

        messages = client.chat_calls[-1]

        context_messages = [
            message
            for message in messages
            if "<previous_conversations>" in message["content"]
        ]

        assert len(context_messages) == 1

        context = context_messages[0]["content"]

        assert "A" * 100 in context
        assert "B" * 100 not in context
        assert "C" * 100 not in context

        assert context.count("[Previous Message") == 1

    finally:
        engine.close()


def test_long_history_keeps_latest_question_and_reply(engine):
    chat = engine.create_new_conversation()
    for index in range(51):
        engine.send_message(chat, f"question {index}")
    context = engine.client.chat_calls[-1]
    assert len(context) == 21
    assert context[-1] == {"role": "user", "content": "question 50"}
    history = engine.get_history(chat)
    assert len(history) == 100
    assert history[0]["content"] == "question 1"
    assert history[-2]["content"] == "question 50"


def test_interrupted_stream_leaves_history_untouched(engine):
    chat = engine.create_new_conversation()
    stream = engine.send_message_stream(chat, "Interrupted")
    next(stream)
    stream.close()
    assert engine.get_history(chat) == []


def test_stream_without_metrics_keeps_answer(engine, monkeypatch):
    chat = engine.create_new_conversation()
    monkeypatch.setattr(engine.client, "chat_stream_with_metrics",
                        lambda **kwargs: iter([{"type": "content", "content": "Answer"}]))
    events = list(engine.send_message_stream_with_metrics(chat, "Question"))
    assert events[-1]["type"] == "complete"
    assert engine.get_history(chat)[-1]["content"] == "Answer"


def test_archive_is_excluded_until_restored(engine):
    from database.repositories.conversation_repo import (
        archive_conversation,
        list_conversations,
    )
    from database.repositories.message_repo import list_messages_for_retrieval

    first = engine.create_new_conversation()
    second = engine.create_new_conversation()
    engine.send_message(first, "History")
    archive_conversation(first, db_path=engine.db_path)
    assert list_messages_for_retrieval(second, db_path=engine.db_path) == []
    assert list_conversations(archived_only=True, db_path=engine.db_path)[0]["conversation_id"] == first
    archive_conversation(first, archived=False, db_path=engine.db_path)
    assert len(list_messages_for_retrieval(second, db_path=engine.db_path)) == 2
