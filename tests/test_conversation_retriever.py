
import pytest

from core.conversation.conversation_retriever import ConversationRetriever
from database.migrations import apply_migrations
from database.repositories.conversation_repo import create_conversation
from database.repositories.message_repo import add_message


@pytest.fixture
def test_db(tmp_path):
    db_path = tmp_path / "conversation_retriever.db"
    apply_migrations(db_path)
    return db_path


@pytest.fixture
def conversations(test_db):
    python_chat = create_conversation(
        "Python Learning",
        db_path=test_db,
    )
    machine_learning_chat = create_conversation(
        "Machine Learning",
        db_path=test_db,
    )
    current_chat = create_conversation(
        "Current Conversation",
        db_path=test_db,
    )

    add_message(
        python_chat,
        "user",
        "I want to learn Python programming and functions.",
        db_path=test_db,
    )
    add_message(
        python_chat,
        "assistant",
        "Python functions help organize reusable code.",
        db_path=test_db,
    )
    add_message(
        machine_learning_chat,
        "user",
        "Explain machine learning algorithms and neural networks.",
        db_path=test_db,
    )
    add_message(
        machine_learning_chat,
        "assistant",
        "Neural networks are used in deep learning.",
        db_path=test_db,
    )
    add_message(
        current_chat,
        "user",
        "I am currently learning Python.",
        db_path=test_db,
    )

    return {
        "python": python_chat,
        "machine_learning": machine_learning_chat,
        "current": current_chat,
    }


def test_retrieve_relevant_messages(test_db, conversations):
    retriever = ConversationRetriever(db_path=test_db)

    results = retriever.retrieve(
        query="Python programming functions",
        exclude_conversation_id=conversations["current"],
    )

    assert results
    assert all(
        "Python" in item["content"]
        or "functions" in item["content"]
        for item in results
    )
    assert results[0]["similarity"] >= results[-1]["similarity"]


def test_excludes_current_conversation(test_db, conversations):
    retriever = ConversationRetriever(db_path=test_db)

    results = retriever.retrieve(
        query="Python learning",
        exclude_conversation_id=conversations["current"],
    )

    assert all(
        item["conversation_id"] != conversations["current"]
        for item in results
    )


def test_returns_message_metadata(test_db, conversations):
    retriever = ConversationRetriever(db_path=test_db)

    results = retriever.retrieve(
        query="Python functions",
        exclude_conversation_id=conversations["current"],
    )

    assert results

    result = results[0]

    assert "message_id" in result
    assert "conversation_id" in result
    assert "conversation_title" in result
    assert "role" in result
    assert "content" in result
    assert "created_at" in result
    assert "similarity" in result
    assert "relevance_score" in result


def test_retrieve_respects_top_k(test_db, conversations):
    retriever = ConversationRetriever(
        db_path=test_db,
        top_k=5,
    )

    results = retriever.retrieve(
        query="Python programming",
        exclude_conversation_id=conversations["current"],
        top_k=1,
    )

    assert len(results) == 1


def test_retrieve_respects_min_score(test_db, conversations):
    retriever = ConversationRetriever(
        db_path=test_db,
        min_score=0.0,
    )

    results = retriever.retrieve(
        query="Python programming",
        exclude_conversation_id=conversations["current"],
        min_score=0.9,
    )

    assert all(item["similarity"] >= 0.9 for item in results)


def test_retrieve_returns_empty_for_blank_query(
    test_db,
    conversations,
):
    retriever = ConversationRetriever(db_path=test_db)

    results = retriever.retrieve(
        query="   ",
        exclude_conversation_id=conversations["current"],
    )

    assert results == []


def test_retrieve_returns_empty_for_unrelated_query(
    test_db,
    conversations,
):
    retriever = ConversationRetriever(
        db_path=test_db,
        min_score=0.5,
    )

    results = retriever.retrieve(
        query="astronomy planets galaxies",
        exclude_conversation_id=conversations["current"],
    )

    assert results == []


def test_retrieve_returns_empty_when_no_previous_messages(test_db):
    current_chat = create_conversation(
        "Only Conversation",
        db_path=test_db,
    )

    retriever = ConversationRetriever(db_path=test_db)

    results = retriever.retrieve(
        query="Python programming",
        exclude_conversation_id=current_chat,
    )

    assert results == []


def test_retrieve_supports_persian_messages(test_db):
    previous_chat = create_conversation(
        "یادگیری پایتون",
        db_path=test_db,
    )
    current_chat = create_conversation(
        "گفتگوی فعلی",
        db_path=test_db,
    )

    add_message(
        previous_chat,
        "user",
        "می‌خواهم برنامه نویسی پایتون را یاد بگیرم.",
        db_path=test_db,
    )

    retriever = ConversationRetriever(
        db_path=test_db,
        min_score=0.0,
    )

    results = retriever.retrieve(
        query="پایتون برنامه نویسی",
        exclude_conversation_id=current_chat,
    )

    assert results
    assert results[0]["conversation_id"] == previous_chat


@pytest.mark.parametrize(
    "top_k",
    [0, -1, True, 1.5, "5"],
)
def test_constructor_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError):
        ConversationRetriever(top_k=top_k)


@pytest.mark.parametrize(
    "min_score",
    [-0.1, 1.1, True, "0.5"],
)
def test_constructor_rejects_invalid_min_score(min_score):
    with pytest.raises(ValueError):
        ConversationRetriever(min_score=min_score)


@pytest.mark.parametrize(
    "max_candidates",
    [0, -1, True, 1.5, "100"],
)
def test_constructor_rejects_invalid_max_candidates(
    max_candidates,
):
    with pytest.raises(ValueError):
        ConversationRetriever(max_candidates=max_candidates)


def test_retrieve_rejects_non_string_query(test_db):
    retriever = ConversationRetriever(db_path=test_db)

    with pytest.raises(TypeError):
        retriever.retrieve(
            query=123,
            exclude_conversation_id=1,
        )


@pytest.mark.parametrize(
    "conversation_id",
    [0, -1, True, 1.5, "1"],
)
def test_retrieve_rejects_invalid_conversation_id(
    test_db,
    conversation_id,
):
    retriever = ConversationRetriever(db_path=test_db)

    with pytest.raises(ValueError):
        retriever.retrieve(
            query="Python",
            exclude_conversation_id=conversation_id,
        )


def test_retrieve_does_not_modify_database(test_db, conversations):
    from database.repositories.conversation_repo import (
        list_conversations,
    )
    from database.repositories.message_repo import count_messages

    conversations_before = list_conversations(
        include_archived=True,
        db_path=test_db,
    )
    messages_before = count_messages(
        conversations["python"],
        db_path=test_db,
    )

    retriever = ConversationRetriever(db_path=test_db)

    retriever.retrieve(
        query="Python functions",
        exclude_conversation_id=conversations["current"],
    )

    conversations_after = list_conversations(
        include_archived=True,
        db_path=test_db,
    )
    messages_after = count_messages(
        conversations["python"],
        db_path=test_db,
    )

    assert conversations_before == conversations_after
    assert messages_before == messages_after
