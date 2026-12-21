import sqlite3

import pytest

from database.migrations import apply_migrations
from database.repositories.conversation_repo import create_conversation
from database.repositories.memory_repo import (
    add_memory,
    count_memories,
    delete_memory,
    get_memory,
    list_memories,
    update_memory,
)
from database.repositories.message_repo import add_message


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    apply_migrations(path)
    return path


@pytest.fixture
def conversation_id(db_path):
    return create_conversation(
        title="Memory Test",
        db_path=db_path,
    )


def test_add_and_get_memory(db_path):
    memory_id = add_memory(
        memory_type="preference",
        content="The user prefers Python.",
        importance=0.8,
        db_path=db_path,
    )

    result = get_memory(memory_id, db_path=db_path)

    assert memory_id > 0
    assert result is not None
    assert result["memory_type"] == "preference"
    assert result["content"] == "The user prefers Python."
    assert result["importance"] == 0.8
    assert result["source_conversation_id"] is None


def test_add_memory_uses_default_importance(db_path):
    memory_id = add_memory(
        memory_type="fact",
        content="Python is a programming language.",
        db_path=db_path,
    )

    result = get_memory(memory_id, db_path=db_path)

    assert result["importance"] == 0.5


def test_add_memory_with_conversation(db_path, conversation_id):
    memory_id = add_memory(
        memory_type="preference",
        content="The user prefers step-by-step explanations.",
        source_conversation_id=conversation_id,
        db_path=db_path,
    )

    result = get_memory(memory_id, db_path=db_path)

    assert result["source_conversation_id"] == conversation_id


@pytest.mark.parametrize(
    "memory_type, content, importance",
    [
        ("", "Valid content", 0.5),
        ("preference", "", 0.5),
        ("preference", "Valid content", -0.1),
        ("preference", "Valid content", 1.1),
        ("preference", "Valid content", True),
        (None, "Valid content", 0.5),
        ("preference", None, 0.5),
    ],
)
def test_add_memory_rejects_invalid_input(
    db_path,
    memory_type,
    content,
    importance,
):
    with pytest.raises(ValueError):
        add_memory(
            memory_type=memory_type,
            content=content,
            importance=importance,
            db_path=db_path,
        )


@pytest.mark.parametrize(
    "conversation_id",
    [0, -1, True, "invalid"],
)
def test_add_memory_rejects_invalid_conversation_id(
    db_path,
    conversation_id,
):
    with pytest.raises(ValueError):
        add_memory(
            memory_type="fact",
            content="Valid content",
            source_conversation_id=conversation_id,
            db_path=db_path,
        )


def test_get_missing_memory(db_path):
    assert get_memory(999, db_path=db_path) is None


@pytest.mark.parametrize(
    "memory_id",
    [0, -1, True, "invalid"],
)
def test_get_memory_rejects_invalid_id(db_path, memory_id):
    with pytest.raises(ValueError):
        get_memory(memory_id, db_path=db_path)


def test_list_memories(db_path):
    add_memory("fact", "Fact A", 0.4, db_path=db_path)
    add_memory("preference", "Preference A", 0.9, db_path=db_path)
    add_memory("fact", "Fact B", 0.7, db_path=db_path)

    results = list_memories(db_path=db_path)

    assert len(results) == 3
    assert results[0]["importance"] == 0.9
    assert results[1]["importance"] == 0.7
    assert results[2]["importance"] == 0.4


def test_list_memories_filters_by_type(db_path):
    add_memory("fact", "Fact A", db_path=db_path)
    add_memory("preference", "Preference A", db_path=db_path)
    add_memory("fact", "Fact B", db_path=db_path)

    results = list_memories(
        memory_type="fact",
        db_path=db_path,
    )

    assert len(results) == 2
    assert all(item["memory_type"] == "fact" for item in results)


def test_list_memories_filters_by_importance(db_path):
    add_memory("fact", "Fact A", 0.3, db_path=db_path)
    add_memory("fact", "Fact B", 0.7, db_path=db_path)
    add_memory("fact", "Fact C", 0.9, db_path=db_path)

    results = list_memories(
        min_importance=0.7,
        db_path=db_path,
    )

    assert len(results) == 2
    assert all(item["importance"] >= 0.7 for item in results)


def test_list_memories_combines_filters(db_path):
    add_memory("fact", "Fact A", 0.9, db_path=db_path)
    add_memory("preference", "Preference A", 0.9, db_path=db_path)
    add_memory("fact", "Fact B", 0.4, db_path=db_path)

    results = list_memories(
        memory_type="fact",
        min_importance=0.8,
        db_path=db_path,
    )

    assert len(results) == 1
    assert results[0]["content"] == "Fact A"


def test_list_memories_pagination(db_path):
    for index in range(5):
        add_memory(
            "fact",
            f"Fact {index}",
            importance=0.5,
            db_path=db_path,
        )

    first_page = list_memories(
        limit=2,
        offset=0,
        db_path=db_path,
    )

    second_page = list_memories(
        limit=2,
        offset=2,
        db_path=db_path,
    )

    assert len(first_page) == 2
    assert len(second_page) == 2
    assert {
        item["memory_id"] for item in first_page
    }.isdisjoint({
        item["memory_id"] for item in second_page
    })


@pytest.mark.parametrize(
    "kwargs",
    [
        {"memory_type": ""},
        {"min_importance": -0.1},
        {"min_importance": 1.1},
        {"min_importance": True},
        {"limit": 0},
        {"limit": -1},
        {"limit": True},
        {"offset": -1},
        {"offset": True},
    ],
)
def test_list_memories_rejects_invalid_filters(db_path, kwargs):
    with pytest.raises(ValueError):
        list_memories(db_path=db_path, **kwargs)


def test_update_memory_content(db_path):
    memory_id = add_memory(
        "fact",
        "Old content",
        db_path=db_path,
    )

    result = update_memory(
        memory_id,
        content="Updated content",
        db_path=db_path,
    )

    memory = get_memory(memory_id, db_path=db_path)

    assert result is True
    assert memory["content"] == "Updated content"


def test_update_memory_importance(db_path):
    memory_id = add_memory(
        "fact",
        "Some content",
        importance=0.5,
        db_path=db_path,
    )

    result = update_memory(
        memory_id,
        importance=0.9,
        db_path=db_path,
    )

    memory = get_memory(memory_id, db_path=db_path)

    assert result is True
    assert memory["importance"] == 0.9


def test_update_memory_type(db_path):
    memory_id = add_memory(
        "fact",
        "Some content",
        db_path=db_path,
    )

    update_memory(
        memory_id,
        memory_type="preference",
        db_path=db_path,
    )

    memory = get_memory(memory_id, db_path=db_path)

    assert memory["memory_type"] == "preference"


def test_update_memory_multiple_fields(db_path):
    memory_id = add_memory(
        "fact",
        "Old content",
        db_path=db_path,
    )

    result = update_memory(
        memory_id,
        content="New content",
        importance=0.95,
        memory_type="preference",
        db_path=db_path,
    )

    memory = get_memory(memory_id, db_path=db_path)

    assert result is True
    assert memory["content"] == "New content"
    assert memory["importance"] == 0.95
    assert memory["memory_type"] == "preference"


def test_update_missing_memory(db_path):
    result = update_memory(
        999,
        content="Updated content",
        db_path=db_path,
    )

    assert result is False


def test_update_memory_rejects_invalid_input(db_path):
    memory_id = add_memory(
        "fact",
        "Valid content",
        db_path=db_path,
    )

    with pytest.raises(ValueError):
        update_memory(
            memory_id,
            content="",
            db_path=db_path,
        )

    with pytest.raises(ValueError):
        update_memory(
            memory_id,
            importance=1.5,
            db_path=db_path,
        )

    with pytest.raises(ValueError):
        update_memory(
            memory_id,
            memory_type="",
            db_path=db_path,
        )

    with pytest.raises(ValueError):
        update_memory(
            memory_id,
            db_path=db_path,
        )


def test_update_memory_rejects_invalid_id(db_path):
    with pytest.raises(ValueError):
        update_memory(
            0,
            content="Updated content",
            db_path=db_path,
        )


def test_delete_memory(db_path):
    memory_id = add_memory(
        "fact",
        "Temporary memory",
        db_path=db_path,
    )

    result = delete_memory(memory_id, db_path=db_path)

    assert result is True
    assert get_memory(memory_id, db_path=db_path) is None
    assert count_memories(db_path=db_path) == 0


def test_delete_missing_memory(db_path):
    assert delete_memory(999, db_path=db_path) is False


def test_delete_memory_rejects_invalid_id(db_path):
    with pytest.raises(ValueError):
        delete_memory(0, db_path=db_path)


def test_count_memories(db_path):
    add_memory("fact", "Fact A", db_path=db_path)
    add_memory("preference", "Preference A", db_path=db_path)
    add_memory("fact", "Fact B", db_path=db_path)

    assert count_memories(db_path=db_path) == 3


def test_count_memories_by_type(db_path):
    add_memory("fact", "Fact A", db_path=db_path)
    add_memory("preference", "Preference A", db_path=db_path)
    add_memory("fact", "Fact B", db_path=db_path)

    assert count_memories(
        memory_type="fact",
        db_path=db_path,
    ) == 2


def test_count_memories_rejects_invalid_type(db_path):
    with pytest.raises(ValueError):
        count_memories(
            memory_type="",
            db_path=db_path,
        )


def test_memory_survives_conversation_deletion(
    db_path,
    conversation_id,
):
    memory_id = add_memory(
        "preference",
        "The user prefers detailed explanations.",
        source_conversation_id=conversation_id,
        db_path=db_path,
    )

    from database.connection import database_connection

    with database_connection(db_path) as connection:
        connection.execute(
            """
            DELETE FROM conversations
            WHERE conversation_id = ?
            """,
            (conversation_id,),
        )

    memory = get_memory(memory_id, db_path=db_path)

    assert memory is not None
    assert memory["source_conversation_id"] is None


def test_memory_rejects_nonexistent_conversation(db_path):
    with pytest.raises(sqlite3.IntegrityError):
        add_memory(
            "fact",
            "Memory with invalid conversation",
            source_conversation_id=999,
            db_path=db_path,
        )


def test_memory_does_not_change_message_count(
    db_path,
    conversation_id,
):
    add_message(
        conversation_id,
        "user",
        "Hello",
        db_path=db_path,
    )

    add_memory(
        "preference",
        "The user prefers concise answers.",
        source_conversation_id=conversation_id,
        db_path=db_path,
    )

    from database.repositories.message_repo import count_messages

    assert count_messages(
        conversation_id,
        db_path=db_path,
    ) == 1
