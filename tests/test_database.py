import sqlite3

import pytest

from database.connection import database_connection, get_connection
from database.migrations import apply_migrations, get_database_version
from database.repositories.conversation_repo import (
    archive_conversation,
    create_conversation,
    delete_conversation,
    get_conversation,
    list_conversations,
    update_conversation,
)
from database.repositories.message_repo import (
    add_message,
    count_messages,
    delete_message,
    get_message,
    list_messages,
)
from database.repositories.settings_repo import (
    delete_setting,
    get_all_settings,
    get_setting,
    initialize_default_settings,
    set_setting,
)


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test_database.db"
    apply_migrations(path)
    return path


def test_database_connection(db_path):
    connection = get_connection(db_path)

    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert connection.execute("SELECT 1").fetchone()[0] == 1

    connection.close()


def test_database_transaction_commit_and_rollback(db_path):
    with database_connection(db_path) as connection:
        connection.execute(
            "INSERT INTO conversations (title) VALUES (?)",
            ("Committed Chat",),
        )

    with (
        pytest.raises(RuntimeError),
        database_connection(db_path) as connection,
    ):
        connection.execute(
            "INSERT INTO conversations (title) VALUES (?)",
            ("Rolled Back Chat",),
        )
        raise RuntimeError("Rollback test")

    conversations = list_conversations(db_path=db_path)

    assert len(conversations) == 1
    assert conversations[0]["title"] == "Committed Chat"


def test_database_migrations(db_path):
    with get_connection(db_path) as connection:
        assert get_database_version(connection) == 7

    assert apply_migrations(db_path) == 7

    with get_connection(db_path) as connection:
        assert get_database_version(connection) == 7

        tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

    expected_tables = {
        "conversations",
        "messages",
        "app_settings",
        "knowledge_sources",
        "knowledge_chunks",
        "memories",
        "schema_migrations",
        "knowledge_embeddings",
        "generation_metrics",
    }

    assert expected_tables.issubset(tables)

    with get_connection(db_path) as connection:
        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(generation_metrics)"
            ).fetchall()
        }

    assert "wall_duration_ns" in columns


def test_conversation_crud(db_path):
    conversation_id = create_conversation(
        title="Test Conversation",
        model_name="qwen3.5:0.8b",
        db_path=db_path,
    )

    conversation = get_conversation(conversation_id, db_path=db_path)

    assert conversation is not None
    assert conversation["title"] == "Test Conversation"

    updated = update_conversation(
        conversation_id,
        title="Updated Conversation",
        db_path=db_path,
    )

    assert updated is True
    assert get_conversation(conversation_id, db_path=db_path)["title"] == (
        "Updated Conversation"
    )

    assert delete_conversation(conversation_id, db_path=db_path) is True
    assert get_conversation(conversation_id, db_path=db_path) is None


def test_conversation_archive_and_list(db_path):
    first_id = create_conversation("First Chat", db_path=db_path)
    second_id = create_conversation("Second Chat", db_path=db_path)

    assert archive_conversation(first_id, db_path=db_path) is True

    active = list_conversations(db_path=db_path)
    all_conversations = list_conversations(
        include_archived=True,
        db_path=db_path,
    )

    assert len(active) == 1
    assert active[0]["conversation_id"] == second_id
    assert len(all_conversations) == 2


def test_conversation_pagination(db_path):
    for index in range(5):
        create_conversation(f"Chat {index}", db_path=db_path)

    first_page = list_conversations(limit=2, offset=0, db_path=db_path)
    second_page = list_conversations(limit=2, offset=2, db_path=db_path)

    assert len(first_page) == 2
    assert len(second_page) == 2


def test_message_crud(db_path):
    conversation_id = create_conversation(db_path=db_path)

    message_id = add_message(
        conversation_id,
        "user",
        "Hello chatbot",
        db_path=db_path,
    )

    message = get_message(message_id, db_path=db_path)

    assert message is not None
    assert message["content"] == "Hello chatbot"
    assert message["role"] == "user"

    assert count_messages(conversation_id, db_path=db_path) == 1

    assert delete_message(message_id, db_path=db_path) is True
    assert get_message(message_id, db_path=db_path) is None
    assert count_messages(conversation_id, db_path=db_path) == 0


def test_message_list_and_pagination(db_path):
    conversation_id = create_conversation(db_path=db_path)

    for index in range(5):
        add_message(
            conversation_id,
            "user",
            f"Message {index}",
            db_path=db_path,
        )

    messages = list_messages(conversation_id, db_path=db_path)
    first_page = list_messages(
        conversation_id,
        limit=2,
        offset=0,
        db_path=db_path,
    )

    assert len(messages) == 5
    assert len(first_page) == 2
    assert count_messages(conversation_id, db_path=db_path) == 5


def test_message_role_validation(db_path):
    conversation_id = create_conversation(db_path=db_path)

    with pytest.raises(ValueError):
        add_message(
            conversation_id,
            "invalid_role",
            "This should fail",
            db_path=db_path,
        )


def test_message_foreign_key(db_path):
    with pytest.raises(sqlite3.IntegrityError):
        add_message(
            999999,
            "user",
            "Invalid conversation",
            db_path=db_path,
        )


def test_message_cascade_delete(db_path):
    conversation_id = create_conversation(db_path=db_path)

    add_message(conversation_id, "user", "Question", db_path=db_path)
    add_message(conversation_id, "assistant", "Answer", db_path=db_path)

    assert count_messages(conversation_id, db_path=db_path) == 2

    delete_conversation(conversation_id, db_path=db_path)

    assert count_messages(conversation_id, db_path=db_path) == 0


def test_settings_crud(db_path):
    initialize_default_settings(db_path)

    assert get_setting("model_name", db_path=db_path) == "qwen3.5:0.8b"

    set_setting("temperature", 0.5, db_path=db_path)

    assert get_setting("temperature", db_path=db_path) == 0.5

    set_setting("temperature", 0.8, db_path=db_path)

    assert get_setting("temperature", db_path=db_path) == 0.8

    assert delete_setting("temperature", db_path=db_path) is True
    assert get_setting("temperature", "Not Found", db_path) == "Not Found"


def test_settings_json_values(db_path):
    set_setting(
        "test_data",
        {"enabled": True, "items": [1, 2, 3]},
        db_path=db_path,
    )

    result = get_setting("test_data", db_path=db_path)

    assert result == {"enabled": True, "items": [1, 2, 3]}


def test_default_settings_initialization(db_path):
    initialize_default_settings(db_path)
    initialize_default_settings(db_path)

    settings = get_all_settings(db_path)

    assert len(settings) == 7
    assert settings["cross_chat_context_enabled"] is True
    assert settings["model_name"] == "qwen3.5:0.8b"
    assert settings["temperature"] == 0.7
    assert settings["memory_enabled"] is True
    assert settings["knowledge_enabled"] is True
