import json

from database.connection import database_connection

VALID_ROLES = {"user", "assistant", "system"}


def add_message(
    conversation_id: int,
    role: str,
    content: str,
    token_count: int | None = None,
    db_path=None,
) -> int:
    """Add a message to an existing conversation."""

    if role not in VALID_ROLES:
        raise ValueError(f"Invalid message role: {role}")

    if not content.strip():
        raise ValueError("Message content cannot be empty.")

    if token_count is not None and token_count < 0:
        raise ValueError("Token count cannot be negative.")

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO messages (
                conversation_id,
                role,
                content,
                token_count
            )
            VALUES (?, ?, ?, ?)
            """,
            (conversation_id, role, content, token_count),
        )

        connection.execute(
            """
            UPDATE conversations
            SET updated_at = CURRENT_TIMESTAMP
            WHERE conversation_id = ?
            """,
            (conversation_id,),
        )

        return cursor.lastrowid


def get_message(
    message_id: int,
    db_path=None,
) -> dict | None:
    """Retrieve a message by its ID."""

    with database_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM messages
            WHERE message_id = ?
            """,
            (message_id,),
        ).fetchone()

        return dict(row) if row else None


def list_messages(
    conversation_id: int,
    limit: int = 100,
    offset: int = 0,
    db_path=None,
) -> list[dict]:
    """Retrieve conversation messages in chronological order."""

    if limit < 1 or offset < 0:
        raise ValueError("Invalid pagination values.")

    with database_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC, message_id ASC
            LIMIT ? OFFSET ?
            """,
            (conversation_id, limit, offset),
        ).fetchall()

        return [dict(row) for row in rows]


def count_messages(
    conversation_id: int,
    db_path=None,
) -> int:
    """Count messages in a conversation."""

    with database_connection(db_path) as connection:
        result = connection.execute(
            """
            SELECT COUNT(*) AS total
            FROM messages
            WHERE conversation_id = ?
            """,
            (conversation_id,),
        ).fetchone()

        return result["total"]


def delete_message(
    message_id: int,
    db_path=None,
) -> bool:
    """Delete a message by its ID."""

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            DELETE FROM messages
            WHERE message_id = ?
            """,
            (message_id,),
        )

        return cursor.rowcount > 0


def list_messages_for_retrieval(
    exclude_conversation_id: int,
    limit: int = 10000,
    db_path=None,
) -> list[dict]:
    """Retrieve messages from other conversations for semantic search."""

    if (
        isinstance(exclude_conversation_id, bool)
        or not isinstance(exclude_conversation_id, int)
        or exclude_conversation_id < 1
    ):
        raise ValueError(
            "exclude_conversation_id must be a positive integer."
        )

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
    ):
        raise ValueError("limit must be a positive integer.")

    with database_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT
                m.message_id,
                m.conversation_id,
                m.role,
                m.content,
                m.created_at,
                c.title AS conversation_title
            FROM messages AS m
            INNER JOIN conversations AS c
                ON c.conversation_id = m.conversation_id
            WHERE m.conversation_id != ? AND c.is_archived = 0
                AND m.role IN ('user', 'assistant')
                AND TRIM(m.content) != ''
            ORDER BY m.message_id DESC
            LIMIT ?
            """,
            (exclude_conversation_id, limit),
        ).fetchall()

        return [dict(row) for row in rows]


def save_turn(conversation_id, question, answer, sources, db_path=None):
    with database_connection(db_path) as connection:
        connection.executemany(
            "INSERT INTO messages (conversation_id, role, content, sources_json) VALUES (?, ?, ?, ?)",
            [
                (conversation_id, "user", question, None),
                (conversation_id, "assistant", answer, json.dumps(sources) if sources else None),
            ],
        )
        connection.execute(
            "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE conversation_id = ?",
            (conversation_id,),
        )


def recent_messages(conversation_id, limit, db_path=None):
    if limit < 1:
        raise ValueError("Invalid history size.")
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT * FROM messages WHERE conversation_id = ? "
            "ORDER BY message_id DESC LIMIT ?", (conversation_id, limit)
        ).fetchall()
    return [dict(row) for row in reversed(rows)]
