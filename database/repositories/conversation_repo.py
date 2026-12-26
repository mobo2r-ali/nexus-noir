
from database.connection import database_connection


def create_conversation(
    title: str = "New Chat",
    model_name: str | None = None,
    db_path=None,
) -> int:
    """Create a new conversation and return its ID."""

    title = title.strip()

    if not title:
        raise ValueError("Conversation title cannot be empty.")

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO conversations (title, model_name)
            VALUES (?, ?)
            """,
            (title, model_name),
        )

        return cursor.lastrowid


def get_conversation(
    conversation_id: int,
    db_path=None,
) -> dict | None:
    """Retrieve a conversation by its ID."""

    with database_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM conversations
            WHERE conversation_id = ?
            """,
            (conversation_id,),
        ).fetchone()

        return dict(row) if row else None


def count_conversations(archived=False, db_path=None):
    with database_connection(db_path) as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM conversations WHERE is_archived = ?", (int(archived),)
        ).fetchone()[0]


def list_conversations(
    include_archived: bool = False,
    limit: int = 50,
    offset: int = 0,
    db_path=None,
    archived_only: bool = False,
) -> list[dict]:
    """Return conversations ordered by latest activity."""

    if limit < 1 or offset < 0:
        raise ValueError("Invalid pagination values.")

    query = """
        SELECT *
        FROM conversations
    """

    if archived_only:
        query += " WHERE is_archived = 1"
    elif not include_archived:
        query += " WHERE is_archived = 0"

    query += """
        ORDER BY updated_at DESC, conversation_id DESC
        LIMIT ? OFFSET ?
    """

    with database_connection(db_path) as connection:
        rows = connection.execute(
            query,
            (limit, offset),
        ).fetchall()

        return [dict(row) for row in rows]


def update_conversation(
    conversation_id: int,
    title: str | None = None,
    model_name: str | None = None,
    db_path=None,
) -> bool:
    """Update conversation information."""

    updates = []

    values = []

    if title is not None:
        title = title.strip()

        if not title:
            raise ValueError("Conversation title cannot be empty.")

        updates.append("title = ?")
        values.append(title)

    if model_name is not None:
        updates.append("model_name = ?")
        values.append(model_name)

    if not updates:
        return False

    updates.append("updated_at = CURRENT_TIMESTAMP")

    values.append(conversation_id)

    query = f"""
        UPDATE conversations
        SET {", ".join(updates)}
        WHERE conversation_id = ?
    """

    with database_connection(db_path) as connection:
        cursor = connection.execute(query, values)

        return cursor.rowcount > 0


def archive_conversation(
    conversation_id: int,
    archived: bool = True,
    db_path=None,
) -> bool:
    """Archive or restore a conversation."""

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE conversations
            SET is_archived = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE conversation_id = ?
            """,
            (int(archived), conversation_id),
        )

        return cursor.rowcount > 0


def delete_conversation(
    conversation_id: int,
    db_path=None,
) -> bool:
    """Delete a conversation and its related messages."""

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            DELETE FROM conversations
            WHERE conversation_id = ?
            """,
            (conversation_id,),
        )

        return cursor.rowcount > 0
