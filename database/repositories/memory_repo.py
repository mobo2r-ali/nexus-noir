from contextlib import nullcontext

from database.connection import database_connection


def add_memory(
    memory_type: str,
    content: str,
    importance: float = 0.5,
    source_conversation_id: int | None = None,
    db_path=None,
    *,
    transaction=None,
) -> int:
    """Add a new memory."""

    if not isinstance(memory_type, str) or not memory_type.strip():
        raise ValueError("Memory type cannot be empty.")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Memory content cannot be empty.")

    if (
        isinstance(importance, bool)
        or not isinstance(importance, (int, float))
        or not 0 <= importance <= 1
    ):
        raise ValueError("Importance must be between 0 and 1.")

    if source_conversation_id is not None and (
        isinstance(source_conversation_id, bool)
        or not isinstance(source_conversation_id, int)
        or source_conversation_id < 1
    ):
        raise ValueError("Invalid source conversation ID.")

    with (nullcontext(transaction) if transaction is not None else database_connection(db_path)) as connection:
        cursor = connection.execute(
            """
            INSERT INTO memories (
                memory_type,
                content,
                importance,
                source_conversation_id
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                memory_type.strip(),
                content.strip(),
                float(importance),
                source_conversation_id,
            ),
        )

        return cursor.lastrowid


def get_memory(
    memory_id: int,
    db_path=None,
) -> dict | None:
    """Retrieve a memory by its ID."""

    if (
        isinstance(memory_id, bool)
        or not isinstance(memory_id, int)
        or memory_id < 1
    ):
        raise ValueError("Invalid memory ID.")

    with database_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM memories
            WHERE memory_id = ?
            """,
            (memory_id,),
        ).fetchone()

        return dict(row) if row else None


def list_memories(
    memory_type: str | None = None,
    min_importance: float | None = None,
    limit: int = 100,
    offset: int = 0,
    db_path=None,
) -> list[dict]:
    """Retrieve memories with optional filters."""

    if memory_type is not None and (
        not isinstance(memory_type, str) or not memory_type.strip()
    ):
        raise ValueError("Memory type cannot be empty.")

    if min_importance is not None and (
        isinstance(min_importance, bool)
        or not isinstance(min_importance, (int, float))
        or not 0 <= min_importance <= 1
    ):
        raise ValueError("Minimum importance must be between 0 and 1.")

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or isinstance(offset, bool)
        or not isinstance(offset, int)
        or offset < 0
    ):
        raise ValueError("Invalid pagination values.")

    query = "SELECT * FROM memories WHERE 1 = 1"
    parameters = []

    if memory_type is not None:
        query += " AND memory_type = ?"
        parameters.append(memory_type.strip())

    if min_importance is not None:
        query += " AND importance >= ?"
        parameters.append(float(min_importance))

    query += """
        ORDER BY importance DESC, updated_at DESC, memory_id DESC
        LIMIT ? OFFSET ?
    """

    parameters.extend([limit, offset])

    with database_connection(db_path) as connection:
        rows = connection.execute(
            query,
            parameters,
        ).fetchall()

        return [dict(row) for row in rows]


def update_memory(
    memory_id: int,
    content: str | None = None,
    importance: float | None = None,
    memory_type: str | None = None,
    db_path=None,
) -> bool:
    """Update a memory's content, importance, or type."""

    if (
        isinstance(memory_id, bool)
        or not isinstance(memory_id, int)
        or memory_id < 1
    ):
        raise ValueError("Invalid memory ID.")

    if content is not None and (
        not isinstance(content, str) or not content.strip()
    ):
        raise ValueError("Memory content cannot be empty.")

    if importance is not None and (
        isinstance(importance, bool)
        or not isinstance(importance, (int, float))
        or not 0 <= importance <= 1
    ):
        raise ValueError("Importance must be between 0 and 1.")

    if memory_type is not None and (
        not isinstance(memory_type, str) or not memory_type.strip()
    ):
        raise ValueError("Memory type cannot be empty.")

    updates = []
    parameters = []

    if content is not None:
        updates.append("content = ?")
        parameters.append(content.strip())

    if importance is not None:
        updates.append("importance = ?")
        parameters.append(float(importance))

    if memory_type is not None:
        updates.append("memory_type = ?")
        parameters.append(memory_type.strip())

    if not updates:
        raise ValueError("At least one field must be provided.")

    updates.append("updated_at = CURRENT_TIMESTAMP")
    parameters.append(memory_id)

    query = f"""
        UPDATE memories
        SET {", ".join(updates)}
        WHERE memory_id = ?
    """

    with database_connection(db_path) as connection:
        cursor = connection.execute(query, parameters)
        return cursor.rowcount > 0


def delete_memory(
    memory_id: int,
    db_path=None,
) -> bool:
    """Delete a memory by its ID."""

    if (
        isinstance(memory_id, bool)
        or not isinstance(memory_id, int)
        or memory_id < 1
    ):
        raise ValueError("Invalid memory ID.")

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            DELETE FROM memories
            WHERE memory_id = ?
            """,
            (memory_id,),
        )

        return cursor.rowcount > 0


def count_memories(
    memory_type: str | None = None,
    db_path=None,
) -> int:
    """Count stored memories."""

    if memory_type is not None and (
        not isinstance(memory_type, str) or not memory_type.strip()
    ):
        raise ValueError("Memory type cannot be empty.")

    query = "SELECT COUNT(*) AS total FROM memories"
    parameters = []

    if memory_type is not None:
        query += " WHERE memory_type = ?"
        parameters.append(memory_type.strip())

    with database_connection(db_path) as connection:
        result = connection.execute(
            query,
            parameters,
        ).fetchone()

        return result["total"]
