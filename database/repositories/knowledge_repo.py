
import json

from database.connection import database_connection

VALID_SOURCE_TYPES = {"file", "conversation", "manual", "web"}
VALID_STATUSES = {"pending", "processing", "completed", "failed"}


def create_knowledge_source(
    title: str,
    source_type: str = "file",
    file_name: str | None = None,
    file_type: str | None = None,
    file_path: str | None = None,
    category: str | None = None,
    status: str = "processing",
    db_path=None,
) -> int:
    """Create a knowledge source and return its ID."""

    title = title.strip()

    if not title:
        raise ValueError("Source title cannot be empty.")

    if source_type not in VALID_SOURCE_TYPES:
        raise ValueError("Invalid source type.")

    if status not in VALID_STATUSES:
        raise ValueError("Invalid source status.")

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            INSERT INTO knowledge_sources (
                title,
                file_name,
                file_type,
                file_path,
                source_type,
                category,
                status
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                title,
                file_name,
                file_type,
                file_path,
                source_type,
                category,
                status,
            ),
        )

        return cursor.lastrowid


def get_knowledge_source(
    source_id: int,
    db_path=None,
) -> dict | None:
    """Retrieve a knowledge source by ID."""

    with database_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT *
            FROM knowledge_sources
            WHERE source_id = ?
            """,
            (source_id,),
        ).fetchone()

        return dict(row) if row else None


def list_knowledge_sources(
    status: str | None = None,
    category: str | None = None,
    limit: int = 50,
    offset: int = 0,
    db_path=None,
) -> list[dict]:
    """List knowledge sources with optional filters."""

    if limit < 1 or offset < 0:
        raise ValueError("Invalid pagination values.")

    if status is not None and status not in VALID_STATUSES:
        raise ValueError("Invalid source status.")

    query = "SELECT * FROM knowledge_sources WHERE 1 = 1"
    values = []

    if status is not None:
        query += " AND status = ?"
        values.append(status)

    if category is not None:
        query += " AND category = ?"
        values.append(category)

    query += """
        ORDER BY created_at DESC, source_id DESC
        LIMIT ? OFFSET ?
    """

    values.extend([limit, offset])

    with database_connection(db_path) as connection:
        rows = connection.execute(
            query,
            values,
        ).fetchall()

        return [dict(row) for row in rows]


def update_knowledge_source_status(
    source_id: int,
    status: str,
    db_path=None,
) -> bool:
    """Update the processing status of a source."""

    if status not in VALID_STATUSES:
        raise ValueError("Invalid source status.")

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            UPDATE knowledge_sources
            SET status = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE source_id = ?
            """,
            (status, source_id),
        )

        return cursor.rowcount > 0


def save_knowledge_chunks(
    source_id: int,
    chunks: list[dict],
    db_path=None,
    mark_completed: bool = True,
) -> int:
    """Save chunks and optionally mark their source as completed."""

    if not isinstance(chunks, list):
        raise TypeError("chunks must be a list.")

    prepared_chunks = []

    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise TypeError("Each chunk must be a dictionary.")

        if "chunk_index" not in chunk or "content" not in chunk:
            raise ValueError(
                "Each chunk must contain chunk_index and content."
            )

        content = chunk["content"]

        if not isinstance(content, str) or not content.strip():
            raise ValueError("Chunk content cannot be empty.")

        metadata = chunk.get("metadata", {})

        if not isinstance(metadata, dict):
            raise TypeError("Chunk metadata must be a dictionary.")

        chunk_index = chunk["chunk_index"]

        if (
            not isinstance(chunk_index, int)
            or isinstance(chunk_index, bool)
            or chunk_index < 0
        ):
            raise ValueError("Invalid chunk index.")

        prepared_chunks.append((
            source_id,
            chunk_index,
            content,
            None,
            None,
            json.dumps(metadata, ensure_ascii=False),
        ))

    indexes = [item[1] for item in prepared_chunks]

    if len(indexes) != len(set(indexes)):
        raise ValueError("Duplicate chunk indexes are not allowed.")

    if not isinstance(mark_completed, bool):
        raise TypeError("mark_completed must be a boolean.")

    with database_connection(db_path) as connection:
        source = connection.execute(
            """
            SELECT source_id
            FROM knowledge_sources
            WHERE source_id = ?
            """,
            (source_id,),
        ).fetchone()

        if source is None:
            raise ValueError("Knowledge source does not exist.")

        connection.executemany(
            """
            INSERT INTO knowledge_chunks (
                source_id,
                chunk_index,
                content,
                token_count,
                embedding_id,
                metadata
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            prepared_chunks,
        )

        if mark_completed:
            connection.execute(
                """
                UPDATE knowledge_sources
                SET status = 'completed',
                    updated_at = CURRENT_TIMESTAMP
                WHERE source_id = ?
                """,
                (source_id,),
            )

        return len(prepared_chunks)


def get_knowledge_chunks(
    source_id: int,
    db_path=None,
) -> list[dict]:
    """Retrieve all chunks belonging to a source."""

    with database_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT *
            FROM knowledge_chunks
            WHERE source_id = ?
            ORDER BY chunk_index ASC
            """,
            (source_id,),
        ).fetchall()

        results = []

        for row in rows:
            chunk = dict(row)

            if chunk["metadata"]:
                chunk["metadata"] = json.loads(chunk["metadata"])
            else:
                chunk["metadata"] = {}

            results.append(chunk)

        return results


def delete_knowledge_source(
    source_id: int,
    db_path=None,
) -> bool:
    """Delete a source and its related chunks."""

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            DELETE FROM knowledge_sources
            WHERE source_id = ?
            """,
            (source_id,),
        )

        return cursor.rowcount > 0


def count_knowledge_sources(
    status: str | None = None,
    db_path=None,
) -> int:
    """Count knowledge sources, optionally by status."""

    if status is not None and status not in VALID_STATUSES:
        raise ValueError("Invalid source status.")

    query = "SELECT COUNT(*) FROM knowledge_sources"
    values = []

    if status is not None:
        query += " WHERE status = ?"
        values.append(status)

    with database_connection(db_path) as connection:
        return connection.execute(
            query,
            values,
        ).fetchone()[0]
