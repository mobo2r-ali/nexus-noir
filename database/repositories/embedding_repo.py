
from __future__ import annotations

import numpy as np

from database.connection import database_connection


def _prepare_embedding(
    embedding: np.ndarray,
) -> tuple[np.ndarray, bytes, int]:
    """Validate and prepare an embedding for SQLite storage."""

    if not isinstance(embedding, np.ndarray):
        raise TypeError("embedding must be a NumPy array.")

    if embedding.ndim != 1 or embedding.size == 0:
        raise ValueError("embedding must be a non-empty 1D array.")

    if not np.issubdtype(embedding.dtype, np.number):
        raise TypeError("embedding must contain numeric values.")

    prepared = np.asarray(embedding, dtype=np.float32)

    if not np.isfinite(prepared).all():
        raise ValueError("embedding must contain only finite values.")

    return prepared, prepared.tobytes(), int(prepared.size)


def save_embedding(
    chunk_id: int,
    model_name: str,
    embedding: np.ndarray,
    replace: bool = False,
    db_path=None,
) -> int:
    """Save one embedding and return its database ID."""

    if (
        not isinstance(chunk_id, int)
        or isinstance(chunk_id, bool)
        or chunk_id < 1
    ):
        raise ValueError("Invalid chunk ID.")

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Model name cannot be empty.")

    _, embedding_blob, dimensions = _prepare_embedding(embedding)
    model_name = model_name.strip()

    with database_connection(db_path) as connection:
        chunk = connection.execute(
            """
            SELECT chunk_id
            FROM knowledge_chunks
            WHERE chunk_id = ?
            """,
            (chunk_id,),
        ).fetchone()

        if chunk is None:
            raise ValueError("Knowledge chunk does not exist.")

        existing = connection.execute(
            """
            SELECT embedding_id
            FROM knowledge_embeddings
            WHERE chunk_id = ? AND model_name = ?
            """,
            (chunk_id, model_name),
        ).fetchone()

        if existing is not None and not replace:
            raise ValueError(
                "An embedding already exists for this chunk and model."
            )

        if existing is not None:
            connection.execute(
                """
                UPDATE knowledge_embeddings
                SET dimensions = ?,
                    embedding = ?,
                    created_at = CURRENT_TIMESTAMP
                WHERE embedding_id = ?
                """,
                (dimensions, embedding_blob, existing["embedding_id"]),
            )
            return existing["embedding_id"]

        cursor = connection.execute(
            """
            INSERT INTO knowledge_embeddings (
                chunk_id,
                model_name,
                dimensions,
                embedding
            )
            VALUES (?, ?, ?, ?)
            """,
            (chunk_id, model_name, dimensions, embedding_blob),
        )

        return cursor.lastrowid


def save_embeddings(
    chunk_ids: list[int],
    model_name: str,
    embeddings: np.ndarray,
    replace: bool = False,
    db_path=None,
) -> int:
    """Save multiple embeddings in one transaction."""

    if not isinstance(chunk_ids, list):
        raise TypeError("chunk_ids must be a list.")

    if not chunk_ids:
        raise ValueError("chunk_ids cannot be empty.")

    if not isinstance(embeddings, np.ndarray):
        raise TypeError("embeddings must be a NumPy array.")

    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunk_ids):
        raise ValueError("Embedding count must match chunk IDs.")

    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Duplicate chunk IDs are not allowed.")

    if (
        not isinstance(model_name, str)
        or not model_name.strip()
    ):
        raise ValueError("Model name cannot be empty.")

    prepared = []

    for embedding in embeddings:
        _, blob, dimensions = _prepare_embedding(embedding)
        prepared.append((blob, dimensions))

    for chunk_id in chunk_ids:
        if (
            not isinstance(chunk_id, int)
            or isinstance(chunk_id, bool)
            or chunk_id < 1
        ):
            raise ValueError("Invalid chunk ID.")

    model_name = model_name.strip()

    with database_connection(db_path) as connection:
        placeholders = ",".join("?" for _ in chunk_ids)

        existing_chunks = connection.execute(
            f"""
            SELECT chunk_id
            FROM knowledge_chunks
            WHERE chunk_id IN ({placeholders})
            """,
            chunk_ids,
        ).fetchall()

        found_ids = {row["chunk_id"] for row in existing_chunks}

        if found_ids != set(chunk_ids):
            raise ValueError("One or more knowledge chunks do not exist.")

        existing_embeddings = connection.execute(
            f"""
            SELECT chunk_id
            FROM knowledge_embeddings
            WHERE model_name = ?
              AND chunk_id IN ({placeholders})
            """,
            [model_name, *chunk_ids],
        ).fetchall()

        existing_ids = {
            row["chunk_id"] for row in existing_embeddings
        }

        if existing_ids and not replace:
            raise ValueError(
                "One or more embeddings already exist for this model."
            )

        connection.executemany(
            """
            INSERT INTO knowledge_embeddings (
                chunk_id,
                model_name,
                dimensions,
                embedding
            )
            VALUES (?, ?, ?, ?)
            ON CONFLICT(chunk_id, model_name)
            DO UPDATE SET
                dimensions = excluded.dimensions,
                embedding = excluded.embedding,
                created_at = CURRENT_TIMESTAMP
            """,
            [
                (chunk_id, model_name, dimensions, blob)
                for chunk_id, (blob, dimensions)
                in zip(chunk_ids, prepared)
            ],
        )

        return len(chunk_ids)


def get_embedding(
    chunk_id: int,
    model_name: str,
    db_path=None,
) -> np.ndarray | None:
    """Retrieve one embedding as a NumPy float32 array."""

    with database_connection(db_path) as connection:
        row = connection.execute(
            """
            SELECT dimensions, embedding
            FROM knowledge_embeddings
            WHERE chunk_id = ? AND model_name = ?
            """,
            (chunk_id, model_name),
        ).fetchone()

        if row is None:
            return None

        dimensions = row["dimensions"]
        blob = row["embedding"]

        if len(blob) != dimensions * np.dtype(np.float32).itemsize:
            raise ValueError("Stored embedding has an invalid byte length.")

        return np.frombuffer(
            blob,
            dtype=np.float32,
        ).copy()


def get_embeddings_by_model(
    model_name: str,
    db_path=None,
) -> list[dict]:
    """Retrieve all embeddings for a model."""

    with database_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT embedding_id, chunk_id, model_name,
                   dimensions, embedding, created_at
            FROM knowledge_embeddings
            WHERE model_name = ?
            ORDER BY chunk_id ASC
            """,
            (model_name,),
        ).fetchall()

        results = []

        for row in rows:
            blob = row["embedding"]
            dimensions = row["dimensions"]

            if len(blob) != dimensions * np.dtype(np.float32).itemsize:
                raise ValueError(
                    "Stored embedding has an invalid byte length."
                )

            results.append({
                "embedding_id": row["embedding_id"],
                "chunk_id": row["chunk_id"],
                "model_name": row["model_name"],
                "dimensions": dimensions,
                "embedding": np.frombuffer(
                    blob,
                    dtype=np.float32,
                ).copy(),
                "created_at": row["created_at"],
            })

        return results


def delete_embedding(
    chunk_id: int,
    model_name: str,
    db_path=None,
) -> bool:
    """Delete an embedding for a specific chunk and model."""

    with database_connection(db_path) as connection:
        cursor = connection.execute(
            """
            DELETE FROM knowledge_embeddings
            WHERE chunk_id = ? AND model_name = ?
            """,
            (chunk_id, model_name),
        )

        return cursor.rowcount > 0


def count_embeddings(
    model_name: str | None = None,
    db_path=None,
) -> int:
    """Count stored embeddings, optionally by model."""

    query = "SELECT COUNT(*) FROM knowledge_embeddings"
    values = []

    if model_name is not None:
        query += " WHERE model_name = ?"
        values.append(model_name)

    with database_connection(db_path) as connection:
        return connection.execute(
            query,
            values,
        ).fetchone()[0]


def has_searchable_embeddings(model_name: str, db_path=None) -> bool:
    with database_connection(db_path) as connection:
        return connection.execute(
            """
            SELECT 1 FROM knowledge_embeddings AS e
            JOIN knowledge_chunks AS c ON c.chunk_id = e.chunk_id
            JOIN knowledge_sources AS s ON s.source_id = c.source_id
            WHERE e.model_name = ? AND s.status = 'completed'
            LIMIT 1
            """,
            (model_name,),
        ).fetchone() is not None


def get_embeddings_with_chunks(
    model_name: str,
    db_path=None,
) -> list[dict]:
    """Retrieve embeddings together with their chunk and source data."""

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Model name cannot be empty.")

    with database_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT
                e.embedding_id,
                e.chunk_id,
                e.model_name,
                e.dimensions,
                e.embedding,
                e.created_at,

                c.chunk_index,
                c.content,
                c.token_count,
                c.metadata,

                s.source_id,
                s.title AS source_title,
                s.file_name,
                s.file_type,
                s.source_type,
                s.category,
                s.status AS source_status

            FROM knowledge_embeddings AS e

            INNER JOIN knowledge_chunks AS c
                ON c.chunk_id = e.chunk_id

            INNER JOIN knowledge_sources AS s
                ON s.source_id = c.source_id

            WHERE e.model_name = ? AND s.status = 'completed'

            ORDER BY e.chunk_id ASC
            """,
            (model_name.strip(),),
        ).fetchall()

        results = []

        for row in rows:
            blob = row["embedding"]
            dimensions = row["dimensions"]

            if len(blob) != dimensions * np.dtype(np.float32).itemsize:
                raise ValueError(
                    "Stored embedding has an invalid byte length."
                )

            results.append({
                "embedding_id": row["embedding_id"],
                "chunk_id": row["chunk_id"],
                "model_name": row["model_name"],
                "dimensions": dimensions,
                "embedding": np.frombuffer(
                    blob,
                    dtype=np.float32,
                ).copy(),
                "created_at": row["created_at"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "token_count": row["token_count"],
                "metadata": row["metadata"],
                "source_id": row["source_id"],
                "source_title": row["source_title"],
                "file_name": row["file_name"],
                "file_type": row["file_type"],
                "source_type": row["source_type"],
                "category": row["category"],
                "source_status": row["source_status"],
            })

        return results
