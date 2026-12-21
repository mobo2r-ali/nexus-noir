
from __future__ import annotations

import numpy as np

from database.repositories.embedding_repo import (
    get_embeddings_with_chunks,
)


class VectorSearch:
    """Search knowledge chunks using cosine similarity."""

    def __init__(
        self,
        model_name: str,
        db_path=None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        self.model_name = model_name.strip()
        self.db_path = db_path

    @staticmethod
    def cosine_similarity(
        query_embedding: np.ndarray,
        stored_embeddings: np.ndarray,
    ) -> np.ndarray:
        """Calculate cosine similarity between a query and stored vectors."""

        if not isinstance(query_embedding, np.ndarray):
            raise TypeError("Query embedding must be a NumPy array.")

        if not isinstance(stored_embeddings, np.ndarray):
            raise TypeError("Stored embeddings must be a NumPy array.")

        if query_embedding.ndim != 1 or query_embedding.size == 0:
            raise ValueError("Query embedding must be a non-empty 1D array.")

        if stored_embeddings.ndim != 2 or stored_embeddings.shape[0] == 0:
            raise ValueError("Stored embeddings must be a non-empty 2D array.")

        if query_embedding.shape[0] != stored_embeddings.shape[1]:
            raise ValueError("Embedding dimensions do not match.")

        if not np.isfinite(query_embedding).all():
            raise ValueError("Query embedding contains invalid values.")

        if not np.isfinite(stored_embeddings).all():
            raise ValueError("Stored embeddings contain invalid values.")

        query_norm = np.linalg.norm(query_embedding)
        stored_norms = np.linalg.norm(stored_embeddings, axis=1)

        if query_norm == 0 or np.any(stored_norms == 0):
            raise ValueError("Embedding vectors cannot have zero norm.")

        similarities = np.dot(
            stored_embeddings,
            query_embedding,
        ) / (stored_norms * query_norm)

        return np.clip(similarities, -1.0, 1.0)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict]:
        """Return ranked chunks with their content and source information."""

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        records = get_embeddings_with_chunks(
            model_name=self.model_name,
            db_path=self.db_path,
        )

        if not records:
            return []

        stored_embeddings = np.stack([
            record["embedding"]
            for record in records
        ])

        similarities = self.cosine_similarity(
            query_embedding,
            stored_embeddings,
        )

        ranked_indexes = np.argsort(-similarities, kind="stable")[:top_k]

        results = []

        for index in ranked_indexes:
            record = records[int(index)]

            results.append({
                "chunk_id": record["chunk_id"],
                "similarity": float(similarities[index]),
                "content": record["content"],
                "chunk_index": record["chunk_index"],
                "metadata": record["metadata"],
                "source_id": record["source_id"],
                "source_title": record["source_title"],
                "file_name": record["file_name"],
                "file_type": record["file_type"],
                "source_type": record["source_type"],
                "category": record["category"],
            })

        return results
