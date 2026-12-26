
from __future__ import annotations

from database.repositories.embedding_repo import has_searchable_embeddings
from knowledge.embedding_service import (
    DEFAULT_MODEL_NAME,
    EmbeddingService,
)
from knowledge.vector_search import VectorSearch


class Retriever:
    """Retrieve relevant knowledge chunks for a text query."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        top_k: int = 5,
        similarity_threshold: float = 0.45,
        db_path=None,
        embedding_service: EmbeddingService | None = None,
        vector_search: VectorSearch | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("Model name cannot be empty.")

        self._validate_top_k(top_k)
        self._validate_similarity_threshold(similarity_threshold)

        self.model_name = model_name.strip()
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        self.embedding_service = (
            embedding_service
            if embedding_service is not None
            else EmbeddingService(model_name=self.model_name)
        )

        if self.embedding_service.model_name != self.model_name:
            raise ValueError(
                "Embedding service model name does not match retriever model."
            )

        self._uses_database = vector_search is None
        self.vector_search = (
            vector_search
            if vector_search is not None
            else VectorSearch(
                model_name=self.model_name,
                db_path=db_path,
            )
        )

        if self.vector_search.model_name != self.model_name:
            raise ValueError(
                "Vector search model name does not match retriever model."
            )

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

    @staticmethod
    def _validate_similarity_threshold(threshold: float) -> None:
        if (
            not isinstance(threshold, (int, float))
            or isinstance(threshold, bool)
            or not 0.0 <= threshold <= 1.0
        ):
            raise ValueError(
                "similarity_threshold must be a number between 0 and 1."
            )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> list[dict]:
        """Retrieve chunks whose similarity meets the configured threshold."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if top_k is None:
            top_k = self.top_k

        self._validate_top_k(top_k)

        if similarity_threshold is None:
            similarity_threshold = self.similarity_threshold

        self._validate_similarity_threshold(similarity_threshold)

        if self._uses_database and not has_searchable_embeddings(
            self.model_name, self.vector_search.db_path
        ):
            return []

        query_embedding = self.embedding_service.embed_text(
            query.strip()
        )

        results = self.vector_search.search(
            query_embedding,
            top_k=top_k,
        )

        return [
            result
            for result in results
            if result["similarity"] >= similarity_threshold
        ]
