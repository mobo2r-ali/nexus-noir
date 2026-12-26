
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.dialogue import normalize_search_text
from database.repositories.memory_repo import list_memories


class MemoryRetriever:
    """Retrieve relevant long-term memories using TF-IDF similarity."""

    def __init__(
        self,
        db_path=None,
        top_k: int = 5,
        min_score: float = 0.15,
        importance_weight: float = 0.3,
    ):
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        if (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or not 0 <= min_score <= 1
        ):
            raise ValueError("min_score must be between 0 and 1.")

        if (
            isinstance(importance_weight, bool)
            or not isinstance(importance_weight, (int, float))
            or not 0 <= importance_weight <= 1
        ):
            raise ValueError(
                "importance_weight must be between 0 and 1."
            )

        self.db_path = db_path
        self.top_k = top_k
        self.min_score = float(min_score)
        self.importance_weight = float(importance_weight)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[dict]:
        """Retrieve and rank memories relevant to a query."""

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        query = query.strip()

        if not query:
            return []

        if top_k is None:
            top_k = self.top_k

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        if min_score is None:
            min_score = self.min_score

        if (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or not 0 <= min_score <= 1
        ):
            raise ValueError("min_score must be between 0 and 1.")

        memories = list_memories(
            limit=10000,
            db_path=self.db_path,
        )

        if not memories:
            return []

        contents = [
            memory["content"]
            for memory in memories
        ]

        vectorizer = TfidfVectorizer(
            preprocessor=normalize_search_text,
            analyzer="word",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b",
            sublinear_tf=True,
        )

        try:
            memory_vectors = vectorizer.fit_transform(contents)
            query_vector = vectorizer.transform([query])
        except ValueError:
            return []

        similarities = cosine_similarity(
            query_vector,
            memory_vectors,
        ).flatten()

        ranked_memories = []

        for memory, similarity in zip(
            memories,
            similarities,
            strict=True,
        ):
            similarity = float(similarity)
            importance = float(memory["importance"])

            final_score = (
                (1 - self.importance_weight) * similarity
                + self.importance_weight * importance
            )

            if similarity <= 0 or final_score < min_score:
                continue

            result = dict(memory)
            result["similarity"] = similarity
            result["relevance_score"] = final_score

            ranked_memories.append(result)

        ranked_memories.sort(
            key=lambda item: (
                item["relevance_score"],
                item["importance"],
                item["memory_id"],
            ),
            reverse=True,
        )

        return ranked_memories[:top_k]
