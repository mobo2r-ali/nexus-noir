
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.dialogue import normalize_search_text
from database.repositories.message_repo import (
    list_messages_for_retrieval,
)


class ConversationRetriever:
    """Retrieve relevant messages from previous conversations."""

    def __init__(
        self,
        db_path=None,
        top_k: int = 5,
        min_score: float = 0.1,
        max_candidates: int = 10000,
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
            isinstance(max_candidates, bool)
            or not isinstance(max_candidates, int)
            or max_candidates < 1
        ):
            raise ValueError(
                "max_candidates must be a positive integer."
            )

        self.db_path = db_path
        self.top_k = top_k
        self.min_score = float(min_score)
        self.max_candidates = max_candidates

    def retrieve(
        self,
        query: str,
        exclude_conversation_id: int,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[dict]:
        """Retrieve messages relevant to a query from other conversations."""

        if not isinstance(query, str):
            raise TypeError("Query must be a string.")

        if (
            isinstance(exclude_conversation_id, bool)
            or not isinstance(exclude_conversation_id, int)
            or exclude_conversation_id < 1
        ):
            raise ValueError(
                "exclude_conversation_id must be a positive integer."
            )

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

        messages = list_messages_for_retrieval(
            exclude_conversation_id=exclude_conversation_id,
            limit=self.max_candidates,
            db_path=self.db_path,
        )

        if not messages:
            return []

        valid_messages = [
            message
            for message in messages
            if isinstance(message.get("content"), str)
            and message["content"].strip()
        ]

        if not valid_messages:
            return []

        contents = [
            message["content"]
            for message in valid_messages
        ]

        vectorizer = TfidfVectorizer(
            preprocessor=normalize_search_text,
            analyzer="word",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b",
            sublinear_tf=True,
        )

        try:
            message_vectors = vectorizer.fit_transform(contents)
            query_vector = vectorizer.transform([query])
        except ValueError:
            return []

        similarities = cosine_similarity(
            query_vector,
            message_vectors,
        ).flatten()

        ranked_messages = []

        for message, similarity in zip(
            valid_messages,
            similarities,
            strict=True,
        ):
            similarity = float(similarity)

            if similarity <= 0 or similarity < min_score:
                continue

            result = dict(message)
            result["similarity"] = similarity
            result["relevance_score"] = similarity

            ranked_messages.append(result)

        ranked_messages.sort(
            key=lambda item: (
                item["relevance_score"],
                item["message_id"],
            ),
            reverse=True,
        )

        return ranked_messages[:top_k]
