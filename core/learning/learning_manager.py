
from uuid import uuid4

from core.learning.detector import LearningDetector
from core.learning.extractor import LearningExtractor
from database.repositories.memory_repo import add_memory


class LearningManager:
    """Manage memory suggestions and persist only user-approved memories."""

    def __init__(
        self,
        detector: LearningDetector | None = None,
        extractor: LearningExtractor | None = None,
        db_path=None,
    ):
        self.detector = detector or LearningDetector()
        self.extractor = extractor or LearningExtractor()
        self.db_path = db_path
        self._pending = {}

    def analyze_message(
        self,
        message: str,
        conversation_id: int | None = None,
    ) -> list[dict]:
        """Detect and extract memory candidates without saving them."""

        if not isinstance(message, str):
            raise TypeError("Message must be a string.")

        if conversation_id is not None and (
            isinstance(conversation_id, bool)
            or not isinstance(conversation_id, int)
            or conversation_id < 1
        ):
            raise ValueError("Invalid conversation ID.")

        message = message.strip()

        if not message:
            return []

        detection = self.detector.detect(message)

        if not detection.get("should_learn"):
            return []

        categories = detection.get("categories", [])

        if not isinstance(categories, list) or not categories:
            return []

        candidates = self.extractor.extract(message, categories)
        suggestions = []

        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue

            memory_type = candidate.get("memory_type")
            content = candidate.get("content")
            importance = candidate.get("importance")

            if not isinstance(memory_type, str):
                continue

            if not isinstance(content, str) or not content.strip():
                continue

            if (
                isinstance(importance, bool)
                or not isinstance(importance, (int, float))
                or not 0 <= importance <= 1
            ):
                continue

            if memory_type not in categories:
                continue

            suggestion_id = uuid4().hex

            suggestion = {
                "suggestion_id": suggestion_id,
                "memory_type": memory_type,
                "content": content.strip(),
                "importance": float(importance),
                "source_conversation_id": conversation_id,
            }

            self._pending[suggestion_id] = suggestion
            suggestions.append(suggestion.copy())

        return suggestions

    def get_pending(
        self,
        suggestion_id: str | None = None,
    ) -> list[dict]:
        """Return pending suggestions, optionally filtered by ID."""

        if suggestion_id is not None:
            if not isinstance(suggestion_id, str) or not suggestion_id:
                raise ValueError("Invalid suggestion ID.")

            suggestion = self._pending.get(suggestion_id)
            return [suggestion.copy()] if suggestion else []

        return [
            suggestion.copy()
            for suggestion in self._pending.values()
        ]

    def confirm(self, suggestion_id: str) -> int | None:
        """Persist one suggestion after explicit user approval."""

        if not isinstance(suggestion_id, str) or not suggestion_id:
            raise ValueError("Invalid suggestion ID.")

        suggestion = self._pending.get(suggestion_id)

        if suggestion is None:
            return None

        memory_id = add_memory(
            memory_type=suggestion["memory_type"],
            content=suggestion["content"],
            importance=suggestion["importance"],
            source_conversation_id=suggestion["source_conversation_id"],
            db_path=self.db_path,
        )

        del self._pending[suggestion_id]

        return memory_id

    def reject(self, suggestion_id: str) -> bool:
        """Discard a pending suggestion without saving it."""

        if not isinstance(suggestion_id, str) or not suggestion_id:
            raise ValueError("Invalid suggestion ID.")

        return self._pending.pop(suggestion_id, None) is not None

    def clear_pending(self) -> int:
        """Discard all pending suggestions."""

        count = len(self._pending)
        self._pending.clear()
        return count
