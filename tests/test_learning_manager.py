
import pytest

from core.learning.learning_manager import LearningManager
from database.migrations import apply_migrations
from database.repositories.conversation_repo import create_conversation
from database.repositories.memory_repo import count_memories, get_memory


class FakeDetector:
    def __init__(self, result=None):
        self.result = result or {
            "should_learn": True,
            "categories": ["preference"],
            "matched_patterns": ["prefer"],
        }

    def detect(self, message):
        return self.result


class FakeExtractor:
    def __init__(self, result=None, error=None):
        self.result = result or [
            {
                "memory_type": "preference",
                "content": "I prefer step-by-step explanations.",
                "importance": 0.8,
            }
        ]
        self.error = error
        self.calls = []

    def extract(self, message, categories):
        self.calls.append((message, categories))

        if self.error:
            raise self.error

        return self.result


def make_manager(tmp_path, detector=None, extractor=None):
    db_path = tmp_path / "test.db"

    apply_migrations(db_path)

    manager = LearningManager(
        detector=detector or FakeDetector(),
        extractor=extractor or FakeExtractor(),
        db_path=db_path,
    )

    return manager, db_path


def test_analyze_message_creates_pending_suggestion(tmp_path):
    manager, db_path = make_manager(tmp_path)

    suggestions = manager.analyze_message(
        "I prefer step-by-step explanations."
    )

    assert len(suggestions) == 1
    assert suggestions[0]["memory_type"] == "preference"
    assert suggestions[0]["content"] == (
        "I prefer step-by-step explanations."
    )
    assert suggestions[0]["importance"] == 0.8
    assert suggestions[0]["suggestion_id"]

    assert len(manager.get_pending()) == 1
    assert count_memories(db_path=db_path) == 0


def test_analyze_message_passes_conversation_id(tmp_path):
    manager, db_path = make_manager(tmp_path)

    # Initialize the temporary database and create a valid conversation.
    conversation_id = create_conversation(
        title="Learning test",
        db_path=db_path,
    )

    suggestions = manager.analyze_message(
        "I prefer step-by-step explanations.",
        conversation_id=conversation_id,
    )

    assert suggestions[0]["source_conversation_id"] == conversation_id
    assert count_memories(db_path=db_path) == 0


def test_analyze_message_returns_empty_when_detector_rejects(tmp_path):
    detector = FakeDetector(
        {
            "should_learn": False,
            "categories": [],
            "matched_patterns": [],
        }
    )
    extractor = FakeExtractor()
    manager, _ = make_manager(
        tmp_path,
        detector=detector,
        extractor=extractor,
    )

    assert manager.analyze_message("Hello!") == []
    assert extractor.calls == []
    assert manager.get_pending() == []


def test_analyze_message_returns_empty_for_blank_message(tmp_path):
    extractor = FakeExtractor()
    manager, _ = make_manager(tmp_path, extractor=extractor)

    assert manager.analyze_message("   ") == []
    assert extractor.calls == []


def test_analyze_message_rejects_invalid_message_type(tmp_path):
    manager, _ = make_manager(tmp_path)

    with pytest.raises(TypeError):
        manager.analyze_message(None)


@pytest.mark.parametrize(
    "conversation_id",
    [0, -1, True, "1", 1.5],
)
def test_analyze_message_rejects_invalid_conversation_id(
    tmp_path,
    conversation_id,
):
    manager, _ = make_manager(tmp_path)

    with pytest.raises(ValueError):
        manager.analyze_message("Some message", conversation_id)


def test_analyze_message_ignores_invalid_candidates(tmp_path):
    extractor = FakeExtractor(
        [
            None,
            {},
            {
                "memory_type": "unknown",
                "content": "Some content",
                "importance": 0.5,
            },
            {
                "memory_type": "preference",
                "content": "Valid content",
                "importance": True,
            },
            {
                "memory_type": "preference",
                "content": "   ",
                "importance": 0.5,
            },
        ]
    )
    manager, db_path = make_manager(tmp_path, extractor=extractor)

    assert manager.analyze_message("I prefer Python.") == []
    assert manager.get_pending() == []
    assert count_memories(db_path=db_path) == 0


def test_get_pending_returns_copies(tmp_path):
    manager, _ = make_manager(tmp_path)

    suggestion = manager.analyze_message("I prefer Python.")[0]
    suggestion_id = suggestion["suggestion_id"]

    pending = manager.get_pending(suggestion_id)
    pending[0]["content"] = "Modified externally"

    original = manager.get_pending(suggestion_id)

    assert original[0]["content"] == "I prefer step-by-step explanations."


def test_get_pending_rejects_invalid_id(tmp_path):
    manager, _ = make_manager(tmp_path)

    with pytest.raises(ValueError):
        manager.get_pending("")


def test_confirm_saves_memory_to_database(tmp_path):
    manager, db_path = make_manager(tmp_path)

    conversation_id = create_conversation(
        title="Confirmation test",
        db_path=db_path,
    )

    suggestion = manager.analyze_message(
        "I prefer step-by-step explanations.",
        conversation_id=conversation_id,
    )[0]

    memory_id = manager.confirm(suggestion["suggestion_id"])

    assert isinstance(memory_id, int)

    saved_memory = get_memory(memory_id, db_path=db_path)

    assert saved_memory is not None
    assert saved_memory["memory_type"] == "preference"
    assert saved_memory["content"] == (
        "I prefer step-by-step explanations."
    )
    assert saved_memory["importance"] == 0.8
    assert saved_memory["source_conversation_id"] == conversation_id

    assert count_memories(db_path=db_path) == 1
    assert manager.get_pending() == []


def test_confirm_returns_none_for_unknown_suggestion(tmp_path):
    manager, db_path = make_manager(tmp_path)

    assert manager.confirm("unknown-id") is None
    assert count_memories(db_path=db_path) == 0


def test_confirm_rejects_invalid_id(tmp_path):
    manager, _ = make_manager(tmp_path)

    with pytest.raises(ValueError):
        manager.confirm("")


def test_confirm_keeps_pending_suggestion_if_save_fails(
    tmp_path,
    monkeypatch,
):
    manager, _ = make_manager(tmp_path)

    suggestion = manager.analyze_message("I prefer Python.")[0]

    def failing_add_memory(**kwargs):
        raise RuntimeError("Database failure")

    monkeypatch.setattr(
        "core.learning.learning_manager.add_memory",
        failing_add_memory,
    )

    with pytest.raises(RuntimeError):
        manager.confirm(suggestion["suggestion_id"])

    assert len(manager.get_pending()) == 1


def test_reject_removes_suggestion_without_saving(tmp_path):
    manager, db_path = make_manager(tmp_path)

    suggestion = manager.analyze_message("I prefer Python.")[0]

    result = manager.reject(suggestion["suggestion_id"])

    assert result is True
    assert manager.get_pending() == []
    assert count_memories(db_path=db_path) == 0


def test_reject_returns_false_for_unknown_suggestion(tmp_path):
    manager, _ = make_manager(tmp_path)

    assert manager.reject("unknown-id") is False


def test_reject_rejects_invalid_id(tmp_path):
    manager, _ = make_manager(tmp_path)

    with pytest.raises(ValueError):
        manager.reject("")


def test_clear_pending_removes_all_suggestions(tmp_path):
    extractor = FakeExtractor(
        [
            {
                "memory_type": "preference",
                "content": "I prefer Python.",
                "importance": 0.8,
            },
            {
                "memory_type": "preference",
                "content": "I prefer step-by-step learning.",
                "importance": 0.9,
            },
        ]
    )
    manager, db_path = make_manager(tmp_path, extractor=extractor)

    suggestions = manager.analyze_message("I prefer Python.")
    assert len(suggestions) == 2

    removed_count = manager.clear_pending()

    assert removed_count == 2
    assert manager.get_pending() == []
    assert count_memories(db_path=db_path) == 0


def test_clear_pending_returns_zero_when_empty(tmp_path):
    manager, _ = make_manager(tmp_path)

    assert manager.clear_pending() == 0


def test_pending_survives_restart_and_follows_conversation_deletion(tmp_path):
    from database.repositories.conversation_repo import delete_conversation

    manager, db_path = make_manager(tmp_path)
    chat = create_conversation(db_path=db_path)
    pending = manager.analyze_message("I prefer Python.", chat)
    reopened = LearningManager(db_path=db_path)
    assert reopened.get_pending() == pending
    delete_conversation(chat, db_path=db_path)
    assert reopened.confirm(pending[0]["suggestion_id"]) is None
    assert reopened.get_pending() == []
