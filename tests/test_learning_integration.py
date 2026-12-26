
import pytest

from core.learning.detector import LearningDetector
from core.learning.extractor import LearningExtractor
from core.learning.learning_manager import LearningManager
from core.ollama_client import OllamaClient
from database.migrations import apply_migrations
from database.repositories.memory_repo import count_memories


@pytest.fixture
def learning_manager(tmp_path):
    db_path = tmp_path / "learning.db"
    apply_migrations(db_path)
    client = OllamaClient()

    extractor = LearningExtractor(
        client=client,
        temperature=0.1,
        max_tokens=512,
    )

    manager = LearningManager(
        detector=LearningDetector(),
        extractor=extractor,
        db_path=db_path,
    )

    yield manager

    client.close()


@pytest.mark.integration
def test_real_ollama_learning_pipeline(learning_manager):
    message = (
        "I am learning Python and data science. "
        "I prefer step-by-step explanations. "
        "My goal is to become a data scientist."
    )

    # 1. Detect learning signals
    detection = learning_manager.detector.detect(message)

    assert detection["should_learn"] is True
    assert detection["categories"]

    # 2. Extract memories and keep them pending
    suggestions = learning_manager.analyze_message(message)

    assert isinstance(suggestions, list)
    assert suggestions, "Ollama did not extract any memory suggestions."

    # 3. Validate extracted suggestions
    for suggestion in suggestions:
        assert suggestion["memory_type"] in {
            "preference",
            "personal_fact",
            "instruction",
            "goal",
            "correction",
        }
        assert isinstance(suggestion["content"], str)
        assert suggestion["content"].strip()
        assert 0 <= suggestion["importance"] <= 1

    # 4. Confirm suggestions are pending only
    pending = learning_manager.get_pending()

    assert len(pending) == len(suggestions)

    assert count_memories(db_path=learning_manager.db_path) == 0
    assert LearningManager(db_path=learning_manager.db_path).get_pending() == pending
