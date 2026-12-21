
import pytest

from core.learning.detector import LearningDetector


@pytest.fixture
def detector():
    return LearningDetector()


@pytest.mark.parametrize(
    ("message", "expected_category"),
    [
        ("I prefer short explanations.", "preference"),
        ("I like Python.", "preference"),
        ("من پاسخ مرحله‌به‌مرحله را ترجیح می‌دهم.", "preference"),
        ("I am a Python developer.", "personal_fact"),
        ("من برنامه‌نویس پایتون هستم.", "personal_fact"),
        ("From now on, answer in Persian.", "instruction"),
        ("از این به بعد فارسی جواب بده.", "instruction"),
        ("My goal is to learn machine learning.", "goal"),
        ("هدفم یادگیری هوش مصنوعی است.", "goal"),
        ("I meant Python, not Java.", "correction"),
        ("منظورم پایتون بود.", "correction"),
    ],
)
def test_detect_learnable_message(
    detector,
    message,
    expected_category,
):
    result = detector.detect(message)

    assert result["should_learn"] is True
    assert expected_category in result["categories"]
    assert result["matched_patterns"]


@pytest.mark.parametrize(
    "message",
    [
        "Hello!",
        "How are you?",
        "What is Python?",
        "Explain machine learning.",
        "سلام، خوبی؟",
        "پایتون چیست؟",
        "",
        "   ",
    ],
)
def test_ignore_regular_messages(detector, message):
    result = detector.detect(message)

    assert result == {
        "should_learn": False,
        "categories": [],
        "matched_patterns": [],
    }


def test_detect_multiple_categories(detector):
    message = (
        "I prefer Python and my goal is to learn "
        "machine learning."
    )

    result = detector.detect(message)

    assert result["should_learn"] is True
    assert "preference" in result["categories"]
    assert "goal" in result["categories"]


@pytest.mark.parametrize(
    "invalid_message",
    [None, 123, [], {}],
)
def test_reject_invalid_message_types(detector, invalid_message):
    with pytest.raises(TypeError):
        detector.detect(invalid_message)
