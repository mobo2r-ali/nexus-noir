
import json

import pytest

from core.learning.extractor import LearningExtractor


class FakeOllamaClient:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.last_request = None

    def chat(self, **kwargs):
        self.last_request = kwargs

        if self.error:
            raise self.error

        return self.response


def make_response(memories):
    return json.dumps({"memories": memories})


@pytest.fixture
def client():
    return FakeOllamaClient(
        response=make_response(
            [
                {
                    "memory_type": "preference",
                    "content": "The user prefers short explanations.",
                    "importance": 0.8,
                }
            ]
        )
    )


@pytest.fixture
def extractor(client):
    return LearningExtractor(client=client)


def test_extract_valid_memory(extractor):
    result = extractor.extract(
        "I prefer short explanations.",
        ["preference"],
    )

    assert len(result) == 1
    assert result[0]["memory_type"] == "preference"
    assert result[0]["importance"] == 0.8


def test_extract_rejects_unauthorized_category(client):
    client.response = make_response(
        [
            {
                "memory_type": "goal",
                "content": "The user wants to learn Python.",
                "importance": 0.8,
            }
        ]
    )

    extractor = LearningExtractor(client=client)

    result = extractor.extract(
        "I prefer Python.",
        ["preference"],
    )

    assert result == []


def test_extract_rejects_unknown_memory_type(client):
    client.response = make_response(
        [
            {
                "memory_type": "password",
                "content": "Sensitive information.",
                "importance": 0.9,
            }
        ]
    )

    extractor = LearningExtractor(client=client)

    result = extractor.extract(
        "I prefer Python.",
        ["preference"],
    )

    assert result == []


def test_extract_rejects_empty_content(client):
    client.response = make_response(
        [
            {
                "memory_type": "preference",
                "content": "   ",
                "importance": 0.8,
            }
        ]
    )

    extractor = LearningExtractor(client=client)

    assert extractor.extract(
        "I prefer Python.",
        ["preference"],
    ) == []


def test_extract_rejects_oversized_content(client):
    client.response = make_response(
        [
            {
                "memory_type": "preference",
                "content": "A" * 1001,
                "importance": 0.8,
            }
        ]
    )

    extractor = LearningExtractor(client=client)

    assert extractor.extract(
        "I prefer Python.",
        ["preference"],
    ) == []


def test_invalid_importance_uses_default(client):
    client.response = make_response(
        [
            {
                "memory_type": "preference",
                "content": "The user prefers Python.",
                "importance": True,
            }
        ]
    )

    extractor = LearningExtractor(client=client)

    result = extractor.extract(
        "I prefer Python.",
        ["preference"],
    )

    assert result[0]["importance"] == 0.8


def test_invalid_json_returns_empty_list(client):
    client.response = "This is not JSON"

    extractor = LearningExtractor(client=client)

    assert extractor.extract(
        "I prefer Python.",
        ["preference"],
    ) == []


def test_missing_memories_key_returns_empty_list(client):
    client.response = json.dumps({"result": "nothing"})

    extractor = LearningExtractor(client=client)

    assert extractor.extract(
        "I prefer Python.",
        ["preference"],
    ) == []


def test_empty_message_does_not_call_model(client):
    extractor = LearningExtractor(client=client)

    assert extractor.extract("", ["preference"]) == []
    assert client.last_request is None


def test_empty_categories_do_not_call_model(client):
    extractor = LearningExtractor(client=client)

    assert extractor.extract(
        "I prefer Python.",
        [],
    ) == []

    assert client.last_request is None


def test_model_error_returns_empty_list(client):
    from core.ollama_client import OllamaConnectionError

    client.error = OllamaConnectionError("Connection failed")

    extractor = LearningExtractor(client=client)

    assert extractor.extract(
        "I prefer Python.",
        ["preference"],
    ) == []


@pytest.mark.parametrize(
    "invalid_message",
    [None, 123, [], {}],
)
def test_invalid_message_type(extractor, invalid_message):
    with pytest.raises(TypeError):
        extractor.extract(invalid_message, ["preference"])


@pytest.mark.parametrize(
    "invalid_categories",
    [None, "preference", 123],
)
def test_invalid_categories_type(extractor, invalid_categories):
    with pytest.raises(TypeError):
        extractor.extract(
            "I prefer Python.",
            invalid_categories,
        )


def test_invalid_category_item_type(extractor):
    with pytest.raises(TypeError):
        extractor.extract(
            "I prefer Python.",
            ["preference", 123],
        )


def test_invalid_temperature():
    with pytest.raises(ValueError):
        LearningExtractor(
            client=FakeOllamaClient(),
            temperature=3,
        )


def test_invalid_max_tokens():
    with pytest.raises(ValueError):
        LearningExtractor(
            client=FakeOllamaClient(),
            max_tokens=0,
        )


def test_prompt_contains_user_message(client):
    extractor = LearningExtractor(client=client)

    extractor.extract(
        "I prefer Python.",
        ["preference"],
    )

    messages = client.last_request["messages"]

    assert "I prefer Python." in messages[1]["content"]


def test_extract_does_not_save_to_database(extractor):
    result = extractor.extract(
        "I prefer Python.",
        ["preference"],
    )

    # Extraction only returns candidates.
    # Database persistence belongs to LearningManager.
    assert isinstance(result, list)
