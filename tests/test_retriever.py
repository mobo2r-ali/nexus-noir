
import numpy as np
import pytest

from knowledge.retriever import Retriever


class FakeEmbeddingService:
    def __init__(self, model_name="test-model"):
        self.model_name = model_name
        self.received_text = None

    def embed_text(self, text):
        self.received_text = text
        return np.array([1.0, 0.0], dtype=np.float32)


class FakeVectorSearch:
    def __init__(self, model_name="test-model"):
        self.model_name = model_name
        self.received_embedding = None
        self.received_top_k = None

    def search(self, query_embedding, top_k=5):
        self.received_embedding = query_embedding
        self.received_top_k = top_k

        return [
            {
                "chunk_id": 1,
                "similarity": 0.95,
                "content": "Python is a programming language.",
            },
            {
                "chunk_id": 2,
                "similarity": 0.75,
                "content": "Python supports machine learning.",
            },
            {
                "chunk_id": 3,
                "similarity": 0.50,
                "content": "Python is used in data science.",
            },
            {
                "chunk_id": 4,
                "similarity": 0.30,
                "content": "The weather is sunny today.",
            },
        ]


@pytest.fixture
def retriever():
    embedding_service = FakeEmbeddingService()
    vector_search = FakeVectorSearch()

    instance = Retriever(
        model_name="test-model",
        top_k=3,
        embedding_service=embedding_service,
        vector_search=vector_search,
    )

    return instance, embedding_service, vector_search


def test_retrieve_converts_query_to_embedding(retriever):
    instance, embedding_service, _ = retriever

    instance.retrieve("What is Python?")

    assert embedding_service.received_text == "What is Python?"


def test_retrieve_passes_embedding_to_vector_search(retriever):
    instance, _, vector_search = retriever

    instance.retrieve("What is Python?")

    np.testing.assert_array_equal(
        vector_search.received_embedding,
        np.array([1.0, 0.0], dtype=np.float32),
    )


def test_retrieve_returns_search_results(retriever):
    instance, _, _ = retriever

    results = instance.retrieve("What is Python?")

    assert len(results) == 3
    assert results[0]["chunk_id"] == 1
    assert results[0]["similarity"] == pytest.approx(0.95)


def test_retrieve_uses_default_top_k(retriever):
    instance, _, vector_search = retriever

    instance.retrieve("What is Python?")

    assert vector_search.received_top_k == 3


def test_retrieve_accepts_custom_top_k(retriever):
    instance, _, vector_search = retriever

    instance.retrieve("What is Python?", top_k=2)

    assert vector_search.received_top_k == 2


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_retrieve_rejects_invalid_query(retriever, query):
    instance, _, _ = retriever

    with pytest.raises(ValueError, match="Query"):
        instance.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_retrieve_rejects_invalid_top_k(retriever, top_k):
    instance, _, _ = retriever

    with pytest.raises(ValueError, match="top_k"):
        instance.retrieve("What is Python?", top_k=top_k)


def test_retrieve_filters_results_by_default_threshold(retriever):
    instance, _, _ = retriever

    results = instance.retrieve("What is Python?")

    assert [item["chunk_id"] for item in results] == [1, 2, 3]


def test_retrieve_accepts_custom_threshold(retriever):
    instance, _, _ = retriever

    results = instance.retrieve(
        "What is Python?",
        similarity_threshold=0.80,
    )

    assert [item["chunk_id"] for item in results] == [1]


def test_retrieve_keeps_result_equal_to_threshold(retriever):
    instance, _, _ = retriever

    results = instance.retrieve(
        "What is Python?",
        similarity_threshold=0.50,
    )

    assert any(item["chunk_id"] == 3 for item in results)


def test_retrieve_returns_empty_list_when_no_result_meets_threshold(retriever):
    instance, _, _ = retriever

    results = instance.retrieve(
        "What is Python?",
        similarity_threshold=0.99,
    )

    assert results == []


def test_retrieve_uses_constructor_threshold():
    embedding_service = FakeEmbeddingService()
    vector_search = FakeVectorSearch()

    instance = Retriever(
        model_name="test-model",
        similarity_threshold=0.80,
        embedding_service=embedding_service,
        vector_search=vector_search,
    )

    results = instance.retrieve("What is Python?")

    assert [item["chunk_id"] for item in results] == [1]


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, True, "0.5", None],
)
def test_retriever_rejects_invalid_constructor_threshold(threshold):
    with pytest.raises(ValueError, match="similarity_threshold"):
        Retriever(
            model_name="test-model",
            similarity_threshold=threshold,
            embedding_service=FakeEmbeddingService(),
            vector_search=FakeVectorSearch(),
        )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1, True, "0.5"],
)
def test_retrieve_rejects_invalid_custom_threshold(retriever, threshold):
    instance, _, _ = retriever

    with pytest.raises(ValueError, match="similarity_threshold"):
        instance.retrieve(
            "What is Python?",
            similarity_threshold=threshold,
        )


def test_retriever_rejects_embedding_model_mismatch():
    embedding_service = FakeEmbeddingService(
        model_name="different-model"
    )

    vector_search = FakeVectorSearch()

    with pytest.raises(ValueError, match="Embedding service model"):
        Retriever(
            model_name="test-model",
            embedding_service=embedding_service,
            vector_search=vector_search,
        )


def test_retriever_rejects_vector_search_model_mismatch():
    embedding_service = FakeEmbeddingService()

    vector_search = FakeVectorSearch(
        model_name="different-model"
    )

    with pytest.raises(ValueError, match="Vector search model"):
        Retriever(
            model_name="test-model",
            embedding_service=embedding_service,
            vector_search=vector_search,
        )
