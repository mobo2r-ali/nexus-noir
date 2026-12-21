import math

import pytest

from evaluation.rag_evaluator import (
    evaluate_retriever,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_at_k():
    result = precision_at_k(
        retrieved_ids=[1, 2, 3],
        relevant_ids={1, 3, 5},
        k=3,
    )

    assert result == pytest.approx(2 / 3)


def test_recall_at_k():
    result = recall_at_k(
        retrieved_ids=[1, 2, 3],
        relevant_ids={1, 3, 5},
        k=3,
    )

    assert result == pytest.approx(2 / 3)


def test_reciprocal_rank():
    result = reciprocal_rank(
        retrieved_ids=[8, 3, 1],
        relevant_ids={1, 3},
    )

    assert result == pytest.approx(0.5)


def test_ndcg_at_k():
    result = ndcg_at_k(
        retrieved_ids=[1, 8, 3],
        relevant_ids={1, 3},
        k=3,
    )

    expected = 1.5 / (1 + 1 / math.log2(3))

    assert result == pytest.approx(expected)


def test_metrics_return_zero_when_no_relevant_results():
    retrieved_ids = [8, 9, 10]
    relevant_ids = {1, 2}

    assert precision_at_k(retrieved_ids, relevant_ids, 3) == 0
    assert recall_at_k(retrieved_ids, relevant_ids, 3) == 0
    assert reciprocal_rank(retrieved_ids, relevant_ids) == 0
    assert ndcg_at_k(retrieved_ids, relevant_ids, 3) == 0


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_k_raises_error(k):
    with pytest.raises(ValueError):
        precision_at_k([1, 2], {1}, k)


def test_empty_relevant_ids_raise_error():
    with pytest.raises(ValueError):
        precision_at_k([1, 2], set(), 2)


def test_empty_retrieved_ids():
    assert precision_at_k([], {1, 2}, 3) == 0
    assert recall_at_k([], {1, 2}, 3) == 0
    assert reciprocal_rank([], {1, 2}) == 0
    assert ndcg_at_k([], {1, 2}, 3) == 0


class FakeRetriever:
    """Provide predictable retrieval results for evaluation tests."""

    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def retrieve(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return [
            {"chunk_id": chunk_id, "similarity": 0.9}
            for chunk_id in self.responses[query]
        ]


def test_evaluate_retriever_returns_average_metrics():
    retriever = FakeRetriever(
        responses={
            "query one": [1, 2, 3],
            "query two": [4, 5, 6],
        }
    )

    dataset = [
        {
            "query": "query one",
            "relevant_chunk_ids": {1, 3},
        },
        {
            "query": "query two",
            "relevant_chunk_ids": {5, 6},
        },
    ]

    result = evaluate_retriever(
        retriever=retriever,
        evaluation_dataset=dataset,
        top_k=3,
    )

    assert result["query_count"] == 2

    assert result["precision_at_k"] == pytest.approx(2 / 3)
    assert result["recall_at_k"] == pytest.approx(1.0)
    assert result["mrr"] == pytest.approx(0.75)

    first_ndcg = (
        1 + 1 / math.log2(4)
    ) / (
        1 + 1 / math.log2(3)
    )

    second_ndcg = (
        1 / math.log2(3) + 1 / math.log2(4)
    ) / (
        1 + 1 / math.log2(3)
    )

    expected_ndcg = (first_ndcg + second_ndcg) / 2

    assert result["ndcg_at_k"] == pytest.approx(expected_ndcg)
    assert len(result["results"]) == 2


def test_evaluate_retriever_passes_similarity_threshold():
    retriever = FakeRetriever(
        responses={"python question": [10, 20]}
    )

    dataset = [
        {
            "query": "python question",
            "relevant_chunk_ids": {10},
        }
    ]

    evaluate_retriever(
        retriever=retriever,
        evaluation_dataset=dataset,
        top_k=3,
        similarity_threshold=0.65,
    )

    assert retriever.calls[0] == (
        "python question",
        {
            "top_k": 3,
            "similarity_threshold": 0.65,
        },
    )


def test_evaluate_retriever_rejects_empty_dataset():
    retriever = FakeRetriever(responses={})

    with pytest.raises(ValueError):
        evaluate_retriever(
            retriever=retriever,
            evaluation_dataset=[],
        )


def test_evaluate_retriever_rejects_invalid_query():
    retriever = FakeRetriever(responses={})

    dataset = [
        {
            "query": " ",
            "relevant_chunk_ids": {1},
        }
    ]

    with pytest.raises(ValueError):
        evaluate_retriever(retriever, dataset)


def test_evaluate_retriever_rejects_empty_relevant_ids():
    retriever = FakeRetriever(responses={})

    dataset = [
        {
            "query": "test query",
            "relevant_chunk_ids": set(),
        }
    ]

    with pytest.raises(ValueError):
        evaluate_retriever(retriever, dataset)


def test_evaluate_retriever_rejects_invalid_top_k():
    retriever = FakeRetriever(responses={})

    with pytest.raises(ValueError):
        evaluate_retriever(
            retriever,
            [{"query": "test", "relevant_chunk_ids": {1}}],
            top_k=0,
        )
