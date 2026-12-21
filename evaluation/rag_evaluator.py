
from __future__ import annotations

import math
from typing import Any


def _validate_k(k: int) -> None:
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer.")


def precision_at_k(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """Calculate Precision@K."""

    _validate_k(k)

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty.")

    top_k = retrieved_ids[:k]
    relevant_count = sum(
        chunk_id in relevant_ids for chunk_id in top_k
    )

    return relevant_count / k


def recall_at_k(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """Calculate Recall@K."""

    _validate_k(k)

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty.")

    top_k = retrieved_ids[:k]
    relevant_count = len(set(top_k) & relevant_ids)

    return relevant_count / len(relevant_ids)


def reciprocal_rank(
    retrieved_ids: list[int],
    relevant_ids: set[int],
) -> float:
    """Calculate Reciprocal Rank."""

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty.")

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved_ids: list[int],
    relevant_ids: set[int],
    k: int,
) -> float:
    """Calculate binary-relevance NDCG@K."""

    _validate_k(k)

    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty.")

    top_k = retrieved_ids[:k]

    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(top_k, start=1)
        if chunk_id in relevant_ids
    )

    ideal_relevant_count = min(len(relevant_ids), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_relevant_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def evaluate_retriever(
    retriever: Any,
    evaluation_dataset: list[dict],
    top_k: int = 5,
    similarity_threshold: float | None = None,
) -> dict:
    """Evaluate a retriever using queries and relevant chunk IDs."""

    _validate_k(top_k)

    if not evaluation_dataset:
        raise ValueError("evaluation_dataset cannot be empty.")

    if not isinstance(evaluation_dataset, list):
        raise TypeError("evaluation_dataset must be a list.")

    if similarity_threshold is not None and (
        not isinstance(similarity_threshold, (int, float))
        or isinstance(similarity_threshold, bool)
        or not 0.0 <= similarity_threshold <= 1.0
    ):
        raise ValueError(
            "similarity_threshold must be between 0 and 1."
        )

    metric_results = []

    for item in evaluation_dataset:
        if not isinstance(item, dict):
            raise TypeError("Each evaluation item must be a dictionary.")

        query = item.get("query")
        relevant_ids = item.get("relevant_chunk_ids")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Each item must have a non-empty query.")

        if not isinstance(relevant_ids, set) or not relevant_ids:
            raise ValueError(
                "Each item must have a non-empty relevant_chunk_ids set."
            )

        retrieve_kwargs = {"top_k": top_k}

        if similarity_threshold is not None:
            retrieve_kwargs["similarity_threshold"] = similarity_threshold

        retrieved_chunks = retriever.retrieve(
            query,
            **retrieve_kwargs,
        )

        retrieved_ids = [
            chunk["chunk_id"]
            for chunk in retrieved_chunks
        ]

        metrics = {
            "query": query,
            "precision_at_k": precision_at_k(
                retrieved_ids, relevant_ids, top_k
            ),
            "recall_at_k": recall_at_k(
                retrieved_ids, relevant_ids, top_k
            ),
            "mrr": reciprocal_rank(
                retrieved_ids, relevant_ids
            ),
            "ndcg_at_k": ndcg_at_k(
                retrieved_ids, relevant_ids, top_k
            ),
        }

        metric_results.append(metrics)

    query_count = len(metric_results)

    return {
        "query_count": query_count,
        "precision_at_k": sum(
            item["precision_at_k"] for item in metric_results
        ) / query_count,
        "recall_at_k": sum(
            item["recall_at_k"] for item in metric_results
        ) / query_count,
        "mrr": sum(
            item["mrr"] for item in metric_results
        ) / query_count,
        "ndcg_at_k": sum(
            item["ndcg_at_k"] for item in metric_results
        ) / query_count,
        "results": metric_results,
    }
