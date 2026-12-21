
import numpy as np
import pytest

from database.connection import database_connection
from database.migrations import apply_migrations
from database.repositories.embedding_repo import save_embeddings
from database.repositories.knowledge_repo import (
    create_knowledge_source,
    save_knowledge_chunks,
)
from knowledge.vector_search import VectorSearch


@pytest.fixture
def vector_search():
    return VectorSearch(model_name="test-model")


def make_record(chunk_id, embedding):
    return {
        "chunk_id": chunk_id,
        "embedding": embedding,
        "content": f"Test content for chunk {chunk_id}",
        "chunk_index": chunk_id - 1,
        "metadata": None,
        "source_id": 1,
        "source_title": "Test Source",
        "file_name": "test.txt",
        "file_type": "txt",
        "source_type": "file",
        "category": "testing",
    }


def test_cosine_similarity_identical_vectors(vector_search):
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    stored = np.array([
        [1.0, 0.0, 0.0],
    ], dtype=np.float32)

    result = vector_search.cosine_similarity(query, stored)

    assert result.shape == (1,)
    assert result[0] == pytest.approx(1.0)


def test_cosine_similarity_orthogonal_vectors(vector_search):
    query = np.array([1.0, 0.0], dtype=np.float32)
    stored = np.array([
        [0.0, 1.0],
    ], dtype=np.float32)

    result = vector_search.cosine_similarity(query, stored)

    assert result[0] == pytest.approx(0.0)


def test_cosine_similarity_opposite_vectors(vector_search):
    query = np.array([1.0, 0.0], dtype=np.float32)
    stored = np.array([
        [-1.0, 0.0],
    ], dtype=np.float32)

    result = vector_search.cosine_similarity(query, stored)

    assert result[0] == pytest.approx(-1.0)


def test_cosine_similarity_multiple_vectors(vector_search):
    query = np.array([1.0, 0.0], dtype=np.float32)
    stored = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 0.0],
    ], dtype=np.float32)

    result = vector_search.cosine_similarity(query, stored)

    assert result.shape == (3,)
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(0.0)
    assert result[2] == pytest.approx(-1.0)


def test_cosine_similarity_rejects_invalid_dimensions(vector_search):
    query = np.array([1.0, 0.0], dtype=np.float32)
    stored = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError, match="dimensions"):
        vector_search.cosine_similarity(query, stored)


def test_cosine_similarity_rejects_zero_vectors(vector_search):
    query = np.array([0.0, 0.0], dtype=np.float32)
    stored = np.array([[1.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError, match="zero norm"):
        vector_search.cosine_similarity(query, stored)


def test_cosine_similarity_rejects_nan(vector_search):
    query = np.array([1.0, 0.0], dtype=np.float32)
    stored = np.array([[np.nan, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError, match="invalid values"):
        vector_search.cosine_similarity(query, stored)


def test_cosine_similarity_rejects_non_array(vector_search):
    query = [1.0, 0.0]
    stored = np.array([[1.0, 0.0]], dtype=np.float32)

    with pytest.raises(TypeError, match="NumPy array"):
        vector_search.cosine_similarity(query, stored)


def test_search_returns_empty_when_no_embeddings(
    vector_search,
    monkeypatch,
):
    def fake_get_embeddings(**kwargs):
        return []

    monkeypatch.setattr(
        "knowledge.vector_search.get_embeddings_with_chunks",
        fake_get_embeddings,
    )

    query = np.array([1.0, 0.0], dtype=np.float32)

    assert vector_search.search(query) == []


def test_search_ranks_results_by_similarity(
    vector_search,
    monkeypatch,
):
    records = [
        make_record(
            10,
            np.array([0.0, 1.0], dtype=np.float32),
        ),
        make_record(
            20,
            np.array([1.0, 0.0], dtype=np.float32),
        ),
        make_record(
            30,
            np.array([-1.0, 0.0], dtype=np.float32),
        ),
    ]

    def fake_get_embeddings(**kwargs):
        return records

    monkeypatch.setattr(
        "knowledge.vector_search.get_embeddings_with_chunks",
        fake_get_embeddings,
    )

    query = np.array([1.0, 0.0], dtype=np.float32)

    results = vector_search.search(query)

    assert [item["chunk_id"] for item in results] == [20, 10, 30]
    assert results[0]["similarity"] == pytest.approx(1.0)
    assert results[1]["similarity"] == pytest.approx(0.0)
    assert results[2]["similarity"] == pytest.approx(-1.0)


def test_search_respects_top_k(vector_search, monkeypatch):
    records = [
        make_record(
            index,
            np.array([1.0, float(index)], dtype=np.float32),
        )
        for index in range(1, 5)
    ]

    def fake_get_embeddings(**kwargs):
        return records

    monkeypatch.setattr(
        "knowledge.vector_search.get_embeddings_with_chunks",
        fake_get_embeddings,
    )

    query = np.array([1.0, 0.0], dtype=np.float32)

    results = vector_search.search(query, top_k=2)

    assert len(results) == 2


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_search_rejects_invalid_top_k(vector_search, top_k):
    query = np.array([1.0, 0.0], dtype=np.float32)

    with pytest.raises(ValueError, match="top_k"):
        vector_search.search(query, top_k=top_k)


def test_search_rejects_invalid_query_embedding(
    vector_search,
    monkeypatch,
):
    monkeypatch.setattr(
        "knowledge.vector_search.get_embeddings_with_chunks",
        lambda **kwargs: [
            make_record(
                1,
                np.array([1.0, 0.0], dtype=np.float32),
            )
        ],
    )

    query = np.array([np.nan, 0.0], dtype=np.float32)

    with pytest.raises(ValueError, match="invalid values"):
        vector_search.search(query)


def test_vector_search_integration_with_database(tmp_path):
    db_path = tmp_path / "vector_search.db"
    model_name = "integration-test-model"

    # 1. Initialize database
    apply_migrations(db_path)

    # 2. Create a knowledge source
    source_id = create_knowledge_source(
        title="Vector Search Integration Test",
        db_path=db_path,
    )

    # 3. Save knowledge chunks
    chunks = [
        {
            "chunk_index": 0,
            "content": "Python is a programming language.",
        },
        {
            "chunk_index": 1,
            "content": "Machine learning is a branch of AI.",
        },
        {
            "chunk_index": 2,
            "content": "RAG combines retrieval and generation.",
        },
    ]

    save_knowledge_chunks(
        source_id,
        chunks,
        db_path=db_path,
    )

    # 4. Retrieve generated chunk IDs
    with database_connection(db_path) as connection:
        rows = connection.execute(
            """
            SELECT chunk_id
            FROM knowledge_chunks
            WHERE source_id = ?
            ORDER BY chunk_index
            """,
            (source_id,),
        ).fetchall()

    chunk_ids = [row["chunk_id"] for row in rows]

    assert len(chunk_ids) == 3

    # 5. Save real embeddings into the database
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [-1.0, 0.0],
        ],
        dtype=np.float32,
    )

    saved_count = save_embeddings(
        chunk_ids,
        model_name,
        embeddings,
        db_path=db_path,
    )

    assert saved_count == 3

    # 6. Perform vector search
    vector_search = VectorSearch(
        model_name=model_name,
        db_path=db_path,
    )

    query_embedding = np.array(
        [1.0, 0.0],
        dtype=np.float32,
    )

    results = vector_search.search(
        query_embedding,
        top_k=3,
    )

    # 7. Verify ranking
    assert len(results) == 3

    assert [item["chunk_id"] for item in results] == chunk_ids

    assert results[0]["similarity"] == pytest.approx(1.0)
    assert results[1]["similarity"] == pytest.approx(0.0)
    assert results[2]["similarity"] == pytest.approx(-1.0)

    # 8. Verify retrieved content and source information
    assert results[0]["content"] == (
        "Python is a programming language."
    )

    assert results[0]["chunk_index"] == 0

    assert results[0]["source_id"] == source_id

    assert results[0]["source_title"] == (
        "Vector Search Integration Test"
    )
