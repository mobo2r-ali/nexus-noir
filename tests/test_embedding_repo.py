
import numpy as np
import pytest

from database.migrations import apply_migrations
from database.repositories.embedding_repo import (
    count_embeddings,
    delete_embedding,
    get_embedding,
    get_embeddings_by_model,
    get_embeddings_with_chunks,
    save_embedding,
    save_embeddings,
)
from database.repositories.knowledge_repo import (
    create_knowledge_source,
    save_knowledge_chunks,
)


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    apply_migrations(path)
    return path


@pytest.fixture
def chunk_ids(db_path):
    source_id = create_knowledge_source(
        title="Embedding Test",
        db_path=db_path,
    )

    save_knowledge_chunks(
        source_id,
        [
            {"chunk_index": 0, "content": "Python is a programming language."},
            {
                "chunk_index": 1,
                "content": "Machine learning is a branch of AI.",
            },
            {
                "chunk_index": 2,
                "content": "RAG combines retrieval and generation.",
            },
        ],
        db_path=db_path,
    )

    from database.connection import database_connection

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

    return [row["chunk_id"] for row in rows]


def test_save_and_get_embedding(db_path, chunk_ids):
    vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    embedding_id = save_embedding(
        chunk_ids[0],
        "test-model",
        vector,
        db_path=db_path,
    )

    result = get_embedding(
        chunk_ids[0],
        "test-model",
        db_path=db_path,
    )

    assert embedding_id > 0
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, vector)


def test_save_embedding_converts_dtype(db_path, chunk_ids):
    vector = np.array([0.1, 0.2, 0.3], dtype=np.float64)

    save_embedding(
        chunk_ids[0],
        "test-model",
        vector,
        db_path=db_path,
    )

    result = get_embedding(
        chunk_ids[0],
        "test-model",
        db_path=db_path,
    )

    assert result.dtype == np.float32


def test_save_embedding_rejects_duplicate(db_path, chunk_ids):
    vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    save_embedding(
        chunk_ids[0],
        "test-model",
        vector,
        db_path=db_path,
    )

    with pytest.raises(ValueError, match="already exists"):
        save_embedding(
            chunk_ids[0],
            "test-model",
            vector,
            db_path=db_path,
        )


def test_save_embedding_replaces_existing(db_path, chunk_ids):
    first = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    second = np.array([0.4, 0.5, 0.6], dtype=np.float32)

    first_id = save_embedding(
        chunk_ids[0],
        "test-model",
        first,
        db_path=db_path,
    )

    second_id = save_embedding(
        chunk_ids[0],
        "test-model",
        second,
        replace=True,
        db_path=db_path,
    )

    result = get_embedding(
        chunk_ids[0],
        "test-model",
        db_path=db_path,
    )

    assert first_id == second_id
    np.testing.assert_array_equal(result, second)


def test_save_embeddings_batch(db_path, chunk_ids):
    vectors = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
        ],
        dtype=np.float32,
    )

    count = save_embeddings(
        chunk_ids,
        "test-model",
        vectors,
        db_path=db_path,
    )

    assert count == 3
    assert count_embeddings(db_path=db_path) == 3

    for chunk_id, expected in zip(chunk_ids, vectors):
        result = get_embedding(
            chunk_id,
            "test-model",
            db_path=db_path,
        )
        np.testing.assert_array_equal(result, expected)


def test_save_embeddings_rejects_existing_without_replace(
    db_path,
    chunk_ids,
):
    vectors = np.ones((3, 4), dtype=np.float32)

    save_embeddings(
        chunk_ids,
        "test-model",
        vectors,
        db_path=db_path,
    )

    with pytest.raises(ValueError, match="already exist"):
        save_embeddings(
            chunk_ids,
            "test-model",
            vectors,
            db_path=db_path,
        )


def test_save_embeddings_replaces_existing(db_path, chunk_ids):
    first = np.ones((3, 4), dtype=np.float32)
    second = np.full((3, 4), 2.0, dtype=np.float32)

    save_embeddings(
        chunk_ids,
        "test-model",
        first,
        db_path=db_path,
    )

    save_embeddings(
        chunk_ids,
        "test-model",
        second,
        replace=True,
        db_path=db_path,
    )

    for chunk_id in chunk_ids:
        result = get_embedding(
            chunk_id,
            "test-model",
            db_path=db_path,
        )
        np.testing.assert_array_equal(result, np.full(4, 2.0))


def test_get_embeddings_by_model(db_path, chunk_ids):
    vectors = np.ones((3, 4), dtype=np.float32)

    save_embeddings(
        chunk_ids,
        "test-model",
        vectors,
        db_path=db_path,
    )

    results = get_embeddings_by_model(
        "test-model",
        db_path=db_path,
    )

    assert len(results) == 3
    assert results[0]["model_name"] == "test-model"
    assert results[0]["dimensions"] == 4
    assert isinstance(results[0]["embedding"], np.ndarray)


def test_get_missing_embedding(db_path, chunk_ids):
    result = get_embedding(
        chunk_ids[0],
        "missing-model",
        db_path=db_path,
    )

    assert result is None


def test_delete_embedding(db_path, chunk_ids):
    save_embedding(
        chunk_ids[0],
        "test-model",
        np.ones(4, dtype=np.float32),
        db_path=db_path,
    )

    result = delete_embedding(
        chunk_ids[0],
        "test-model",
        db_path=db_path,
    )

    assert result is True
    assert count_embeddings(db_path=db_path) == 0


def test_delete_missing_embedding(db_path, chunk_ids):
    result = delete_embedding(
        chunk_ids[0],
        "missing-model",
        db_path=db_path,
    )

    assert result is False


def test_count_embeddings_by_model(db_path, chunk_ids):
    save_embedding(
        chunk_ids[0],
        "model-a",
        np.ones(4, dtype=np.float32),
        db_path=db_path,
    )

    save_embedding(
        chunk_ids[1],
        "model-b",
        np.ones(4, dtype=np.float32),
        db_path=db_path,
    )

    assert count_embeddings(db_path=db_path) == 2
    assert count_embeddings("model-a", db_path=db_path) == 1
    assert count_embeddings("model-b", db_path=db_path) == 1


@pytest.mark.parametrize(
    "vector",
    [
        np.array([], dtype=np.float32),
        np.array([[0.1, 0.2]], dtype=np.float32),
        np.array([np.nan, 0.2], dtype=np.float32),
        np.array([np.inf, 0.2], dtype=np.float32),
    ],
)
def test_save_embedding_rejects_invalid_vectors(
    db_path,
    chunk_ids,
    vector,
):
    with pytest.raises(ValueError):
        save_embedding(
            chunk_ids[0],
            "test-model",
            vector,
            db_path=db_path,
        )


def test_save_embedding_rejects_non_array(db_path, chunk_ids):
    with pytest.raises(TypeError):
        save_embedding(
            chunk_ids[0],
            "test-model",
            [0.1, 0.2, 0.3],
            db_path=db_path,
        )


def test_save_embedding_rejects_missing_chunk(db_path):
    with pytest.raises(ValueError, match="does not exist"):
        save_embedding(
            9999,
            "test-model",
            np.ones(4, dtype=np.float32),
            db_path=db_path,
        )


def test_save_embeddings_rolls_back_on_duplicate(db_path, chunk_ids):
    save_embedding(
        chunk_ids[0],
        "test-model",
        np.ones(4, dtype=np.float32),
        db_path=db_path,
    )

    vectors = np.ones((3, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="already exist"):
        save_embeddings(
            chunk_ids,
            "test-model",
            vectors,
            db_path=db_path,
        )

    assert count_embeddings(db_path=db_path) == 1


def test_delete_chunk_cascades_embeddings(db_path, chunk_ids):
    save_embedding(
        chunk_ids[0],
        "test-model",
        np.ones(4, dtype=np.float32),
        db_path=db_path,
    )

    from database.connection import database_connection

    with database_connection(db_path) as connection:
        connection.execute(
            "DELETE FROM knowledge_chunks WHERE chunk_id = ?",
            (chunk_ids[0],),
        )

    assert count_embeddings(db_path=db_path) == 0


def test_get_embeddings_with_chunks(db_path, chunk_ids):
    vectors = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
        ],
        dtype=np.float32,
    )

    save_embeddings(
        chunk_ids,
        "test-model",
        vectors,
        db_path=db_path,
    )

    results = get_embeddings_with_chunks(
        "test-model",
        db_path=db_path,
    )

    assert len(results) == 3

    first = results[0]

    assert first["chunk_id"] == chunk_ids[0]
    assert first["chunk_index"] == 0
    assert first["content"] == "Python is a programming language."
    assert first["source_title"] == "Embedding Test"
    assert first["source_type"] == "file"
    assert first["model_name"] == "test-model"
    assert isinstance(first["embedding"], np.ndarray)
    assert first["dimensions"] == 3


def test_get_embeddings_with_chunks_preserves_order(
    db_path,
    chunk_ids,
):
    vectors = np.ones((3, 4), dtype=np.float32)

    save_embeddings(
        chunk_ids,
        "test-model",
        vectors,
        db_path=db_path,
    )

    results = get_embeddings_with_chunks(
        "test-model",
        db_path=db_path,
    )

    returned_ids = [item["chunk_id"] for item in results]

    assert returned_ids == sorted(chunk_ids)


def test_get_embeddings_with_chunks_empty_model(db_path):
    results = get_embeddings_with_chunks(
        "missing-model",
        db_path=db_path,
    )

    assert results == []


@pytest.mark.parametrize(
    "model_name",
    [
        "",
        " ",
        None,
        123,
    ],
)
def test_get_embeddings_with_chunks_rejects_invalid_model(
    db_path,
    model_name,
):
    with pytest.raises(ValueError, match="Model name"):
        get_embeddings_with_chunks(
            model_name,
            db_path=db_path,
        )
