
import pytest

from core.memory.memory_retriever import MemoryRetriever
from database.migrations import apply_migrations
from database.repositories.memory_repo import add_memory


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "memory_retriever.db"
    apply_migrations(path)
    return path


@pytest.fixture
def populated_db(db_path):
    add_memory(
        "preference",
        "The user prefers Python programming.",
        importance=0.8,
        db_path=db_path,
    )

    add_memory(
        "goal",
        "The user wants to become a data scientist.",
        importance=0.9,
        db_path=db_path,
    )

    add_memory(
        "instruction",
        "The user prefers step by step explanations.",
        importance=0.7,
        db_path=db_path,
    )

    add_memory(
        "fact",
        "The user uses SQLite databases.",
        importance=0.6,
        db_path=db_path,
    )

    return db_path


def test_retrieve_relevant_memory(populated_db):
    retriever = MemoryRetriever(db_path=populated_db)

    results = retriever.retrieve("Python programming")

    assert results
    assert results[0]["content"] == (
        "The user prefers Python programming."
    )
    assert "similarity" in results[0]
    assert "relevance_score" in results[0]


def test_retrieve_returns_ranked_results(populated_db):
    retriever = MemoryRetriever(db_path=populated_db)

    results = retriever.retrieve("data scientist")

    scores = [item["relevance_score"] for item in results]

    assert scores == sorted(scores, reverse=True)


def test_retrieve_respects_top_k(populated_db):
    retriever = MemoryRetriever(
        db_path=populated_db,
        top_k=2,
    )

    results = retriever.retrieve("Python programming")

    assert len(results) <= 2


def test_retrieve_respects_min_score(populated_db):
    retriever = MemoryRetriever(
        db_path=populated_db,
        min_score=0.9,
    )

    results = retriever.retrieve("Python programming")

    assert all(
        item["relevance_score"] >= 0.9
        for item in results
    )


def test_retrieve_empty_query(db_path):
    retriever = MemoryRetriever(db_path=db_path)

    assert retriever.retrieve("") == []
    assert retriever.retrieve("   ") == []


def test_retrieve_non_string_query(db_path):
    retriever = MemoryRetriever(db_path=db_path)

    with pytest.raises(TypeError):
        retriever.retrieve(None)


def test_retrieve_empty_database(db_path):
    retriever = MemoryRetriever(db_path=db_path)

    assert retriever.retrieve("Python programming") == []


def test_retrieve_persian_memory(db_path):
    add_memory(
        "preference",
        "کاربر زبان برنامه نویسی پایتون را ترجیح می‌دهد.",
        importance=0.9,
        db_path=db_path,
    )

    retriever = MemoryRetriever(db_path=db_path)

    results = retriever.retrieve("پایتون")

    assert results
    assert results[0]["memory_type"] == "preference"


def test_retrieve_respects_runtime_top_k(populated_db):
    retriever = MemoryRetriever(db_path=populated_db)

    results = retriever.retrieve(
        "Python programming",
        top_k=1,
    )

    assert len(results) <= 1


def test_retrieve_does_not_modify_database(db_path):
    memory_id = add_memory(
        "preference",
        "The user prefers Python.",
        importance=0.8,
        db_path=db_path,
    )

    retriever = MemoryRetriever(db_path=db_path)
    retriever.retrieve("Python")

    from database.repositories.memory_repo import get_memory

    memory = get_memory(memory_id, db_path=db_path)

    assert memory is not None
    assert memory["content"] == "The user prefers Python."
    assert memory["importance"] == 0.8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": 0},
        {"top_k": -1},
        {"top_k": True},
        {"min_score": -0.1},
        {"min_score": 1.1},
        {"min_score": True},
        {"importance_weight": -0.1},
        {"importance_weight": 1.1},
        {"importance_weight": True},
    ],
)
def test_constructor_rejects_invalid_parameters(db_path, kwargs):
    with pytest.raises(ValueError):
        MemoryRetriever(db_path=db_path, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": 0},
        {"top_k": -1},
        {"top_k": True},
        {"min_score": -0.1},
        {"min_score": 1.1},
        {"min_score": True},
    ],
)
def test_retrieve_rejects_invalid_runtime_parameters(
    db_path,
    kwargs,
):
    retriever = MemoryRetriever(db_path=db_path)

    with pytest.raises(ValueError):
        retriever.retrieve("Python", **kwargs)
