
import numpy as np
import pytest

from knowledge.embedding_service import EmbeddingService


@pytest.fixture(scope="module")
def embedding_service():
    return EmbeddingService(device="cpu")


def test_model_dimension(embedding_service):
    assert embedding_service.get_embedding_dimension() == 384


def test_embed_single_text(embedding_service):
    embedding = embedding_service.embed_text(
        "هوش مصنوعی به کامپیوترها توانایی یادگیری می‌دهد."
    )

    assert isinstance(embedding, np.ndarray)
    assert embedding.shape == (384,)
    assert embedding.dtype == np.float32
    assert np.isfinite(embedding).all()


def test_embed_multiple_texts(embedding_service):
    texts = [
        "یادگیری ماشین یکی از شاخه‌های هوش مصنوعی است.",
        "Machine learning is a branch of artificial intelligence.",
    ]

    embeddings = embedding_service.embed_texts(texts)

    assert embeddings.shape == (2, 384)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()


def test_embeddings_are_normalized(embedding_service):
    texts = [
        "برنامه‌نویسی با پایتون",
        "Python programming",
    ]

    embeddings = embedding_service.embed_texts(texts)
    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)


def test_empty_text_raises_error(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_text("")


def test_whitespace_text_raises_error(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_text("   ")


def test_empty_text_list(embedding_service):
    embeddings = embedding_service.embed_texts([])

    assert embeddings.shape == (0, 384)
    assert embeddings.dtype == np.float32


def test_invalid_text_list_type(embedding_service):
    with pytest.raises(TypeError):
        embedding_service.embed_texts("hello")


def test_invalid_item_in_text_list(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_texts(["valid text", ""])


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        EmbeddingService(batch_size=0)


def test_model_is_loaded_once(embedding_service):
    first_model = embedding_service.model
    second_model = embedding_service.model

    assert first_model is second_model
