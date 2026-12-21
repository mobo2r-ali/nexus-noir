
import numpy as np
import pytest
from reportlab.pdfgen import canvas

from database.migrations import apply_migrations
from database.repositories.embedding_repo import get_embeddings_by_model
from knowledge.document_loader import (
    DocumentLoader,
    DocumentLoadError,
    UnsupportedFileError,
)
from knowledge.knowledge_manager import KnowledgeManager
from knowledge.processor import KnowledgeProcessor
from knowledge.text_splitter import TextSplitter


class FakeEmbeddingService:
    """Provide deterministic embeddings for tests."""

    model_name = "test-embedding-model"

    def embed_texts(self, texts):
        return np.array(
            [
                [float(index + 1), 0.5, 0.25]
                for index, _ in enumerate(texts)
            ],
            dtype=np.float32,
        )


@pytest.fixture
def knowledge_manager(tmp_path):
    db_path = tmp_path / "test_knowledge.db"
    apply_migrations(db_path=db_path)

    return KnowledgeManager(
        embedding_service=FakeEmbeddingService(),
        db_path=db_path,
    )


@pytest.fixture
def loader():
    return DocumentLoader()


@pytest.fixture
def txt_file(tmp_path):
    path = tmp_path / "sample.txt"
    path.write_text(
        "Python is a programming language.\n"
        "Machine Learning is a branch of AI.",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def pdf_file(tmp_path):
    path = tmp_path / "sample.pdf"

    pdf = canvas.Canvas(str(path))
    pdf.drawString(72, 750, "Python is a programming language.")
    pdf.drawString(72, 720, "Machine Learning is a branch of AI.")
    pdf.save()

    return path


def test_load_txt(loader, txt_file):
    result = loader.load(txt_file)

    assert result["file_type"] == "txt"
    assert result["file_name"] == "sample.txt"
    assert "Python" in result["content"]
    assert "Machine Learning" in result["content"]


def test_load_pdf(loader, pdf_file):
    result = loader.load(pdf_file)

    assert result["file_type"] == "pdf"
    assert result["file_name"] == "sample.pdf"
    assert "Python" in result["content"]
    assert "Machine Learning" in result["content"]


def test_metadata(loader, txt_file):
    result = loader.load(txt_file)

    assert result["title"] == "sample"
    assert result["file_path"] == str(txt_file.resolve())
    assert result["character_count"] == len(result["content"])


def test_missing_file(loader, tmp_path):
    with pytest.raises(DocumentLoadError):
        loader.load(tmp_path / "missing.txt")


def test_directory_instead_of_file(loader, tmp_path):
    with pytest.raises(DocumentLoadError):
        loader.load(tmp_path)


def test_unsupported_format(loader, tmp_path):
    path = tmp_path / "sample.docx"
    path.write_text("test", encoding="utf-8")

    with pytest.raises(UnsupportedFileError):
        loader.load(path)


def test_empty_txt_file(loader, tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")

    with pytest.raises(DocumentLoadError):
        loader.load(path)


def test_invalid_txt_encoding(loader, tmp_path):
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe\xfa")

    with pytest.raises(DocumentLoadError):
        loader.load(path)


def test_empty_pdf(loader, tmp_path):
    path = tmp_path / "empty.pdf"

    pdf = canvas.Canvas(str(path))
    pdf.save()

    with pytest.raises(DocumentLoadError):
        loader.load(path)


def test_loader_accepts_string_path(loader, txt_file):
    result = loader.load(str(txt_file))

    assert result["file_type"] == "txt"
    assert "Python" in result["content"]


def test_text_splitter_basic():
    splitter = TextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )

    chunks = splitter.split_text("A" * 2500)

    assert len(chunks) == 3
    assert [len(chunk) for chunk in chunks] == [1000, 1000, 900]


def test_text_splitter_short_text():
    splitter = TextSplitter(
        chunk_size=100,
        chunk_overlap=20,
    )

    assert splitter.split_text("Short text") == ["Short text"]


def test_text_splitter_empty_text():
    splitter = TextSplitter()

    assert splitter.split_text("") == []
    assert splitter.split_text("   ") == []


def test_text_splitter_overlap():
    splitter = TextSplitter(
        chunk_size=100,
        chunk_overlap=20,
    )

    chunks = splitter.split_text("A" * 250)

    assert chunks[0][-20:] == chunks[1][:20]
    assert chunks[1][-20:] == chunks[2][:20]


def test_text_splitter_max_chunk_size():
    splitter = TextSplitter(
        chunk_size=100,
        chunk_overlap=20,
    )

    chunks = splitter.split_text("Python is great. " * 100)

    assert all(len(chunk) <= 100 for chunk in chunks)


def test_text_splitter_normalizes_whitespace():
    splitter = TextSplitter()

    result = splitter.split_text(
        "Python   is great.\r\n\r\n\r\nMachine Learning"
    )

    assert result == ["Python is great.\n\nMachine Learning"]


def test_text_splitter_invalid_chunk_size():
    with pytest.raises(ValueError):
        TextSplitter(chunk_size=0)


def test_text_splitter_invalid_overlap():
    with pytest.raises(ValueError):
        TextSplitter(chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValueError):
        TextSplitter(chunk_size=100, chunk_overlap=-1)


def test_text_splitter_rejects_non_string():
    splitter = TextSplitter()

    with pytest.raises(TypeError):
        splitter.split_text(123)


def test_split_documents_preserves_metadata():
    splitter = TextSplitter(
        chunk_size=100,
        chunk_overlap=20,
    )

    documents = [
        {
            "title": "Python Guide",
            "file_name": "python.txt",
            "file_type": "txt",
            "content": "Python is a programming language. " * 20,
        }
    ]

    results = splitter.split_documents(documents)

    assert len(results) > 1
    assert results[0]["chunk_index"] == 0
    assert results[1]["chunk_index"] == 1
    assert results[0]["metadata"]["title"] == "Python Guide"
    assert results[0]["metadata"]["file_type"] == "txt"
    assert "content" not in results[0]["metadata"]


def test_split_documents_rejects_invalid_document():
    splitter = TextSplitter()

    with pytest.raises(ValueError):
        splitter.split_documents([{"title": "Missing content"}])


def test_split_documents_rejects_non_list():
    splitter = TextSplitter()

    with pytest.raises(TypeError):
        splitter.split_documents("invalid")


def test_processor_processes_txt_file(tmp_path):
    file_path = tmp_path / "python.txt"
    file_path.write_text(
        "Python is a programming language.",
        encoding="utf-8",
    )

    result = KnowledgeProcessor().process_file(file_path)

    assert result["document"]["title"] == "python"
    assert result["document"]["file_type"] == "txt"
    assert result["chunk_count"] == 1
    assert len(result["chunks"]) == 1
    assert "Python" in result["chunks"][0]["content"]


def test_processor_preserves_chunk_metadata(tmp_path):
    file_path = tmp_path / "machine_learning.txt"
    file_path.write_text(
        "Machine learning is a branch of AI.",
        encoding="utf-8",
    )

    result = KnowledgeProcessor().process_file(file_path)

    metadata = result["chunks"][0]["metadata"]

    assert metadata["title"] == "machine_learning"
    assert metadata["file_name"] == "machine_learning.txt"
    assert metadata["file_type"] == "txt"


def test_processor_handles_multiple_chunks(tmp_path):
    file_path = tmp_path / "long_document.txt"
    file_path.write_text(
        "Python programming and machine learning.\n" * 100,
        encoding="utf-8",
    )

    processor = KnowledgeProcessor()
    result = processor.process_file(file_path)

    assert result["chunk_count"] > 1

    for chunk in result["chunks"]:
        assert len(chunk["content"]) <= 1000


def test_processor_rejects_missing_file(tmp_path):
    file_path = tmp_path / "missing.txt"

    processor = KnowledgeProcessor()

    from knowledge.document_loader import DocumentLoadError

    try:
        processor.process_file(file_path)
        assert False, "Expected DocumentLoadError"
    except DocumentLoadError:
        pass


def test_manager_adds_file_to_knowledge_base(
    knowledge_manager,
    tmp_path,
):
    file_path = tmp_path / "python.txt"
    file_path.write_text(
        "Python is a programming language.\n"
        "Machine learning is a branch of AI.",
        encoding="utf-8",
    )

    source_id = knowledge_manager.add_file(
        file_path,
        category="programming",
    )

    source = knowledge_manager.get_source(source_id)
    chunks = knowledge_manager.get_chunks(source_id)

    assert source is not None
    assert source["title"] == "python"
    assert source["source_type"] == "file"
    assert source["category"] == "programming"
    assert source["status"] == "completed"
    assert len(chunks) > 0
    assert "Python" in chunks[0]["content"]
    embeddings = get_embeddings_by_model(
        "test-embedding-model",
        db_path=knowledge_manager.db_path,
    )

    assert len(embeddings) == len(chunks)
    assert all(item["dimensions"] == 3 for item in embeddings)

    saved_chunk_ids = {chunk["chunk_id"] for chunk in chunks}
    embedded_chunk_ids = {item["chunk_id"] for item in embeddings}

    assert saved_chunk_ids == embedded_chunk_ids


def test_manager_lists_and_filters_sources(
    knowledge_manager,
    tmp_path,
):
    first_file = tmp_path / "python.txt"
    second_file = tmp_path / "machine_learning.txt"

    first_file.write_text("Python programming.", encoding="utf-8")
    second_file.write_text("Machine learning.", encoding="utf-8")

    knowledge_manager.add_file(first_file, category="programming")
    knowledge_manager.add_file(second_file, category="AI")

    all_sources = knowledge_manager.list_sources()
    programming_sources = knowledge_manager.list_sources(
        category="programming"
    )

    assert len(all_sources) == 2
    assert len(programming_sources) == 1
    assert programming_sources[0]["category"] == "programming"
    assert knowledge_manager.count_sources() == 2
    assert knowledge_manager.count_sources(status="completed") == 2


def test_manager_deletes_source_and_chunks(
    knowledge_manager,
    tmp_path,
):
    file_path = tmp_path / "python.txt"
    file_path.write_text(
        "Python is a programming language.",
        encoding="utf-8",
    )

    source_id = knowledge_manager.add_file(file_path)

    assert knowledge_manager.get_source(source_id) is not None
    assert len(knowledge_manager.get_chunks(source_id)) > 0

    deleted = knowledge_manager.delete_source(source_id)

    assert deleted is True
    assert knowledge_manager.get_source(source_id) is None
    assert knowledge_manager.get_chunks(source_id) == []
    assert knowledge_manager.count_sources() == 0


def test_manager_marks_source_failed_when_saving_chunks_fails(
    tmp_path,
):
    class FailingProcessor:
        def process_file(self, file_path):
            return {
                "document": {
                    "title": "invalid_document",
                    "file_name": "invalid.txt",
                    "file_type": "txt",
                    "file_path": str(file_path),
                },
                "chunks": [
                    {
                        "chunk_index": 0,
                        "content": "First chunk",
                        "metadata": {},
                    },
                    {
                        "chunk_index": 0,
                        "content": "Duplicate chunk",
                        "metadata": {},
                    },
                ],
                "chunk_count": 2,
            }

    db_path = tmp_path / "failure_test.db"
    apply_migrations(db_path=db_path)

    manager = KnowledgeManager(
        processor=FailingProcessor(),
        db_path=db_path,
    )

    with pytest.raises(ValueError):
        manager.add_file("invalid.txt")

    sources = manager.list_sources()

    assert len(sources) == 1
    assert sources[0]["status"] == "failed"
    assert manager.get_chunks(sources[0]["source_id"]) == []


def test_manager_marks_source_failed_when_embedding_fails(
    tmp_path,
):
    class FailingEmbeddingService:
        model_name = "failing-test-model"

        def embed_texts(self, texts):
            raise RuntimeError("Embedding generation failed.")

    db_path = tmp_path / "embedding_failure.db"
    apply_migrations(db_path=db_path)

    manager = KnowledgeManager(
        embedding_service=FailingEmbeddingService(),
        db_path=db_path,
    )

    file_path = tmp_path / "failure.txt"
    file_path.write_text(
        "Python is a programming language.",
        encoding="utf-8",
    )

    with pytest.raises(
        RuntimeError,
        match="Embedding generation failed",
    ):
        manager.add_file(file_path)

    failed_sources = manager.list_sources(status="failed")

    assert len(failed_sources) == 1

    source_id = failed_sources[0]["source_id"]

    assert failed_sources[0]["status"] == "failed"
    assert len(manager.get_chunks(source_id)) > 0

    embeddings = get_embeddings_by_model(
        "failing-test-model",
        db_path=db_path,
    )

    assert embeddings == []
