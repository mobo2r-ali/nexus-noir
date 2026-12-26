from pathlib import Path
from uuid import UUID, uuid4

from config import DATA_DIR
from database.repositories.embedding_repo import save_embeddings
from database.repositories.knowledge_repo import (
    count_knowledge_sources,
    create_knowledge_source,
    delete_knowledge_source,
    get_knowledge_chunks,
    get_knowledge_source,
    list_knowledge_sources,
    save_knowledge_chunks,
    update_knowledge_source_status,
)
from knowledge.document_loader import validate_file_size
from knowledge.embedding_service import EmbeddingService
from knowledge.processor import KnowledgeProcessor


class KnowledgeManager:
    """Manage document processing and knowledge storage."""

    def __init__(
        self,
        processor: KnowledgeProcessor | None = None,
        embedding_service: EmbeddingService | None = None,
        db_path=None,
    ):
        self.processor = processor or KnowledgeProcessor()
        self.embedding_service = embedding_service or EmbeddingService()
        self.db_path = db_path

    def add_upload(self, name, data, category=None):
        validate_file_size(len(data))
        filename = Path(name.replace("\\", "/")).name
        if filename in {"", ".", ".."}:
            raise ValueError("Invalid file name.")
        folder = DATA_DIR / "knowledge_uploads" / uuid4().hex
        folder.mkdir(parents=True)
        path = folder / filename
        try:
            path.write_bytes(data)
            return self.add_file(path, category)
        except Exception:
            self._remove_upload(path)
            raise

    @staticmethod
    def _remove_upload(path):
        root = (DATA_DIR / "knowledge_uploads").resolve()
        if path.parent.parent.resolve() != root or path.parent.is_symlink():
            return
        try:
            if UUID(path.parent.name).hex != path.parent.name:
                return
        except ValueError:
            return
        path.unlink(missing_ok=True)
        if path.parent.exists() and not any(path.parent.iterdir()):
            path.parent.rmdir()

    def add_file(
        self,
        file_path: str | Path,
        category: str | None = None,
    ) -> int:
        """Process a file, store chunks, and generate embeddings."""

        path = Path(file_path).expanduser()

        # Step 1: Process the document
        result = self.processor.process_file(path)
        document = result["document"]

        # Step 2: Create source record
        source_id = create_knowledge_source(
            title=document["title"],
            source_type="file",
            file_name=document["file_name"],
            file_type=document["file_type"],
            file_path=document["file_path"],
            category=category,
            status="processing",
            db_path=self.db_path,
        )

        try:
            # Step 3: Save chunks without completing the source
            save_knowledge_chunks(
                source_id=source_id,
                chunks=result["chunks"],
                db_path=self.db_path,
                mark_completed=False,
            )

            # Step 4: Retrieve saved chunks and their database IDs
            chunks = get_knowledge_chunks(
                source_id,
                db_path=self.db_path,
            )

            if not chunks:
                raise ValueError("No knowledge chunks were generated.")

            chunk_ids = [chunk["chunk_id"] for chunk in chunks]
            texts = [chunk["content"] for chunk in chunks]

            # Step 5: Generate embeddings
            embeddings = self.embedding_service.embed_texts(texts)

            # Step 6: Store embeddings
            save_embeddings(
                chunk_ids=chunk_ids,
                model_name=self.embedding_service.model_name,
                embeddings=embeddings,
                db_path=self.db_path,
            )

            # Step 7: Complete source only after successful embedding storage
            update_knowledge_source_status(
                source_id=source_id,
                status="completed",
                db_path=self.db_path,
            )

        except Exception:
            update_knowledge_source_status(
                source_id=source_id,
                status="failed",
                db_path=self.db_path,
            )
            raise

        return source_id

    def get_source(self, source_id: int) -> dict | None:
        """Retrieve a knowledge source."""

        return get_knowledge_source(
            source_id,
            db_path=self.db_path,
        )

    def list_sources(
        self,
        status: str | None = None,
        category: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict]:
        """List knowledge sources with optional filters."""

        return list_knowledge_sources(
            status=status,
            category=category,
            limit=limit,
            offset=offset,
            db_path=self.db_path,
        )

    def get_chunks(self, source_id: int) -> list[dict]:
        """Retrieve chunks of a source."""

        return get_knowledge_chunks(
            source_id,
            db_path=self.db_path,
        )

    def delete_source(self, source_id: int) -> bool:
        """Delete a source and its chunks."""

        source = self.get_source(source_id)
        if source and source.get("file_path"):
            self._remove_upload(Path(source["file_path"]))
        return delete_knowledge_source(
            source_id,
            db_path=self.db_path,
        )

    def count_sources(self, status: str | None = None) -> int:
        """Count stored knowledge sources."""

        return count_knowledge_sources(
            status=status,
            db_path=self.db_path,
        )
