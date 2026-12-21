
from pathlib import Path

from knowledge.document_loader import DocumentLoader
from knowledge.text_splitter import TextSplitter


class KnowledgeProcessor:
    """Process documents and prepare them for knowledge storage."""

    def __init__(
        self,
        loader: DocumentLoader | None = None,
        splitter: TextSplitter | None = None,
    ):
        self.loader = loader or DocumentLoader()
        self.splitter = splitter or TextSplitter()

    def process_file(self, file_path: str | Path) -> dict:
        """
        Load a document, split its content, and return
        structured processing results.
        """

        # Step 1: Load document
        document = self.loader.load(file_path)

        # Step 2: Split document into chunks
        chunks = self.splitter.split_documents([document])

        # Step 3: Extract document metadata
        document_metadata = {
            key: value
            for key, value in document.items()
            if key != "content"
        }

        # Step 4: Return processing result
        return {
            "document": document_metadata,
            "chunks": chunks,
            "chunk_count": len(chunks),
        }
