from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".pdf"}


class DocumentLoaderError(Exception):
    """Base exception for document loading errors."""


class UnsupportedFileError(DocumentLoaderError):
    """Raised when a file format is not supported."""


class DocumentLoadError(DocumentLoaderError):
    """Raised when a document cannot be loaded."""


class DocumentLoader:
    """Load text content from supported document formats."""

    def load(self, file_path: str | Path) -> dict:
        path = Path(file_path).expanduser()

        if not path.exists():
            raise DocumentLoadError(
                f"File does not exist: {path}"
            )

        if not path.is_file():
            raise DocumentLoadError(
                f"Path is not a file: {path}"
            )

        extension = path.suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileError(
                f"Unsupported file format: {extension}"
            )

        try:
            if extension == ".txt":
                content = self._load_txt(path)

            elif extension == ".pdf":
                content = self._load_pdf(path)

            else:
                raise UnsupportedFileError(
                    f"Unsupported file format: {extension}"
                )

        except DocumentLoaderError:
            raise

        except Exception as exc:
            raise DocumentLoadError(
                f"Failed to load document: {path.name}"
            ) from exc

        content = content.strip()

        if not content:
            raise DocumentLoadError(
                f"Document contains no extractable text: {path.name}"
            )

        return {
            "title": path.stem,
            "file_name": path.name,
            "file_type": extension.lstrip("."),
            "file_path": str(path.resolve()),
            "content": content,
            "character_count": len(content),
        }

    @staticmethod
    def _load_txt(path: Path) -> str:
        """Read a UTF-8 text file."""

        try:
            return path.read_text(
                encoding="utf-8-sig"
            )

        except UnicodeDecodeError as exc:
            raise DocumentLoadError(
                f"Text file is not valid UTF-8: {path.name}"
            ) from exc

    @staticmethod
    def _load_pdf(path: Path) -> str:
        """Extract text from all pages of a PDF."""

        reader = PdfReader(str(path))

        if reader.is_encrypted:
            raise DocumentLoadError(
                f"Encrypted PDF is not supported: {path.name}"
            )

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text()

            if text and text.strip():
                pages.append(text.strip())

        return "\n\n".join(pages)
