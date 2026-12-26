from pathlib import Path

from pypdf import PdfReader

MAX_FILE_MIB = 20
MAX_TEXT_CHARS = 2_000_000
MAX_PDF_PAGES = 500


def validate_file_size(size):
    if size > MAX_FILE_MIB * 1024 * 1024:
        raise DocumentLoadError(f"Document exceeds {MAX_FILE_MIB} MiB.")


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
            validate_file_size(path.stat().st_size)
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

        if len(content) > MAX_TEXT_CHARS:
            raise DocumentLoadError(f"Document exceeds {MAX_TEXT_CHARS:,} characters.")
        if "\x00" in content:
            raise DocumentLoadError("Document contains binary data.")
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
            with path.open(encoding="utf-8-sig") as source:
                return source.read(MAX_TEXT_CHARS + 1)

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

        if len(reader.pages) > MAX_PDF_PAGES:
            raise DocumentLoadError(f"PDF exceeds {MAX_PDF_PAGES} pages.")

        pages = []
        total = 0

        for page in reader.pages:
            text = page.extract_text()

            if text and text.strip():
                total += len(text.strip()) + (2 if pages else 0)
                if total > MAX_TEXT_CHARS:
                    raise DocumentLoadError(f"PDF exceeds {MAX_TEXT_CHARS:,} characters.")
                pages.append(text.strip())

        return "\n\n".join(pages)
