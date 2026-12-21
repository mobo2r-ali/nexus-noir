
import re


class TextSplitter:
    """Split long documents into smaller overlapping text chunks."""

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separator: str = "\n",
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be smaller than chunk_size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator

    def split_text(self, text: str) -> list[str]:
        """Split text into overlapping chunks."""

        if not isinstance(text, str):
            raise TypeError("text must be a string.")

        text = self._normalize_text(text)

        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.chunk_size, text_length)

            if end < text_length:
                boundary = text.rfind(
                    self.separator,
                    start,
                    end,
                )

                # Avoid creating an excessively small chunk.
                minimum_boundary = start + self.chunk_size // 2

                if boundary >= minimum_boundary:
                    end = boundary

            chunk = text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            if end >= text_length:
                break

            next_start = end - self.chunk_overlap

            if next_start <= start:
                next_start = end

            start = next_start

        return chunks

    def split_documents(self, documents: list[dict]) -> list[dict]:
        """Split multiple loaded documents and preserve metadata."""

        if not isinstance(documents, list):
            raise TypeError("documents must be a list.")

        results = []

        for document in documents:
            if not isinstance(document, dict):
                raise TypeError("Each document must be a dictionary.")

            if "content" not in document:
                raise ValueError(
                    "Document must contain a 'content' field."
                )

            chunks = self.split_text(document["content"])

            for index, chunk in enumerate(chunks):
                results.append({
                    "chunk_index": index,
                    "content": chunk,
                    "character_count": len(chunk),
                    "metadata": {
                        key: value
                        for key, value in document.items()
                        if key != "content"
                    },
                })

        return results

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalize whitespace without destroying paragraph boundaries."""

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)

        return text.strip()
