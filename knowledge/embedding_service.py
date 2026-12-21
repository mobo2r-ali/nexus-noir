
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


class EmbeddingService:
    """Generate normalized multilingual text embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "cpu",
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero.")

        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings

        self._model: SentenceTransformer | None = None

    def load_model(self) -> None:
        """Load the embedding model once."""
        if self._model is None:
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
            )

    @property
    def model(self) -> SentenceTransformer:
        """Return the loaded model."""
        self.load_model()
        return self._model

    def get_embedding_dimension(self) -> int:
        """Return the embedding vector dimension."""
        return self.model.get_embedding_dimension()

    def embed_text(self, text: str) -> np.ndarray:
        """Convert one text into an embedding vector."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string.")

        embeddings = self.embed_texts([text])
        return embeddings[0]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Convert multiple texts into embedding vectors."""
        if not isinstance(texts, list):
            raise TypeError("texts must be a list of strings.")

        if not texts:
            return np.empty(
                (0, self.get_embedding_dimension()),
                dtype=np.float32,
            )

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError("All texts must be non-empty strings.")

        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=False,
        )

        return np.asarray(embeddings, dtype=np.float32)
