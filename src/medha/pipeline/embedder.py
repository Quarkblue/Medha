from typing import Protocol
import os


class Embedder(Protocol):
    """Embeds text into vectors. Implementations: local sentence-transformers, OpenAI, etc."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...

    @property
    def model_name(self) -> str: ...


class SentenceTransformerEmbedder:
    """Local embedding via sentence-transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer
        self._model_name = model_name
        self._model = SentenceTransformer(model_name, token=os.getenv("HF_TOKEN") or None)

    @property
    def model_name(self) -> str:
        return self._model_name

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(texts, show_progress_bar=False)
        return [v.tolist() for v in vectors]
