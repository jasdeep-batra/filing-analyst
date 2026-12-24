from typing import Any, Protocol


class EmbedderProtocol(Protocol):
    """Contract shared by FastEmbedder and lightweight test fakes."""

    expected_dim: int

    def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class FastEmbedder:
    """Local CPU embedding generator backed by fastembed (ONNX Runtime)."""

    def __init__(self, model_name: str, expected_dim: int) -> None:
        self.model_name = model_name
        self.expected_dim = expected_dim
        self._model: Any | None = None

    def _get_model(self) -> Any:
        # Lazy import/load keeps startup and unit tests fast until embeddings run.
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def _validate(self, vectors: list[list[float]]) -> list[list[float]]:
        for idx, vec in enumerate(vectors):
            if len(vec) != self.expected_dim:
                raise ValueError(
                    f"Embedding {idx} has dim {len(vec)}, "
                    f"expected {self.expected_dim} for {self.model_name}."
                )
        return vectors

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks using passage_embed() for retrieval quality."""
        if not texts:
            return []
        model = self._get_model()
        vectors = [arr.tolist() for arr in model.passage_embed(texts)]
        return self._validate(vectors)

    def embed_query(self, query: str) -> list[float]:
        """Embed a user search question using query_embed()."""
        stripped = query.strip()
        if not stripped:
            raise ValueError("Query text cannot be empty.")
        model = self._get_model()
        vectors = [arr.tolist() for arr in model.query_embed([stripped])]
        return self._validate(vectors)[0]