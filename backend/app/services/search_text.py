"""Adapter для отдельного text-only semantic channel (Kasya/Giga)."""

from __future__ import annotations

import numpy as np


class SecondaryTextEncoder:
    """Единый callable-контракт `(texts, query) -> cosine scores`.

    Основной EmbeddingGemma остаётся моделью медиа/интересов/риска. Этот
    adapter работает только с текстом и добавляет независимое ранжирование в
    RRF. Промпты задаются явно и входят в variant/cache signature.
    """

    def __init__(
        self,
        model,
        *,
        query_prompt: str,
        document_prompt: str,
        batch_size: int,
        model_name: str,
        revision: str,
    ) -> None:
        self.model = model
        self.query_prompt = query_prompt
        self.document_prompt = document_prompt
        self.batch_size = max(1, int(batch_size))
        self.model_name = model_name
        self.revision = revision
        self.device = str(getattr(model, "device", "cpu"))

    def __call__(self, texts: list[str], query: str) -> list[float]:
        docs = [str(text or "") for text in texts]
        if not docs:
            return []
        query_vector = self.model.encode(
            [str(query or "")],
            prompt=self.query_prompt or None,
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        document_vectors = self.model.encode(
            docs,
            prompt=self.document_prompt or None,
            normalize_embeddings=True,
            convert_to_numpy=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        matrix = np.asarray(document_vectors, dtype=np.float32).reshape(len(docs), -1)
        return [float(value) for value in matrix @ q]


__all__ = ["SecondaryTextEncoder"]
