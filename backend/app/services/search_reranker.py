"""Horizon cross-encoder adapter: scoring query/document pairs after RRF."""

from __future__ import annotations

import torch


class HorizonReranker:
    """Callable `(query, documents) -> raw relevance logits`.

    Скорость/память: батчи, truncation до training length 384, inference_mode.
    Возвращаются raw logits (могут быть отрицательными), а не вероятности.
    """

    def __init__(
        self,
        tokenizer,
        model,
        *,
        device: str,
        max_seq_length: int,
        batch_size: int,
        model_name: str,
        revision: str,
    ) -> None:
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.max_seq_length = max(1, int(max_seq_length))
        self.batch_size = max(1, int(batch_size))
        self.model_name = model_name
        self.revision = revision

    def __call__(self, query: str, documents: list[str]) -> list[float]:
        docs = [str(document or "") for document in documents]
        if not docs:
            return []
        scores: list[float] = []
        self.model.eval()
        with torch.inference_mode():
            for start in range(0, len(docs), self.batch_size):
                chunk = docs[start : start + self.batch_size]
                encoded = self.tokenizer(
                    [str(query or "")] * len(chunk),
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                logits = self.model(**encoded).logits.reshape(-1)
                scores.extend(float(value) for value in logits.detach().cpu().tolist())
        return scores


__all__ = ["HorizonReranker"]
