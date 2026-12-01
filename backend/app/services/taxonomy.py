"""Таксономии интересов/занятости + embedding-ранжирование (P1).

Перенесено из analysis.py без изменения логики.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path

from sentence_transformers import util

from app.config import settings
from app.services.model_registry import get_embedding_model
from app.services.text_utils import _clamp_confidence

logger = logging.getLogger(__name__)
_APP_DIR = Path(__file__).resolve().parents[1]
_INTERESTS_PATH = _APP_DIR / "interests_list.json"
_OCCUPATIONS_PATH = _APP_DIR / "occupations_list.json"


@lru_cache(maxsize=1)
def _load_interest_taxonomy() -> tuple[dict, ...]:
    try:
        data = json.loads(_INTERESTS_PATH.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Failed to load interests taxonomy")
        return ()

    items = []
    for item in data.get("interests", []):
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        keywords = [str(keyword) for keyword in item.get("keywords", []) if str(keyword).strip()]
        description = str(item.get("description", "")).strip()
        text_parts = [
            name,
            description,
            " ".join(keywords[:20]),
            str(item.get("category", "")),
        ]
        items.append({**item, "name": name, "embedding_text": ". ".join(part for part in text_parts if part)})
    return tuple(items)


@lru_cache(maxsize=1)
def _load_occupation_taxonomy() -> tuple[dict, ...]:
    try:
        data = json.loads(_OCCUPATIONS_PATH.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Failed to load occupations taxonomy")
        return ()

    items = []
    for item in data.get("occupations", []):
        name = str(item.get("name", "")).strip()
        description = str(item.get("description", "")).strip()
        if not name or not description:
            continue
        items.append({**item, "name": name, "embedding_text": f"{name}. {description}"})
    return tuple(items)


@lru_cache(maxsize=4)
def _taxonomy_embeddings(kind: str, model_name: str) -> tuple[tuple[dict, ...], object | None]:
    items = _load_interest_taxonomy() if kind == "interest" else _load_occupation_taxonomy()
    if not items:
        return items, None

    try:
        model = get_embedding_model()
        texts = [item["embedding_text"] for item in items]
        embeddings = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
        return items, embeddings
    except Exception:
        logger.exception("Failed to encode %s taxonomy", kind)
        return items, None


def _build_profile_embedding_text(signal_context: dict) -> str:
    messages = signal_context.get("qa_source_messages", [])
    parts = [
        "Ключевые слова: " + ", ".join(signal_context.get("keywords", [])[:24]),
        "Частые слова: " + ", ".join(signal_context.get("frequent_keywords", [])[:24]),
        "Сообщения: " + " ".join(str(message) for message in messages[:18]),
    ]
    return "\n".join(part for part in parts if part.strip())[:4500]


def _rank_taxonomy(kind: str, profile_text: str, top_n: int = 8) -> list[dict]:
    clean_text = (profile_text or "").strip()
    if not clean_text:
        return []

    try:
        model = get_embedding_model()
        model_name = getattr(settings, "embedding_model_name", "") or model.__class__.__name__
        items, item_embeddings = _taxonomy_embeddings(kind, model_name)
        if item_embeddings is None:
            return []

        query_embedding = model.encode([clean_text], convert_to_tensor=True, normalize_embeddings=True)
        scores = util.cos_sim(query_embedding, item_embeddings)[0].tolist()
    except Exception:
        logger.exception("Taxonomy ranking failed: %s", kind)
        return []

    ranked = []
    for item, score in zip(items, scores, strict=False):
        confidence = _clamp_confidence((float(score) + 1.0) / 2.0)
        ranked.append({**item, "confidence": confidence, "similarity": float(score)})

    ranked.sort(key=lambda item: item["confidence"], reverse=True)
    return ranked[:top_n]
