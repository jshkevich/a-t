"""Тональность (P1) и разбор по сообщениям для профиля тональности.

Эмоции как отдельный блок профиля больше не считаются: модель остаётся
источником тональности pos/neu/neg, а её разметка по сообщениям уходит в
`services/sentiment.py`. Логика подсчёта процентов не менялась.
"""

from __future__ import annotations

import logging
import re

from app.config import settings
from app.interests import EMOTION_TO_SENTIMENT
from app.services.model_registry import get_emotion_pipeline
from app.services.sentiment import refine_sentiment_label

logger = logging.getLogger(__name__)

_EMOTION_LABEL_RU_MAP = {
    "joy": "радость",
    "happiness": "счастье",
    "sadness": "грусть",
    "anger": "гнев",
    "fear": "страх",
    "disgust": "отвращение",
    "surprise": "удивление",
    "no_emotion": "нейтральное",
}

_NATIVE_SENTIMENT_LABELS = {
    "positive": "positive",
    "neutral": "neutral",
    "negative": "negative",
}


def _normalize_emotion_label(label: str) -> str:
    l = str(label).strip().lower()
    l = re.sub(r"\s+", " ", l)
    return _EMOTION_LABEL_RU_MAP.get(l, l)


def sentiment_from_result(result, text: str, backend: str | None = None) -> dict | None:
    """Production-адаптер вывода pipeline в pos/neu/neg.

    CEDR — это independent sigmoid scores эмоций, поэтому sentiment выбирается
    по одной top emotion, а не по сумме scores всех классов. Тот же адаптер
    используется в профиле и A/B, чтобы benchmark не сравнивал другую модель.
    """
    entries = result if isinstance(result, list) else [result]
    if not entries:
        return None
    top = max(entries, key=lambda item: float(item.get("score") or 0.0))
    raw_label = str(top.get("label", "")).strip().lower()
    native = str(backend or settings.sentiment_backend).strip().lower() == "native"
    if native:
        top_label = raw_label
        proposed = _NATIVE_SENTIMENT_LABELS.get(raw_label, "neutral")
        if raw_label not in _NATIVE_SENTIMENT_LABELS:
            logger.warning("Unknown native sentiment label: %r", raw_label)
    else:
        top_label = _normalize_emotion_label(raw_label)
        proposed = EMOTION_TO_SENTIMENT.get(top_label, "neutral")
    score = round(float(top.get("score") or 0.0), 4)
    return {
        "sentiment": refine_sentiment_label(text, proposed, score),
        "proposedSentiment": proposed,
        "label": top_label,
        "score": score,
    }


def _emotion_details(messages: list[str]) -> tuple[dict[str, int], list[dict], list[dict]]:
    """Тональность, эмоции и разбор по сообщениям.

    Третий элемент — список `{index, sentiment, label, score}` по сообщениям
    выборки: из него `services/sentiment.py` собирает профиль тональности,
    не гоняя модель второй раз.
    """
    emotion_pipe = get_emotion_pipeline()
    if not emotion_pipe:
        return {"positive": 33, "neutral": 34, "negative": 33, "confidence": 0.0}, [], []

    sample = messages[-settings.emotion_sample_size:]
    offset = len(messages) - len(sample)
    try:
        results = emotion_pipe(sample)
    except Exception:
        return {"positive": 33, "neutral": 34, "negative": 33, "confidence": 0.0}, [], []

    from app.schemas import EmotionScore

    emotion_totals: dict[str, float] = {}
    emotion_counts: dict[str, int] = {}
    details: list[dict] = []
    by_message = {"positive": 0, "neutral": 0, "negative": 0}
    native = str(settings.sentiment_backend).strip().lower() == "native"
    for position, result in enumerate(results):
        decision = sentiment_from_result(
            result,
            sample[position] if position < len(sample) else "",
            "native" if native else "cedr",
        )
        if decision is None:
            continue
        by_message[decision["sentiment"]] += 1
        details.append(
            {
                "index": offset + position,
                "sentiment": decision["sentiment"],
                "label": decision["label"],
                "score": decision["score"],
            }
        )
        if not native:
            entries = result if isinstance(result, list) else [result]
            for r in entries:
                label = _normalize_emotion_label(r["label"])
                emotion_totals[label] = emotion_totals.get(label, 0.0) + r["score"]
                emotion_counts[label] = emotion_counts.get(label, 0) + 1

    total_score = sum(emotion_totals.values()) or 1
    emotions_pct = {k: round((v / total_score) * 100) for k, v in emotion_totals.items()}

    # Распределение — по репликам, а не по сумме всех оценок модели. Прежний
    # вариант складывал уверенности всех эмоций сразу: вторичный anger 0.3
    # добавлял негатив сообщению, у которого нейтраль была основной. Отчёт
    # обещает «распределение по сообщениям», значит так и должно считаться.
    messages_total = sum(by_message.values())
    if messages_total:
        tonality = {
            key: round(value / messages_total * 100)
            for key, value in by_message.items()
        }
        tonality["confidence"] = round(
            max(by_message.values()) / messages_total, 2
        )
    else:
        tonality = {
            "positive": 0,
            "neutral": 0,
            "negative": 0,
            "confidence": 0.0,
        }

    top_emotions = sorted(emotions_pct.items(), key=lambda x: x[1], reverse=True)
    emotions_list = []
    if not native:
        emotions_list = [
            EmotionScore(
                label=label,
                percentage=pct,
                confidence=round((emotion_totals.get(label, 0.0) / max(emotion_counts.get(label, 1), 1)), 2),
            )
            for label, pct in top_emotions
            if pct >= 3
        ][:8]

    return tonality, [e.model_dump() for e in emotions_list], details


def _analyze_emotions(messages: list[str]) -> tuple[dict[str, int], list[dict]]:
    """Обратная совместимость: тональность и эмоции без разбора по сообщениям."""
    tonality, emotions, _details = _emotion_details(messages)
    return tonality, emotions
