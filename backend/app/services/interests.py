"""Интересы — темы, извлечённые из самого текста (services/interests_free).

Прежний путь выбирал интересы из закрытого списка из 103 рубрик
(`interests_list.json`) и опирался на два сигнала: cosine к эмбеддингам
названий рубрик и срабатывание ключевых слов словаря. Намерение разумное, но
результат получался чужим: подпись к профилю приходила из перечня, который
кто-то составил заранее, а темы, которых в перечне не оказалось, терялись
целиком.

Теперь интересы — это названия, взятые дословно из переписки. Текст
разбивается на кластеры эмбеддингами, каждый кластер получает имя из своих
же слов, а вердикт сопровождается цитатами из сообщений кластера.

Политика прежняя: вердикт = confidence + цитаты; сигнала нет — честный
«Интересы не выражены». Замена пути переключателем возвращена не будет:
второй decision-слой в проекте запрещён.
"""

from __future__ import annotations

import logging

from app.config import settings
from app.schemas import InterestScore
from app.services.perf import stage
from app.services.text_utils import _clamp_confidence

logger = logging.getLogger(__name__)

UNKNOWN_INTEREST = "Интересы не выражены"


def _unknown_interest() -> InterestScore:
    return InterestScore(name=UNKNOWN_INTEREST, confidence=0.0)


def _is_placeholder_interest(interest: InterestScore) -> bool:
    return interest.confidence <= 0.0 or interest.name.lower().startswith(
        ("мало данных", "интересы не выражены")
    )


def _has_confident_interests(interests: list[InterestScore], threshold: float = 0.45) -> bool:
    return any(not _is_placeholder_interest(interest) and interest.confidence >= threshold
               for interest in interests)


def _threshold() -> float:
    return float(getattr(settings, "interest_confidence_threshold", 0.45))


def _limit() -> int:
    return int(getattr(settings, "interest_max_results", 8))


def _finalize(scored: list[tuple[str, float, list[str]]]) -> list[InterestScore]:
    """Сортировка, отсев по порогу, ограничение по числу результатов.

    Без цитат confidence режется: вердикт без доказательства не тянет на
    порог «уверенного интереса» (инвариант AGENTS.md).
    """
    threshold, limit = _threshold(), _limit()
    scored.sort(key=lambda item: item[1], reverse=True)
    results: list[InterestScore] = []
    for name, confidence, citations in scored:
        if confidence < threshold:
            continue
        if not citations:
            confidence = confidence * 0.75
            if confidence < threshold:
                continue
        results.append(InterestScore(
            name=name,
            confidence=_clamp_confidence(confidence),
            evidence=citations,
        ))
    return results[:limit] or [_unknown_interest()]


def _free_decide(messages: list[str]) -> list[InterestScore]:
    """Кластеризация текста и подпись тем их собственными словами."""
    from app.services import interests_free

    with stage("interests.cluster"):
        themes = interests_free.extract_interests(messages)

    if not themes:
        return [_unknown_interest()]

    scored = [
        (str(theme["name"]), float(theme["confidence"]), list(theme.get("evidence") or []))
        for theme in themes
    ]
    return _finalize(scored)


def _extract_interests_from_signal_context(signal_context: dict) -> list[InterestScore]:
    """Совместимость со старым вызовом: контекст отдаёт плоские тексты."""
    messages = list(signal_context.get("flat_messages") or [])
    return _free_decide(messages)


def _extract_interests_dynamic(messages: list) -> list[InterestScore]:
    """Точка входа: темы из текста переписки."""
    from app.services.laya_decide import message_text

    decider = (getattr(settings, "interests_decider", "free") or "").lower()
    if decider == "off":
        return [_unknown_interest()]

    flat = [message_text(message) for message in messages]
    return _free_decide(flat)