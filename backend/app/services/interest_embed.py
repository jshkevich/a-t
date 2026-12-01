"""Интересы — быстрый CPU-декодер на эмбеддингах (multilabel, без Laya).

Замер в этом же контейнере (1500 сообщений, 12 CPU; на тот момент стояла
granite-embedding-97m, сейчас проект использует одну EmbeddingGemma 2
(текстовый бэкбон через services/text_embedder.py)):

    Laya noul, 12 вопросов x 8 чанков        399 000 мс
    NLI-кроссэнкодер mDeBERTa, 12 пар@3000    23 200 мс  (96 пар -> OOM)
    этот модуль (cosine + лексика)                 <   10 мс

Почему Laya здесь не годится: пакет noul НЕ батчит — каждый вопрос заново
кроссэнкодит весь state, стоимость ~ state_tokens x questions (замерено:
3.7 с на вопрос при state 3000 симв. и 0.37 с при state 300 симв.).
Интересы — multilabel из 103 классов, то есть худший случай для такой
архитектуры: 96 кросс-энкодов вместо одного matmul.

Сигналы (все дешёвые, ни одного прохода по всей истории):
    1) семантика — cosine профильного текста к эмбеддингам таксономии
       (тот самый encode, который уже делает taxonomy._rank_taxonomy);
    2) лексика   — сработавшие ключевые слова словаря интересов;
    3) поддержка — сколько РАЗНЫХ ключевых слов подтвердило интерес
       (одно общее слово — слабый признак, три — устойчивый).

Confidence честно НЕ откалиброван: реальной разметки ещё нет (AGENTS.md §7,
п.7). Пороги логистики вынесены в config, чтобы переобучить их на eval-данных,
не трогая код. Сигнал тем слабее, чем ниже cosine, — оба порога настраиваются.

Политика прежняя: вердикт = confidence + цитаты; недоступен эмбеддер — None,
и вызывающий честно отвечает «Интересы не выражены».
"""

from __future__ import annotations

import logging
import math

from app.config import settings
from app.services.perf import stage

logger = logging.getLogger(__name__)

INTEREST_DECIDERS = ("embedding", "laya", "off")


def is_embedding_decider() -> bool:
    """True, если интересы считает эмбеддинговый декодер, а не Laya."""
    return (getattr(settings, "interests_decider", "embedding") or "").lower() == "embedding"


def _logistic(cosine: float) -> float:
    """Cosine -> вероятность интереса. Пороги в settings, не зашиты в код."""
    try:
        z = (float(cosine) - settings.interest_cosine_mid) / max(settings.interest_cosine_scale, 1e-6)
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _cosine_to_taxonomy(profile_text: str, names: list[str]) -> dict[str, float]:
    """Cosine профиля к таксономии интересов.

    Таксономия закодирована один раз (taxonomy._taxonomy_embeddings), профиль
    кодируется здесь. Пустой dict = сигнала нет (вызывающий не выдумывает).
    """
    from sentence_transformers import util

    from app.services.model_registry import get_embedding_model
    from app.services.taxonomy import _taxonomy_embeddings

    clean_text = (profile_text or "").strip()
    names = [name for name in names if name]
    if not clean_text or not names:
        return {}

    try:
        model = get_embedding_model()
        if model is None:
            return {}
        model_name = getattr(settings, "embedding_model_name", "") or model.__class__.__name__
        items, item_embeddings = _taxonomy_embeddings("interest", model_name)
        if item_embeddings is None:
            return {}
        index = {str(item["name"]): pos for pos, item in enumerate(items)}
        matched = [(name, index[name]) for name in names if name in index]
        if not matched:
            return {}
        query = model.encode([clean_text], convert_to_tensor=True, normalize_embeddings=True)
        scores = util.cos_sim(query, item_embeddings)[0].tolist()
        return {name: float(scores[row]) for name, row in matched}
    except Exception:
        logger.exception("Interest cosine scoring failed")
        return {}


def _lexical_hits(signal_context: dict) -> dict[str, dict]:
    """{имя интереса: {score, hits}} по сработавшим ключевым словам."""
    out: dict[str, dict] = {}
    for item in signal_context.get("keyword_matches", []) or []:
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        out[name] = {"score": float(item.get("score", 0.0)), "hits": list(item.get("hits", []))}
    return out


def _lexical_support(score: float, hits: int) -> float:
    """Лексическая поддержка: сила словаря × breadth разных ключей."""
    if score <= 0.0:
        return 0.0
    breadth = min(int(hits), 3) / 3.0
    return min(1.0, 0.45 * float(score) + 0.35 * breadth)


def score_candidates(signal_context: dict, candidates: list[dict]) -> dict[str, float]:
    """{имя кандидата: вероятность 0..1} из семантики и лексики.

    Семантика — основной сигнал, лексика её поддерживает и одновременно даёт
    цитаты. Кандидат без семантики живёт только на лексике и наоборот:
    уверенность одного без другого ограничена потолком из settings.
    """
    if not candidates:
        return {}

    names = [str(candidate.get("name", "")) for candidate in candidates]
    with stage("interests.cosine"):
        cosine = _cosine_to_taxonomy(signal_context.get("profile_text", ""), names)
    lexical = _lexical_hits(signal_context)

    out: dict[str, float] = {}
    for name in names:
        p_sem = _logistic(cosine[name]) if name in cosine else 0.0
        lexical_hit = lexical.get(name) or {}
        hits = lexical_hit.get("hits") or []
        p_lex = _lexical_support(lexical_hit.get("score", 0.0), len(hits))
        breadth = min(len(hits), 3) / 3.0

        if p_lex <= 0.0:
            # Одной семантики без слов из словаря не даём уверенный вердикт.
            if p_sem < settings.interest_semantic_floor:
                out[name] = 0.0
                continue
            combined = p_sem
            ceiling = settings.interest_semantic_ceiling
        elif p_sem <= 0.0:
            combined = p_lex
            ceiling = settings.interest_lexical_ceiling
        else:
            combined = p_sem * (0.70 + 0.30 * p_lex)
            ceiling = 1.0

        # Потолок ограничивает итог целиком, иначе бонус за breadth пробивал бы
        # его у интересов, подтверждённых только одним сигналом.
        out[name] = min(ceiling, max(0.0, combined + 0.08 * breadth * combined))
    return out


def citations_for(signal_context: dict, name: str, limit: int = 3) -> list[str]:
    """Цитаты: сообщения, где встретились ключевые слова интереса.

    Берёмся за сработавшие ключи, а не за эмбеддинг-близость: совпадение
    слова буквальное, поэтому цитата действительно доказывает интерес.
    """
    hits = ((_lexical_hits(signal_context).get(name) or {}).get("hits")) or []
    messages = signal_context.get("flat_messages") or []
    needles = [str(hit).lower() for hit in hits if hit and len(str(hit)) > 2]
    if not needles or not messages:
        return []

    found: list[str] = []
    for message in reversed(messages):
        text = str(message).strip()
        if not text:
            continue
        lowered = text.lower()
        if any(needle in lowered for needle in needles):
            found.append(text[:220])
        if len(found) >= limit:
            break
    return list(reversed(found))