"""Интересы по подпискам: каналы и группы из экспорта (п.1 ТЗ).

До 2026-11-11 подписки импортировались и показывались, но на профиль не
влияли. Здесь они становятся **вторым источником интересов**: названия
каналов кластеризуются эмбеддингами, тема кластера подписывается tf-idf
терминами из самих названий.

Почему отдельный модуль, а не расширение `interests_free`:

- у сообщений есть тексты и цитаты; у подписок — только названия. Кластер
  из трёх каналов «Крипта|Трейдинг|Инвестиции» — это тема, но доказательство
  здесь не реплика автора, а сам факт подписки;
- слияние источников должно быть видимым (`source`), а не размытым в одном
  числе. Пользователь видит, откуда тема: из переписки, из подписок или из
  обоих.

Модуль ничего не решает о личности: это тематические метки, как и интересы
по сообщениям. Пустой список — честный ответ «подписок мало или модель
недоступна», а не «интересов нет».
"""

from __future__ import annotations

import logging

from app.config import settings
from app.services.perf import stage
from app.services.text_utils import _clamp_confidence

logger = logging.getLogger(__name__)

MIN_CHANNELS = 5
MAX_CHANNELS = 120
MAX_INTERESTS = 5


def _clean_names(names) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in names or []:
        name = str(value or "").strip()
        if len(name) < 3:
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(name)
        if len(cleaned) >= MAX_CHANNELS:
            break
    return cleaned


def _label_from_names(names: list[str]) -> str:
    """Тема кластера: до трёх значимых терминов из названий каналов."""
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer

        from app.services.interests_free import _is_labelable_term, _meaningful_lemmas
    except Exception:
        return ""

    docs = [_meaningful_lemmas(name) for name in names]
    docs = [doc for doc in docs if doc]
    if not docs:
        return ""
    try:
        vectorizer = TfidfVectorizer(analyzer=lambda tokens: tokens, min_df=1)
        matrix = vectorizer.fit_transform(docs)
    except Exception:
        return ""
    scores = matrix.sum(axis=0).A1
    terms = vectorizer.get_feature_names_out()
    ranked = sorted(zip(terms, scores), key=lambda item: -item[1])
    picked: list[str] = []
    for term, _score in ranked:
        if not _is_labelable_term(term) or term in picked:
            continue
        picked.append(term)
        if len(picked) >= 3:
            break
    return ", ".join(picked)


def extract_channel_interests(names) -> list[dict]:
    """[{name, confidence, evidence, source}] по названиям подписок.

    Кластеризация — тот же метод, что и для сообщений (KMeans по
    эмбеддингам), но на коротких названиях. Меньше пяти каналов не
    кластеризуем: два канала — это два канала, а не тема.
    """
    if not getattr(settings, "subscriptions_interests_enabled", True):
        return []
    cleaned = _clean_names(names)
    if len(cleaned) < MIN_CHANNELS:
        return []

    try:
        from sklearn.cluster import KMeans

        from app.services.model_registry import get_embedding_model
    except Exception:
        logger.exception("Channel interests: clustering dependencies unavailable")
        return []

    model = get_embedding_model()
    if model is None:
        return []

    try:
        from app.services.interests_free import _cohesion

        prefix = str(getattr(settings, "embedding_cluster_prompt", "") or "")
        embeddings = model.encode(
            [prefix + name for name in cleaned],
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = embeddings.cpu().numpy() if hasattr(embeddings, "cpu") else embeddings
        cluster_count = max(2, min(8, len(cleaned) // 4))
        with stage("interests.channels"):
            kmeans = KMeans(n_clusters=cluster_count, n_init=4, random_state=42)
            labels = kmeans.fit_predict(vectors)
    except Exception:
        logger.exception("Channel interests: clustering failed")
        return []

    results: list[dict] = []
    for cluster in range(cluster_count):
        members = [
            name
            for name, label in zip(cleaned, labels, strict=False)
            if int(label) == cluster
        ]
        if not members:
            continue
        label = _label_from_names(members)
        if not label:
            continue
        ingestion = len(members) / len(cleaned)
        try:
            cohesion = _cohesion(
                vectors, kmeans.cluster_centers_[cluster], labels, cluster
            )
        except Exception:
            cohesion = 0.5
        confidence = _clamp_confidence(0.5 * cohesion + 0.5 * min(1.0, ingestion * 3))
        results.append(
            {
                "name": label,
                "confidence": confidence,
                "evidence": members[:3],
                "source": "subscriptions",
            }
        )

    results.sort(key=lambda item: -item["confidence"])
    return results[:MAX_INTERESTS]


def merge_interests(message_interests, channel_interests) -> list[dict]:
    """Слить интересы переписки и подписок, не теряя источник.

    Совпавшее по названию получает `source="both"`: тема подтверждена и
    словами автора, и подписками. Источник виден в UI, поэтому слияние не
    превращается в «модель так решила».
    """
    merged: dict[str, dict] = {}
    for item in list(message_interests or []) + list(channel_interests or []):
        # Кластеры переписки — InterestScore (Pydantic), каналы — dict.
        # Раньше модели молча пропускались, и подписки стирали темы сообщений.
        if isinstance(item, dict):
            data = item
        elif hasattr(item, "model_dump"):
            data = item.model_dump()
        else:
            continue
        name = str(data.get("name") or "").strip()
        if not name:
            continue
        key = name.lower()
        source = str(data.get("source") or "messages")
        current = merged.get(key)
        if current is None:
            entry = dict(data)
            entry["name"] = name
            entry["source"] = source
            merged[key] = entry
            continue
        current["source"] = (
            "both"
            if {current.get("source"), source} == {"messages", "subscriptions"}
            else current.get("source") or source
        )
        current["confidence"] = max(
            float(current.get("confidence") or 0.0),
            float(data.get("confidence") or 0.0),
        )
        evidence = list(current.get("evidence") or [])
        for quote in data.get("evidence") or []:
            if quote not in evidence:
                evidence.append(quote)
        current["evidence"] = evidence[:4]

    ordered = sorted(
        merged.values(), key=lambda item: -float(item.get("confidence") or 0.0)
    )
    return ordered[:MAX_INTERESTS]


__all__ = ["extract_channel_interests", "merge_interests"]
