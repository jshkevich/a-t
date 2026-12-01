"""Zero-shot поиск сообщений, релевантных категориям риска.

Это не participation-вердикт. Словарь, EmbeddingGemma и GLiNER независимо
ранжируют сегменты переписки, а RRF объединяет их позиции. Форварды, новости,
третьи лица, предупреждения и жертвы не отбрасываются: человек просматривает
исходный контекст и сам решает, подходит ли сообщение категории.

Обучения и разметки не требуется. Словарь перестаёт быть шлюзом и становится
одним из трёх каналов. Итоговый score — рейтинг объединённого поиска, а не
вероятность и не утверждение об автоторе.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time

import numpy as np

from app.config import settings
from app.services import risk_gliner, risk_rules
from app.services.segments import build_segments

logger = logging.getLogger(__name__)

_ANCHOR_CACHE: dict | None = None


def _encode(model, texts: list[str]) -> np.ndarray:
    vectors = model.encode(
        [str(settings.risk_embed_prompt) + text for text in texts],
        batch_size=int(settings.risk_embed_batch_size),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def _anchor_matrices(model) -> dict | None:
    """Тематические якоря discovery, отдельно от participation anchorPhrases."""
    global _ANCHOR_CACHE
    policy = risk_rules.load_policy()
    signature_raw = json.dumps(
        {
            "policy": policy,
            "prompt": str(settings.risk_embed_prompt),
            "model": str(settings.risk_embed_model_name),
            "revision": str(settings.risk_embed_model_revision),
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    signature = hashlib.sha256(signature_raw).hexdigest()
    if (
        _ANCHOR_CACHE is not None
        and _ANCHOR_CACHE.get("model_id") == id(model)
        and _ANCHOR_CACHE.get("signature") == signature
    ):
        return _ANCHOR_CACHE

    per_category: dict[str, np.ndarray] = {}
    for category in policy.get("categories", []):
        phrases = [str(item) for item in category.get("discoveryAnchors", []) if str(item).strip()]
        if phrases:
            per_category[str(category["id"])] = _encode(model, phrases)
    if not per_category:
        logger.info("Risk discovery: в политике нет discoveryAnchors")
        return None
    neutral = [str(item) for item in policy.get("neutralAnchors", []) if str(item).strip()]
    neutral_matrix = _encode(model, neutral) if neutral else None
    _ANCHOR_CACHE = {
        "model_id": id(model),
        "signature": signature,
        "categories": per_category,
        "neutral": neutral_matrix,
    }
    return _ANCHOR_CACHE


def _semantic_scores(texts: list[str], encoder=None) -> tuple[dict[str, dict[int, float]], str]:
    """Мульти-label semantic ranking: margin к нейтральному фону."""
    if not texts:
        return {}, "skipped"
    model = encoder
    if model is None:
        from app.services.model_registry import get_risk_embed

        model = get_risk_embed()
    if model is None:
        return {}, "unavailable"
    anchors = _anchor_matrices(model)
    if not anchors:
        return {}, "unavailable"
    try:
        vectors = _encode(model, texts)
    except Exception:
        logger.exception("Risk discovery: semantic encoding failed")
        return {}, "error"

    topk = max(1, min(int(settings.risk_embed_topk), 5))
    neutral_similarity = None
    if anchors["neutral"] is not None:
        neutral_matrix = anchors["neutral"]
        k = min(topk, neutral_matrix.shape[0])
        neutral_similarity = np.sort(vectors @ neutral_matrix.T, axis=1)[:, -k:].mean(axis=1)

    margin_min = float(settings.risk_discovery_semantic_margin_min)
    scores: dict[str, dict[int, float]] = {}
    for category_id, matrix in anchors["categories"].items():
        similarity = vectors @ matrix.T
        k = min(topk, matrix.shape[0])
        category_similarity = np.sort(similarity, axis=1)[:, -k:].mean(axis=1)
        margin = (
            category_similarity - neutral_similarity
            if neutral_similarity is not None
            else category_similarity
        )
        for index, value in enumerate(margin):
            value = float(value)
            if value > 0.0 and value >= margin_min:
                scores.setdefault(category_id, {})[index] = round(value, 4)
    return scores, "ready"


def _lexical_scores(
    segments,
    texts: list[str],
    category_ids: list[str],
) -> tuple[dict[str, dict[int, float]], dict[str, dict[int, int]]]:
    """Словарный ранг без participation/external/warning/victim фильтров."""
    scores: dict[str, dict[int, float]] = {}
    anchors: dict[str, dict[int, int]] = {}
    for position, segment in enumerate(segments):
        for category_id in category_ids:
            best_score = 0.0
            best_index: int | None = None
            for index in segment.indexes:
                score, _term = risk_rules.category_term_score(texts[index], category_id)
                if score > best_score:
                    best_score = score
                    best_index = index
            if best_score > 0 and best_index is not None:
                scores.setdefault(category_id, {})[position] = best_score
                anchors.setdefault(category_id, {})[position] = best_index
    return scores, anchors


def _gliner_shortlist(
    segments_count: int,
    lexical: dict[str, dict[int, float]],
    semantic: dict[str, dict[int, float]],
    category_ids: list[str],
) -> tuple[list[int], int]:
    """Дешёвая верхушка для GLiNER: отдельный top-N по каждой категории."""
    per_category = int(settings.risk_discovery_gliner_per_category)
    if per_category <= 0:
        return list(range(segments_count)), segments_count
    selected: set[int] = set()
    rrf_k = max(1, int(settings.risk_discovery_rrf_k))
    for category_id in category_ids:
        rankings = [
            [
                int(index)
                for index, _score in sorted(
                    (lexical.get(category_id) or {}).items(),
                    key=lambda item: -float(item[1]),
                )[: max(1, int(settings.risk_discovery_channel_limit))]
            ],
            [
                int(index)
                for index, _score in sorted(
                    (semantic.get(category_id) or {}).items(),
                    key=lambda item: -float(item[1]),
                )[: max(1, int(settings.risk_discovery_channel_limit))]
            ],
        ]
        fused = _rrf([ranking for ranking in rankings if ranking], rrf_k)
        selected.update(
            int(index)
            for index, _score in sorted(fused.items(), key=lambda item: -item[1])[:per_category]
        )
    return sorted(selected), len(selected)


def _gliner_scores(
    texts: list[str],
    indexes: list[int],
    classifier=None,
) -> tuple[dict[str, dict[int, float]], str]:
    if not texts or not indexes:
        return {}, "skipped"
    if classifier is None and not settings.risk_gliner_enabled:
        return {}, "disabled"
    try:
        kwargs = {"max_chars": int(settings.risk_segment_text_max_chars)}
        if classifier is None:
            classifier = risk_gliner.classify
            kwargs["raise_on_error"] = True
        raw = classifier(texts, indexes, **kwargs)
    except Exception:
        logger.exception("Risk discovery: GLiNER failed")
        return {}, "error"
    floor = float(settings.risk_discovery_gliner_min_score)
    scores: dict[str, dict[int, float]] = {}
    for category_id, bucket in (raw or {}).items():
        for index, value in bucket.items():
            value = float(value)
            if value >= floor:
                scores.setdefault(str(category_id), {})[int(index)] = round(value, 4)
    return scores, "ready"


def _rrf(rankings: list[list[int]], k: int) -> dict[int, float]:
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + rank + 1)
    return fused


def _limited_segments(segments):
    cap = int(settings.risk_discovery_max_segments)
    if cap <= 0 or len(segments) <= cap:
        return segments, False
    step = len(segments) / float(cap)
    indexes = sorted({int(i * step) for i in range(cap)})
    return [segments[index] for index in indexes], True


def discover_risk(
    messages: list,
    forwarded: list[bool] | None = None,
    dates: list | None = None,
    *,
    top_k: int | None = None,
    semantic_encoder=None,
    gliner_classifier=None,
) -> dict:
    """Найти топ сегментов для каждой категории и вернуть message-level hits.

    `semantic_encoder` и `gliner_classifier` — точки подмены для тестов и
    воспроизводимых benchmark-прогонов. В production используются общие
    EmbeddingGemma и GLiNER из model registry.
    """
    started = time.perf_counter()
    texts = [str(item.get("text", "") or "") if isinstance(item, dict) else str(item or "") for item in (messages or [])]
    if not any(text.strip() for text in texts):
        return {
            "hits": [],
            "meta": {
                "scannedMessages": len(texts),
                "scannedSegments": 0,
                "truncated": False,
                "channels": {"lexical": "skipped", "semantic": "skipped", "gliner": "skipped"},
                "elapsedMs": 0,
            },
        }

    segments, truncated = _limited_segments(
        build_segments(
            texts,
            dates,
            turn_gap_seconds=float(settings.risk_segment_turn_gap_seconds),
            max_gap_seconds=float(settings.risk_segment_max_gap_seconds),
            max_messages=int(settings.risk_segment_max_messages),
            max_chars=int(settings.risk_segment_max_chars),
            topic_threshold=float(settings.risk_segment_topic_threshold),
        )
    )
    unit_texts = [segment.text(texts, int(settings.risk_segment_text_max_chars)) for segment in segments]
    scanned_message_indexes = sorted({index for segment in segments for index in segment.indexes})
    policy = risk_rules.load_policy()
    categories = [item for item in policy.get("categories", []) if item.get("id")]
    category_ids = [str(item["id"]) for item in categories]
    meta_by_id = {str(item["id"]): item for item in categories}

    lexical, lexical_anchors = _lexical_scores(segments, texts, category_ids)
    semantic, semantic_status = _semantic_scores(unit_texts, semantic_encoder)
    gliner_indexes, gliner_candidate_count = _gliner_shortlist(
        len(segments), lexical, semantic, category_ids
    )
    gliner, gliner_status = _gliner_scores(
        unit_texts, gliner_indexes, gliner_classifier
    )

    limit = max(1, int(top_k or settings.risk_discovery_top_k))
    channel_limit = max(1, int(settings.risk_discovery_channel_limit))
    rrf_k = max(1, int(settings.risk_discovery_rrf_k))
    flags = list(forwarded or [])
    hits: list[dict] = []
    total_hits = 0
    candidate_positions: set[int] = set()

    for category in categories:
        category_id = str(category["id"])
        buckets = {
            "lexical": lexical.get(category_id, {}),
            "semantic": semantic.get(category_id, {}),
            "gliner": gliner.get(category_id, {}),
        }
        rankings: list[list[int]] = []
        ranked_channels: list[set[int]] = []
        for bucket in buckets.values():
            ranking = [
                int(index)
                for index, _score in sorted(bucket.items(), key=lambda item: -float(item[1]))[:channel_limit]
            ]
            rankings.append(ranking)
            ranked_channels.append(set(ranking))
        if not any(rankings):
            continue
        fused = _rrf(rankings, rrf_k)
        max_possible = sum(1.0 / (rrf_k + 1) for ranking in rankings if ranking)
        total_hits += len(fused)
        candidate_positions.update(fused)
        for position, raw_score in sorted(fused.items(), key=lambda item: -item[1])[:limit]:
            segment = segments[position]
            anchor = lexical_anchors.get(category_id, {}).get(position)
            if anchor is None:
                anchor = next((index for index in segment.indexes if texts[index].strip()), segment.indexes[0])
            signals = {
                name: round(float(bucket.get(position, 0.0)), 4)
                for name, bucket in buckets.items()
            }
            methods = [name for name, bucket in buckets.items() if position in bucket]
            agreement = sum(1 for channel in ranked_channels if position in channel)
            hits.append(
                {
                    "category": category_id,
                    "name": str(category.get("name") or category_id),
                    "severity": str(category.get("severity") or "medium"),
                    "messageIndex": int(anchor),
                    "contextIndexes": [int(index) for index in segment.indexes],
                    "quote": str(texts[anchor] or "").strip()[:220],
                    "relevanceScore": round(float(raw_score) / max_possible, 4) if max_possible else 0.0,
                    "rrfScore": round(float(raw_score), 6),
                    "agreement": int(agreement),
                    "signals": signals,
                    "methods": methods,
                    "forwarded": any(
                        bool(flags[index]) if index < len(flags) else False
                        for index in segment.indexes
                    ),
                }
            )

    hits.sort(key=lambda item: (-float(item["relevanceScore"]), str(item["category"]), int(item["messageIndex"])))
    return {
        "hits": hits,
        "meta": {
            "scannedMessages": len(texts),
            "scannedCorpusIndexes": scanned_message_indexes,
            "scannedSegments": len(segments),
            "glinerCandidates": gliner_candidate_count,
            "candidateMessages": len(candidate_positions),
            "totalHits": total_hits,
            "truncated": truncated or gliner_candidate_count < len(segments),
            "channels": {
                "lexical": "ready",
                "semantic": semantic_status,
                "gliner": gliner_status,
            },
            "topKPerCategory": limit,
            "elapsedMs": int(round((time.perf_counter() - started) * 1000)),
        },
    }


def reset_anchor_cache() -> None:
    """Забыть якоря после выгрузки embedding-модели (id может быть переиспользован)."""
    global _ANCHOR_CACHE
    _ANCHOR_CACHE = None


__all__ = ["discover_risk", "reset_anchor_cache"]
