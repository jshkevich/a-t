"""Семантический поиск (P1). Перенесено из analysis.py без изменения логики."""

from __future__ import annotations

import logging
from time import perf_counter

from fastapi import HTTPException
from sentence_transformers import util

from app.config import settings
from app.importer.telegram_export import extract_text
from app.nlp.preprocess import preprocess_text
from app.services.cache import (
    _make_messages_key,
    _semantic_cache_get,
    _semantic_cache_set,
)
from app.services.model_registry import get_embedding_model

logger = logging.getLogger(__name__)


def semantic_search_messages(
    query: str,
    messages: list[str],
    top_k: int = 5,
    min_score: float = 0.2,
) -> list[dict]:
    started = perf_counter()
    logger.info(
        "Semantic search started: query_len=%s, messages=%s, top_k=%s, min_score=%.2f",
        len((query or "").strip()),
        len(messages),
        top_k,
        min_score,
    )
    clean_query = (query or "").strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Пустой запрос semantic поиска")
    if not messages:
        raise HTTPException(status_code=400, detail="Нет сообщений для semantic поиска")

    model = get_embedding_model()
    indexed_candidates: list[tuple[int, str]] = [
        (i, m) for i, m in enumerate(messages) if isinstance(m, str) and m.strip()
    ]
    if not indexed_candidates:
        raise HTTPException(status_code=400, detail="Нет текстовых сообщений для semantic поиска")
    if len(indexed_candidates) > settings.semantic_max_messages:
        indexed_candidates = indexed_candidates[-settings.semantic_max_messages:]

    limit = max(1, min(int(top_k or 5), 20))
    floor = max(0.0, min(float(min_score or 0.0), 1.0))

    candidate_messages = [m for _, m in indexed_candidates]
    candidate_indices = [i for i, _ in indexed_candidates]

    messages_key = _make_messages_key(candidate_messages)
    cached_embeddings = _semantic_cache_get(messages_key)
    if cached_embeddings:
        cached_messages, message_embeddings, cached_token_sets = cached_embeddings
        logger.info("Semantic cache hit: messages=%s", len(cached_messages))
    else:
        cached_messages = candidate_messages
        embed_started = perf_counter()
        cached_token_sets = [set(preprocess_text(m)) for m in cached_messages]

        documents = [settings.embedding_document_prompt + m for m in cached_messages]
        message_embeddings = model.encode(documents, convert_to_tensor=True, normalize_embeddings=True)

        _semantic_cache_set(messages_key, (cached_messages, message_embeddings, cached_token_sets))
        logger.info(
            "Semantic cache miss: embedded_messages=%s, elapsed_ms=%s",
            len(cached_messages),
            round((perf_counter() - embed_started) * 1000),
        )

    query_tokens = set(preprocess_text(clean_query))
    # EmbeddingGemma: префикс задачи обязателен, иначе качество падает.
    query_text = settings.embedding_query_prompt + clean_query
    query_embedding = model.encode([query_text], convert_to_tensor=True, normalize_embeddings=True)
    sims = util.cos_sim(query_embedding, message_embeddings)[0]

    scored = []
    for idx, score in enumerate(sims.tolist()):
        cos_value = float(score)
        tokens = cached_token_sets[idx] if idx < len(cached_token_sets) else set()
        denom = max(len(query_tokens | tokens), 1)
        jaccard = (len(query_tokens & tokens) / denom) if query_tokens else 0.0
        value = 0.88 * cos_value + 0.12 * jaccard
        if value >= floor:
            scored.append(
                {
                    "message": cached_messages[idx],
                    "score": round(value, 4),
                    "index": int(candidate_indices[idx]) if idx < len(candidate_indices) else idx,
                }
            )

    scored.sort(key=lambda item: item["score"], reverse=True)
    result = scored[:limit]
    logger.info("Semantic search finished: returned=%s, elapsed_ms=%s", len(result), round((perf_counter() - started) * 1000))
    return result


def semantic_search_chat(
    chat: dict,
    query: str,
    top_users: int = 5,
    per_user_k: int = 2,
    min_score: float = 0.25,
) -> list[dict]:
    started = perf_counter()
    clean_query = (query or "").strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="Пустой запрос semantic поиска по чату")

    raw_messages = chat.get("messages", []) or []
    if not isinstance(raw_messages, list) or not raw_messages:
        raise HTTPException(status_code=400, detail="В чате нет сообщений для поиска")

    # Собираем кандидатов: (messageIndex в export, userId, userName, text)
    candidates: list[tuple[int, str, str, str]] = []
    for i, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("type") != "message":
            continue
        uid = msg.get("from_id")
        name = msg.get("from")
        if not uid or not name:
            continue
        text = extract_text(msg.get("text"))
        if not text or not text.strip():
            continue
        candidates.append((i, str(uid), str(name), text))

    if not candidates:
        raise HTTPException(status_code=400, detail="Нет текстовых сообщений с отправителями для поиска")

    # Ограничиваем объём: берём хвост чата (обычно он наиболее актуален).
    if len(candidates) > settings.semantic_max_messages:
        candidates = candidates[-settings.semantic_max_messages :]

    limit_users = max(1, min(int(top_users or 5), 20))
    limit_per_user = max(1, min(int(per_user_k or 2), 5))
    floor = max(0.0, min(float(min_score or 0.0), 1.0))

    model = get_embedding_model()
    texts = [t for _, _, _, t in candidates]
    message_indices = [i for i, _, _, _ in candidates]
    user_ids = [uid for _, uid, _, _ in candidates]
    user_names = [name for _, _, name, _ in candidates]

    messages_key = _make_messages_key(texts)
    cached_embeddings = _semantic_cache_get(messages_key)
    if cached_embeddings:
        cached_texts, message_embeddings, cached_token_sets = cached_embeddings
        logger.info("Telegram semantic cache hit: messages=%s", len(cached_texts))
    else:
        cached_texts = texts
        cached_token_sets = [set(preprocess_text(m)) for m in cached_texts]

        documents = [settings.embedding_document_prompt + m for m in cached_texts]
        embed_started = perf_counter()
        message_embeddings = model.encode(documents, convert_to_tensor=True, normalize_embeddings=True)
        _semantic_cache_set(messages_key, (cached_texts, message_embeddings, cached_token_sets))
        logger.info(
            "Telegram semantic cache miss: embedded_messages=%s, elapsed_ms=%s",
            len(cached_texts),
            round((perf_counter() - embed_started) * 1000),
        )

    query_tokens = set(preprocess_text(clean_query))
    # EmbeddingGemma: префикс задачи обязателен, иначе качество падает.
    query_text = settings.embedding_query_prompt + clean_query
    query_embedding = model.encode([query_text], convert_to_tensor=True, normalize_embeddings=True)
    sims = util.cos_sim(query_embedding, message_embeddings)[0]

    # Сообщения ранжируем, потом агрегируем по пользователям.
    message_hits: list[dict] = []
    for local_idx, cos_score in enumerate(sims.tolist()):
        cos_value = float(cos_score)
        tokens = cached_token_sets[local_idx] if local_idx < len(cached_token_sets) else set()
        denom = max(len(query_tokens | tokens), 1)
        jaccard = (len(query_tokens & tokens) / denom) if query_tokens else 0.0
        score = 0.88 * cos_value + 0.12 * jaccard
        if score < floor:
            continue
        message_hits.append(
            {
                "userId": user_ids[local_idx],
                "name": user_names[local_idx],
                "message": cached_texts[local_idx],
                "score": float(score),
                "messageIndex": int(message_indices[local_idx]) if local_idx < len(message_indices) else int(local_idx),
            }
        )

    message_hits.sort(key=lambda x: x["score"], reverse=True)

    users: dict[str, dict] = {}
    for hit in message_hits:
        uid = hit["userId"]
        entry = users.get(uid)
        if not entry:
            entry = {"userId": uid, "name": hit["name"], "score": hit["score"], "matches": []}
            users[uid] = entry
        entry["score"] = max(float(entry["score"]), float(hit["score"]))
        if len(entry["matches"]) < limit_per_user:
            entry["matches"].append(
                {
                    "message": hit["message"],
                    "score": round(float(hit["score"]), 4),
                    "messageIndex": hit["messageIndex"],
                }
            )

    results = sorted(users.values(), key=lambda x: x["score"], reverse=True)[:limit_users]
    # Подправим формат score
    for r in results:
        r["score"] = round(float(r["score"]), 4)
    logger.info("Telegram semantic search finished: users=%s, elapsed_ms=%s", len(results), round((perf_counter() - started) * 1000))
    return results
