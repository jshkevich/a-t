"""Единый поиск по чату: ключевые слова + эмбеддинги + медиа + цвет.

Один запрос — один список результатов. BM25 работает по тексту/подписи и имени
файла, смысловой слой EmbeddingGemma 2 объединяет текст, фото, кадры видео и
аудио в одном 768-мерном пространстве. Цветовой слой извлекает доминирующие
цвета фото и кадров видео без модели. Ранги складываются через RRF, поэтому
шкалы BM25 и косинуса не смешиваются напрямую.

Медиа-файлы браузера доступны через opaque `mediaSessionId`; серверный
`EXPORT_MEDIA_DIR` — необязательная альтернатива. Без файлов остаётся честный
поиск по подписи, имени, типу и дате.

Фильтры в строке запроса (как в поиске по переписке):
    from:Иван        — только этот автор
    type:photo       — тип вложения (photo/video/voice/audio/file, синонимы:
                       фото/видео/голос/аудио/файл)
    after:2026-01-01 — с даты
    before:2026-06-01 — по дату
    "точная фраза"   — искать фразу целиком
"""

from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from time import perf_counter

from app.config import settings
from app.importer.telegram_export import extract_text
from app.nlp.preprocess import preprocess_text
from app.services.media import (
    MEDIA_KINDS,
    TEXT_KIND,
    expand_types,
    kind_of,
)

MODES = ("auto", "keywords", "semantic", "media")
logger = logging.getLogger(__name__)

_FILTER_RE = re.compile(
    r"(?<![\w])/?(from|type|after|before|автор|тип|после|до):(\S+)",
    re.IGNORECASE,
)

_MIN_TERM_LEN = 2


# ---------------------------------------------------------------- запрос


def parse_query(raw: str) -> dict:
    """Разобрать строку: текст + фильтры. Неизвестные токены остаются текстом."""
    text = str(raw or "")
    filters = {
        "author": None,
        "types": set(),
        "after": None,
        "before": None,
        "exact": False,
    }

    for match in _FILTER_RE.finditer(text):
        key = match.group(1).lower()
        value = match.group(2).strip("\"'«»,")
        if not value:
            continue
        if key in ("from", "автор"):
            filters["author"] = value.lower().lstrip("@")
        elif key in ("type", "тип"):
            filters["types"] |= expand_types(re.split(r"[|,]", value))
        elif key in ("after", "после"):
            filters["after"] = value[:10]
        elif key in ("before", "до"):
            filters["before"] = value[:10]

    text = _FILTER_RE.sub(" ", text).strip()
    # Кавычки могут стоять в любом месте запроса: «машина "купил новую"».
    quoted = re.search(r'"([^"]+)"', text)
    if quoted:
        filters["exact"] = True
        text = (text[: quoted.start()] + quoted.group(1) + text[quoted.end():]).strip()

    return {"text": " ".join(text.split()), **filters}


def _tokens(text: str) -> list[str]:
    try:
        lemmas = preprocess_text(str(text or ""))
    except Exception:
        lemmas = str(text or "").lower().split()
    return [lemma for lemma in lemmas if len(lemma) > _MIN_TERM_LEN]


# ---------------------------------------------------------------- кандидаты


def build_candidates(
    chat: dict, parsed: dict, mode: str, include_media_without_caption: bool = False
) -> list[dict]:
    """Сообщения, среди которых ищем.

    В auto участвует текст и медиа с подписью (медиа без подписи иначе
    всплывало бы по имени файла на любой запрос). Если доступны эмбеддинги
    медиа — участвует и медиа без подписи: его сравнивают по содержимому.
    В media — все вложения: без подписи ищутся по имени файла и типу.
    """
    messages = chat.get("messages") or []
    wanted = set(parsed["types"])
    rows: list[dict] = []

    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("type") != "message":
            continue
        author = str(message.get("from") or "")
        date = str(message.get("date") or "")
        if parsed["author"] and parsed["author"] not in author.lower():
            continue
        if parsed["after"] and date[:10] < parsed["after"]:
            continue
        if parsed["before"] and date[:10] > parsed["before"]:
            continue

        kind, path = kind_of(message)
        text = extract_text(message.get("text"))
        if mode == "media" and kind == TEXT_KIND:
            continue
        if wanted and kind not in wanted:
            continue

        if kind == TEXT_KIND:
            if not text.strip():
                continue
        else:
            if mode == "media":
                if kind not in MEDIA_KINDS:
                    continue
            elif not text.strip() and not include_media_without_caption:
                # Имя файла — полноценный поисковый документ. В keywords
                # вложения без подписи участвуют всегда, а в auto только
                # когда запрос действительно совпал с именем: пустой текст
                # не должен всплывать на любом смысловом запросе.
                file_tokens = set(_tokens(os.path.basename(path)))
                query_tokens = set(_tokens(parsed.get("text") or ""))
                if mode != "keywords" and not (file_tokens & query_tokens):
                    continue

        rows.append(
            {
                "messageIndex": index,
                "messageId": message.get("id"),
                "kind": kind,
                "path": path,
                "fileName": os.path.basename(path) if path else "",
                "searchText": " ".join(
                    part for part in (text, os.path.basename(path) if path else "") if part
                ),
                "sourcePath": str(chat.get("sourcePath") or ""),
                "text": text,
                "date": date,
                "author": author,
            }
        )
    return rows


# ---------------------------------------------------------------- лексика


def bm25_scores(query_tokens: list[str], docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """BM25 без библиотек: корпус — сообщения одного чата."""
    count = len(docs_tokens)
    if not count or not query_tokens:
        return [0.0] * count

    doc_freq: Counter = Counter()
    for doc in docs_tokens:
        for token in set(doc):
            doc_freq[token] += 1

    avg_len = sum(len(doc) for doc in docs_tokens) / count or 1.0
    scores: list[float] = []
    for doc in docs_tokens:
        term_freq = Counter(doc)
        doc_len = len(doc) or 1
        score = 0.0
        for token in set(query_tokens):
            freq = term_freq.get(token, 0)
            if not freq:
                continue
            idf = math.log(1 + (count - doc_freq[token] + 0.5) / (doc_freq[token] + 0.5))
            score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * doc_len / avg_len))
        scores.append(score)
    return scores


def _rank(values: list[float], floor: float = 0.0) -> list[int]:
    """Индексы по убыванию score (только выше floor)."""
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    return [i for i in order if values[i] > floor]


# ---------------------------------------------------------------- смысл


def semantic_scores(
    query: str, texts: list[str], encoder=None
) -> list[float] | None:
    """Косинус между запросом и текстами. None — модель недоступна.

    encoder — точка подмены для тестов: `encoder(texts, query) -> list[float]`.
    """
    if not texts:
        return []
    if encoder is None:
        from app.services.model_registry import get_embedding_model

        model = get_embedding_model()
        if model is None:
            return None

        def encoder(batch, question):  # noqa: F811 - локальная реализация
            from sentence_transformers import util

            documents = [
                settings.embedding_document_prompt + text for text in batch
            ]
            doc_vectors = model.encode(
                documents, convert_to_tensor=True, normalize_embeddings=True
            )
            query_vector = model.encode(
                [settings.embedding_query_prompt + question],
                convert_to_tensor=True,
                normalize_embeddings=True,
            )
            return util.cos_sim(query_vector, doc_vectors)[0].tolist()

    # Пустая подпись медиа не имеет текстового смысла. Не кодируем её и не
    # даём семантическому каналу положительный score: такое медиа остаётся
    # только в media/color/keywords ranking.
    active_indexes = [index for index, text in enumerate(texts) if str(text).strip()]
    if not active_indexes:
        return [0.0] * len(texts)
    active_texts = [str(texts[index]) for index in active_indexes]
    try:
        values = list(encoder(active_texts, query))
    except Exception:
        return None
    if len(values) != len(active_texts):
        return None
    aligned = [0.0] * len(texts)
    for index, value in zip(active_indexes, values):
        aligned[index] = float(value)
    return aligned


# ---------------------------------------------------------------- слияние


def rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: складываем 1/(k+rank) по всем ранжированиям."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            fused[index] = fused.get(index, 0.0) + 1.0 / (k + rank + 1)
    return fused


def _normalize(values: dict[int, float]) -> dict[int, float]:
    if not values:
        return {}
    top = max(values.values()) or 1.0
    return {key: value / top for key, value in values.items()}


# ---------------------------------------------------------------- поиск


def search_chat(
    chat: dict,
    query: str,
    mode: str = "auto",
    top_k: int = 20,
    min_score: float = 0.0,
    encoder=None,
    media_root: str | None = None,
    media_scorer=None,
    media_resolver=None,
    *,
    text_encoder=None,
    reranker=None,
) -> dict:
    started = perf_counter()
    mode = mode if mode in MODES else "auto"
    parsed = parse_query(query)
    text_query = parsed["text"]
    if not text_query and not parsed["types"] and not parsed["author"] and mode != "media":
        return {
            "hits": [],
            "total": 0,
            "returned": 0,
            "mode": mode,
            "used": {
                "keywords": False,
                "semantic": False,
                "semanticText": False,
                "media": False,
                "color": False,
                "rerank": False,
            },
            "elapsedMs": 0,
            "error": "Пустой запрос",
        }

    from app.services import runtime
    from app.services.media_colors import query_colors

    media_requested = media_scorer is not None or bool(media_resolver is not None or media_root)
    media_embeddings_on = media_scorer is not None
    color_query = query_colors(text_query)
    color_search_on = bool(
        color_query
        and media_requested
        and settings.media_search_enabled
        and settings.media_color_search_enabled
        and mode in ("auto", "semantic", "media")
    )
    color_only_query = bool(color_search_on and len(_tokens(text_query)) <= len(color_query))
    if media_requested and not media_embeddings_on and settings.media_search_enabled and not color_only_query:
        try:
            from app.services.model_registry import get_embedding_model

            model = get_embedding_model()
            media_embeddings_on = bool(
                model is not None
                and getattr(model, "supports_media", False)
                and runtime.embedding_modalities() != "text"
            )
        except Exception:
            logger.exception("Embedding model load failed before media search")
    media_stats = {"encoded": 0, "failed": 0, "missing": 0, "cached": 0, "timedOut": False, "error": ""}
    color_stats = {"indexed": 0, "failed": 0, "missing": 0}
    media_ranked = False
    color_ranked = False
    color_matches: set[int] = set()

    rows = build_candidates(
        chat, parsed, mode, include_media_without_caption=media_embeddings_on or color_search_on
    )
    if parsed["exact"] and text_query:
        needle = text_query.lower()
        rows = [row for row in rows if needle in str(row["text"]).lower()]

    media_total = sum(1 for row in rows if row["kind"] != TEXT_KIND)
    runtime_info = {
        "keywords": False,
        "semantic": False,
        "semanticText": False,
        "media": False,
        "color": False,
        "rerank": False,
    }
    text_channel_enabled = text_encoder is not None or bool(settings.search_text_enabled)
    rerank_enabled = reranker is not None or bool(settings.search_reranker_enabled)
    text_channel_info = {
        "enabled": text_channel_enabled,
        "model": settings.search_text_model_name,
        "status": "disabled",
        "elapsedMs": 0,
        "error": "",
    }
    rerank_info = {
        "enabled": rerank_enabled,
        "model": settings.search_reranker_model_name,
        "status": "disabled",
        "candidates": 0,
        "scored": 0,
        "elapsedMs": 0,
        "error": "",
    }

    rankings: list[list[int]] = []
    per_source: dict[int, list[str]] = {}
    lexical_values: list[float] = []

    if rows and text_query:
        query_tokens = _tokens(text_query)
        docs_tokens = [_tokens(row.get("searchText") or row["text"]) for row in rows]
        lexical_values = bm25_scores(query_tokens, docs_tokens)
        if mode in ("auto", "keywords") and any(value > 0 for value in lexical_values):
            ranking = _rank(lexical_values, floor=0.0)
            rankings.append(ranking)
            runtime_info["keywords"] = True
            for index in ranking:
                per_source.setdefault(index, []).append("keywords")

    semantic_values: list[float] = []
    if rows and text_query and mode in ("auto", "semantic") and not color_only_query:
        texts = [row["text"] for row in rows]
        if any(text.strip() for text in texts):
            # Длинный чат целиком не кодируем: берём хвост (обычно актуальнее)
            # в пределах того же лимита, что и старый поиск.
            cap = max(1, int(settings.semantic_max_messages))
            start = max(0, len(texts) - cap)
            values = semantic_scores(text_query, texts[start:], encoder=encoder)
            if values is not None:
                semantic_values = [0.0] * start + values
                # Порог 0.15 — фильтр выдачи, а не уверенность (шкала
                # EmbeddingGemma): отсекаем явный шум, ранжирование решает.
                floor = max(0.0, float(min_score or settings.search_semantic_floor))
                ranking = _rank(semantic_values, floor=floor)
                if ranking:
                    rankings.append(ranking)
                    runtime_info["semantic"] = True
                    for index in ranking:
                        per_source.setdefault(index, []).append("semantic")
            # В режиме semantic без модели честно возвращаем пусто.

    # Отдельный text-only канал (Kasya/Giga): ещё одно ранжирование перед RRF.
    # EmbeddingGemma остаётся основной моделью медиа/интересов/риска.
    if (
        text_channel_enabled
        and rows
        and text_query
        and mode in ("auto", "semantic")
        and not color_only_query
    ):
        started_text = perf_counter()
        texts = [row["text"] for row in rows]
        cap = max(1, int(settings.semantic_max_messages))
        start = max(0, len(texts) - cap)
        try:
            active_encoder = text_encoder
            if active_encoder is None:
                from app.services.model_registry import get_search_text_encoder

                active_encoder = get_search_text_encoder()
            if active_encoder is None:
                text_channel_info["status"] = "unavailable"
            else:
                text_channel_info["model"] = str(
                    getattr(active_encoder, "model_name", text_channel_info["model"])
                )
                values = semantic_scores(
                    text_query, texts[start:], encoder=active_encoder
                )
                if values is None:
                    text_channel_info["status"] = "error"
                    text_channel_info["error"] = "text encoder вернул некорректный результат"
                else:
                    ranking = _rank(
                        [0.0] * start + values,
                        floor=max(0.0, float(settings.search_text_floor)),
                    )
                    if ranking:
                        rankings.append(ranking)
                        runtime_info["semanticText"] = True
                        text_channel_info["status"] = "ready"
                        for index in ranking:
                            per_source.setdefault(index, []).append("semantic_text")
                    else:
                        text_channel_info["status"] = "skipped"
        except Exception as exc:
            logger.exception("Secondary text search failed")
            text_channel_info["status"] = "error"
            text_channel_info["error"] = type(exc).__name__
        text_channel_info["elapsedMs"] = int(
            round((perf_counter() - started_text) * 1000)
        )
    elif text_channel_enabled:
        text_channel_info["status"] = "skipped"

    # Цветовой слой: детерминированный профиль палитры фото и кадров видео.
    # Он работает и без embedding-модели, а при явном цвете в запросе не
    # пропускает визуальные файлы, чья палитра не совпала.
    if color_search_on and text_query:
        from app.services import media_colors

        visual_rows = [
            (index, row)
            for index, row in enumerate(rows)
            if row["kind"] in ("photo", "video", "sticker")
        ]
        if visual_rows:
            try:
                scores = media_colors.score_items(
                    media_root,
                    text_query,
                    [
                        {
                            "messageIndex": row["messageIndex"],
                            "kind": row["kind"],
                            "path": row.get("path") or "",
                            "sourcePath": row.get("sourcePath") or "",
                        }
                        for _, row in visual_rows
                    ],
                    resolver=media_resolver,
                    stats=color_stats,
                )
            except Exception:
                logger.exception("Media color search failed")
                scores = {}
            if scores:
                ranked = [
                    visual_rows[position][0]
                    for position in sorted(
                        range(len(visual_rows)),
                        key=lambda position: scores.get(visual_rows[position][1]["messageIndex"], 0.0),
                        reverse=True,
                    )
                    if scores.get(visual_rows[position][1]["messageIndex"], 0.0) > 0
                ]
                if ranked:
                    rankings.append(ranked)
                    color_matches = set(ranked)
                    for index in ranked:
                        per_source.setdefault(index, []).append("color")
                    runtime_info["color"] = True
                    color_ranked = True

    # Третий источник: содержимое фото/видео/аудио той же EmbeddingGemma 2.
    # В semantic режиме он тоже участвует: иначе «покажи фото машины» без
    # текстовых сообщений возвращало бы пустоту.
    if media_embeddings_on and text_query and mode in ("auto", "semantic", "media"):
        media_rows = [(index, row) for index, row in enumerate(rows) if row["kind"] != TEXT_KIND]
        if media_rows:
            values: list[float] | None = None
            if media_scorer is not None:
                try:
                    values = list(media_scorer([row for _, row in media_rows], text_query))
                except Exception:
                    values = None
            else:
                try:
                    from app.services import media_embeddings
                    from app.services.model_registry import get_embedding_model

                    model = get_embedding_model()
                    if model is not None:
                        items = [
                            {
                                "messageIndex": row["messageIndex"],
                                "kind": row["kind"],
                                "path": row.get("path") or "",
                                "sourcePath": row.get("sourcePath") or "",
                            }
                            for _, row in media_rows
                        ]
                        scores = media_embeddings.score_items(
                            model,
                            media_root,
                            text_query,
                            items,
                            resolver=media_resolver,
                            stats=media_stats,
                        )
                        values = [
                            float(scores.get(row["messageIndex"], 0.0))
                            for _, row in media_rows
                        ]
                except Exception:
                    logger.exception("Media embedding search failed")
                    values = None
            if values is not None and len(values) == len(media_rows):
                floor = max(0.0, float(min_score or settings.search_semantic_floor))
                ranked = [
                    media_rows[position][0]
                    for position in _rank(values, floor=floor)
                ]
                if ranked:
                    rankings.append(ranked)
                    for index in ranked:
                        per_source.setdefault(index, []).append("media")
                    runtime_info["media"] = True
                    media_ranked = True

    if not rows:
        fused: dict[int, float] = {}
    elif rankings:
        fused = _normalize(rrf(rankings))
    elif mode == "media" or not text_query:
        # Просмотр без запроса: свежие сверху, score не притворяется сходством.
        ordered = sorted(
            range(len(rows)),
            key=lambda i: str(rows[i].get("date") or ""),
            reverse=True,
        )
        fused = {index: 0.0 for index in ordered}
        per_source = {index: [] for index in ordered}
    else:
        fused = {}

    ordered = sorted(fused.items(), key=lambda item: item[1], reverse=True)
    if color_search_on:
        ordered = [
            item
            for item in ordered
            if rows[item[0]]["kind"] == TEXT_KIND or item[0] in color_matches
        ]
    limit = max(1, min(int(top_k or 20), 100))

    # Horizon переранжирует только text-bearing кандидатов внутри своих же
    # слотов. Неподписанные фото/видео/аудио не получают выдуманный text score.
    rerank_scores: dict[int, float] = {}
    if (
        rerank_enabled
        and ordered
        and text_query
        and mode in ("auto", "semantic", "keywords")
    ):
        started_rerank = perf_counter()
        shortlist_size = min(
            len(ordered), max(limit, int(settings.search_reranker_candidates))
        )
        shortlist = ordered[:shortlist_size]
        text_positions = [
            position
            for position, (index, _score) in enumerate(shortlist)
            if str(rows[index].get("text") or "").strip()
        ]
        rerank_info["candidates"] = len(text_positions)
        try:
            active_reranker = reranker
            if active_reranker is None:
                from app.services.model_registry import get_search_reranker

                active_reranker = get_search_reranker()
            if active_reranker is None:
                rerank_info["status"] = "unavailable"
            elif not text_positions:
                rerank_info["status"] = "skipped"
            else:
                rerank_info["model"] = str(
                    getattr(active_reranker, "model_name", rerank_info["model"])
                )
                documents = [
                    str(rows[shortlist[position][0]]["text"])
                    for position in text_positions
                ]
                values = list(active_reranker(text_query, documents))
                if len(values) != len(documents):
                    raise ValueError("reranker score count mismatch")
                ranked_positions = sorted(
                    range(len(text_positions)),
                    key=lambda position: (-float(values[position]), text_positions[position]),
                )
                reordered = list(shortlist)
                for target, source in zip(text_positions, ranked_positions):
                    original_position = text_positions[source]
                    index, rrf_score = shortlist[original_position]
                    reordered[target] = (index, rrf_score)
                    rerank_scores[index] = float(values[source])
                ordered = reordered + ordered[shortlist_size:]
                runtime_info["rerank"] = True
                rerank_info["status"] = "ready"
                rerank_info["scored"] = len(documents)
        except Exception as exc:
            logger.exception("Search reranker failed; keeping RRF order")
            rerank_info["status"] = "error"
            rerank_info["error"] = type(exc).__name__
        finally:
            if (
                reranker is None
                and settings.search_reranker_release_after_use
            ):
                try:
                    from app.services.model_registry import release_role

                    release_role("search_reranker")
                except Exception:
                    logger.exception("Search reranker release failed")
            rerank_info["elapsedMs"] = int(
                round((perf_counter() - started_rerank) * 1000)
            )
    elif rerank_enabled:
        rerank_info["status"] = "skipped"

    hits: list[dict] = []
    for index, score in ordered:
        row = rows[index]
        hits.append(
            {
                "kind": row["kind"],
                "message": row["text"] or row.get("path") or "",
                "messageIndex": int(row["messageIndex"]),
                "messageId": row.get("messageId"),
                "date": row["date"],
                "author": row["author"],
                "score": round(float(score), 4),
                "rerankScore": rerank_scores.get(index),
                "sources": per_source.get(index, []),
                "mediaPath": row.get("path") or None,
            }
        )
        if len(hits) >= limit:
            break

    media_rows = [row for row in rows if row["kind"] != TEXT_KIND]
    indexed = int(media_stats.get("encoded", 0)) + int(media_stats.get("cached", 0))
    failed = int(media_stats.get("failed", 0))
    missing = int(media_stats.get("missing", 0))
    media_error = str(media_stats.get("error") or "")
    color_indexed = int(color_stats.get("indexed", 0))
    color_failed = int(color_stats.get("failed", 0))
    color_missing = int(color_stats.get("missing", 0))
    if media_ranked or color_ranked or indexed or color_indexed:
        media_status = "partial" if failed or missing or color_failed or color_missing else "ready"
    elif color_search_on and color_failed:
        media_status = "error"
    elif failed:
        media_status = "error"
    elif media_requested and not settings.media_search_enabled:
        media_status = "disabled"
    else:
        media_status = "unavailable"
    return {
        "hits": hits,
        "total": len(rows),
        "returned": len(hits),
        "mode": mode,
        "used": runtime_info,
        "semanticText": text_channel_info,
        "rerank": rerank_info,
        "media": {
            "total": len(media_rows),
            "withCaption": sum(1 for row in media_rows if str(row["text"]).strip()),
            "kinds": sorted({row["kind"] for row in media_rows}),
            "available": bool(media_embeddings_on or color_ranked),
            "embeddings": bool(media_ranked),
            "colors": bool(color_ranked),
            "status": media_status,
            "indexed": indexed,
            "cached": int(media_stats.get("cached", 0)),
            "failed": failed,
            "missing": missing,
            "colorIndexed": color_indexed,
            "colorFailed": color_failed,
            "colorMissing": color_missing,
        },
        "elapsedMs": int(round((perf_counter() - started) * 1000)),
        "error": media_error,
    }
