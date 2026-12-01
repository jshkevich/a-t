"""Медиа-векторы EmbeddingGemma 2 и безопасное сопоставление файлов.

Файлы браузера разрешаются через opaque `mediaSessionId`; серверный
`EXPORT_MEDIA_DIR` проверяется на traversal/symlink escape. Один повреждённый
файл не отменяет весь поиск, а кэш ограничен и включает compute/decoder-signature.
"""

from __future__ import annotations

import logging
import os
import time
from collections import OrderedDict
from pathlib import Path

from app.config import settings
from app.services.media_index import MediaIndexError, normalize_media_path

logger = logging.getLogger(__name__)

_CACHE: OrderedDict[tuple, list[float]] = OrderedDict()
_CACHE_LIMIT = max(1, int(getattr(settings, "media_cache_size", 2048)))
_ENCODING_VERSION = "embeddinggemma2-media/v1"

_PLACEHOLDER = {
    "photo": ("<|image|>", "image"),
    "video": ("<|video|>", "video"),
    "voice": ("<|audio|>", "audio"),
    "audio": ("<|audio|>", "audio"),
}


def _safe_server_path(media_root: str, source_path: str, relative: str) -> str | None:
    try:
        root = Path(media_root).expanduser().resolve()
        wanted = normalize_media_path(relative)
        source = normalize_media_path(source_path) if source_path else ""
    except (MediaIndexError, OSError):
        return None
    if not root.is_dir():
        return None
    candidates = [root / wanted]
    if source:
        candidates.append(root / Path(source).parent / wanted)
    found: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)
        except (OSError, ValueError):
            continue
        if resolved.is_file():
            found.add(resolved)
    if len(found) == 1:
        return str(next(iter(found)))
    if len(found) > 1:
        return None
    # Старые экспорты без sourcePath: допускаем только однозначный суффикс.
    matches = {
        path.resolve()
        for path in root.glob(f"*/{wanted}")
        if path.is_file()
    }
    safe: set[Path] = set()
    for path in matches:
        try:
            path.relative_to(root)
        except ValueError:
            continue
        safe.add(path)
    return str(next(iter(safe))) if len(safe) == 1 else None


def media_input(
    item: dict,
    media_root: str | None,
    resolver=None,
) -> dict | None:
    """Вход для модели по одному вложению (или None, если файла нет)."""
    relative = str(item.get("path") or "")
    if not relative:
        return None
    kind = str(item.get("kind") or "")
    if kind not in _PLACEHOLDER and kind != "sticker":
        return None
    source_path = str(item.get("sourcePath") or "")
    if resolver is not None:
        path = resolver(source_path, relative)
    elif media_root:
        path = _safe_server_path(str(media_root), source_path, relative)
    else:
        path = None
    if not path:
        return None
    payload_kind = "photo" if kind == "sticker" else kind
    return {"kind": payload_kind, "path": path}


def _cache_key(path: str, model_name: str, signature: str = "", media_device: str = "") -> tuple:
    from app.services import runtime

    try:
        stat = os.stat(path)
        mtime, size = stat.st_mtime_ns, stat.st_size
    except OSError:
        mtime, size = 0, 0
    return (
        path,
        mtime,
        size,
        model_name,
        signature,
        media_device,
        runtime.fingerprint(),
        runtime.embedding_modalities(),
        _ENCODING_VERSION,
    )


def _cache_put(key: tuple, vector: list[float]) -> None:
    _CACHE[key] = vector
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_LIMIT:
        _CACHE.popitem(last=False)


def _vector_values(vector) -> list[float]:
    return vector.tolist() if hasattr(vector, "tolist") else list(vector)


def encode_items(
    model,
    media_root: str | None,
    items: list[dict],
    *,
    resolver=None,
    stats: dict | None = None,
) -> dict[int, list[float]]:
    """Векторы медиа: {messageIndex: вектор}. Ошибки файлов — по отдельности.

    Общий дедлайн не даёт поиску крутиться бесконечно. Кэшированные файлы
    проверяются даже после дедлайна: они уже посчитаны и отвечают мгновенно.
    """
    limit = max(1, int(settings.media_max_items))
    selected = items[:limit]
    timeout = max(1.0, float(settings.media_search_timeout))
    deadline = time.monotonic() + timeout
    model_name = str(getattr(settings, "embedding_model_name", ""))
    signature = str(getattr(model, "media_encoding_signature", ""))
    vectors: dict[int, list[float]] = {}
    counters = stats if stats is not None else {}
    counters.update({
        "encoded": 0,
        "failed": 0,
        "missing": 0,
        "cached": 0,
        "timedOut": False,
        "error": "",
    })

    for item in selected:
        payload = media_input(item, media_root, resolver=resolver)
        if payload is None:
            counters["missing"] += 1
            continue
        modality = "vision" if payload["kind"] in ("photo", "video") else "audio"
        media_devices = getattr(model, "media_devices", {}) or {}
        # Подпись процессора и фактическое устройство могут появиться/измениться
        # только во время первого encode_media(), поэтому перечитываем их для
        # каждого файла (включая безопасный откат GPU → CPU).
        signature = str(getattr(model, "media_encoding_signature", signature))
        media_device = str(media_devices.get(modality, ""))
        key = _cache_key(str(payload["path"]), model_name, signature, media_device)
        cached = _CACHE.get(key)
        if cached is not None:
            _CACHE.move_to_end(key)
            vectors[int(item["messageIndex"])] = cached
            counters["cached"] += 1
            continue
        if time.monotonic() >= deadline:
            counters["timedOut"] = True
            break
        try:
            encode_media = getattr(model, "encode_media", None)
            if callable(encode_media):
                encoded = encode_media([payload], normalize_embeddings=True)
            else:
                # Совместимость с мульимодальным SentenceTransformer/FakeModel.
                encoded = model.encode([payload], normalize_embeddings=True)
            vector = _vector_values(encoded[0])
            if not vector:
                raise ValueError("Пустой медиа-вектор")
            # Первый вызов загрузил processor config и обновил подпись. Если
            # сохранить вектор под старым (пустым) ключом, следующий запрос
            # гарантированно промахнётся мимо кэша и пересчитает весь файл.
            signature = str(getattr(model, "media_encoding_signature", signature))
            media_device = str((getattr(model, "media_devices", {}) or {}).get(modality, ""))
            key = _cache_key(str(payload["path"]), model_name, signature, media_device)
            _cache_put(key, vector)
            vectors[int(item["messageIndex"])] = vector
            counters["encoded"] += 1
        except Exception:
            counters["failed"] += 1
            logger.warning(
                "Не удалось закодировать медиа %s (%s)",
                str(item.get("path") or "")[:160],
                str(item.get("kind") or ""),
                exc_info=True,
            )

    processed = counters["encoded"] + counters["cached"] + counters["failed"] + counters["missing"]
    if counters["timedOut"]:
        counters["error"] = (
            f"Медиапоиск остановлен: превышен лимит {int(timeout)} с. "
            f"Обработано {processed} из {len(selected)} файлов."
        )
    elif counters["failed"] or counters["missing"]:
        parts = []
        if counters["failed"]:
            parts.append(f"не удалось обработать {counters['failed']}")
        if counters["missing"]:
            parts.append(f"не найдено {counters['missing']}")
        counters["error"] = "Медиа: " + ", ".join(parts) + ". Проверьте файлы или повторите поиск."
    return vectors


def encode_query(model, query: str) -> list[float] | None:
    try:
        vector = model.encode(
            [settings.embedding_query_prompt + query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _vector_values(vector[0])
    except Exception:
        logger.exception("Не удалось закодировать текстовый запрос для медиа")
        return None


def cosine(a: list[float], b: list[float]) -> float:
    """Косинус без numpy: векторы уже нормализованы, но масштаб не гарантируем."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = norm_a = norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return dot / ((norm_a**0.5) * (norm_b**0.5))


def score_items(
    model,
    media_root: str | None,
    query: str,
    items: list[dict],
    *,
    resolver=None,
    stats: dict | None = None,
) -> dict[int, float]:
    """{messageIndex: косинус} для медиа, которые удалось закодировать."""
    vectors = encode_items(model, media_root, items, resolver=resolver, stats=stats)
    if not vectors:
        return {}
    query_vector = encode_query(model, query)
    if query_vector is None:
        return {}
    return {index: cosine(query_vector, vector) for index, vector in vectors.items()}


def reset_cache() -> None:
    _CACHE.clear()
