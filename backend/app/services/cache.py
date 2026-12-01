"""Кэши анализа и семантического поиска (P1): вынесены из analysis.py."""

from __future__ import annotations

import hashlib
import json
import time

from collections import OrderedDict
from datetime import datetime, timezone
from threading import Lock

from app.config import settings
from app.services import runtime

_cache: OrderedDict = OrderedDict()
_cache_lock = Lock()
# Когда считался профиль: ключ → unix-время. Нужно, чтобы UI мог показать
# «найден сохранённый результат от …» и предложить пересчитать.
_cache_times: OrderedDict = OrderedDict()
_semantic_embeddings_cache: OrderedDict = OrderedDict()
_semantic_cache_lock = Lock()


def _make_cache_key(username: str, messages: list[str], datetimes: list | None = None,
                    dates: list | None = None, extra: list | None = None) -> str:
    payload = {
        "username": username,
        "messages": messages,
        "datetimes": datetimes or [],
        "dates": dates or [],
    }
    if extra:
        # Флаги форвардов влияют на риск-вердикт — без них кэш вернул бы
        # профиль, посчитанный по другой разметке сообщений.
        payload["extra"] = extra
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def _cache_get(key: str):
    with _cache_lock:
        if key not in _cache:
            return None
        value = _cache.pop(key)
        _cache[key] = value
        return value


def _cache_set(key: str, value) -> None:
    with _cache_lock:
        _cache[key] = value
        _cache_times[key] = time.time()
        _cache_times.move_to_end(key)
        if len(_cache) > settings.analysis_cache_size:
            oldest, _ = _cache.popitem(last=False)
            _cache_times.pop(oldest, None)


def _cache_info(key: str) -> dict | None:
    """Когда считался профиль: ISO-время, возраст в секундах.

    None — в кэше нет записи. Кэш живёт в памяти процесса, поэтому после
    перезапуска контейнера статус честно покажет «нет сохранённого».
    """
    with _cache_lock:
        if key not in _cache:
            return None
        saved_at = _cache_times.get(key)
        if saved_at is None:
            return None
        created = datetime.fromtimestamp(saved_at, tz=timezone.utc)
        return {
            "createdAt": created.isoformat(),
            "ageSeconds": max(0, int(time.time() - saved_at)),
        }


def _cache_clear() -> None:
    """Очистить кэш профилей (тесты и ручная инвалидация)."""
    with _cache_lock:
        _cache.clear()
        _cache_times.clear()


def _make_messages_key(messages: list[str]) -> str:
    payload = {
        "embeddingModel": getattr(settings, "embedding_model_name", ""),
        "embeddingRevision": getattr(settings, "embedding_model_revision", ""),
        "embeddingMaxSeqLength": getattr(settings, "embedding_max_seq_length", 512),
        # Промпты входят в вектор: со сменой префикса кэш недействителен.
        "embeddingDocumentPrompt": getattr(settings, "embedding_document_prompt", ""),
        "compute": runtime.fingerprint(),
        "messages": messages,
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def _semantic_cache_get(key: str):
    with _semantic_cache_lock:
        if key not in _semantic_embeddings_cache:
            return None
        value = _semantic_embeddings_cache.pop(key)
        _semantic_embeddings_cache[key] = value
        return value


def _semantic_cache_set(key: str, value) -> None:
    with _semantic_cache_lock:
        _semantic_embeddings_cache[key] = value
        if len(_semantic_embeddings_cache) > settings.semantic_cache_size:
            _semantic_embeddings_cache.popitem(last=False)
