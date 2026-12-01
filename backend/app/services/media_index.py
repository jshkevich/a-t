"""Временные медиа-сессии для поиска по содержимому.

Браузер отправляет только выбранные фото/видео/аудио. Клиентские пути никогда
не становятся путями на сервере: файл получает случайное имя, а JSON-путь и
`sourcePath` остаются ключом сопоставления. Сессии живут в памяти и временной
папке, ограничены по числу/объёму и автоматически удаляются по TTL.
"""

from __future__ import annotations

import secrets
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from app.config import settings


class MediaIndexError(ValueError):
    pass


@dataclass
class MediaIndexSession:
    id: str
    directory: Path
    created_at: float = field(default_factory=time.monotonic)
    last_used_at: float = field(default_factory=time.monotonic)
    total_bytes: int = 0
    files: dict[tuple[str, str], Path] = field(default_factory=dict)
    finalized: bool = False


_LOCK = threading.RLock()
_SESSIONS: dict[str, MediaIndexSession] = {}


def normalize_media_path(value: str) -> str:
    text = str(value or "").replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    if not text or "\x00" in text or text.startswith("/") or "://" in text:
        raise MediaIndexError("Некорректный путь медиа")
    if any(part == ".." for part in text.split("/")):
        raise MediaIndexError("Некорректный путь медиа")
    return text


def media_key(source_path: str, relative_path: str) -> tuple[str, str]:
    return normalize_media_path(source_path), normalize_media_path(relative_path)


def _ttl() -> float:
    return max(60, int(settings.media_index_ttl))


def _remove(session: MediaIndexSession) -> None:
    shutil.rmtree(session.directory, ignore_errors=True)
    _SESSIONS.pop(session.id, None)


def cleanup_expired() -> None:
    with _LOCK:
        now = time.monotonic()
        for session in list(_SESSIONS.values()):
            if now - session.last_used_at > _ttl():
                _remove(session)


def create_session() -> MediaIndexSession:
    cleanup_expired()
    with _LOCK:
        maximum = max(1, int(settings.media_index_max_sessions))
        while len(_SESSIONS) >= maximum:
            oldest = min(_SESSIONS.values(), key=lambda item: item.last_used_at)
            _remove(oldest)
        session_id = secrets.token_urlsafe(18)
        directory = Path(tempfile.mkdtemp(prefix=f"a-t-media-{session_id[:8]}-"))
        session = MediaIndexSession(id=session_id, directory=directory)
        _SESSIONS[session_id] = session
        return session


def get_session(session_id: str) -> MediaIndexSession | None:
    cleanup_expired()
    with _LOCK:
        session = _SESSIONS.get(str(session_id or ""))
        if session is None:
            return None
        if time.monotonic() - session.last_used_at > _ttl():
            _remove(session)
            return None
        session.last_used_at = time.monotonic()
        return session


def delete_session(session_id: str) -> bool:
    with _LOCK:
        session = _SESSIONS.pop(str(session_id or ""), None)
        if session is None:
            return False
        shutil.rmtree(session.directory, ignore_errors=True)
        return True


def abort_session(session_id: str) -> None:
    delete_session(session_id)


def add_bytes(
    session: MediaIndexSession,
    *,
    source_path: str,
    relative_path: str,
    data: bytes,
) -> None:
    key = media_key(source_path, relative_path)
    with _LOCK:
        current = _SESSIONS.get(session.id)
        if current is not session or current.finalized:
            raise MediaIndexError("Медиа-сессия уже закрыта")
        if key in current.files:
            raise MediaIndexError("Дубликат медиа в манифесте")
        limit = max(1, int(settings.media_max_file_mb)) * 1024 * 1024
        total_limit = max(1, int(settings.media_max_total_mb)) * 1024 * 1024
        if not data or len(data) > limit:
            raise MediaIndexError("Медиафайл пуст или превышает лимит размера")
        if current.total_bytes + len(data) > total_limit:
            raise MediaIndexError("Превышен общий лимит медиа-сессии")
        target = current.directory / f"{uuid.uuid4().hex}.bin"
        target.write_bytes(data)
        current.files[key] = target
        current.total_bytes += len(data)


async def add_upload(session: MediaIndexSession, upload, *, source_path: str, relative_path: str) -> int:
    """Потоково принять UploadFile, не удерживая файл целиком в памяти."""
    key = media_key(source_path, relative_path)
    limit = max(1, int(settings.media_max_file_mb)) * 1024 * 1024
    total_limit = max(1, int(settings.media_max_total_mb)) * 1024 * 1024
    with _LOCK:
        current = _SESSIONS.get(session.id)
        if current is not session or current.finalized:
            raise MediaIndexError("Медиа-сессия уже закрыта")
        if key in current.files:
            raise MediaIndexError("Дубликат медиа в манифесте")
        target = current.directory / f"{uuid.uuid4().hex}.bin"
    size = 0
    try:
        with target.open("wb") as output:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise MediaIndexError("Медиафайл превышает лимит размера")
                with _LOCK:
                    if session.total_bytes + size > total_limit:
                        raise MediaIndexError("Превышен общий лимит медиа-сессии")
                output.write(chunk)
        if size <= 0:
            raise MediaIndexError("Медиафайл пуст")
        with _LOCK:
            if session.total_bytes + size > total_limit:
                raise MediaIndexError("Превышен общий лимит медиа-сессии")
            session.files[key] = target
            session.total_bytes += size
        return size
    except Exception:
        target.unlink(missing_ok=True)
        raise


def finalize_session(session: MediaIndexSession) -> dict:
    with _LOCK:
        if _SESSIONS.get(session.id) is not session:
            raise MediaIndexError("Медиа-сессия не найдена")
        session.finalized = True
        session.last_used_at = time.monotonic()
        return session_status(session)


def session_status(session: MediaIndexSession) -> dict:
    return {
        "mediaSessionId": session.id,
        "files": len(session.files),
        "bytes": session.total_bytes,
        "expiresInSeconds": max(0, int(_ttl() - (time.monotonic() - session.last_used_at))),
    }


def resolve_path(session_id: str, source_path: str, relative_path: str) -> str | None:
    session = get_session(session_id)
    if session is None or not session.finalized:
        return None
    try:
        key = media_key(source_path, relative_path)
    except MediaIndexError:
        return None
    path = session.files.get(key)
    return str(path) if path is not None and path.is_file() else None


def reset_sessions() -> None:
    with _LOCK:
        for session in list(_SESSIONS.values()):
            _remove(session)
