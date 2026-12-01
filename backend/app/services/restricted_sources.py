"""Республиканский список экстремистских материалов: локальная копия и сверка.

Список ведёт Министерство информации Республики Беларусь и публикует на
`mininform.gov.by/ru/extrim-material-ru` (решения судов, дата вступления в
силу). Копию собирает `tools/update_restricted_sources.py`: сайт отдаёт
таблицу постранично, в записях уже есть идентификаторы — адреса сайтов,
телеграм-каналы, аккаунты соцсетей.

Почему копия не лежит в репозитории: в записях есть имена и аккаунты
частных лиц. По правилам проекта персональные данные в git и в архив не
попадают. Путь задаётся `RESTRICTED_SOURCES_PATH`; в Docker это отдельный
том, поэтому обновление списка не требует пересборки образа.

Сверка — факт, а не вердикт: совпадение означает «ссылка ведёт на материал,
внесённый в список», и не доказывает участие автора в чём-либо. Поэтому
`link_profile` показывает это отдельной строкой, а не категорией риска.

Формат файла (схема 1):

    {
      "schema": 1,
      "source": "Республиканский список экстремистских материалов",
      "sourceUrl": "https://mininform.gov.by/ru/extrim-material-ru",
      "retrievedAt": "2026-11-16",
      "pages": 50,
      "records": 500,
      "items": [
        {"match": "domain", "host": "example.by", "pathKey": "",
         "label": "...", "listedAt": "2026-11-11", "record": "..."},
        {"match": "path", "host": "t.me", "pathKey": "example_channel",
         "label": "...", "listedAt": "2026-11-06", "record": "..."}
      ]
    }

`match=domain` — запрещён ресурс целиком, совпадает любой путь и поддомен.
`match=path` — запрещён конкретный аккаунт/канал/страница: `t.me/x`
совпадает с `t.me/x/123`, но не с `t.me/xyz`.
"""

from __future__ import annotations

import hashlib
import json
import os

from pathlib import Path

from app.services.url_tools import match_path, normalize_host, split_url

LIST_SOURCE = "Республиканский список экстремистских материалов"
LIST_SOURCE_URL = "https://mininform.gov.by/ru/extrim-material-ru"

_DEFAULT_PATH = Path(__file__).resolve().parents[1] / "data" / "restricted_sources.json"

# Один кэш на процесс. Пересобирается, когда меняется файл (mtime/размер):
# список обновляют без перезапуска контейнера.
_CACHE: dict = {
    "signature": object(),
    "status": {},
    "domains": {},
    "paths": {},
}


def list_path() -> Path:
    raw = os.getenv("RESTRICTED_SOURCES_PATH", "").strip()
    return Path(raw) if raw else _DEFAULT_PATH


def _signature(path: Path):
    try:
        stat = path.stat()
    except OSError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def reset_cache() -> None:
    """Сбросить кэш (тесты и обновление файла без перезапуска)."""
    _CACHE["signature"] = object()
    _CACHE["status"] = {}
    _CACHE["domains"] = {}
    _CACHE["paths"] = {}


def content_signature() -> dict:
    """Необратимая сигнатура файла для profile/LLM cache.

    В кэш-ключ не попадают ни записи списка, ни путь с персональными
    данными: только SHA-256 содержимого и признак доступности. Обновление
    тома поэтому инвалидирует старые факты о ссылках без их раскрытия.
    """
    path = list_path()
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return {"available": False, "error": exc.__class__.__name__}
    return {
        "available": True,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size": len(raw),
    }


def _empty_status(path: Path, error: str) -> dict:
    return {
        "available": False,
        "source": LIST_SOURCE,
        "sourceUrl": LIST_SOURCE_URL,
        "retrievedAt": "",
        "records": 0,
        "entries": 0,
        "path": str(path),
        "error": error,
    }


def _build(path: Path) -> None:
    domains: dict[str, dict] = {}
    paths: dict[str, list[dict]] = {}
    status = _empty_status(path, "")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        status["error"] = "Файл списка не найден."
        _CACHE.update(status=status, domains={}, paths={})
        return
    except (OSError, ValueError) as exc:
        status["error"] = f"Список не прочитан: {exc.__class__.__name__}."
        _CACHE.update(status=status, domains={}, paths={})
        return

    if not isinstance(data, dict):
        status["error"] = "Список не является объектом JSON."
        _CACHE.update(status=status, domains={}, paths={})
        return

    items = data.get("items")
    if not isinstance(items, list):
        status["error"] = "В списке нет массива items."
        _CACHE.update(status=status, domains={}, paths={})
        return

    entries = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        host = normalize_host(item.get("host") or "")
        if not host:
            continue
        key = match_path(host, item.get("pathKey") or item.get("path") or "")
        entry = {
            "host": host,
            "pathKey": key,
            "label": str(item.get("label") or "").strip()[:200],
            "listedAt": str(item.get("listedAt") or "").strip()[:20],
            "record": str(item.get("record") or "").strip()[:300],
            "match": "path" if key else "domain",
        }
        if key:
            paths.setdefault(host, []).append(entry)
        else:
            domains[host] = entry
        entries += 1

    status.update(
        {
            "available": entries > 0,
            "source": str(data.get("source") or LIST_SOURCE),
            "sourceUrl": str(data.get("sourceUrl") or LIST_SOURCE_URL),
            "retrievedAt": str(data.get("retrievedAt") or ""),
            "records": int(data.get("records") or entries),
            "entries": entries,
            "error": "" if entries else "Список пуст.",
        }
    )
    _CACHE.update(status=status, domains=domains, paths=paths)


def _ensure_loaded() -> None:
    path = list_path()
    signature = _signature(path)
    if signature == _CACHE["signature"]:
        return
    _build(path)
    _CACHE["signature"] = signature


def status() -> dict:
    """Сведения о копии списка: дата, число записей, доступность."""
    _ensure_loaded()
    return dict(_CACHE["status"])


def _parent_hosts(host: str):
    candidate = host
    while candidate:
        yield candidate
        index = candidate.find(".")
        if index < 0:
            return
        candidate = candidate[index + 1 :]


def match_url(url: str) -> dict | None:
    """Запись списка для ссылки или None.

    Сначала проверяется сам хост и его родительские домены (запись
    `example.by` покрывает `m.example.by`), затем конкретные пути.
    """
    _ensure_loaded()
    if not _CACHE["domains"] and not _CACHE["paths"]:
        return None

    host, path, _scheme = split_url(url)
    if not host:
        return None

    for candidate in _parent_hosts(host):
        entry = _CACHE["domains"].get(candidate)
        if entry is not None:
            return dict(entry)

    key = match_path(host, path)
    for entry in _CACHE["paths"].get(host, ()):
        prefix = entry["pathKey"]
        if key == prefix or key.startswith(prefix + "/"):
            return dict(entry)
    return None


__all__ = [
    "LIST_SOURCE",
    "LIST_SOURCE_URL",
    "content_signature",
    "list_path",
    "match_url",
    "reset_cache",
    "status",
]
