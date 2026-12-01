"""Разбор ссылок на хост и путь: одна нормализация для всех проверок.

Зачем отдельный модуль: одну и ту же ссылку видят два независимых места —
`services/link_profile.py` (что за ресурс и о чём он) и
`services/restricted_sources.py` (есть ли она в Республиканском списке).
Если нормализовать по-разному, совпадение теряется: в самом официальном
списке встречается `youtube.сom` с кириллической «с», а в переписке —
обычный `youtube.com`. Поэтому хост приводится к нижнему регистру, теряет
`www.`, порт и гомоглифы, а путь — хвостовой слэш и query-строку.

Нормализация — только приведение формы. Она не решает, является ли ссылка
запрещённой: это делает `restricted_sources.py` по загруженной копии списка.
"""

from __future__ import annotations

import re

from urllib.parse import unquote, urlsplit

# Кириллические (и пара греческих) буквы, которые в списках и в тексте
# встречаются вместо латинских. Без этого `youtube.сom` и `youtube.com` —
# разные хосты, и запись списка не находится.
_HOMOGLYPHS = {
    "а": "a",
    "в": "b",
    "е": "e",
    "к": "k",
    "м": "m",
    "н": "h",
    "о": "o",
    "р": "p",
    "с": "c",
    "т": "t",
    "у": "y",
    "х": "x",
    "і": "i",
    "ј": "j",
    "ѕ": "s",
    "ԁ": "d",
    "ɡ": "g",
}

_HOMOGLYPH_TABLE = str.maketrans(_HOMOGLYPHS)

# Один сервис — разные домены. Без приведения запись списка на threads.com
# не совпадёт со ссылкой threads.net, хотя это один и тот же аккаунт.
_HOST_ALIASES = {
    "threads.net": "threads.com",
    "twitter.com": "x.com",
    "telegram.me": "t.me",
    "telegram.dog": "t.me",
}


def fold_homoglyphs(value: str) -> str:
    """Схлопнуть буквы-двойники в латиницу (только для хостов и @ников)."""
    return str(value or "").translate(_HOMOGLYPH_TABLE)


def normalize_host(host: str) -> str:
    """Хост для сравнения: без порта, `www.`, точки на конце и гомоглифов."""
    value = str(host or "").strip().lower().strip(".")
    if not value:
        return ""
    # user:pass@host — берём только хост.
    if "@" in value:
        value = value.rsplit("@", 1)[1]
    # Порт и хвостовая точка.
    value = value.split(":", 1)[0].strip(".")
    if value.startswith("www."):
        value = value[4:]
    value = fold_homoglyphs(value)
    if not value:
        return ""
    try:
        value = value.encode("idna").decode("ascii")
    except (UnicodeError, ValueError):
        # Битая IDNA-метка — оставляем как есть: лучше не совпасть, чем
        # упасть на одной ссылке.
        pass
    return _HOST_ALIASES.get(value, value)


def normalize_path(path: str) -> str:
    """Путь без query, якоря, повторных и хвостовых слэшей."""
    value = unquote(str(path or "")).strip()
    if not value:
        return ""
    value = value.split("?", 1)[0].split("#", 1)[0]
    value = re.sub(r"/{2,}", "/", value).strip("/")
    return value


def split_url_parts(url: str) -> tuple[str, str, str, str]:
    """(host, path, query, scheme) из ссылки или голого домена."""
    raw = str(url or "").strip()
    if not raw:
        return "", "", "", ""
    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        parts = urlsplit(candidate)
    except ValueError:
        return "", "", "", ""
    return (
        normalize_host(parts.netloc),
        normalize_path(parts.path),
        str(parts.query or ""),
        (parts.scheme or "").lower(),
    )


def split_url(url: str) -> tuple[str, str, str]:
    """(host, path, scheme) — без query: для сверки со списком он не нужен."""
    host, path, _query, scheme = split_url_parts(url)
    return host, path, scheme


def match_path(host: str, path: str) -> str:
    """Ключ пути для сверки со списком: полный путь, без слэшей.

    `@ник` и имя телеграм-канала схлопываются в латиницу: в официальном
    списке встречается `@сernyerusy` (кириллическая «с»), а человек
    присылает `@cernyerusy`.
    """
    segments = [part for part in normalize_path(path).split("/") if part]
    if not segments:
        return ""
    if segments[0].startswith("@") or host in {"t.me", "telegram.me", "telegram.dog"}:
        segments[0] = fold_homoglyphs(segments[0])
    return "/".join(segments)


_TECH_SEGMENTS = frozenset(
    {
        "watch", "video", "videos", "p", "reel", "reels", "stories", "story",
        "wall", "id", "club", "public", "catalog", "feed", "explore",
        "search", "settings", "login", "share", "post", "posts", "status",
        "photos", "photo", "about", "profile", "tv", "playlist", "album",
        "audio", "track", "hashtag", "index", "main", "home", "user", "users",
    }
)


def _is_account_segment(segment: str) -> bool:
    if len(segment) < 3 or segment.isdigit() or segment in _TECH_SEGMENTS:
        return False
    return bool(re.fullmatch(r"[a-z0-9_.]+", segment))


def resource_scope(host: str, path: str, account_host: bool = False) -> tuple[str, str]:
    """(ключ группировки, отображаемый путь) для ресурса ссылки.

    Аккаунт выделяется только там, где путь и есть аккаунт: `t.me/канал`,
    `*/@ник` и профили соцсетей (`vk.com/ivan`). Иначе
    `youtube.com/watch?v=…` превратился бы в ресурс «youtube.com/watch», а
    все видео — в один «канал watch».
    """
    segments = [part for part in normalize_path(path).split("/") if part]
    if not segments:
        return host, ""
    if host in {"t.me", "telegram.me", "telegram.dog"}:
        name = fold_homoglyphs(segments[0])
        return f"{host}/{name}", name
    if segments[0].startswith("@"):
        name = fold_homoglyphs(segments[0])
        return f"{host}/{name}", name
    if account_host and _is_account_segment(segments[0]):
        name = fold_homoglyphs(segments[0])
        return f"{host}/{name}", name
    return host, ""


def display_url(host: str, path: str, query: str = "") -> str:
    """Ссылка для показа: всегда со схемой, без хвостового слэша."""
    if not host:
        return ""
    clean = normalize_path(path)
    base = f"https://{host}/{clean}".rstrip("/")
    return f"{base}?{query}" if query else base


__all__ = [
    "display_url",
    "fold_homoglyphs",
    "match_path",
    "normalize_host",
    "normalize_path",
    "resource_scope",
    "split_url",
    "split_url_parts",
]
