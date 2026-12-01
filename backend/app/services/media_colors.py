"""Поиск фото и видео по доминирующим цветам.

Слой не использует embedding-модель: PIL квантует небольшой кадр, а RGB
палитра сопоставляется с названиями цветов из запроса. Для видео берутся
несколько равномерных кадров. Результат входит в тот же RRF, что и лексика,
смысл и медиа-векторы; отдельного поля поиска нет.
"""

from __future__ import annotations

import logging
import os
from collections import OrderedDict

from app.config import settings
from app.nlp.preprocess import preprocess_text
from app.services import media_embeddings, media_decode

logger = logging.getLogger(__name__)

_VERSION = "media-colors/v1"
_CACHE: OrderedDict[tuple, tuple[tuple[str, float], ...]] = OrderedDict()
_CACHE_LIMIT = max(64, int(settings.media_cache_size))

# Референсные цвета в RGB. Взвешенное расстояние чуть сильнее наказывает
# ошибку в зелёной компоненте: именно её ошибка делает жёлтый «коричневым».
_REFERENCES = {
    "red": (220, 20, 60),
    "orange": (255, 140, 0),
    "yellow": (255, 215, 0),
    "green": (34, 139, 34),
    "cyan": (0, 206, 209),
    "blue": (30, 80, 220),
    "purple": (128, 0, 255),
    "pink": (255, 105, 180),
    "brown": (139, 69, 19),
    "beige": (245, 245, 220),
    "gray": (128, 128, 128),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "gold": (212, 175, 55),
    "silver": (192, 192, 196),
    "burgundy": (128, 0, 32),
    "lilac": (200, 162, 200),
}

_ALIASES = {
    "red": {"red", "reds", "красный", "алый", "багровый"},
    "orange": {"orange", "oranges", "оранжевый"},
    "yellow": {"yellow", "yellows", "желтый", "жёлтый", "золотой"},
    "green": {"green", "greens", "зеленый", "зелёный"},
    "cyan": {"cyan", "turquoise", "голубой", "бирюзовый", "циан"},
    "blue": {"blue", "blues", "синий"},
    "purple": {"purple", "violet", "фиолетовый", "сиреневый", "лиловый"},
    "pink": {"pink", "pinks", "розовый"},
    "brown": {"brown", "browns", "коричневый"},
    "beige": {"beige", "бежевый"},
    "gray": {"gray", "grey", "серый", "серебристый"},
    "black": {"black", "blacks", "черный", "чёрный"},
    "white": {"white", "whites", "белый"},
    "gold": {"gold", "golden", "золотой"},
    "silver": {"silver", "серебристый"},
    "burgundy": {"burgundy", "maroon", "бордовый"},
    "lilac": {"lilac", "сиреневый", "лиловый"},
}
_LOOKUP = {alias: color for color, aliases in _ALIASES.items() for alias in aliases}


def query_colors(text: str) -> list[str]:
    """Канонические цвета из запроса, с учётом русских родовых форм."""
    found: list[str] = []
    for token in preprocess_text(str(text or "")):
        color = _LOOKUP.get(token.lower())
        if color and color not in found:
            found.append(color)
    return found


def _nearest(rgb: tuple[int, int, int]) -> str:
    red, green, blue = rgb
    return min(
        _REFERENCES,
        key=lambda name: (
            2 * (red - _REFERENCES[name][0]) ** 2
            + 4 * (green - _REFERENCES[name][1]) ** 2
            + 3 * (blue - _REFERENCES[name][2]) ** 2
        ),
    )


def image_profile(image) -> tuple[tuple[str, float], ...]:
    """До пяти цветов кадра и их доли в палитре."""
    from PIL import Image, ImageOps

    frame = ImageOps.exif_transpose(image).convert("RGB")
    frame.thumbnail((96, 96))
    if frame.width <= 0 or frame.height <= 0:
        return ()
    quantized = frame.quantize(colors=16, method=Image.Quantize.MEDIANCUT)
    palette = quantized.getpalette()
    counts = quantized.getcolors(maxcolors=16) or []
    total = sum(count for count, _index in counts)
    if total <= 0:
        return ()
    shares: dict[str, float] = {}
    for count, index in counts:
        offset = int(index) * 3
        rgb = tuple(palette[offset : offset + 3])
        if len(rgb) != 3:
            continue
        color = _nearest(rgb)
        shares[color] = shares.get(color, 0.0) + count / total
    floor = max(0.01, min(0.25, float(settings.media_color_min_share)))
    return tuple(sorted(((color, share) for color, share in shares.items() if share >= floor), key=lambda item: item[1], reverse=True)[:5])


def _cache_key(path: str) -> tuple:
    try:
        stat = os.stat(path)
        mtime, size = stat.st_mtime_ns, stat.st_size
    except OSError:
        mtime, size = 0, 0
    return path, mtime, size, _VERSION


def path_profile(kind: str, path: str) -> tuple[tuple[str, float], ...]:
    """Цветовой профиль файла с ограниченным LRU-кэшем."""
    key = _cache_key(path)
    cached = _CACHE.get(key)
    if cached is not None:
        _CACHE.move_to_end(key)
        return cached
    frames = media_decode.visual_frames(kind, path)
    if not frames:
        return ()
    totals: dict[str, float] = {}
    for frame in frames:
        for color, share in image_profile(frame):
            totals[color] = totals.get(color, 0.0) + share / len(frames)
    profile = tuple(sorted(((color, share) for color, share in totals.items() if share >= max(0.01, float(settings.media_color_min_share))), key=lambda item: item[1], reverse=True)[:5])
    _CACHE[key] = profile
    _CACHE.move_to_end(key)
    while len(_CACHE) > _CACHE_LIMIT:
        _CACHE.popitem(last=False)
    return profile


def score_items(
    media_root: str | None,
    query: str,
    items: list[dict],
    *,
    resolver=None,
    stats: dict | None = None,
) -> dict[int, float]:
    """{messageIndex: доля цвета} только для визуальных совпадений."""
    colors = query_colors(query)
    counters = stats if stats is not None else {}
    counters.update({"indexed": 0, "failed": 0, "missing": 0})
    if not colors:
        return {}
    scores: dict[int, float] = {}
    limit = max(1, int(settings.media_max_items))
    for item in items[:limit]:
        kind = str(item.get("kind") or "")
        if kind not in ("photo", "video", "sticker"):
            continue
        payload = media_embeddings.media_input(item, media_root, resolver=resolver)
        if payload is None:
            counters["missing"] += 1
            continue
        try:
            shares = dict(path_profile(str(payload["kind"]), str(payload["path"])))
            counters["indexed"] += 1
        except Exception:
            counters["failed"] += 1
            logger.warning("Не удалось извлечь цвета медиа %s", str(item.get("path") or "")[:160], exc_info=True)
            continue
        matched = [shares[color] for color in colors if color in shares]
        if matched:
            scores[int(item["messageIndex"])] = max(matched)
    return scores


def reset_cache() -> None:
    _CACHE.clear()
