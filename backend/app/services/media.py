"""Медиа-вложения из экспорта Telegram: тип, файл, подпись.

Нужно единому поиску: чтобы «покажи видео», «что он присылал про кота» и
фильтр `type:photo` работали по тем же сообщениям, что и текст.

Важное ограничение: **вложения не идут вместе с JSON в профиль**. Экспорт —
это папка (`photos/`, `video_files/`, `voice_messages/`), а браузер автоматически
отправляет выбранные фото/видео/аудио в отдельную временную поисковую сессию.
Здесь доступны тип, имя файла и подпись; байты для смыслового и цветового
поиска берутся из этой сессии или `EXPORT_MEDIA_DIR`. Без файлов медиа ищется
по подписи, имени файла, типу и дате — это честный ответ, а не «ничего не
найдено».
"""

from __future__ import annotations

import os

from app.importer.telegram_export import extract_text

# media_type из экспорта → наш вид.
MEDIA_TYPE_MAP = {
    "photo": "photo",
    "video_file": "video",
    "video_message": "video",
    "animation": "video",
    "gif": "video",
    "voice_message": "voice",
    "audio_file": "audio",
    "sticker": "sticker",
    "document": "file",
}

TEXT_KIND = "text"
MEDIA_KINDS = ("photo", "video", "video_message", "voice", "audio", "sticker", "file")
VIDEO_KINDS = ("video", "video_message")
AUDIO_KINDS = ("voice", "audio")

# Синонимы для фильтра `type:` и для распознавания «покажи видео».
TYPE_ALIASES = {
    "photo": {"photo", "фото", "картинка", "картинки", "изображение", "снимок"},
    "video": {"video", "видео", "ролик", "кружок", "видеофайл", "gif", "гифка"},
    "voice": {"voice", "голос", "голосовое", "войс", "voice_message"},
    "audio": {"audio", "аудио", "музыка", "трек", "audio_file"},
    "file": {"file", "файл", "документ", "document", "документы"},
    "sticker": {"sticker", "стикер", "стикеры"},
    "text": {"text", "текст", "сообщение", "сообщения"},
}


def expand_types(values) -> set[str]:
    """Привести синонимы (`фото`, `видео`, `voice`) к внутренним видам."""
    result: set[str] = set()
    for value in values or []:
        token = str(value or "").strip().lower()
        if not token:
            continue
        for kind, aliases in TYPE_ALIASES.items():
            if token == kind or token in aliases:
                result.add(kind)
                break
    return result


def kind_of(message: dict) -> tuple[str, str]:
    """Вид вложения и путь к файлу относительно папки экспорта."""
    if not isinstance(message, dict):
        return TEXT_KIND, ""
    photo = message.get("photo")
    if isinstance(photo, str) and photo:
        return "photo", photo
    media_type = str(message.get("media_type") or "").strip().lower()
    path = str(message.get("file") or message.get("path") or message.get("photo_path") or message.get("file_path") or "")
    if media_type in MEDIA_TYPE_MAP:
        return MEDIA_TYPE_MAP[media_type], path
    if path:
        return "file", path
    return TEXT_KIND, ""


def collect_media(messages: list) -> list[dict]:
    """Все медиа-сообщения: {messageIndex, kind, path, caption, date, author}.

    Подпись (caption) — обычный текст сообщения: с ним медиа участвует в
    смысловом поиске, без него остаётся поиск по имени файла и типу.
    """
    items: list[dict] = []
    for index, message in enumerate(messages or []):
        if not isinstance(message, dict):
            continue
        if message.get("type") != "message":
            continue
        kind, path = kind_of(message)
        if kind == TEXT_KIND:
            continue
        caption = extract_text(message.get("text"))
        items.append(
            {
                "messageIndex": index,
                "kind": kind,
                "path": path,
                "fileName": os.path.basename(path) if path else "",
                "caption": caption,
                "date": str(message.get("date") or ""),
                "author": str(message.get("from") or ""),
            }
        )
    return items


def media_search_text(item: dict) -> str:
    """Текст, по которому ищется медиа: подпись + имя файла."""
    parts = [item.get("caption") or "", item.get("fileName") or ""]
    return " ".join(part for part in parts if part).strip()
