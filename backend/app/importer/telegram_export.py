"""Импорт/парсинг Telegram-экспорта (P1: единый парсер всех форматов).

Поддерживаемые входы:
1. Single-chat JSON: {"messages": [...]} (+ опционально name/type/id).
2. Full result.json: {"chats": {"list": [{name, type, id, messages: [...]}, ...]}}
   или {"chats": [...]}, или {"left_chats": ...} (игнорируются).
3. Пустой/битый вход -> пустые списки, без исключений.

Единый источник истины для бэкенда И фронтенда: фронтенд шлёт сырой JSON
на /telegram/*, вся нормализация — здесь (убирает дублирование chat.js).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def extract_text(text_data: Any) -> str:
    if isinstance(text_data, str):
        return text_data
    if isinstance(text_data, list):
        out: list[str] = []
        for part in text_data:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict):
                out.append(str(part.get("text") or ""))
        return "".join(out)
    return ""


def parse_message_date(value: Any) -> datetime | None:
    """Парсинг поля `date` из Telegram Desktop export.

    Формат обычно ISO-8601 без TZ: "2023-05-01T12:34:56".
    Возвращает naive datetime (как в экспорте, т.е. локальное время
    экспортировавшего) либо None, если распарсить нельзя.
    """
    if not value:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(float(value))
        except (ValueError, OSError, OverflowError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        # Частый кейс: "2023-05-01T12:34:56" или с Z / offset
        candidate = text.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(candidate)
        except ValueError:
            # Fallback: "2023-05-01 12:34:56"
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d.%m.%Y %H:%M:%S"):
                try:
                    return datetime.strptime(text[:19], fmt)
                except ValueError:
                    continue
            return None
        if dt.tzinfo is not None:
            # Приводим к UTC и отбрасываем TZ: для агрегации важна
            # относительная картина, абсолютный сдвиг фиксируем отдельно.
            dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    return None


def _author_name(message: dict) -> str:
    """Имя автора из экспорта Telegram.

    В разных выгрузках поле называется `from`, `from_name`, `author` или
    `sender`. Для group-экспорта без `from_id` и `username` это единственный
    идентификатор участника, поэтому не теряем его.
    """
    raw = None
    for key in ("from", "from_name", "author", "sender", "actor"):
        value = message.get(key)
        if value not in (None, ""):
            raw = value
            break
    if isinstance(raw, dict):
        raw = raw.get("name") or raw.get("title") or raw.get("username") or ""
    if raw is None:
        return ""
    return " ".join(str(raw).split())


def _normalize_author_key(name: str) -> str:
    return " ".join(str(name or "").split()).casefold()


def _author_id(message: dict, name: str | None = None) -> str:
    """Стабильный id автора: from_id, иначе синтетический ключ по имени."""
    raw = message.get("from_id")
    if raw is not None and str(raw).strip() != "":
        return str(raw)
    author = _author_name(message) if name is None else name
    return f"name:{_normalize_author_key(author)}" if author else ""


def _message_meta(message: dict) -> dict[str, Any]:
    """Дополнительные признаки сообщения: медиа, форварды, автор (P1)."""
    text = extract_text(message.get("text"))
    has_media = any(
        message.get(key) not in (None, "", [])
        for key in ("photo", "file", "media_type", "photo_path", "file_path")
    )
    forwarded_from = message.get("forwarded_from") or message.get("forward_from")
    if isinstance(forwarded_from, dict):
        forwarded_from = (
            forwarded_from.get("from")
            or forwarded_from.get("name")
            or forwarded_from.get("title")
            or "пересланное сообщение"
        )
    author = _author_name(message)
    author_id = _author_id(message, author)
    raw_date = message.get("date")
    if raw_date in (None, ""):
        raw_date = message.get("date_unixtime")
    return {
        "has_text": bool(text and text.strip()),
        "has_media": bool(has_media),
        "forwarded_from": str(forwarded_from) if forwarded_from else "",
        "date": parse_message_date(raw_date),
        "rawDate": str(raw_date) if raw_date not in (None, "") else "",
        "messageId": message.get("id"),
        "author": author,
        "authorId": author_id,
    }


# ---------------------------------------------------------------------------
# Нормализация входа: single-chat vs full result.json
# ---------------------------------------------------------------------------

def iter_chats(raw: Any) -> list[dict]:
    """Вернуть список чатов в едином виде [{name, type, id, messages}]."""
    if not isinstance(raw, dict):
        return []
    # 1. Single-chat: {"messages": [...]}
    messages = raw.get("messages")
    if isinstance(messages, list) and "chats" not in raw:
        return [{
            "name": str(raw.get("name") or "Чат"),
            "type": str(raw.get("type") or "personal_chat"),
            "id": str(raw.get("id") or "0"),
            "messages": messages,
            "sourcePath": str(raw.get("sourcePath") or raw.get("sourceFile") or ""),
        }]
    # 2. Full export: {"chats": {"list": [...]}} | {"chats": [...]}
    chats_node = raw.get("chats")
    chat_list: Any = []
    if isinstance(chats_node, dict):
        chat_list = chats_node.get("list", [])
    elif isinstance(chats_node, list):
        chat_list = chats_node
    if not isinstance(chat_list, list):
        return []
    out = []
    for idx, chat in enumerate(chat_list):
        if not isinstance(chat, dict):
            continue
        msgs = chat.get("messages")
        if not isinstance(msgs, list):
            msgs = []
        out.append({
            "name": str(chat.get("name") or f"Чат {idx + 1}"),
            "type": str(chat.get("type") or "unknown"),
            "id": str(chat.get("id") or f"chat:{idx}"),
            "messages": msgs,
            "sourcePath": str(chat.get("sourcePath") or chat.get("sourceFile") or ""),
        })
    return out


def resolve_chat(raw: Any, chat_index: int | None = None) -> dict:
    """Выбрать активный чат: по индексу либо самый большой по сообщениям."""
    chats = iter_chats(raw)
    if not chats:
        return {"name": "Чат", "type": "unknown", "id": "0", "messages": []}
    if chat_index is not None and 0 <= int(chat_index) < len(chats):
        return chats[int(chat_index)]
    # По умолчанию — чат с максимумом сообщений (а не первый!)
    return max(chats, key=lambda c: len(c.get("messages") or []))


def get_chat_list(raw: Any) -> list[dict]:
    """Список чатов для селектора во фронтенде."""
    result = []
    for idx, chat in enumerate(iter_chats(raw)):
        msgs = chat.get("messages") or []
        text_count = sum(
            1 for m in msgs
            if isinstance(m, dict) and m.get("type") == "message" and extract_text(m.get("text")).strip()
        )
        result.append({
            "index": idx,
            "id": chat["id"],
            "name": chat["name"],
            "type": chat["type"],
            "messageCount": len(msgs),
            "textMessageCount": text_count,
        })
    result.sort(key=lambda c: (-c["textMessageCount"], c["name"].lower()))
    return result


def get_subscriptions(raw: Any, limit: int = 30) -> list[dict]:
    """Подписки: каналы/группы из полного экспорта (P1, требование ТЗ).

    Эвристика: чат считается подпиской, если его type содержит
    channel/group/supergroup (а не personal/bot). Возвращаем топ по объёму.
    """
    subs = []
    for idx, chat in enumerate(iter_chats(raw)):
        ctype = str(chat.get("type", "")).lower()
        if any(k in ctype for k in ("channel", "group", "super")):
            msgs = chat.get("messages") or []
            subs.append({
                "index": idx,
                "id": chat["id"],
                "name": chat["name"],
                "type": chat["type"],
                "messageCount": len(msgs),
            })
    subs.sort(key=lambda c: -c["messageCount"])
    return subs[: max(0, limit)]


# ---------------------------------------------------------------------------
# Участники и сообщения (работают на нормализованном чате)
# ---------------------------------------------------------------------------

def get_participants(chat_json: dict) -> list[dict[str, str | int]]:
    users_map: dict[str, str] = {}
    counts: dict[str, int] = {}
    media_counts: dict[str, int] = {}
    first_seen: dict[str, str] = {}
    last_seen: dict[str, str] = {}
    for message in chat_json.get("messages", []) or []:
        if not isinstance(message, dict) or message.get("type") != "message":
            continue
        name = _author_name(message)
        uid = _author_id(message, name)
        # Групповые выгрузки могут не содержать from_id/username. Тогда
        # группируем по видимому имени автора; сообщения без имени и id
        # остаются в корпусе чата, но не создают фиктивного участника.
        if not uid:
            continue
        users_map.setdefault(uid, name or uid)
        meta = _message_meta(message)
        if meta["has_text"]:
            counts[uid] = counts.get(uid, 0) + 1
        if meta["has_media"]:
            media_counts[uid] = media_counts.get(uid, 0) + 1
        raw_date = message.get("date")
        if raw_date and uid not in first_seen:
            first_seen[uid] = str(raw_date)
        if raw_date:
            last_seen[uid] = str(raw_date)

    participants = [
        {
            "id": uid,
            "name": name,
            "messageCount": counts.get(uid, 0),
            "mediaCount": media_counts.get(uid, 0),
            "firstSeen": first_seen.get(uid, ""),
            "lastSeen": last_seen.get(uid, ""),
        }
        for uid, name in users_map.items()
    ]
    participants.sort(key=lambda item: (-int(item["messageCount"]), str(item["name"]).lower()))
    return participants


def get_user_messages(chat_json: dict, user_id: str) -> list[str]:
    msgs: list[str] = []
    for message in chat_json.get("messages", []) or []:
        if not isinstance(message, dict):
            continue
        if message.get("type") != "message":
            continue
        if _author_id(message) != str(user_id):
            continue
        text = extract_text(message.get("text"))
        if text and text.strip():
            msgs.append(text)
    return msgs


def _iter_message_items(chat_json: dict, user_id: str | None = None):
    """Единый нормализатор обычных сообщений с исходной идентичностью.

    `messageIndex` — позиция в сыром массиве, включая service-сообщения.
    Поэтому ссылка отчёта не съезжает после фильтрации текста или медиа.
    """
    for message_index, message in enumerate(chat_json.get("messages", []) or []):
        if not isinstance(message, dict) or message.get("type") != "message":
            continue
        name = _author_name(message)
        uid = _author_id(message, name)
        if user_id is not None and uid != str(user_id):
            continue
        text = extract_text(message.get("text"))
        meta = _message_meta(message)
        yield {
            "text": text,
            "hasText": bool(text and text.strip()),
            "date": meta["date"],
            "forwarded": bool(meta["forwarded_from"]),
            "forwardedFrom": meta["forwarded_from"],
            "messageId": meta["messageId"],
            "messageIndex": message_index,
            "rawDate": meta["rawDate"],
            "author": name or "Без автора",
            "authorId": uid,
            "hasMedia": meta["has_media"],
        }


def get_chat_message_items(
    chat_json: dict,
    *,
    text_only: bool = False,
    exclude_forwarded: bool = False,
) -> list[dict]:
    """Все обычные сообщения чата: текстовый корпус или события активности.

    Для чата текст и активность разделены: медиа без подписи и форвард
    участвуют в графиках, но не выдаются за собственную речь участников.
    """
    return [
        item
        for item in _iter_message_items(chat_json)
        if (not text_only or item["hasText"])
        and (not exclude_forwarded or not item["forwarded"])
    ]


def get_user_messages_with_meta(chat_json: dict, user_id: str) -> list[dict]:
    """Сообщения пользователя с метаданными (текст, дата, форвард).

    Нужно риск-модулю: пересланное сообщение — не речь автора, поэтому
    флаг forwarded идёт в анализ вместе с текстом (analyze_profile).
    """
    return [item for item in _iter_message_items(chat_json, user_id) if item["hasText"]]


def get_user_messages_with_dates(
    chat_json: dict, user_id: str
) -> list[tuple[str, datetime | None]]:
    """Сообщения пользователя вместе с датами (для анализа активности).

    Возвращает список (text, datetime|None) в порядке экспорта.
    """
    return [
        (item["text"], item["date"])
        for item in get_user_messages_with_meta(chat_json, user_id)
    ]


def get_user_datetimes(chat_json: dict, user_id: str) -> list[datetime]:
    """Только успешно распарсенные даты сообщений пользователя."""
    return [dt for _, dt in get_user_messages_with_dates(chat_json, user_id) if dt is not None]


def get_user_stats(chat_json: dict, user_id: str) -> dict:
    """Расширенная статистика пользователя: медиа, форварды, период (P1)."""
    texts = 0
    media = 0
    forwarded = 0
    dates: list[datetime] = []
    for message in chat_json.get("messages", []) or []:
        if not isinstance(message, dict):
            continue
        if message.get("type") != "message":
            continue
        if _author_id(message) != str(user_id):
            continue
        meta = _message_meta(message)
        if meta["has_text"]:
            texts += 1
        if meta["has_media"]:
            media += 1
        if meta["forwarded_from"]:
            forwarded += 1
        if meta["date"] is not None:
            dates.append(meta["date"])
    dates.sort()
    return {
        "textMessages": texts,
        "mediaMessages": media,
        "forwardedMessages": forwarded,
        "firstDate": dates[0].isoformat() if dates else "",
        "lastDate": dates[-1].isoformat() if dates else "",
        "datedMessages": len(dates),
    }


def get_username(chat_json: dict, user_id: str) -> str | None:
    for message in chat_json.get("messages", []) or []:
        if not isinstance(message, dict):
            continue
        if message.get("type") != "message":
            continue
        if _author_id(message) != str(user_id):
            continue
        name = _author_name(message)
        if name:
            return name
    return None
