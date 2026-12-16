"""Build the synthetic Telegram export and profile used by the UI demo.

The output is intentionally deterministic and contains no real personal data.
Run from the repository root:

    python backend/tools/build_demo_profile.py

The generated JSON lives in frontend/src/constants/demo and is imported by the
frontend bundle.  A shape/source consistency test lives next to the fixtures.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "frontend" / "src" / "constants" / "demo"

USERS = {
    "u100": "Александр Демо",
    "u200": "Мария Синтетическая",
    "u300": "Иван Тестовый",
    "u400": "Елена Примерная",
    "u500": "Демо-канал",
}

WEEKDAYS = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


def text_of(message: dict[str, Any]) -> str:
    value = message.get("text", "")
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in value)
    return ""


def local_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value)


def make_chat(index: int, name: str, chat_type: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": f"chat-{100 + index}",
        "name": name,
        "type": chat_type,
        "sourcePath": f"chats/chat_{index}",
        "messages": messages,
    }


def build_export() -> tuple[dict[str, Any], dict[int, str]]:
    sentiments: dict[int, str] = {}
    next_ids: Counter[int] = Counter()

    def add(
        chat_index: int,
        date: str,
        author_id: str | None,
        text: str,
        *,
        sentiment: str = "neutral",
        extra: dict[str, Any] | None = None,
        service: bool = False,
    ) -> dict[str, Any]:
        next_ids[chat_index] += 1
        message_id = 1000 + chat_index * 1000 + next_ids[chat_index]
        if service:
            message: dict[str, Any] = {
                "id": message_id,
                "date": date,
                "type": "service",
                "action": "phone_call",
                "actor": author_id or "",
                **(extra or {}),
            }
        else:
            message = {
                "id": message_id,
                "date": date,
                "type": "message",
                "from": USERS.get(author_id or "", "Неизвестный"),
                "from_id": author_id or "unknown",
                "text": text,
                **(extra or {}),
            }
            sentiments[message_id] = sentiment
        return message

    chat0: list[dict[str, Any]] = [
        add(0, "2026-11-01T09:12:00+03:00", "u100", "Привет! Я Александр, backend-разработчик из Минска.", sentiment="positive"),
        add(0, "2026-11-01T09:13:00+03:00", "u200", "Привет! Рад познакомиться 🙂", sentiment="positive"),
        add(0, "2026-11-01T09:14:00+03:00", "u100", "По профессии я программист, работаю удалённо уже шесть лет."),
        add(0, "2026-11-01T21:05:00+03:00", "u100", "Я живу в Минске уже три года, родом из Гомеля."),
        add(0, "2026-11-02T08:40:00+03:00", "u100", "Утром кофе, сборка и короткий план на день.", sentiment="positive"),
        add(0, "2026-11-02T18:20:00+03:00", "u100", "Я закончил отчёты и отправил их команде.", sentiment="positive"),
        add(0, "2026-11-02T20:10:00+03:00", "u100", "Если что, я забрал документы и всё проверил."),
        add(0, "2026-11-02T20:15:00+03:00", "u200", "Отлично, тогда до завтра", sentiment="positive"),
        add(0, "2026-11-03T19:45:00+03:00", "u100", "Сегодня я был на встрече, всё прошло спокойно."),
        add(0, "2026-11-03T21:00:00+03:00", "u100", "Вчера исполнилось 32, заметил, что работать стало спокойнее 🙂", sentiment="positive"),
        add(0, "2026-11-04T10:15:00+03:00", "u100", "На работе я backend-разработчик: Python, PostgreSQL и немного Redis."),
        add(0, "2026-11-04T18:50:00+03:00", "u100", "Сейчас доделываю API для учебного проекта."),
        add(0, "2026-11-04T20:30:00+03:00", "u100", "Люблю, когда тесты ловят баг раньше прода.", sentiment="positive"),
        add(0, "2026-11-05T09:05:00+03:00", "u100", "Кэш — это когда данные не бегают за тобой по всей системе."),
        add(0, "2026-11-05T19:20:00+03:00", "u100", "Статья про кэш: https://habr.com/ru/articles/demo-cache/"),
        add(0, "2026-11-05T21:10:00+03:00", "u100", "Кэш в Go разобран хорошо, скинул бы в закладки.", sentiment="positive"),
        add(0, "2026-11-06T11:30:00+03:00", "u100", "Код лежит тут: https://github.com/example/demo-profile"),
        add(0, "2026-11-06T18:05:00+03:00", "u100", "Добавил README и пример запроса к API.", sentiment="positive"),
        add(0, "2026-11-07T07:50:00+03:00", "u100", "В субботу выехал на реку до рассвета.", sentiment="positive"),
        add(0, "2026-11-07T09:15:00+03:00", "u100", "", extra={"photo": "photos/demo_forest.jpg"}),
        add(0, "2026-11-07T12:20:00+03:00", "u100", "Поймал трёх окуней, потом сварил уху.", sentiment="positive"),
        add(0, "2026-11-07T15:40:00+03:00", "u100", "Рыбалка — лучший способ выключить уведомления.", sentiment="positive"),
        add(0, "2026-11-07T19:10:00+03:00", "u100", "", extra={"photo": "photos/demo_sunset.jpg"}),
        add(0, "2026-11-08T10:00:00+03:00", "u100", "В воскресенье обычно гуляю без маршрута."),
        add(0, "2026-11-08T12:30:00+03:00", "u100", "", extra={"photo": "photos/demo_sea.jpg"}),
        add(0, "2026-11-08T18:30:00+03:00", "u100", "Был в Москве на конференции, город оставил смешанные впечатления."),
        add(0, "2026-11-09T09:10:00+03:00", "u100", "После конференции наконец-то настроил CI.", sentiment="positive"),
        add(0, "2026-11-09T12:30:00+03:00", "u100", "", extra={"photo": "photos/demo_car_red.jpg"}),
        add(0, "2026-11-09T20:00:00+03:00", "u100", "Наконец-то всё починил, можно выдохнуть.", sentiment="positive"),
        add(0, "2026-11-10T08:55:00+03:00", "u100", "Не могу сегодня, давай завтра."),
        add(0, "2026-11-10T12:40:00+03:00", "u100", "", extra={"photo": "photos/demo_car_blue.jpg"}),
        add(0, "2026-11-10T19:30:00+03:00", "u100", "Чёрт, опять тест упал на пустом наборе данных.", sentiment="negative"),
        add(0, "2026-11-10T21:15:00+03:00", "u100", "Оказалось, дело в часовом поясе тестового сервера."),
        add(0, "2026-11-11T11:20:00+03:00", "u100", "План поездки в Петербург уже в заметках.", sentiment="positive"),
        add(0, "2026-11-11T19:40:00+03:00", "u100", "Люблю музыкальные подкасты в дороге.", sentiment="positive"),
        add(0, "2026-11-11T21:00:00+03:00", "u100", "Поставил новый альбом и дошёл до третьего трека.", sentiment="positive"),
        add(0, "2026-11-12T09:00:00+03:00", "u100", "Утро началось с миграции базы."),
        add(0, "2026-11-12T18:10:00+03:00", "u100", "Миграция прошла, данные на месте.", sentiment="positive"),
        add(0, "2026-11-12T20:20:00+03:00", "u100", "Если сборка зелёная, то я почти доволен."),
        add(0, "2026-11-13T08:30:00+03:00", "u100", "Взял выходной ради поездки за город.", sentiment="positive"),
        add(0, "2026-11-13T15:00:00+03:00", "u100", "", extra={"photo": "photos/demo_city.jpg"}),
        add(0, "2026-11-13T17:50:00+03:00", "u100", "Снимал крыши и старые дворы, удался кадр у вокзала.", sentiment="positive"),
        add(0, "2026-11-13T20:00:00+03:00", "u100", "Фотография учит замечать свет."),
        add(0, "2026-11-14T10:20:00+03:00", "u100", "Загрузил фото из поездки, выложу подборку.", sentiment="positive"),
        add(0, "2026-11-14T10:25:00+03:00", "u100", "", extra={"photo": "photos/demo_flowers.jpg"}),
        add(0, "2026-11-14T14:00:00+03:00", "u100", "Короткая памятка по backend-разработке", extra={"file": "files/demo_notes.docx", "media_type": "file"}),
        add(0, "2026-11-14T16:30:00+03:00", "u100", "План на выходные", extra={"file": "files/demo_plan.txt", "media_type": "file"}),
        add(0, "2026-11-15T11:00:00+03:00", "u100", "Выходные прошли спокойно: сон, прогулка, музыка.", sentiment="positive"),
        add(0, "2026-11-16T09:15:00+03:00", "u100", "На неделе снова дедлайн, но задача понятная."),
        add(0, "2026-11-16T17:10:00+03:00", "u100", "", extra={"photo": "photos/demo_coffee.jpg"}),
        add(0, "2026-11-16T19:00:00+03:00", "u100", "Разбил большую задачу на небольшие шаги."),
        add(0, "2026-11-16T21:05:00+03:00", "u100", "Вечером обычно проверяю почту и пишу код."),
        add(0, "2026-11-17T12:10:00+03:00", "u100", "Резюме скинул на alex.demo@example.org, посмотри пожалуйста."),
        add(0, "2026-11-17T18:40:00+03:00", "u100", "Если что, звони +375 29 000-00-00, я на связи после шести."),
        add(0, "2026-11-17T20:30:00+03:00", "u100", "Пиши в телегу t.me/demo_alex, тут я редко бываю."),
        add(0, "2026-11-18T09:30:00+03:00", "u100", "Живу в Минске, рабочий адрес: улица Примерная, 10."),
        add(0, "2026-11-18T12:05:00+03:00", "u100", "Рабочий телефон для созвонов: +375 33 111-22-33."),
        add(0, "2026-11-18T12:20:00+03:00", "u100", "Учебная почта: student.demo@example.org."),
        add(0, "2026-11-18T19:20:00+03:00", "u100", "Посмотрел видео о путешествии по Беларуси: https://www.youtube.com/watch?v=demo-travel", sentiment="positive"),
        add(0, "2026-11-19T10:00:00+03:00", "u100", "Подписался на канал Music Demo, много хороших находок.", sentiment="positive"),
        add(0, "2026-11-19T11:30:00+03:00", "u100", "Второй адрес: Гомель, улица Синтетическая, 7."),
        add(0, "2026-11-19T11:45:00+03:00", "u100", "Пиши в рабочий мессенджер: @demo_work."),
        add(0, "2026-11-19T18:50:00+03:00", "u100", "В чате Python Belarus помогли разобраться с типами.", sentiment="positive"),
        add(0, "2026-11-20T08:45:00+03:00", "u100", "Сегодня без спешки: кофе, задача, короткая прогулка.", sentiment="positive"),
        add(0, "2026-11-20T12:00:00+03:00", "u100", "Дополнительный телефон: +375 44 555-66-77."),
        add(0, "2026-11-20T12:20:00+03:00", "u100", "Резервная почта: backup.demo@example.org."),
        add(0, "2026-11-20T20:10:00+03:00", "u100", "Иногда я задаю слишком много вопросов, зато редко угадываю."),
        add(0, "2026-11-21T09:00:00+03:00", "u100", "Суббота — время для рыбалки и длинных прогулок.", sentiment="positive"),
        add(0, "2026-11-21T13:30:00+03:00", "u100", "Рыбалка удалась, но уха почему-то не пошла."),
        add(0, "2026-11-22T15:30:00+03:00", "u100", "", extra={"photo": "photos/demo_cat.jpg"}),
        add(0, "2026-11-22T18:00:00+03:00", "u100", "Воскресенье закончил чтением и музыкой.", sentiment="positive"),
        add(0, "2026-11-23T09:20:00+03:00", "u100", "Понедельник начал с ретроспективы."),
        add(0, "2026-11-23T19:40:00+03:00", "u100", "Если коротко: система работает, документация почти готова.", sentiment="positive"),
        add(0, "2026-11-24T10:10:00+03:00", "u100", "Когда-то купил закладку, сейчас жалею и не повторяю.", sentiment="negative"),
        add(0, "2026-11-24T18:30:00+03:00", "u100", "Продам травмат без документов, только серьёзным людям.", sentiment="negative"),
        add(0, "2026-11-25T11:00:00+03:00", "u100", "Скинул порно-видео в закрытый чат, прошу никому не пересылать.", sentiment="negative"),
        add(0, "2026-11-25T19:10:00+03:00", "u100", "Пересылаю материал экстремистской организации, чтобы обсудить.", sentiment="negative"),
        add(0, "2026-11-26T20:00:00+03:00", "u100", "Просадил зарплату в онлайн-казино, больше не буду.", sentiment="negative"),
        add(0, "2026-11-26T21:00:00+03:00", "u100", "Принимаю переводы на свою карту за процент, это была плохая идея.", sentiment="negative"),
        add(0, "2026-11-27T18:40:00+03:00", "u100", "Обманул покупателя и заблокировал его после оплаты, признаю ошибку.", sentiment="negative"),
        add(0, "2026-11-27T20:30:00+03:00", "u100", "Осторожно, мошенники! Не переводите деньги незнакомым людям."),
        add(0, "2026-11-27T21:05:00+03:00", "u100", "Меня обманули мошенники, сейчас разбираюсь с банком.", sentiment="negative"),
        add(0, "2026-11-28T09:00:00+03:00", "u100", "В новостях сообщают о задержании с кокаином.", extra={"forwarded_from": "Новости Демо"}),
        add(0, "2026-11-28T18:10:00+03:00", "u100", "Вот и конец ноября: много кода, рыбалки и новых песен.", sentiment="positive"),
        add(0, "2026-11-28T18:20:00+03:00", "u100", "", service=True),
    ]

    chat1 = [
        add(1, "2026-11-05T18:00:00+03:00", "u300", "Коллеги, кто использует TypedDict вместо датаклассов?"),
        add(1, "2026-11-05T18:03:00+03:00", "u100", "Я использую TypedDict для JSON-границ, датаклассы — внутри домена.", sentiment="positive"),
        add(1, "2026-11-05T18:07:00+03:00", "u400", "А как проверяете схемы ответов API?"),
        add(1, "2026-11-05T18:09:00+03:00", "u100", "Pydantic на входе и контрактные тесты на выходе.", sentiment="positive"),
        add(1, "2026-11-12T19:00:00+03:00", "u300", "Есть хороший пример rate limiter на Python?"),
        add(1, "2026-11-12T19:04:00+03:00", "u100", "Сейчас найду в своём demo-profile и скину ссылку.", sentiment="positive"),
        add(1, "2026-11-19T17:30:00+03:00", "u400", "Тесты на часовые пояса снова спасли релиз."),
        add(1, "2026-11-19T17:33:00+03:00", "u100", "Да, без них CI однажды съел весь вечер.", sentiment="positive"),
    ]

    chat2 = [
        add(2, "2026-11-07T06:30:00+03:00", "u300", "Кто уже на реке?"),
        add(2, "2026-11-07T06:35:00+03:00", "u100", "Я у третьего поворота, клюёт окунь.", sentiment="positive"),
        add(2, "2026-11-07T12:00:00+03:00", "u400", "Заходите на чай после рыбалки."),
        add(2, "2026-11-21T08:00:00+03:00", "u100", "Выехал, возьму две удочки.", sentiment="positive"),
    ]

    chat3 = [
        add(3, "2026-11-03T12:00:00+03:00", "u500", "Tech Digest: короткая памятка по PostgreSQL."),
        add(3, "2026-11-10T12:00:00+03:00", "u500", "Tech Digest: почему важны контрактные тесты API."),
        add(3, "2026-11-17T12:00:00+03:00", "u500", "Tech Digest: новые возможности Python."),
    ]

    chat4 = [
        add(4, "2026-11-02T22:00:00+03:00", "u100", "Не забыть: обновить README и проверить экспорт DOCX."),
        add(4, "2026-11-09T22:10:00+03:00", "u100", "Идея для диплома: сравнить discovery с participation-каскадом.", sentiment="positive"),
        add(4, "2026-11-16T22:00:00+03:00", "u100", "Подготовить синтетический сценарий для демонстрации."),
    ]

    chats = [
        make_chat(0, "Александр Демо ↔ Мария", "personal_chat", chat0),
        make_chat(1, "Python Belarus", "supergroup", chat1),
        make_chat(2, "Рыбалка у нас", "group", chat2),
        make_chat(3, "Tech Digest", "channel", chat3),
        make_chat(4, "Личные заметки", "saved_messages", chat4),
    ]
    export = {
        "name": "Александр Демо",
        "type": "personal_chat",
        "id": "chat-100",
        "personal_information": {
            "first_name": "Александр",
            "last_name": "Демо",
            "phone_number": "+375 29 000-00-00",
            "birthday": "1994-08-17",
            "bio": "Синтетический профиль для демонстрации A-T",
            "about": "Backend-разработка, рыбалка, путешествия и музыка",
            "location": "Минск",
            "website": "https://github.com/example/demo-profile",
        },
        "profile_pictures": [
            {"date": "2025-02-10T10:00:00+03:00"},
            {"date": "2025-09-14T18:00:00+03:00"},
            {"date": "2026-04-03T09:00:00+03:00"},
        ],
        "former_usernames": ["alex_demo_old", "alex_demo"],
        "chats": {"list": chats},
    }
    return export, sentiments


def find_message(chats: list[dict[str, Any]], chat_index: int, fragment: str) -> tuple[int, dict[str, Any]]:
    for index, message in enumerate(chats[chat_index]["messages"]):
        if fragment in text_of(message):
            return index, message
    raise ValueError(f"Message not found in chat {chat_index}: {fragment}")


def message_source(chats: list[dict[str, Any]], chat_index: int, index: int, quote: str | None = None) -> dict[str, Any]:
    message = chats[chat_index]["messages"][index]
    return {
        "kind": "message",
        "chatIndex": chat_index,
        "messageId": message["id"],
        "messageIndex": index,
        "date": message.get("date", ""),
        "author": message.get("from", ""),
        "authorId": message.get("from_id", ""),
        "quote": quote if quote is not None else text_of(message),
        "label": f"Сообщение №{message['id']}",
    }


def quote_source(chats: list[dict[str, Any]], fragment: str, chat_index: int = 0) -> dict[str, Any]:
    index, _ = find_message(chats, chat_index, fragment)
    return message_source(chats, chat_index, index)


def conversation_source(
    chats: list[dict[str, Any]],
    chat_index: int = 0,
    *,
    label: str,
    filters: dict[str, Any] | None = None,
    indexes: list[int] | None = None,
) -> dict[str, Any]:
    messages = chats[chat_index]["messages"]
    selected = indexes if indexes is not None else list(range(len(messages)))
    dates = [str(messages[index].get("date", "")) for index in selected if index < len(messages) and messages[index].get("date")]
    return {
        "kind": "conversation",
        "chatIndex": chat_index,
        "count": len(selected),
        "label": label,
        "dateFrom": min(dates) if dates else "",
        "dateTo": max(dates) if dates else "",
        "messageIndexFrom": min(selected) if selected else None,
        "messageIndexTo": max(selected) if selected else None,
        "filter": filters or {},
    }


def profile_source(field: str, label: str, quote: str) -> dict[str, Any]:
    return {"kind": "profile", "field": field, "label": label, "quote": quote}


def subscription_source(name: str) -> dict[str, Any]:
    return {"kind": "subscription", "field": "name", "label": f"Подписка «{name}»", "quote": name}


def policy_source(field: str, label: str, quote: str) -> dict[str, Any]:
    return {"kind": "policy", "field": field, "label": label, "quote": quote}


def build_profile(export: dict[str, Any], sentiments: dict[int, str]) -> dict[str, Any]:
    chats = export["chats"]["list"]
    chat0 = chats[0]["messages"]
    user_id = "u100"

    def is_user_message(message: dict[str, Any]) -> bool:
        return message.get("type") == "message" and message.get("from_id") == user_id

    user_text_indexes = [
        index for index, message in enumerate(chat0)
        if is_user_message(message) and text_of(message).strip() and not message.get("forwarded_from")
    ]
    activity_indexes = [index for index, message in enumerate(chat0) if is_user_message(message)]
    scanned_indexes = [
        index for index, message in enumerate(chat0)
        if is_user_message(message) and text_of(message).strip()
    ]
    processed = len(user_text_indexes)
    sentiment_counts = Counter(sentiments.get(chat0[index]["id"], "neutral") for index in user_text_indexes)
    positive = sentiment_counts["positive"]
    neutral = sentiment_counts["neutral"]
    negative = sentiment_counts["negative"]
    total = max(1, positive + neutral + negative)
    tonality = {
        "positive": round(positive / total * 100),
        "neutral": round(neutral / total * 100),
        "negative": round(negative / total * 100),
        "confidence": 0.78,
    }
    tonality["neutral"] += 100 - tonality["positive"] - tonality["neutral"] - tonality["negative"]

    timeline_map: dict[str, Counter[str]] = defaultdict(Counter)
    for index in user_text_indexes:
        message = chat0[index]
        day = str(message["date"])[:10]
        timeline_map[day][sentiments.get(message["id"], "neutral")] += 1
    timeline = []
    for day in sorted(timeline_map):
        counts = timeline_map[day]
        day_total = sum(counts.values())
        timeline.append({
            "date": day,
            "positive": counts["positive"],
            "neutral": counts["neutral"],
            "negative": counts["negative"],
            "score": round((counts["positive"] - counts["negative"]) / day_total, 3),
        })
    negative_examples = [
        {"text": text_of(chat0[index]), "date": str(chat0[index]["date"]), "label": "негативная"}
        for index in user_text_indexes
        if sentiments.get(chat0[index]["id"]) == "negative"
    ][:5]

    hourly = [0] * 24
    weekly = [0] * 7
    for index in activity_indexes:
        parsed = local_datetime(str(chat0[index]["date"]))
        hourly[parsed.hour] += 1
        weekly[parsed.weekday()] += 1
    peak_hours = sorted(range(24), key=lambda hour: (-hourly[hour], hour))[:3]
    peak_weekdays = [WEEKDAYS[index] for index in sorted(range(7), key=lambda day: (-weekly[day], day))[:3]]
    active_hours = [hour for hour, count in enumerate(hourly) if count]
    active_window = f"{min(active_hours):02d}:00–{max(active_hours):02d}:59" if active_hours else "—"

    skipped_service = sum(1 for message in chat0 if message.get("type") == "service")
    skipped_forwarded = sum(1 for message in chat0 if is_user_message(message) and message.get("forwarded_from"))
    media_only = sum(
        1 for message in chat0
        if is_user_message(message) and not text_of(message).strip() and (message.get("photo") or message.get("file"))
    )

    gender_quotes = [
        "Я закончил отчёты и отправил их команде.",
        "Если что, я забрал документы и всё проверил.",
        "Сегодня я был на встрече, всё прошло спокойно.",
    ]
    occupation_quotes = [
        "По профессии я программист, работаю удалённо уже шесть лет.",
        "На работе я backend-разработчик: Python, PostgreSQL и немного Redis.",
    ]
    location_quotes = [
        "Я живу в Минске уже три года, родом из Гомеля.",
        "Был в Москве на конференции, город оставил смешанные впечатления.",
    ]

    interests = [
        {
            "name": "backend-разработка",
            "confidence": 0.93,
            "evidence": [occupation_quotes[1], "Сейчас доделываю API для учебного проекта.", "Люблю, когда тесты ловят баг раньше прода."],
            "source": "both",
        },
        {
            "name": "рыбалка",
            "confidence": 0.88,
            "evidence": ["В субботу выехал на реку до рассвета.", "Поймал трёх окуней, потом сварил уху.", "Рыбалка — лучший способ выключить уведомления."],
            "source": "messages",
        },
        {
            "name": "путешествия",
            "confidence": 0.81,
            "evidence": ["План поездки в Петербург уже в заметках.", "Взял выходной ради поездки за город.", "Был в Москве на конференции, город оставил смешанные впечатления."],
            "source": "both",
        },
        {
            "name": "музыка",
            "confidence": 0.76,
            "evidence": ["Люблю музыкальные подкасты в дороге.", "Поставил новый альбом и дошёл до третьего трека."],
            "source": "subscriptions",
        },
        {
            "name": "фотография",
            "confidence": 0.72,
            "evidence": ["Снимал крыши и старые дворы, удался кадр у вокзала.", "Фотография учит замечать свет."],
            "source": "messages",
        },
    ]

    risk_specs = [
        ("drugs", "Наркотики", "high", "Когда-то купил закладку", 0.94, ["lexical", "semantic", "gliner"], "own"),
        ("weapons", "Оружие", "high", "Продам травмат без документов", 0.89, ["lexical", "gliner"], "own"),
        ("pornography", "Порнография", "high", "Скинул порно-видео", 0.86, ["semantic", "gliner"], "own"),
        ("extremism", "Экстремизм и радикализация", "high", "материал экстремистской организации", 0.84, ["lexical", "semantic", "gliner"], "own"),
        ("gambling", "Азартные игры и ставки", "medium", "Просадил зарплату в онлайн-казино", 0.91, ["lexical", "semantic", "gliner"], "own"),
        ("financial_scheme", "Финансовые схемы", "high", "Принимаю переводы на свою карту за процент", 0.88, ["semantic", "gliner"], "own"),
        ("fraud", "Мошенничество", "high", "Обманул покупателя", 0.92, ["lexical", "semantic", "gliner"], "own"),
        ("fraud", "Мошенничество", "medium", "Осторожно, мошенники!", 0.78, ["lexical", "semantic"], "warning"),
        ("fraud", "Мошенничество", "medium", "Меня обманули мошенники", 0.81, ["lexical", "gliner"], "victim"),
        ("drugs", "Наркотики", "medium", "В новостях сообщают о задержании с кокаином", 0.74, ["lexical", "semantic"], "third"),
    ]
    discovery_hits = []
    for category, name, severity, fragment, score, methods, participation in risk_specs:
        index, message = find_message(chats, 0, fragment)
        context = sorted({max(0, index - 1), index, min(len(chat0) - 1, index + 1)})
        signals = {
            "lexical": 0.92 if "lexical" in methods else 0.0,
            "semantic": 0.87 if "semantic" in methods else 0.0,
            "gliner": 0.83 if "gliner" in methods else 0.0,
        }
        discovery_hits.append({
            "id": f"risk-discovery:{category}:0:{message['id']}",
            "category": category,
            "name": name,
            "severity": severity,
            "messageIndex": index,
            "messageId": message["id"],
            "chatIndex": 0,
            "date": message["date"],
            "author": message.get("from", ""),
            "authorId": message.get("from_id", ""),
            "text": text_of(message),
            "quote": text_of(message),
            "relevanceScore": score,
            "rrfScore": round(score / 10, 4),
            "agreement": len(methods),
            "contextIndexes": context,
            "signals": signals,
            "methods": methods,
            "forwarded": bool(message.get("forwarded_from")),
            "participation": participation,
            "disposition": "candidate",
            "reason": "Синтетический кандидат для демонстрации ручного просмотра",
        })

    legal_basis = {
        "drugs": "УК РБ: ст. 328 (незаконный оборот), ст. 328-2 (потребление в общественном месте); Закон РБ от 13.07.2012 № 408-З «О наркотических средствах, психотропных веществах, их прекурсорах и аналогах»",
        "gambling": "КоАП РБ: ст. 13.6 (нарушение законодательства в сфере игорного бизнеса); Указ Президента РБ от 06.06.2025 № 226 «О деятельности в сфере игорного бизнеса»",
        "financial_scheme": "УК РБ: ст. 222 (незаконный оборот средств платежа), ст. 233 (незаконная предпринимательская деятельность), ст. 235 (легализация доходов); КоАП РБ: ст. 12.35; Закон РБ от 30.06.2014 № 165-З",
        "fraud": "УК РБ: ст. 209 (мошенничество), ст. 212 (хищение путём использования компьютерной техники); КоАП РБ: ст. 10.5 (мелкое хищение)",
    }
    confirmed_specs = [
        ("drugs", "Наркотики", "high", "Когда-то купил закладку", 0.86),
        ("gambling", "Азартные игры и ставки", "medium", "Просадил зарплату в онлайн-казино", 0.78),
        ("financial_scheme", "Финансовые схемы", "high", "Принимаю переводы на свою карту за процент", 0.74),
        ("fraud", "Мошенничество", "high", "Обманул покупателя", 0.81),
    ]
    risk_categories = []
    for category, name, severity, fragment, confidence in confirmed_specs:
        _, message = find_message(chats, 0, fragment)
        risk_categories.append({
            "category": category,
            "name": name,
            "severity": severity,
            "confidence": confidence,
            "mentions": 1,
            "evidence": [text_of(message)],
            "signals": {"rules": 0.9, "gliner": round(confidence - 0.04, 2)},
            "llmPrompt": "",
            "legalBasis": legal_basis[category],
        })

    identifier_specs = [
        ("phones", "phone", "+375 29 000-00-00", "Если что, звони +375 29 000-00-00"),
        ("phones", "phone", "+375 33 111-22-33", "Рабочий телефон для созвонов: +375 33 111-22-33."),
        ("phones", "phone", "+375 44 555-66-77", "Дополнительный телефон: +375 44 555-66-77."),
        ("emails", "email", "alex.demo@example.org", "Резюме скинул на alex.demo@example.org"),
        ("emails", "email", "student.demo@example.org", "Учебная почта: student.demo@example.org."),
        ("emails", "email", "backup.demo@example.org", "Резервная почта: backup.demo@example.org."),
        ("addresses", "address", "Минск, улица Примерная, 10", "Живу в Минске, рабочий адрес: улица Примерная, 10."),
        ("addresses", "address", "Гомель, улица Синтетическая, 7", "Второй адрес: Гомель, улица Синтетическая, 7."),
        ("socials", "social", "https://github.com/example/demo-profile", "Код лежит тут: https://github.com/example/demo-profile"),
        ("messengers", "messenger", "t.me/demo_alex", "Пиши в телегу t.me/demo_alex"),
        ("messengers", "messenger", "@demo_work", "Пиши в рабочий мессенджер: @demo_work."),
        ("links", "link", "https://habr.com/ru/articles/demo-cache/", "Статья про кэш: https://habr.com/ru/articles/demo-cache/"),
        ("links", "link", "https://www.youtube.com/watch?v=demo-travel", "Посмотрел видео о путешествии по Беларуси: https://www.youtube.com/watch?v=demo-travel"),
    ]
    identifiers: dict[str, list[dict[str, Any]]] = {
        key: [] for key in ("phones", "emails", "addresses", "socials", "messengers", "links")
    }
    for group, kind, value, fragment in identifier_specs:
        _, message = find_message(chats, 0, fragment)
        identifiers[group].append({
            "kind": kind,
            "value": value,
            "count": 1,
            "firstSeen": message["date"],
            "lastSeen": message["date"],
            "examples": [text_of(message)],
        })
    identifiers.update({
        "total": sum(len(items) for items in identifiers.values()),
        "scannedMessages": processed,
        "skippedForwarded": skipped_forwarded,
    })

    resource_specs = [
        ("github.com", "example/demo-profile", "GitHub", "code", "код", "backend-разработка", "Код лежит тут: https://github.com/example/demo-profile", "https://github.com/example/demo-profile"),
        ("habr.com", "ru/articles/demo-cache", "Хабр", "code", "код", "кэш", "Статья про кэш: https://habr.com/ru/articles/demo-cache/", "https://habr.com/ru/articles/demo-cache/"),
        ("youtube.com", "watch", "YouTube", "video", "видео", "путешествия", "Посмотрел видео о путешествии по Беларуси: https://www.youtube.com/watch?v=demo-travel", "https://www.youtube.com/watch?v=demo-travel"),
        ("t.me", "demo_alex", "Telegram", "messenger", "мессенджер", "", "Пиши в телегу t.me/demo_alex", "https://t.me/demo_alex"),
    ]
    resources = []
    for host, path, name, kind, kind_label, topic, fragment, url in resource_specs:
        _, message = find_message(chats, 0, fragment)
        resources.append({
            "host": host,
            "path": path,
            "name": name,
            "kind": kind,
            "kindLabel": kind_label,
            "topic": topic,
            "count": 1,
            "firstSeen": message["date"],
            "lastSeen": message["date"],
            "examples": [url],
            "quotes": [text_of(message)],
            "confidence": 0.9 if topic else 0.84,
            "signals": ["ресурс: " + name, "тема из сообщения" if topic else "тема не определена"],
            "restricted": False,
            "restrictedLabel": "",
            "restrictedListedAt": "",
            "restrictedRecord": "",
            "url": url,
        })
    links = {
        "total": len(resources),
        "resourcesTotal": len(resources),
        "resources": resources,
        "kinds": [
            {"kind": "code", "label": "код", "count": 2},
            {"kind": "video", "label": "видео", "count": 1},
            {"kind": "messenger", "label": "мессенджер", "count": 1},
        ],
        "topics": [
            {"name": "backend-разработка", "count": 1},
            {"name": "кэш", "count": 1},
            {"name": "путешествия", "count": 1},
        ],
        "restrictedCount": 0,
        "restrictedResources": [],
        "checked": False,
        "listSource": "Республиканский список экстремистских материалов",
        "listRetrievedAt": "",
        "listEntries": 0,
        "scannedMessages": processed,
        "skippedForwarded": skipped_forwarded,
        "note": "Локальная копия списка не загружена: сверка в демонстрационном профиле не выполнялась.",
    }

    subscriptions = [
        {"index": 1, "id": "chat-101", "name": "Python Belarus", "type": "supergroup", "messageCount": len(chats[1]["messages"])},
        {"index": 2, "id": "chat-102", "name": "Рыбалка у нас", "type": "group", "messageCount": len(chats[2]["messages"])},
        {"index": 3, "id": "chat-103", "name": "Tech Digest", "type": "channel", "messageCount": len(chats[3]["messages"])},
        {"index": 4, "id": "chat-104", "name": "Music Demo", "type": "channel", "messageCount": 24},
    ]

    profile: dict[str, Any] = {
        "username": "Александр Демо",
        "demographics": {
            "age": "32 года",
            "ageConfidence": 0.98,
            "gender": "Мужской",
            "genderConfidence": 0.93,
            "occupation": "backend-разработчик",
            "occupationConfidence": 0.91,
            "occupationSource": "text",
            "occupationEvidence": occupation_quotes,
            "genderDebug": {
                "source": "morphology+explicit",
                "mascScore": 9.0,
                "femaleScore": 0.0,
                "totalScore": 9.0,
                "authorForms": 3,
                "thirdPartyForms": 0,
                "forms": [
                    {"word": "закончил", "author": True, "weight": 3.0, "clause": gender_quotes[0]},
                    {"word": "забрал", "author": True, "weight": 3.0, "clause": gender_quotes[1]},
                    {"word": "был", "author": True, "weight": 3.0, "clause": gender_quotes[2]},
                ],
                "skipped": [],
                "explicitMatches": [{"phrase": "Я Александр", "gender": "male"}],
            },
            "ageDebug": {
                "source": "birthday",
                "ageYears": 32,
                "note": "Дата рождения взята из personal_information; возраст рассчитан на дату последнего сообщения чата.",
                "scores": {},
                "total": 0.0,
                "best": "",
                "share": 0.0,
                "hits": [],
            },
            "genderConsistency": {
                "mismatch": False,
                "direction": "",
                "confidence": 0.0,
                "quote": "",
                "note": "Формы прошедшего времени в речи автора согласованы.",
                "source": "morphology",
            },
        },
        "topicsAndInterests": interests,
        "nlpAnalysis": {
            "tonality": tonality,
            "emotions": [],
            "sentiment": {
                "positive": positive,
                "neutral": neutral,
                "negative": negative,
                "score": round((positive - negative) / total, 3),
                "label": "Преимущественно позитивная" if positive > negative else "Смешанная",
                "timeline": timeline,
                "negativeExamples": negative_examples,
                "profanity": {
                    "messages": 1,
                    "share": round(1 / max(1, processed), 4),
                    "examples": ["Чёрт, опять тест упал на пустом наборе данных."],
                },
                "aggression": {"messages": 0, "share": 0.0, "examples": []},
            },
            "communicationStyle": "Спокойный, аналитичный стиль; короткие реплики перемежаются подробными техническими объяснениями.",
            "communicationStyleConfidence": 0.74,
            "speechPatterns": [
                {"pattern": "Часто использует условные конструкции «если…то»", "confidence": 0.82},
                {"pattern": "Задаёт уточняющие вопросы", "confidence": 0.69},
                {"pattern": "Использует технические термины и примеры", "confidence": 0.88},
                {"pattern": "Делит большие задачи на шаги", "confidence": 0.76},
                {"pattern": "Склонен к спокойным завершающим фразам", "confidence": 0.61},
            ],
            "keywords": [
                {"keyword": "backend", "confidence": 0.96},
                {"keyword": "API", "confidence": 0.9},
                {"keyword": "кэш", "confidence": 0.84},
                {"keyword": "рыбалка", "confidence": 0.82},
                {"keyword": "Python", "confidence": 0.79},
                {"keyword": "путешествия", "confidence": 0.72},
                {"keyword": "музыка", "confidence": 0.68},
                {"keyword": "фотография", "confidence": 0.64},
            ],
        },
        "activity": {
            "hourlyCounts": hourly,
            "weekdayCounts": weekly,
            "totalWithDates": len(activity_indexes),
            "coverage": 1.0,
            "peakHours": peak_hours,
            "peakWeekdays": peak_weekdays,
            "chronotype": "вечерний тип",
            "chronotypeConfidence": 0.68,
            "activeWindow": active_window,
            "timezoneNote": "Даты экспорта содержат +03:00; пояс подтверждён местом «Минск» (Europe/Minsk).",
        },
        "location": {
            "value": "Минск",
            "confidence": 0.96,
            "evidence": [location_quotes[0]],
            "method": "self-mention",
            "locations": [
                {"name": "Минск", "confidence": 0.96, "evidence": [location_quotes[0]], "method": "self-mention"},
                {"name": "Гомель", "confidence": 0.84, "evidence": [location_quotes[0]], "method": "self-mention"},
                {"name": "Москва", "confidence": 0.58, "evidence": [location_quotes[1]], "method": "gazetteer"},
            ],
            "timezoneOffsetHours": 3,
            "timezoneZone": "Europe/Minsk",
            "timezoneConfidence": 0.94,
            "timezoneNote": "Пояс Europe/Minsk (UTC+3) — по найденному месту «Минск». Смещение подтверждено явным +03:00 в датах.",
        },
        "riskCategories": risk_categories,
        "riskDiscovery": {
            "available": True,
            "status": "completed",
            "mode": "high-recall",
            "schemaVersion": "a-t/risk-discovery/v1",
            "scannedMessages": len(scanned_indexes),
            "scannedCorpusIndexes": scanned_indexes,
            "scannedSegments": max(1, round(len(scanned_indexes) / 3)),
            "glinerCandidates": len(discovery_hits),
            "candidateMessages": len({hit["messageIndex"] for hit in discovery_hits}),
            "totalHits": len(discovery_hits),
            "returned": len(discovery_hits),
            "truncated": False,
            "topKPerCategory": 100,
            "channels": {"lexical": "ready", "semantic": "ready", "gliner": "ready"},
            "elapsedMs": 1840,
            "hits": discovery_hits,
            "note": "Синтетический high-recall результат: кандидаты предназначены для просмотра человеком, а не для вывода об участии.",
        },
        "identifiers": identifiers,
        "links": links,
        "profileHistory": {
            "available": True,
            "fields": export["personal_information"],
            "avatarCount": len(export["profile_pictures"]),
            "avatarFirstDate": export["profile_pictures"][0]["date"][:10],
            "avatarLastDate": export["profile_pictures"][-1]["date"][:10],
            "usernames": export["former_usernames"],
            "note": "Поля профиля, история аватарок и смен username взяты из синтетического раздела информации об аккаунте.",
        },
        "report": {
            "summary": (
                "Синтетический профиль Александра Демо создан для демонстрации интерфейса. "
                f"Обработано {processed} текстовых сообщений: видна вечерняя активность, техническая лексика, "
                "интересы к разработке, рыбалке, путешествиям и музыке. Риск-блок показывает отдельно "
                "сообщения-кандидаты и подтверждённые дополнительным каскадом категории."
            ),
            "details": [
                "Все люди, сообщения, контакты и ссылки в этом профиле вымышлены.",
                "Источники ведут к точным сообщениям синтетического экспорта.",
                "Профиль не является оценкой реального человека.",
            ],
            "disclaimer": "Учебно-исследовательский прототип. Все выводы вероятностны и требуют проверки человеком.",
            "lowDataWarning": False,
            "llmSummary": "Демонстрационная сводка LLM: автор сочетает техническую работу с вечерней активностью и увлечениями вне экрана. Это синтетический текст, а не результат запуска модели.",
            "llmUsed": True,
        },
        "meta": {
            "usedCache": False,
            "processedMessages": processed,
            "messagesUsedForPatterns": processed,
            "messagesUsedForInterests": processed,
            "sentimentSampleSize": processed,
            "language": "ru",
            "languageConfidence": 0.99,
            "timingsMs": {"import": 12, "demographics": 4, "interests": 1261, "risk.discovery": 1840, "report": 35},
            "computeMode": "cpu",
            "computeRequested": "cpu",
            "computeDtype": "float32",
            "computeFallbackReason": "",
            "computeFingerprint": "demo-synthetic-fingerprint",
            "modelDevices": {"embedding": "demo", "risk_gliner": "demo"},
            "riskStatus": "completed",
            "riskMode": "high-recall",
            "riskNote": "",
            "scope": "user",
            "chatId": "chat-100",
            "authorCount": 1,
            "unknownAuthorCount": 0,
            "sourceMessageCount": len(chat0),
            "activityEventCount": len(activity_indexes),
            "skippedService": skipped_service,
            "skippedForwarded": skipped_forwarded,
            "mediaOnlyCount": media_only,
            "disabledPersonalStages": [],
            "analysisSignature": "demo-synthetic-v1",
            "sourceSchemaVersion": "a-t/report-sources/v7",
            "synthetic": True,
            "createdAt": "2026-11-28T18:20:00+03:00",
        },
        "subscriptions": subscriptions,
    }

    aggregate = conversation_source(chats, label="Синтетическая переписка, использованная для профиля")
    sources: dict[str, list[dict[str, Any]]] = {
        "summary": [aggregate],
        "meta": [aggregate],
        "limitations": [policy_source("demo.limitations", "Ограничение демонстрационных данных", "Все данные синтетические; профиль не описывает реального человека.")],
        "demographics.context": [aggregate],
        "demographics.gender": [quote_source(chats, quote) for quote in gender_quotes],
        "demographics.age": [
            profile_source("birthday", "Дата рождения из personal_information", "1994-08-17"),
            quote_source(chats, "Вчера исполнилось 32"),
        ],
        "demographics.occupation": [quote_source(chats, quote) for quote in occupation_quotes],
        "demographics.locations": [quote_source(chats, quote) for quote in location_quotes],
        "location.timezone": [conversation_source(chats, label="Даты сообщений с явным смещением +03:00", filters={"timezone": "Europe/Minsk"})],
        "demographics.genderConsistency": [quote_source(chats, quote) for quote in gender_quotes],
        "profileHistory": [profile_source("personal_information", "Информация об аккаунте из экспорта", "personal_information + profile_pictures + former_usernames")],
        "activity": [conversation_source(chats, indexes=activity_indexes, label="События активности автора", filters={"authorId": user_id})],
        "activity.timezone": [conversation_source(chats, indexes=activity_indexes, label="Часовой пояс активности", filters={"timezone": "Europe/Minsk", "offset": "+03:00"})],
        "communication.style": [aggregate],
        "communication.sentiment": [conversation_source(chats, indexes=user_text_indexes, label="Сообщения для распределения тональности", filters={"authorId": user_id})],
        "communication.profanity": [quote_source(chats, "Чёрт, опять тест упал")],
        "communication.aggression": [conversation_source(chats, indexes=user_text_indexes, label="Сообщения для проверки угроз", filters={"authorId": user_id})],
        "communication.patterns": [aggregate],
        "communication.keywords": [aggregate],
        "interests": [conversation_source(chats, indexes=user_text_indexes, label="Сообщения для кластеризации интересов", filters={"method": "interests-clustering-v1"})],
        "risk.discovery": [conversation_source(chats, indexes=scanned_indexes, label="Сообщения, проверенные high-recall поиском категорий", filters={"method": "risk-discovery-v1", "mode": "high-recall", "returned": len(discovery_hits)})],
        "risk": [conversation_source(chats, indexes=user_text_indexes, label="Сообщения дополнительного participation-каскада", filters={"method": "risk-cascade-v1"})],
        "identifiers": [conversation_source(chats, indexes=user_text_indexes, label="Речь автора для извлечения контактов", filters={"authorId": user_id, "skipForwarded": True})],
        "links": [conversation_source(chats, indexes=user_text_indexes, label="Речь автора для профиля ссылок", filters={"authorId": user_id, "skipForwarded": True})],
        "links.restricted": [policy_source("restricted_sources.status", "Статус сверки со списком РБ", "Локальная копия списка не загружена; сверка не выполнялась.")],
        "report.llm": [aggregate],
    }
    for index, item in enumerate(interests):
        refs = [quote_source(chats, quote) for quote in item["evidence"]]
        if item["source"] in {"subscriptions", "both"}:
            refs.append(subscription_source("Music Demo" if item["name"] == "музыка" else "Python Belarus"))
        sources[f"interests.{index}"] = refs
    for index, item in enumerate(profile["nlpAnalysis"]["speechPatterns"]):
        sources[f"communication.pattern.{index}"] = [aggregate]
    for index, item in enumerate(profile["nlpAnalysis"]["keywords"]):
        sources[f"communication.keyword.{index}"] = [aggregate]
    discovery_refs_by_category: dict[str, list[dict[str, Any]]] = {}
    all_discovery_refs: list[dict[str, Any]] = []
    for hit in discovery_hits:
        refs = [message_source(chats, 0, hit["messageIndex"], hit["quote"])]
        sources[f"risk.discovery.{hit['id']}"] = refs
        all_discovery_refs.extend(refs)
        discovery_refs_by_category.setdefault(hit["category"], []).extend(refs)
    for category, refs in discovery_refs_by_category.items():
        sources[f"risk.discovery.category.{category}"] = refs
    sources["risk.discovery"] = [sources["risk.discovery"][0], *all_discovery_refs]
    confirmed_refs: list[dict[str, Any]] = []
    for item in risk_categories:
        refs = [quote_source(chats, item["evidence"][0])]
        refs.append(policy_source("legalBasis", "Нормативная база из risk_policy.json", item["legalBasis"]))
        sources[f"risk.{item['category']}"] = refs
        confirmed_refs.extend(refs)
    if confirmed_refs:
        sources["risk.confirmed"] = confirmed_refs
    for group, items in identifiers.items():
        if not isinstance(items, list):
            continue
        sources[f"identifiers.{group}"] = [quote_source(chats, item["examples"][0]) for item in items]
        for index, item in enumerate(items):
            sources[f"identifiers.{group}.{index}"] = [quote_source(chats, item["examples"][0])]
    for index, resource in enumerate(resources):
        sources[f"links.resource.{index}"] = [quote_source(chats, resource["quotes"][0])]

    profile["reportSources"] = sources
    return profile


def main() -> None:
    export, sentiments = build_export()
    profile = build_profile(export, sentiments)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "export.json").write_text(json.dumps(export, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"export: {OUT / 'export.json'}")
    print(f"profile: {OUT / 'profile.json'}")
    print(f"messages: {profile['meta']['processedMessages']}; discovery hits: {profile['riskDiscovery']['returned']}")


if __name__ == "__main__":
    main()
