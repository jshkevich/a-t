"""История профиля из экспорта Telegram (п.2 ТЗ).

Раньше парсер её не читал: профиль отвечал «кто пишет», но не «как человек
менял аккаунт». Здесь извлекается то, что реально есть в файле, без догадок:

- `personal_information` — имя, телефон, день рождения, bio, если раздел
  «Информация об аккаунте» был включён при экспорте;
- `profile_pictures` — сколько аватарок и за какой период (частота смены —
  поведенческий признак, а не украшение);
- `former_usernames` / `username_history` — смена @ника;
- `birthday` — прямой сигнал возраста, если он есть (он же сильнее любых
  текстовых маркеров, которыми занимается `demographics.py`).

Главный инвариант: **нет данных — так и пишем**. Экспорт без раздела
«Информация об аккаунте» — обычный случай, и `available=False` честнее, чем
«изменений не было». Значения не логируются: телефон и день рождения — PII,
они уходят только в ответ владельцу экспорта.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_FIELD_KEYS = (
    "first_name",
    "last_name",
    "phone_number",
    "birthday",
    "bio",
    "about",
    "location",
    "website",
)

_USERNAME_CONTAINERS = ("former_usernames", "username_history", "usernames")
_AVATAR_KEYS = ("profile_pictures", "profile_pictures_history", "avatars")


def _find_key(raw: dict, keys: tuple[str, ...]):
    """Найти значение по ключу в корне и в `personal_information`."""
    if not isinstance(raw, dict):
        return None
    sources = [raw]
    personal = raw.get("personal_information")
    if isinstance(personal, dict):
        sources.append(personal)
    for source in sources:
        for key in keys:
            if key in source and source[key]:
                return source[key]
    return None


def _scalar_fields(personal) -> dict[str, str]:
    fields: dict[str, str] = {}
    if not isinstance(personal, dict):
        return fields
    for key in _FIELD_KEYS:
        value = personal.get(key)
        if isinstance(value, (str, int)) and str(value).strip():
            fields[key] = str(value).strip()[:200]
    # Вложенные блоки (например, birthday {day,month,year}) — собираем строкой.
    birthday = personal.get("birthday")
    if isinstance(birthday, dict):
        parts = [
            str(birthday.get(part)).strip()
            for part in ("day", "month", "year")
            if birthday.get(part)
        ]
        if parts:
            fields["birthday"] = ".".join(parts)
    return fields


def _avatar_dates(pictures) -> tuple[int, str, str]:
    if not isinstance(pictures, list):
        return 0, "", ""
    dates: list[str] = []
    for item in pictures:
        if isinstance(item, dict):
            value = item.get("date") or item.get("created_at")
            if isinstance(value, str) and value.strip():
                dates.append(value.strip())
        elif isinstance(item, str) and item.strip():
            dates.append(item.strip())
    if not dates:
        return len(pictures), "", ""
    ordered = sorted(dates)
    return len(pictures), ordered[0][:10], ordered[-1][:10]


def _usernames(value) -> list[str]:
    result: list[str] = []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return result
    for item in value:
        name = str(item or "").strip().lstrip("@")
        if name and name not in result:
            result.append(name)
    return result[:20]


def extract_profile_history(raw: dict) -> dict:
    """Вернуть dict, совместимый с `ProfileHistoryBlock`."""
    if not isinstance(raw, dict):
        return {"available": False, "note": "Экспорт без информации о профиле."}

    personal = raw.get("personal_information")
    fields = _scalar_fields(personal)
    if not fields:
        # Иногда раздел лежит в корне, а не в personal_information.
        fields = _scalar_fields(
            {
                key: raw.get(key)
                for key in _FIELD_KEYS
                if raw.get(key) is not None
            }
        )

    avatars = _find_key(raw, _AVATAR_KEYS)
    avatar_count, first_date, last_date = _avatar_dates(avatars)

    usernames = _usernames(_find_key(raw, _USERNAME_CONTAINERS))

    notes: list[str] = []
    if fields:
        notes.append("поля профиля из раздела информации об аккаунте")
    if avatar_count:
        notes.append(f"история аватарок: {avatar_count}")
    if usernames:
        notes.append(f"смен username: {len(usernames)}")
    available = bool(fields or avatar_count or usernames)
    if not available:
        return {
            "available": False,
            "fields": {},
            "avatarCount": 0,
            "avatarFirstDate": "",
            "avatarLastDate": "",
            "usernames": [],
            "note": (
                "В экспорте нет раздела «Информация об аккаунте» — история "
                "профиля недоступна. Это ограничение файла, а не отсутствие "
                "изменений."
            ),
        }

    return {
        "available": True,
        "fields": fields,
        "avatarCount": avatar_count,
        "avatarFirstDate": first_date,
        "avatarLastDate": last_date,
        "usernames": usernames,
        "note": "; ".join(notes) + ".",
    }


__all__ = ["extract_profile_history"]
