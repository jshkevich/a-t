"""Аналитика идентификаторов: контакты и ссылки, оставленные автором.

Отвечает на вопрос «оставлял ли человек о себе контактные данные в этом
чате»: телефон, email, адрес, профили соцсетей, другие мессенджеры и
просто ссылки. Считается только речь автора — пересланные сообщения
(forwarded) не приписываются человеку.

Это извлечение, а не вердикт: никаких «вероятностей» здесь нет. Каждый
идентификатор показывается с числом сообщений, датами и цитатой, чтобы
было видно, откуда он взялся. Телефон в подписи коллеги или ссылка в
новости остаются тем, чем были, — упоминанием в тексте автора.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

# Группы в ответе (порядок важен для UI).
GROUPS = ("phones", "emails", "addresses", "socials", "messengers", "links")

_GROUP_BY_KIND = {
    "phone": "phones",
    "email": "emails",
    "address": "addresses",
    "social": "socials",
    "messenger": "messengers",
    "link": "links",
}

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

# Схема или www — явная ссылка. t.me в экспорте часто идёт без схемы.
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'«»]+", re.IGNORECASE)
BARE_TG_RE = re.compile(
    r"(?<![\w./@])t\.me/[A-Za-z0-9_+%\-]{3,}(?:/[A-Za-z0-9_+%\-]+)*",
    re.IGNORECASE,
)
# Голый домен без схемы: «заказал на ozon.ru/product/123». В переписке так
# пишут чаще, чем полным адресом. Список TLD ограничен, чтобы «файл.pdf»
# или «т.е.» не стали ссылками; путь и кириллица не обязательны.
BARE_DOMAIN_RE = re.compile(
    r"(?<![\w./@-])"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"(?:by|ru|com|org|net|io|me|tv|info|pro|site|online|store|shop|club|"
    r"xyz|app|dev|edu|gov|ua|kz|pl|lt|lv|de|uk|eu|co|ai)"
    r"(?:/[^\s<>\"'«»]*)?",
    re.IGNORECASE,
)

# Телефон: цифры с разделителями. Границы — не буквы и не цифры, чтобы не
# выхватить номер из середины идентификатора.
PHONE_RE = re.compile(r"(?<![\w+])\+?\d[\d\s().\-]{7,18}\d(?![\w])")

# Слова рядом с номером, которые подтверждают, что это телефон, а не номер
# заказа/накладной. «Номер» без уточнения сюда не входит: «номер заказа
# 123 456 78 90» — не контакт. Допускаем «мой номер», «номер телефона»,
# «мобильный», «звони», «тел.», «phone».
_PHONE_CUE_RE = re.compile(
    r"(?i)(?:тел(?:ефон)?|моб(?:ильн\w*)?|звон|позвон|phone|tel\b|call|"
    r"whatsapp|viber|telegram|тг|контакт|пиши|связ|"
    r"(?:мой|мобильн\w*|контактн\w*)\s+номер)"
)

# Дата/время: 2026-09-05, 05.09.2026, 12:30. Такие наборы цифр не телефон,
# даже если по длине и разделителям похожи.
_PHONE_DATE_RE = re.compile(
    r"(?i)(?<!\d)(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|"
    r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|"
    r"\d{1,2}:\d{2})(?!\d)"
)

# Коды белорусских мобильных операторов: локальный номер без страны — 9 цифр.
_BY_MOBILE_PREFIXES = {"25", "29", "33", "44"}

# @username без ссылки: засчитываем только рядом со словами о связи, иначе
# это упоминание собеседника, а не контакт автора.
MENTION_RE = re.compile(r"(?<![\w/])@([A-Za-z][A-Za-z0-9_]{4,31})\b")
_MENTION_CUES = (
    "пиши", "пишите", "напиши", "напишите", "телега", "телеграм", "telegram",
    "тг", "связь", "связи", "контакт", "лс", "личк", "dm", "в личку",
)

STREET_RE = re.compile(
    r"\b(?:ул\.|улиц[а-яё]+|проспект[а-яё]*|пр-т|пр\.|переул[а-яё]+|пер\.|бульвар[а-яё]*|б-р|"
    r"шоссе|ш\.|набережн[а-яё]+|наб\.|площад[а-яё]+|пл\.|микрорайон[а-яё]*|мкр\.?|"
    r"район[а-яё]*|р-н)\s+"
    r"(?:им\.\s*)?[А-ЯЁA-Z][\w\-]*(?:\s+[А-ЯЁA-Z][\w\-]*){0,3}"
    r"(?:[,\s]+(?:д\.?|дом)\s*\d+[а-яА-Я]?)?"
    r"(?:[,\s]+(?:кв\.?|квартира)\s*\d+)?",
    re.UNICODE,
)

SOCIAL_HOSTS = (
    "vk.com", "vk.ru", "instagram.com", "tiktok.com", "facebook.com", "fb.com",
    "x.com", "twitter.com", "youtube.com", "youtu.be", "github.com", "ok.ru",
    "linkedin.com", "reddit.com", "pinterest.com", "snapchat.com", "threads.net",
)

MESSENGER_HOSTS = (
    "t.me", "telegram.me", "telegram.dog", "wa.me", "whatsapp.com",
    "discord.gg", "discord.com", "viber.com", "signal.me", "max.ru",
)

_TRAILING = ".,;:!?)]}>»\"'"


def _host(url: str) -> str:
    try:
        parsed = urlsplit(url if "://" in url else f"https://{url}")
    except ValueError:
        return ""
    host = (parsed.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def _classify_link(url: str) -> str:
    host = _host(url)
    if any(host == h or host.endswith("." + h) for h in SOCIAL_HOSTS):
        return "social"
    if any(host == h or host.endswith("." + h) for h in MESSENGER_HOSTS):
        return "messenger"
    return "link"


def _phone_digits(raw: str) -> str:
    return re.sub(r"\D", "", raw)


def _valid_phone(raw: str, context: str = "") -> bool:
    """Похоже ли найденное число на телефон, а не на другой номер.

    Одной длины мало: «2026-09-05 12:00» — 12 цифр с разделителями, «1234
    5678 9012» — карта, «123 456 78 90» — номер заказа. Поэтому проверяются
    структура, длина по формату и слова-подсказки рядом.

    Телефон принимается, если:
    - международный (`+`), 10–15 цифр;
    - российский/казахстанский местный: 11 цифр и начинается с 7/8;
    - локальный: 10 цифр, и рядом есть слово о связи/телефоне;
    - белорусский мобильный: 9 цифр, код оператора 25/29/33/44 и слово рядом.

    Всё остальное — не телефон. Лучше пропустить спорный номер, чем выдать
    номер заказа за контакт: блок называется «контакты автора».
    """
    raw = str(raw or "").strip()
    if not raw or "/" in raw or ":" in raw:
        return False
    if _PHONE_DATE_RE.search(raw):
        return False

    digits = _phone_digits(raw)
    if not (9 <= len(digits) <= 15):
        return False
    if not digits.strip("0"):
        return False

    has_plus = raw.startswith("+")
    has_paren = "(" in raw or ")" in raw
    groups = [part for part in re.split(r"[\s().\-]+", raw.lstrip("+")) if part]
    if len(groups) > 1 and max(len(part) for part in groups) > 6:
        return False
    # 4-4-4 без «+» — это номер карты/счёта, а не телефон.
    if not has_plus and len(groups) == 3 and all(len(part) == 4 for part in groups):
        return False

    cue = bool(_PHONE_CUE_RE.search(context or ""))

    if len(digits) == 9:
        # Белорусский локальный без страны: 29 123-45-67.
        return cue and digits[:2] in _BY_MOBILE_PREFIXES
    if len(digits) == 10:
        # Локальный 10-значный номер без кода страны неотличим от заказа
        # без контекста, поэтому требуем слово о телефоне.
        return cue
    if len(digits) == 11:
        # 8XXXXXXXXXX / 7XXXXXXXXXX — сильный формат сам по себе.
        return digits[0] in "78" or has_plus
    if 12 <= len(digits) <= 15:
        # Международный формат: +375…, +380… и т.п. Без «+» допускаем
        # только белорусский 375 + 9 цифр и при наличии слова-подсказки.
        if has_plus:
            return True
        return bool(cue and digits.startswith("375"))
    return False


def _scan_message(text: str) -> list[tuple[str, str, str]]:
    """(kind, отображаемое значение, ключ дедупликации) из одного сообщения."""
    found: list[tuple[str, str, str]] = []
    masked = text

    for match in EMAIL_RE.finditer(text):
        value = match.group(0)
        found.append(("email", value, value.lower()))
        masked = masked.replace(value, " " * len(value))

    for match in URL_RE.finditer(text):
        value = match.group(0).rstrip(_TRAILING)
        if len(value) < 6:
            continue
        found.append((_classify_link(value), value, value.lower().rstrip("/")))
        masked = masked.replace(match.group(0), " " * len(match.group(0)))

    for match in BARE_TG_RE.finditer(masked):
        value = match.group(0).rstrip(_TRAILING)
        found.append(("messenger", value, value.lower()))
        masked = masked[: match.start()] + " " * (match.end() - match.start()) + masked[match.end():]

    for match in BARE_DOMAIN_RE.finditer(masked):
        value = match.group(0).rstrip(_TRAILING)
        # Одиночный домен без пути — тоже ссылка («нашёл на kufar.by»),
        # но совсем короткие строки пропускаем: это скорее аббревиатура.
        if len(value) < 6:
            continue
        found.append((_classify_link(value), value, value.lower().rstrip("/")))
        masked = masked[: match.start()] + " " * (match.end() - match.start()) + masked[match.end():]

    lowered = text.lower()
    if any(cue in lowered for cue in _MENTION_CUES):
        for match in MENTION_RE.finditer(masked):
            nick = match.group(1)
            value = f"@{nick}"
            found.append(("messenger", value, f"tg:{nick.lower()}"))
            masked = masked[: match.start()] + " " * (match.end() - match.start()) + masked[match.end():]

    for match in PHONE_RE.finditer(masked):
        raw = match.group(0).strip()
        if not _valid_phone(raw, text):
            continue
        found.append(("phone", re.sub(r"\s+", " ", raw), _phone_digits(raw)))
        masked = masked[: match.start()] + " " * (match.end() - match.start()) + masked[match.end():]

    for match in STREET_RE.finditer(text):
        value = re.sub(r"\s+", " ", match.group(0)).strip().rstrip(".,;:")
        if len(value) < 6:
            continue
        found.append(("address", value, value.lower()))

    return found


def extract_identifiers(
    messages: list[str],
    dates: list | None = None,
    forwarded: list[bool] | None = None,
) -> dict:
    """Идентификаторы из сообщений автора.

    messages — только речь автора; forwarded — флаги пересланных сообщений
    параллельно messages (такие сообщения пропускаются).
    """
    items: dict[tuple[str, str], dict] = {}
    scanned = 0
    skipped = 0

    for index, text in enumerate(messages):
        if forwarded and index < len(forwarded) and forwarded[index]:
            skipped += 1
            continue
        scanned += 1
        raw_date = dates[index] if dates and index < len(dates) else ""
        date = str(raw_date or "")

        seen_in_message: set[tuple[str, str]] = set()
        for kind, value, norm in _scan_message(str(text or "")):
            key = (kind, norm)
            if key in seen_in_message:
                continue
            seen_in_message.add(key)
            item = items.get(key)
            if item is None:
                item = items[key] = {
                    "kind": kind,
                    "value": value,
                    "count": 0,
                    "firstSeen": "",
                    "lastSeen": "",
                    "examples": [],
                }
            item["count"] += 1
            # Показываем самую длинную форму: «+375 (29) 123-45-67» полезнее,
            # чем обрезанная копия из другого сообщения.
            if len(value) > len(item["value"]):
                item["value"] = value
            if date:
                if not item["firstSeen"] or date < item["firstSeen"]:
                    item["firstSeen"] = date
                if not item["lastSeen"] or date > item["lastSeen"]:
                    item["lastSeen"] = date
            if len(item["examples"]) < 2:
                quote = re.sub(r"\s+", " ", str(text)).strip()[:200]
                if quote and quote not in item["examples"]:
                    item["examples"].append(quote)

    blocks: dict[str, list[dict]] = {group: [] for group in GROUPS}
    for item in items.values():
        group = _GROUP_BY_KIND[item["kind"]]
        blocks[group].append(item)

    for group in GROUPS:
        blocks[group].sort(key=lambda it: (-it["count"], it["value"]))

    blocks["total"] = sum(len(blocks[group]) for group in GROUPS)
    blocks["scannedMessages"] = scanned
    blocks["skippedForwarded"] = skipped
    if not blocks["total"]:
        # Пустой блок — честный ответ «контактов не оставлял», а не догадка.
        return {"total": 0, "scannedMessages": scanned, "skippedForwarded": skipped,
                **{group: [] for group in GROUPS}}
    return blocks
