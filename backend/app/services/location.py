"""Модуль предполагаемого местоположения (P0).

Источники сигналов (по приоритету):
1. Явные само-указания: "я из X", "живу в X", "я в X", "г. X".
2. Упоминание города из встроенного газетира в тексте.
3. NER LOC/GPE через spaCy (если модель доступна) — как подтверждение.
4. Язык текста (ru -> русскоязычная аудитория) — только слабый сигнал.

Всегда возвращает evidence (цитаты) и честную уверенность.
Никогда не "угадывает" город без упоминания.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Встроенный газетир: крупнейшие города RU + ближнее зарубежье + мировые.
# Хранится в коде bewustно, чтобы не тянуть внешний датасет.
CITIES = [
    "Москва", "Санкт-Петербург", "Новосибирск", "Екатеринбург", "Казань",
    "Нижний Новгород", "Самара", "Омск", "Челябинск", "Ростов-на-Дону",
    "Уфа", "Красноярск", "Воронеж", "Пермь", "Волгоград", "Краснодар",
    "Сочи", "Саратов", "Тюмень", "Иркутск", "Владивосток", "Хабаровск",
    "Калининград", "Минск", "Киев", "Алматы", "Ташкент", "Баку",
    "Тбилиси", "Ереван", "Астана", "Бишкек", "Кишинёв", "Рига",
    "Вильнюс", "Таллин", "Берлин", "Париж", "Лондон", "Нью-Йорк",
    "Стамбул", "Дубай", "Пхукет", "Бали",
]

_NOISE_CITY_WORDS = {
    "начале", "конце", "этом", "таком", "другом", "общем", "целом",
    "школе", "универе", "институте", "доме", "гостях", "пути", "связи",
    "деле", "шоке", "слезах", "итоге", "курсе", "поиске", "отпуске",
    "декрете", "армии", "больнице", "тюрьме", "бане", "настроении",
    "форме", "порядке", "сети", "теме", "чате", "группе", "канале",
    "эфире", "моменте", "возрасте", "детстве", "юности", "молодости",
    "сознании", "памяти", "теории", "практике", "реальности", "жизни",
    "мире", "стране", "работе", "офисе", "центре", "парке", "кафе",
    "магазине", "кино", "театре", "пробке", "очереди", "дороге",
    "поезде", "самолёте", "машине", "лифте", "комнате", "кухне",
    "постели", "кровати", "небе", "раю", "аду",
}


def _looks_like_place(name: str) -> bool:
    """Похоже ли слово на топоним, а не на глагол или обычное слово.

    «Я в Казани» — место, «я в слезах» — нет. Без этой проверки шаблон
    «я в <слово>» объявлял городом любое слово: «я в шоке», «я в итоге»,
    «я в слезах» давали локацию с уверенностью 0.6.

    Одной заглавной буквы недостаточно: NER-модель принимала за город
    «Перестань» и «Стоит» — глаголы в начале предложения. Поэтому сначала
    смотрим морфологию: глагол/инфинитив отбрасывается, топоним (`Geox`)
    принимается, имя собственное (`Name`) — тоже, а незнакомое
    существительное — только с заглавной. Так «Барановичи» (нет в газетире,
    но существительное) остаются городом, а «Перестань» — нет.
    """
    if not name:
        return False
    value = str(name).strip(".,!?:;\"'()[]")
    if not value or value.lower() in _NOISE_CITY_WORDS:
        return False
    try:
        from app.nlp.preprocess import get_morph

        parse = get_morph().parse(value)[0]
        grammemes = parse.tag.grammemes
        if "VERB" in grammemes or "INFN" in grammemes:
            return False
        if grammemes & {"Geox", "Name"}:
            return True
        if "NOUN" in grammemes:
            return value[:1].isupper()
    except Exception:
        pass
    # Морфология недоступна: остаётся осторожная эвристика по заглавной.
    return value[:1].isupper()


_STREET_PREFIX_RE = re.compile(
    r"(?i)^(?:ул\.?|улица|улицы|улице|проспект|просп\.?|пр-т|переулок|"
    r"пер\.?|шоссе|набережная|наб\.?|бульвар|б-р|площадь|пл\.?|"
    r"микрорайон|мкр\.?|квартал)\s+"
)
_STREET_BEFORE_RE = re.compile(
    r"(?i)(?:^|\s)(?:ул\.?|улица|улицы|улице|проспект|просп\.?|пр-т|"
    r"переулок|пер\.?|шоссе|набережная|наб\.?|бульвар|б-р|площадь|"
    r"пл\.?|микрорайон|мкр\.?|квартал)\s*\.?\s*$"
)
_HOUSE_AFTER_RE = re.compile(
    r"(?i)^\s*[,;]?\s*(?:\d{1,4}|(?:д|дом|кв|квартира|стр|строение)\.?\s*\d{1,4})\b"
)


def _quote_name_position(name: str, quote: str) -> int:
    """Позиция топонима в цитате с учётом падежей; -1, если его нет."""
    direct = str(quote or "").casefold().find(str(name or "").casefold())
    if direct >= 0:
        return direct
    try:
        from app.nlp.preprocess import get_morph

        morph = get_morph()
        name_tokens = re.findall(r"[А-ЯЁA-Zа-яёa-z]+(?:-[А-ЯЁA-Zа-яёa-z]+)*", str(name or ""))
        wanted = {morph.parse(token)[0].normal_form.casefold() for token in name_tokens}
        if not wanted:
            return -1
        first = -1
        quote_norms = set()
        for match in re.finditer(r"[А-ЯЁA-Zа-яёa-z]+(?:-[А-ЯЁA-Zа-яёa-z]+)*", str(quote or "")):
            normal = morph.parse(match.group(0))[0].normal_form.casefold()
            quote_norms.add(normal)
            if normal in wanted and first < 0:
                first = match.start()
        return first if wanted.issubset(quote_norms) else -1
    except Exception:
        return -1


def is_plausible_location(name: str, quote: str = "") -> bool:
    """Топоним, а не название улицы или выдуманный по адресу город.

    spaCy и LLM могут пометить «Ленина» в «живу на ул. Ленина» как Geox.
    Морфология это пропускает, поэтому отдельно проверяем адресный контекст.
    Если цитата дана, название места обязано встречаться в ней с учётом
    падежей: «Минск» по фразе про улицу Ленина не возвращается.
    """
    value = str(name or "").strip(".,!?:;\"'()[]")
    if not value or not _looks_like_place(value):
        return False
    if _STREET_PREFIX_RE.match(value):
        return False
    text = str(quote or "")
    position = _quote_name_position(value, text) if text else -1
    if text and position < 0:
        return False
    if position >= 0:
        before = text[:position]
        after = text[position + len(value):]
        if _STREET_BEFORE_RE.search(before) or _HOUSE_AFTER_RE.match(after):
            return False
    return True


def _canon_city(raw: str) -> str:
    """Нормализация падежа («Казани» -> «Казань») через pymorphy, иначе как есть."""
    text = (raw or "").strip(".,!?:;\"'()[]")
    if not text:
        return text
    lowers = {c.lower(): c for c in CITIES}
    if text.lower() in lowers:
        return lowers[text.lower()]
    try:
        from app.nlp.preprocess import get_morph

        parse = get_morph().parse(text)[0]
        norm = parse.normal_form
        if norm.lower() in lowers:
            return lowers[norm.lower()]
        # Города вне газетира тоже приводим к именительному падежу:
        # «родом из Гомеля» — это Гомель, а не «Гомеля». Только Geox, чтобы
        # имена людей не превращались в топонимы.
        if "Geox" in parse.tag.grammemes:
            return norm.capitalize()
        # Эвристика для женского рода на -и: Казани -> Казань
        if text.lower().endswith("и") and (text.lower()[:-1] + "ь") in lowers:
            return lowers[text.lower()[:-1] + "ь"]
    except Exception:
        pass
    return text[:60]


_SELF_PATTERN_SPECS = [
    (re.compile(r"(?i)\b(?:живу|проживаю)\s+в\s+([А-ЯЁA-Z][\w\-ёЁ]+)"), 0.85),
    (re.compile(r"(?i)\bпереехал[а]?\s+в\s+([А-ЯЁA-Z][\w\-ёЁ]+)"), 0.8),
    (re.compile(r"(?i)\bродом\s+из\s+([А-ЯЁA-Z][\w\-ёЁ]+)"), 0.8),
    (re.compile(r"(?i)\bя\s+(?:сам[а]?\s+)?из\s+([А-ЯЁA-Z][\w\-ёЁ]+)"), 0.8),
    (re.compile(r"(?i)\bг\.\s*([А-ЯЁA-Z][\w\-ёЁ]+)"), 0.75),
    (re.compile(r"(?i)\bгород\s+([А-ЯЁA-Z][\w\-ёЁ]+)"), 0.75),
    (re.compile(r"(?i)\bя\s+в\s+([А-ЯЁA-Z][\w\-ёЁ]{2,})"), 0.6),
    (re.compile(r"(?i)\bлечу\s+в\s+([А-ЯЁA-Z][\w\-ёЁ]+)"), 0.45),
]

MAX_LOCATIONS = 5


def _add_location(
    bucket: dict[str, dict],
    name: str,
    confidence: float,
    quote: str,
    method: str,
) -> None:
    """Добавить место в общий список, не теряя более сильное свидетельство.

    Одно и то же место может встретиться и в само-указании, и в газетире.
    Храним максимум уверенности, до двух разных цитат и сильнейший способ:
    «живу в Минске» не должно понижаться до простого упоминания.
    """
    key = name.lower()
    entry = bucket.get(key)
    if entry is None:
        bucket[key] = {
            "name": name[:60],
            "confidence": round(min(0.95, confidence), 2),
            "evidence": [quote] if quote else [],
            "method": method,
            "mentions": 1,
        }
        return
    entry["mentions"] += 1
    entry["confidence"] = round(min(0.95, max(entry["confidence"], confidence) + 0.02), 2)
    if quote and quote not in entry["evidence"] and len(entry["evidence"]) < 2:
        entry["evidence"].append(quote)
    # Сильнейший способ остаётся в поле method: self-mention > gazetteer > ner.
    order = {"self-mention": 3, "gazetteer": 2, "ner": 1}
    if order.get(method, 0) > order.get(entry["method"].split("+")[0], 0):
        entry["method"] = method


def _collect_self_mentions(messages: list[str], bucket: dict[str, dict]) -> None:
    """Все само-указания («живу в …», «я из …»), а не только первое.

    Раньше возвращалось одно место, и «живу в Минске, родом из Гомеля»
    теряло второе. Теперь оба факта видны, но более сильный источник
    («живу») стоит выше простого упоминания.
    """
    known = {city.lower() for city in CITIES}
    for msg in messages[-500:]:
        text = str(msg or "")
        if not text:
            continue
        for pattern, base in _SELF_PATTERN_SPECS:
            for match in pattern.finditer(text):
                cand = match.group(1).strip(".,!?:;\"'()[]")
                if len(cand) < 3 or cand.lower() in _NOISE_CITY_WORDS:
                    continue
                canon = _canon_city(cand)
                known_city = canon.lower() in known
                if not known_city and not is_plausible_location(cand, text):
                    continue
                confidence = base + (0.05 if known_city else 0.0)
                _add_location(
                    bucket,
                    canon,
                    confidence,
                    text.strip()[:220],
                    "self-mention",
                )


def _collect_gazetteer_mentions(messages: list[str], bucket: dict[str, dict]) -> None:
    """Все города газетира с частотами и первой цитатой каждого."""
    city_lowers = {c.lower(): c for c in CITIES}
    counts: dict[str, int] = {}
    quotes: dict[str, str] = {}
    for msg in messages[-500:]:
        low = str(msg or "").lower()
        for clow, canon in city_lowers.items():
            # границы слов, дефис учитываем
            if re.search(r"(?i)(?<![\w\-])" + re.escape(clow) + r"(?![\w\-])", low):
                counts[canon] = counts.get(canon, 0) + 1
                if canon not in quotes:
                    quotes[canon] = str(msg).strip()[:220]
    for canon, count in counts.items():
        # Простое упоминание слабее само-указания; повтор в переписке
        # немного усиливает, но потолок 0.8 не даёт обогнать «живу в …».
        confidence = min(0.55 + 0.05 * (count - 1), 0.8)
        _add_location(bucket, canon, confidence, quotes.get(canon, ""), "gazetteer")


def _ner_locations(messages: list[str]) -> list[str]:
    try:
        from app.services.analysis import get_model

        nlp = get_model("nlp")
    except Exception:
        return []
    if nlp is None:
        return []
    try:
        doc = nlp(" ".join(str(m) for m in messages[-50:])[:4000])
        locs = []
        for ent in getattr(doc, "ents", []):
            if ent.label_ in {"LOC", "GPE"}:
                name = ent.text.strip()
                if len(name) > 2:
                    locs.append(name)
        return locs[:10]
    except Exception:
        logger.exception("NER location extraction failed")
        return []


def _apply_ner(
    bucket: dict[str, dict], messages: list[str], names: list[str]
) -> None:
    """Подтвердить известные места и добавить найденные NER (слабее правил)."""
    if not names:
        return
    known = {city.lower() for city in CITIES}
    for name in names:
        cleaned = str(name or "").strip(".,!?:;\"'()[]")
        if len(cleaned) < 3 or cleaned.lower() in _NOISE_CITY_WORDS:
            continue
        canon = _canon_city(cleaned)
        key = canon.lower()
        quote = ""
        for message in messages[-50:]:
            if cleaned.lower() in str(message).lower():
                quote = str(message).strip()[:220]
                break
        if key not in known and not is_plausible_location(cleaned, quote):
            continue
        if key in bucket:
            bucket[key]["confidence"] = round(
                min(0.95, bucket[key]["confidence"] + 0.05), 2
            )
            # +ner дописываем только к газетиру: само-указание остаётся
            # self-mention, иначе ломается публичное значение method.
            if str(bucket[key]["method"]).startswith("gazetteer") and not str(
                bucket[key]["method"]
            ).endswith("+ner"):
                bucket[key]["method"] += "+ner"
            continue
        _add_location(bucket, canon, 0.35, quote, "ner")


def detect_location(messages: list[str], language: str = "unknown") -> dict:
    msgs = [str(m) for m in (messages or []) if str(m or "").strip()]
    if not msgs:
        return {
            "value": "Не определено (нет сообщений)",
            "confidence": 0.0,
            "evidence": [],
            "method": "no-data",
            "locations": [],
        }

    bucket: dict[str, dict] = {}
    _collect_self_mentions(msgs, bucket)
    _collect_gazetteer_mentions(msgs, bucket)
    _apply_ner(bucket, msgs, _ner_locations(msgs))

    ordered = sorted(
        bucket.values(),
        key=lambda item: (-item["confidence"], -item["mentions"], -len(item["name"])),
    )[:MAX_LOCATIONS]
    if ordered:
        primary = ordered[0]
        return {
            "value": primary["name"][:60],
            "confidence": primary["confidence"],
            "evidence": primary["evidence"],
            "method": primary["method"],
            "locations": ordered,
        }

    # Только слабый языковой сигнал — город не называем
    if language == "ru":
        return {
            "value": "Не определён (русскоязычная аудитория, гео-упоминаний нет)",
            "confidence": 0.0,
            "evidence": [],
            "method": "language-only",
            "locations": [],
        }
    return {
        "value": "Не определено (нет гео-упоминаний)",
        "confidence": 0.0,
        "evidence": [],
        "method": "none",
        "locations": [],
    }


# ---------------------------------------------------------------------------
# Часовой пояс по активности (п.3 ТЗ)
# ---------------------------------------------------------------------------

# Часовой пояс определяется по найденному месту, а не спрашивается у человека:
# профиль уже знает город, а пояс города — факт из базы IANA. Пары «город →
# зона» хранятся в коде, потому что газетир тоже здесь: внешний датасет ради
# 60 городов не нужен.
#
# В России несколько зон, поэтому соответствие не «Россия → Москва», а по
# каждому городу. Для страны без однозначной зоны (Россия, США) зоны нет:
# молчаливая подстановка Москвы для Владивостока — ошибка на 7 часов.
CITY_TIMEZONES: dict[str, str] = {
    "москва": "Europe/Moscow",
    "санкт-петербург": "Europe/Moscow",
    # Разговорные названия: «я в Питере» нормализуется в «Питер».
    "питер": "Europe/Moscow",
    "спб": "Europe/Moscow",
    "нижний новгород": "Europe/Moscow",
    "воронеж": "Europe/Moscow",
    "краснодар": "Europe/Moscow",
    "сочи": "Europe/Moscow",
    "ростов-на-дону": "Europe/Moscow",
    "тверь": "Europe/Moscow",
    "тула": "Europe/Moscow",
    "ярославль": "Europe/Moscow",
    "калининград": "Europe/Kaliningrad",
    "самара": "Europe/Samara",
    "саратов": "Europe/Saratov",
    "волгоград": "Europe/Volgograd",
    "уфа": "Asia/Yekaterinburg",
    "екатеринбург": "Asia/Yekaterinburg",
    "челябинск": "Asia/Yekaterinburg",
    "омск": "Asia/Omsk",
    "новосибирск": "Asia/Novosibirsk",
    "красноярск": "Asia/Krasnoyarsk",
    "иркутск": "Asia/Irkutsk",
    "хабаровск": "Asia/Vladivostok",
    "владивосток": "Asia/Vladivostok",
    # Беларусь
    "минск": "Europe/Minsk",
    "гомель": "Europe/Minsk",
    "брест": "Europe/Minsk",
    "гродно": "Europe/Minsk",
    "витебск": "Europe/Minsk",
    "могилёв": "Europe/Minsk",
    "могилев": "Europe/Minsk",
    "бобруйск": "Europe/Minsk",
    "барановичи": "Europe/Minsk",
    # Ближнее зарубежье
    "киев": "Europe/Kyiv",
    "алматы": "Asia/Almaty",
    "астана": "Asia/Almaty",
    "ташкент": "Asia/Tashkent",
    "баку": "Asia/Baku",
    "тбилиси": "Asia/Tbilisi",
    "ереван": "Asia/Yerevan",
    "бишкек": "Asia/Bishkek",
    "кишинёв": "Europe/Chisinau",
    "кишинев": "Europe/Chisinau",
    "рига": "Europe/Riga",
    "вильнюс": "Europe/Vilnius",
    "таллин": "Europe/Tallinn",
    # Дальнее зарубежье
    "берлин": "Europe/Berlin",
    "париж": "Europe/Paris",
    "лондон": "Europe/London",
    "нью-йорк": "America/New_York",
    "стамбул": "Europe/Istanbul",
    "дубай": "Asia/Dubai",
    "пхукет": "Asia/Bangkok",
    "бали": "Asia/Makassar",
}

# Страны, у которых одна часовая зона. Для остальных (Россия, США, Канада)
# записи нет: выбрать столицу значит поставить неверный пояс.
COUNTRY_TIMEZONES: dict[str, str] = {
    "беларусь": "Europe/Minsk",
    "белоруссия": "Europe/Minsk",
    "украина": "Europe/Kyiv",
    "польша": "Europe/Warsaw",
    "литва": "Europe/Vilnius",
    "латвия": "Europe/Riga",
    "эстония": "Europe/Tallinn",
    "молдова": "Europe/Chisinau",
    "грузия": "Asia/Tbilisi",
    "армения": "Asia/Yerevan",
    "азербайджан": "Asia/Baku",
    "узбекистан": "Asia/Tashkent",
    "киргизия": "Asia/Bishkek",
    "казахстан": "Asia/Almaty",
    "турция": "Europe/Istanbul",
    "германия": "Europe/Berlin",
    "франция": "Europe/Paris",
    "великобритания": "Europe/London",
    "оаэ": "Asia/Dubai",
    "таиланд": "Asia/Bangkok",
}

_OFFSET_RE = re.compile(r"([+-])(\d{2}):?(\d{2})\s*$")


def timezone_for_place(name: str) -> str | None:
    """IANA-зона по названию места или None, если место неизвестно/неоднозначно.

    Падеж нормализуется тем же `_canon_city`, что и локация, поэтому «из
    Гомеля» и «Гомель» дают одну зону. Для составных названий («Ростов-на-
    Дону») сначала ищется точное совпадение, затем — по вхождению, чтобы
    «Нижний Новгород» не свёлся к «Новгороду».
    """
    key = _canon_city(str(name or "")).lower().strip()
    if not key:
        return None
    if key in CITY_TIMEZONES:
        return CITY_TIMEZONES[key]
    if key in COUNTRY_TIMEZONES:
        return COUNTRY_TIMEZONES[key]
    # Город с уточнением: «Минск (Беларусь)», «Москва, Россия».
    for city, zone in CITY_TIMEZONES.items():
        if re.search(r"(?<![\w-])" + re.escape(city) + r"(?![\w-])", key):
            return zone
    for country, zone in COUNTRY_TIMEZONES.items():
        if country in key:
            return zone
    return None


def _zone_offset(zone: str, reference: date | None = None) -> int | None:
    """Смещение UTC зоны на дату переписки (летом и зимой оно разное).

    Опорная точка — полдень, чтобы не попасть ровно на момент перехода на
    летнее время. Если `zoneinfo` недоступен или зона не найдена — None, а
    не догадка.
    """
    try:
        from datetime import date as _date
        from datetime import datetime, time
        from zoneinfo import ZoneInfo

        day = reference or _date.today()
        moment = datetime.combine(day, time(12, 0), tzinfo=ZoneInfo(zone))
        offset = moment.utcoffset()
        if offset is None:
            return None
        return int(round(offset.total_seconds() / 3600.0))
    except Exception:
        logger.exception("Не удалось определить смещение зоны %s", zone)
        return None


def _explicit_offsets(raw_dates) -> list[float]:
    """Смещения UTC, если даты в экспорте записаны с явным offset.

    Telegram Desktop обычно пишет naive-время («2023-05-01T12:34:56»), но
    некоторые клиенты/парсеры оставляют «+03:00». Только такой формат даёт
    настоящий абсолютный часовой пояс: по naive-времени его вывести нельзя,
    и подменять догадкой не нужно.
    """
    offsets: list[float] = []
    for value in raw_dates or []:
        if not isinstance(value, str):
            continue
        match = _OFFSET_RE.search(value.strip())
        if not match:
            continue
        sign = 1.0 if match.group(1) == "+" else -1.0
        offsets.append(sign * (int(match.group(2)) + int(match.group(3)) / 60.0))
    return offsets


def _quiet_window(hourly) -> tuple[int, int, float] | None:
    """Шестичасовое окно минимума сообщений: (начало, конец, контраст).

    Сглаживание по кругу: одиночный «ночной» час не должен задавать окно.
    None — данных мало или активность равномерна настолько, что окно
    ничего не значит.
    """
    counts = [int(value or 0) for value in (hourly or [])]
    if len(counts) < 24:
        counts = (counts + [0] * 24)[:24]
    total = sum(counts)
    if total < 20:
        return None
    smooth = [
        (counts[(hour - 1) % 24] + counts[hour] + counts[(hour + 1) % 24]) / 3.0
        for hour in range(24)
    ]
    best_start, best_sum = 0, float("inf")
    for start in range(24):
        window = sum(smooth[(start + step) % 24] for step in range(6))
        if window < best_sum:
            best_start, best_sum = start, window
    end = (best_start + 6) % 24
    average_window = total / 24.0 * 6.0
    contrast = 1.0 - best_sum / average_window if average_window > 0 else 0.0
    return best_start, end, max(0.0, min(1.0, contrast))


def _format_offset(hours: int) -> str:
    return f"UTC{hours:+d}"


def _location_candidates(locations) -> list[tuple[str, float]]:
    """Пары (место, уверенность) по убыванию уверенности.

    Принимает и `LocationCandidate`-словари, и просто строки: функция выше
    вызывается из анализа, тестов и отчёта, и требовать один тип ради
    удобства вызывающего не стоит.
    """
    result: list[tuple[str, float]] = []
    for item in locations or []:
        if isinstance(item, dict):
            name = str(item.get("name") or "").strip()
            try:
                confidence = float(item.get("confidence") or 0.0)
            except (TypeError, ValueError):
                confidence = 0.0
        else:
            name = str(item or "").strip()
            confidence = 0.5
        if name:
            result.append((name, max(0.0, min(1.0, confidence))))
    result.sort(key=lambda pair: -pair[1])
    return result


def estimate_timezone(
    raw_dates=None,
    hourly=None,
    user_offset: int | None = None,
    locations=None,
    reference=None,
) -> dict:
    """Часовой пояс: из дат с offset, иначе по найденному месту, иначе «тихие часы».

    Приоритет источников:

    1. явный offset в датах сообщений — это данные, а не догадка;
    2. **пояс найденного места**: профиль уже определил город, а зона города —
       факт из базы IANA. Смещение считается на дату последнего сообщения,
       поэтому летнее время учитывается (`zoneinfo`);
    3. `USER_UTC_OFFSET` из настроек установки — только если место не дало
       однозначного пояса (например, найден только «Россия»: зон несколько,
       и подставлять Москву нельзя). Ручного выбора в интерфейсе больше нет;
    4. иначе — только «тихие часы» и честное `timezoneOffsetHours=None`.

    Пояс не угадывается по языку: UTC+3 — это и Минск, и Стамбул. Если место
    не найдено, абсолютного пояса нет.
    """
    offsets = _explicit_offsets(raw_dates)
    if offsets:
        rounded = [round(item) for item in offsets]
        offset = max(set(rounded), key=rounded.count)
        share = rounded.count(offset) / len(rounded)
        confidence = round(min(0.95, 0.4 + 0.5 * share), 2)
        note = (
            f"Смещение {_format_offset(int(offset))} взято из дат сообщений "
            f"({share:.0%} дат с явным offset)."
        )
        zone = None
        for name, _confidence in _location_candidates(locations):
            zone = timezone_for_place(name)
            if zone:
                break
        if zone:
            note += f" Найденное место соответствует зоне {zone}."
        if user_offset is not None and round(user_offset) != offset:
            note += (
                f" Настройка установки {_format_offset(user_offset)} "
                "расходится с данными — приоритет у данных."
            )
        return {
            "timezoneOffsetHours": int(offset),
            "timezoneConfidence": confidence,
            "timezoneNote": note,
            "timezoneZone": zone or "",
        }

    # Пояс по месту: это основной источник после явного offset.
    for place, place_confidence in _location_candidates(locations):
        zone = timezone_for_place(place)
        if not zone:
            continue
        offset = _zone_offset(zone, reference)
        if offset is None:
            continue
        confidence = round(min(0.9, 0.45 + 0.45 * place_confidence), 2)
        note = (
            f"Пояс {zone} ({_format_offset(offset)}) — по найденному месту "
            f"«{place}»."
        )
        window = _quiet_window(hourly)
        if window is not None:
            quiet_start, quiet_end, contrast = window
            utc_start = (quiet_start - offset) % 24
            utc_end = (quiet_end - offset) % 24
            note += (
                f" Тихие часы {quiet_start:02d}:00–{quiet_end:02d}:00 по этому "
                f"поясу (в UTC {utc_start:02d}:00–{utc_end:02d}:00)."
            )
            confidence = round(min(0.9, confidence + 0.05 * contrast), 2)
        return {
            "timezoneOffsetHours": int(offset),
            "timezoneConfidence": confidence,
            "timezoneNote": note,
            "timezoneZone": zone,
        }

    window = _quiet_window(hourly)
    if user_offset is not None:
        offset = int(user_offset)
        if window is None:
            return {
                "timezoneOffsetHours": offset,
                "timezoneConfidence": 0.4,
                "timezoneNote": (
                    f"Пояс {_format_offset(offset)} задан настройкой установки: "
                    "место не найдено или у него несколько часовых зон. "
                    "Сообщений с датами мало, поэтому окно активности не "
                    "строится — пояс не подтверждён данными."
                ),
                "timezoneZone": "",
            }
        quiet_start, quiet_end, contrast = window
        # Время в экспорте — локальное для владельца аккаунта, поэтому окно
        # уже в его поясе; в UTC переводим для справки.
        utc_start = (quiet_start - offset) % 24
        utc_end = (quiet_end - offset) % 24
        confidence = round(min(0.9, 0.5 + 0.4 * contrast), 2)
        return {
            "timezoneOffsetHours": offset,
            "timezoneConfidence": confidence,
            "timezoneNote": (
                f"Пояс {_format_offset(offset)} задан настройкой установки: "
                "место не найдено или у него несколько часовых зон. "
                f"Тихие часы {quiet_start:02d}:00–{quiet_end:02d}:00 по этому "
                f"поясу (в UTC {utc_start:02d}:00–{utc_end:02d}:00)."
            ),
            "timezoneZone": "",
        }

    if window is None:
        return {
            "timezoneOffsetHours": None,
            "timezoneConfidence": 0.0,
            "timezoneNote": (
                "Место не определено, дат с явным смещением нет — часовой "
                "пояс не оценивается."
            ),
            "timezoneZone": "",
        }

    quiet_start, quiet_end, contrast = window
    # Контраст — мера, насколько «тихие» часы действительно тихие: при
    # равномерной активности окно ничего не значит.
    confidence = round(max(0.0, min(0.5, 0.5 * contrast)), 2)
    return {
        "timezoneOffsetHours": None,
        "timezoneConfidence": confidence,
        "timezoneNote": (
            f"Тихие часы {quiet_start:02d}:00–{quiet_end:02d}:00. Место не "
            "определено, поэтому абсолютный часовой пояс не выводится; это "
            "признак режима дня, а не геолокация."
        ),
        "timezoneZone": "",
    }
