"""Экспорт отчёта в DOCX и PDF.

Текст отчёта собирает `services/report.py`; здесь он раскладывается в
документ. Правила те же, что в UI: сводка, детали, категории риска,
контакты, ресурсы ссылок и безопасные координаты источников. Правовая база,
вероятностный дисклеймер, тексты цитат и report-level дисклеймер в файл не
попадают. Ничего не досчитывается и не додумывается — в документ попадают
только уже посчитанные факты профиля.
Известные телефоны и дата рождения удаляются на границе модели документа,
поэтому DOCX и PDF используют один и тот же отфильтрованный текст.

Кириллица требует встроенного TTF-шрифта: у reportlab нет русских встроенных
шрифтов, а Helvetica выводит вместо букв пустые прямоугольники. Шрифт
DejaVu ставится в образ (`fonts-dejavu-core`), локально ищется системный.
"""

from __future__ import annotations

import io
import logging
import os
import re
from datetime import date

logger = logging.getLogger(__name__)

SEVERITY_RU = {
    "critical": "критическая",
    "high": "высокая",
    "medium": "средняя",
    "low": "низкая",
}
_PHONE_MASK = "[телефон скрыт]"
_BIRTHDAY_MASK = "[дата рождения скрыта]"

# Кандидат для дополнительной защиты свободного текста: 10–15 цифр с
# телефонными разделителями. Двоеточие исключён намеренно, чтобы не захватить
# обычную дату со временем (2026-09-05 12:00).
_PHONE_LIKE_RE = re.compile(r"(?<![\w+])\+?\d[\d\s().\-]{8,29}\d(?![\w:])")
_DATE_LIKE_RE = re.compile(
    r"(?<!\d)(\d{1,4})[\s./\-](\d{1,2})[\s./\-](\d{1,4})(?!\d)"
)
_BIRTHDAY_RE = re.compile(
    r"^\s*(\d{1,4})[\s./\-](\d{1,2})[\s./\-](\d{1,4})\s*$"
)

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)

_FONT_BOLD_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)


def _first_existing(paths) -> str | None:
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def font_paths() -> tuple[str | None, str | None]:
    """(regular, bold) — пути к TTF с кириллицей или (None, None)."""
    regular = _first_existing(_FONT_CANDIDATES)
    bold = _first_existing(_FONT_BOLD_CANDIDATES) or regular
    return regular, bold


def _pct(value) -> str:
    try:
        return f"{round(max(0.0, min(float(value), 1.0)) * 100)}%"
    except (TypeError, ValueError):
        return "0%"


def _severity(value) -> str:
    raw = str(value or "").strip()
    return SEVERITY_RU.get(raw, raw or "не указана")


def _risk_not_performed_text(meta: dict, *, chat_scope: bool) -> str:
    """Явный статус вместо пустой таблицы, которую можно прочитать как «чисто»."""
    status = str(meta.get("riskStatus") or "completed")
    if status == "disabled":
        reason = "не выполнялась: отключена настройками"
    elif status == "error":
        reason = "не завершилась из-за ошибки"
    else:
        return ""
    subject = "категорий в сообщениях чата" if chat_scope else "категорий риска"
    text = f"Проверка {subject} {reason}."
    note = str(meta.get("riskNote") or "").strip()
    return f"{text} {note}" if note else text


# ---------------------------------------------------------------- приватность


def _birthday_parts(value) -> tuple[int, int, int] | None:
    """Разобрать известную дату рождения в день/месяц/год."""
    if isinstance(value, dict):
        try:
            born = date(int(value["year"]), int(value["month"]), int(value["day"]))
        except (KeyError, TypeError, ValueError):
            return None
        return born.day, born.month, born.year
    match = _BIRTHDAY_RE.match(str(value or ""))
    if not match:
        return None
    first, second, third = (int(part) for part in match.groups())
    if len(match.group(1)) == 4:
        year, month, day = first, second, third
    else:
        day, month, year = first, second, third
    try:
        born = date(year, month, day)
    except ValueError:
        return None
    return born.day, born.month, born.year


def _short_number_pattern(value: int) -> str:
    return f"0?{value}" if value < 10 else str(value)


def _birthday_patterns(value) -> list[re.Pattern]:
    """Точные варианты известной даты, но не все даты подряд."""
    raw = str(value or "").strip()
    parts = _birthday_parts(value)
    patterns: list[re.Pattern] = []
    if parts:
        day, month, year = parts
        day_pattern = _short_number_pattern(day)
        month_pattern = _short_number_pattern(month)
        separator = r"[\s./\-]"
        patterns.append(
            re.compile(
                rf"(?<!\d){day_pattern}{separator}{month_pattern}"
                rf"{separator}{year}(?!\d)"
            )
        )
        patterns.append(
            re.compile(
                rf"(?<!\d){year}{separator}{month_pattern}"
                rf"{separator}{day_pattern}(?!\d)"
            )
        )
        month_names = {
            1: r"январ(?:ь|я)", 2: r"феврал(?:ь|я)",
            3: r"март(?:а)?", 4: r"апрел(?:ь|я)",
            5: r"ма(?:й|я)", 6: r"июн(?:ь|я)",
            7: r"июл(?:ь|я)", 8: r"август(?:а)?",
            9: r"сентябр(?:ь|я)", 10: r"октябр(?:ь|я)",
            11: r"ноябр(?:ь|я)", 12: r"декабр(?:ь|я)",
        }
        patterns.append(
            re.compile(
                rf"(?<!\d){day_pattern}\s+{month_names[month]}\s+{year}"
                rf"(?:\s*г\.)?(?!\d)",
                re.IGNORECASE,
            )
        )
    elif raw:
        # Дата без года или незнакомый формат тоже ПДн: убираем хотя бы
        # дословное значение, не расширяя правило на остальные даты.
        patterns.append(
            re.compile(rf"(?<![\w.]){re.escape(raw)}(?![\w.])", re.IGNORECASE)
        )
    return patterns


def _known_phone_patterns(profile: dict) -> list[re.Pattern]:
    """Номера из профиля в любом обычном форматировании."""
    identifiers = profile.get("identifiers") or {}
    history_fields = (profile.get("profileHistory") or {}).get("fields") or {}
    values = [
        item.get("value")
        for item in (identifiers.get("phones") or [])
        if isinstance(item, dict)
    ]
    # Телефон из personal_information сейчас не экспортируется, но если он
    # попал в свободную строку, известное значение всё равно должно быть скрыто.
    values.append(history_fields.get("phone_number"))

    by_digits: dict[str, re.Pattern] = {}
    for value in values:
        digits = re.sub(r"\D", "", str(value or ""))
        if not (7 <= len(digits) <= 15):
            continue
        body = r"[\s().\-]*".join(re.escape(digit) for digit in digits)
        by_digits[digits] = re.compile(rf"(?<!\d)\+?\s*{body}(?!\d)")
    return [by_digits[digits] for digits in sorted(by_digits, key=len, reverse=True)]


def _contains_date_like(raw: str) -> bool:
    for match in _DATE_LIKE_RE.finditer(raw):
        first, second, third = match.groups()
        if len(first) == 4:
            year, month, day = int(first), int(second), int(third)
        elif len(third) in (2, 4):
            day, month, year = int(first), int(second), int(third)
        else:
            continue
        if 1 <= month <= 12 and 1 <= day <= 31:
            return True
    return False


def _looks_like_phone(raw: str) -> bool:
    digits = re.sub(r"\D", "", raw)
    if not (10 <= len(digits) <= 15):
        return False
    # Обычные даты и дата со временем — не телефон. Год короче 10 цифр и
    # отсекается проверкой длины выше.
    if _contains_date_like(raw):
        return False
    # Голый длинный номер заказа/карты без разделителей не считаем телефоном.
    return raw.startswith("+") or bool(re.search(r"[\s().\-]", raw))


def _redact_phone_like(text: str) -> str:
    """Маскировать телефон, не захватывая соседнюю дату одним кандидатом."""
    parts: list[str] = []
    cursor = 0
    for match in _DATE_LIKE_RE.finditer(text):
        if not _contains_date_like(match.group(0)):
            continue
        parts.append(_PHONE_LIKE_RE.sub(
            lambda phone: _PHONE_MASK if _looks_like_phone(phone.group(0)) else phone.group(0),
            text[cursor:match.start()],
        ))
        parts.append(match.group(0))
        cursor = match.end()
    parts.append(_PHONE_LIKE_RE.sub(
        lambda phone: _PHONE_MASK if _looks_like_phone(phone.group(0)) else phone.group(0),
        text[cursor:],
    ))
    return "".join(parts)


def _make_export_redactor(profile: dict):
    """Скомпилировать фильтр один раз на документ, не мутируя профиль."""
    history_fields = (profile.get("profileHistory") or {}).get("fields") or {}
    birthdays = _birthday_patterns(history_fields.get("birthday"))
    phones = _known_phone_patterns(profile)

    def redact(text: str) -> str:
        for pattern in birthdays:
            text = pattern.sub(_BIRTHDAY_MASK, text)
        for pattern in phones:
            text = pattern.sub(_PHONE_MASK, text)
        return _redact_phone_like(text)

    return redact


def _redact_export_value(value, redact):
    """Пропустить через фильтр каждую строку плоской модели документа."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [_redact_export_value(item, redact) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_export_value(item, redact) for item in value)
    if isinstance(value, dict):
        return {key: _redact_export_value(item, redact) for key, item in value.items()}
    return value


# ---------------------------------------------------------------- модель


def _source_locator(source: dict) -> str:
    """Безопасная координата источника для DOCX/PDF без цитат и авторов."""
    kind = str(source.get("kind") or "")
    chat = source.get("chatIndex")
    prefix = f"Чат №{chat}" if chat is not None else "Источник"
    if kind == "message":
        message_id = source.get("messageId")
        if message_id is None and source.get("messageIndex") is not None:
            message_id = int(source["messageIndex"]) + 1
        label = f"{prefix}, сообщение №{message_id}" if message_id is not None else f"{prefix}, сообщение"
        if source.get("date"):
            label += f", {str(source['date'])[:19].replace('T', ' ')}"
        return label
    if kind == "conversation":
        label = f"{prefix}, сообщений: {int(source.get('count') or 0)}"
        if source.get("dateFrom") or source.get("dateTo"):
            label += f", период: {str(source.get('dateFrom') or '—')[:10]}–{str(source.get('dateTo') or '—')[:10]}"
        return label
    return str(source.get("label") or kind or "Источник")


def export_model(profile: dict) -> dict:
    """Плоская модель документа: только то, что уже посчитано в профиле."""
    from app.services.report import tonality_percentages

    report = profile.get("report") or {}
    demo = profile.get("demographics") or {}
    activity = profile.get("activity") or {}
    location = profile.get("location") or {}
    nlp = profile.get("nlpAnalysis") or {}
    sentiment = nlp.get("sentiment") or nlp.get("tonality") or {}
    history = profile.get("profileHistory") or {}
    meta = profile.get("meta") or {}
    risks = profile.get("riskCategories") or []
    chat_scope = meta.get("scope") == "chat"
    risk_status = str(meta.get("riskStatus") or "completed")
    risk_not_performed = _risk_not_performed_text(meta, chat_scope=chat_scope)

    rows = [] if chat_scope else [
        ("Пол", str(demo.get("gender") or "Не определено"), _pct(demo.get("genderConfidence"))),
        ("Возраст", str(demo.get("age") or "Не определено"), _pct(demo.get("ageConfidence"))),
        (
            "Занятость",
            str(demo.get("occupation") or "Не определена"),
            _pct(demo.get("occupationConfidence")),
        ),
        (
            "Местоположение",
            str(location.get("value") or "Не определён"),
            _pct(location.get("confidence")),
        ),
    ]

    risk_rows = [] if risk_status != "completed" else [
        {
            "name": str(item.get("name") or item.get("category") or ""),
            "severity": _severity(item.get("severity")),
            "confidence": _pct(item.get("confidence")),
            "mentions": int(item.get("mentions") or 0),
            "fact": f"risk.{item.get('category') or ''}",
        }
        for item in risks
    ]
    discovery = profile.get("riskDiscovery") or {}
    discovery_enabled = meta.get("riskMode") == "high-recall"
    raw_discovery_hits = (
        (discovery.get("hits") or [])
        if discovery_enabled and discovery.get("status") in {"completed", "partial"}
        else []
    )
    discovery_counts: dict[str, dict] = {}
    for item in raw_discovery_hits:
        category = str(item.get("category") or "other")
        name = str(item.get("name") or category or "категория")
        current = discovery_counts.setdefault(name, {
            "name": name,
            "category": category,
            "count": 0,
            "fact": f"risk.discovery.category.{category}",
        })
        current["count"] += 1
    discovery_categories = list(discovery_counts.values())
    hourly = activity.get("hourlyCounts") or []
    weekday = activity.get("weekdayCounts") or []

    identifiers = profile.get("identifiers") or {}
    contact_rows = []
    contact_groups = []
    for group_label, key in (
        ("Email", "emails"),
        ("Адреса", "addresses"),
        ("Соцсети", "socials"),
        ("Мессенджеры", "messengers"),
        ("Ссылки", "links"),
    ):
        items = []
        for index, item in enumerate(identifiers.get(key) or []):
            value = str(item.get("value") or "").strip()
            if not value:
                continue
            row = {
                "group": group_label,
                "value": value,
                "count": int(item.get("count") or 0),
                "fact": f"identifiers.{key}.{index}",
            }
            contact_rows.append(row)
            items.append(row)
        if items:
            contact_groups.append({"label": group_label, "items": items})
    phone_count = sum(int(item.get("count") or 0) for item in identifiers.get("phones") or [])

    link_block = profile.get("links") or {}
    link_rows = []
    for index, item in enumerate(link_block.get("resources") or []):
        name = str(item.get("name") or item.get("host") or "")
        path = str(item.get("path") or "").strip()
        if path:
            name = f"{name} / {path}" if name else path
        link_rows.append(
            {
                "name": name or "ресурс",
                "type": str(item.get("kindLabel") or item.get("kind") or ""),
                "topic": str(item.get("topic") or ""),
                "count": int(item.get("count") or 0),
                "restricted": bool(item.get("restricted")),
                "fact": f"links.resource.{index}",
            }
        )

    source_rows = []
    for fact, sources in (profile.get("reportSources") or {}).items():
        # Legacy-источник пустого report.disclaimer не является фактом отчёта
        # и не должен возвращать блок ограничений в экспорт.
        if fact == "limitations":
            continue
        seen = set()
        for source in sources or []:
            # Правовая база остаётся в API, но в документ не выводится.
            if source.get("field") == "legalBasis":
                continue
            # Область сканирования и статус discovery — собственные источники
            # сводки; точные кандидаты уже имеют отдельные fact-ключи.
            if fact == "risk.discovery" and source.get("kind") == "message":
                continue
            locator = _source_locator(source or {})
            if locator in seen:
                continue
            seen.add(locator)
            source_rows.append({"fact": str(fact), "source": locator})

    tone_pct = tonality_percentages(sentiment)
    tone_distribution = (
        f"позитив {tone_pct['positive']}%, нейтрально {tone_pct['neutral']}%, "
        f"негатив {tone_pct['negative']}%"
        if tone_pct else "не определена"
    )

    context_notes = []
    if not chat_scope:
        if location.get("timezoneNote"):
            context_notes.append({"text": str(location.get("timezoneNote")), "fact": "location.timezone"})
        consistency = demo.get("genderConsistency") or {}
        if consistency.get("mismatch"):
            lead = (
                "LLM видит намеренную смену рода"
                if consistency.get("source") == "llm"
                else "в речи автора есть формы противоположного рода"
            )
            text = f"Согласованность рода: {lead} ({_pct(consistency.get('confidence', 0))})."
            if consistency.get("note"):
                text += f" {consistency.get('note')}"
            text += " Вердикт пола оставлен по морфологии, уверенность снижена."
            context_notes.append({"text": text, "fact": "demographics.genderConsistency"})
        if history.get("available"):
            parts = []
            if history.get("avatarCount"):
                period = ""
                if history.get("avatarFirstDate"):
                    period = f" ({history.get('avatarFirstDate')}–{history.get('avatarLastDate') or history.get('avatarFirstDate')})"
                parts.append(f"аватарок: {history.get('avatarCount')}{period}")
            if history.get("usernames"):
                parts.append(f"смен username: {len(history.get('usernames') or [])}")
            if (history.get("fields") or {}).get("birthday"):
                parts.append("дата рождения указана в профиле (значение не выводится)")
            history_text = "История профиля: " + ("; ".join(parts) if parts else "данные есть в экспорте") + "."
        else:
            history_text = "История профиля: в экспорте нет раздела «Информация об аккаунте»."
        context_notes.append({"text": history_text, "fact": "profileHistory"})
    else:
        context_notes = [
            {"text": f"Участников с сообщениями: {meta.get('authorCount') or 0}.", "fact": "meta"},
            {"text": "Пол, возраст, занятость и личная локация для группы не определяются: коллективные сообщения нельзя приписывать одному человеку.", "fact": "demographics.context"},
            {"text": "Подписки отдельных участников в этот профиль не входят.", "fact": "demographics.context"},
        ]

    patterns = []
    for index, item in enumerate(nlp.get("speechPatterns") or []):
        patterns.append({
            "text": str(item.get("pattern") or ""),
            "confidence": _pct(item.get("confidence")),
            "fact": f"communication.pattern.{index}",
        })
    communication = {
        "style": str(nlp.get("communicationStyle") or "Не определен"),
        "styleConfidence": _pct(nlp.get("communicationStyleConfidence")),
        "sentiment": tone_distribution,
        "sentimentConfidence": _pct((nlp.get("tonality") or {}).get("confidence")),
        "profanity": int((sentiment.get("profanity") or {}).get("messages") or 0),
        "aggression": int((sentiment.get("aggression") or {}).get("messages") or 0),
        "patterns": patterns,
        "keywords": ", ".join(str(item.get("keyword") or "") for item in (nlp.get("keywords") or [])[:12] if item.get("keyword")),
    }
    interest_sources = {"messages": "сообщения", "subscriptions": "подписки", "both": "сообщения и подписки"}
    interests = [
        {
            "name": str(item.get("name") or ""),
            "confidence": _pct(item.get("confidence")),
            "source": interest_sources.get(item.get("source"), str(item.get("source") or "")),
            "fact": f"interests.{index}",
        }
        for index, item in enumerate(profile.get("topicsAndInterests") or [])
        if float(item.get("confidence") or 0) > 0
    ]
    locations = [
        {
            "name": str(item.get("name") or ""),
            "confidence": _pct(item.get("confidence")),
            "method": str(item.get("method") or ""),
            "fact": "demographics.locations",
        }
        for item in (location.get("locations") or [])
    ]

    model = {
        "username": str(profile.get("username") or "пользователь"),
        "scope": "chat" if chat_scope else "user",
        "created": date.today().isoformat(),
        "messages": int(meta.get("processedMessages") or 0),
        "language": str(meta.get("language") or ""),
        "withDates": int(activity.get("totalWithDates") or 0),
        "summary": str(report.get("summary") or ""),
        "details": [str(x) for x in (report.get("details") or [])],
        "llmSummary": str(report.get("llmSummary") or "") if report.get("llmUsed") else "",
        "demography": rows,
        "demographyFacts": [
            "demographics.gender", "demographics.age", "demographics.occupation", "demographics.locations",
        ] if not chat_scope else [],
        "contextNotes": context_notes,
        "locations": locations,
        "communication": communication,
        "interests": interests,
        "sources": source_rows,
        "risks": risk_rows,
        "riskStatus": risk_status,
        "riskNotPerformed": risk_not_performed,
        "discoveryStatus": str(discovery.get("status") or "unavailable"),
        "discoveryEnabled": discovery_enabled,
        "discoveryTotal": len(raw_discovery_hits),
        "discoveryCategories": discovery_categories,
        "discoveryNote": str(discovery.get("note") or ""),
        "confirmedRiskNames": [str(item.get("name") or item.get("category") or "") for item in risks] if risk_status == "completed" else [],
        "contacts": contact_rows,
        "contactGroups": contact_groups,
        "phoneCount": phone_count,
        "links": link_rows,
        "linksTotal": int(link_block.get("total") or 0),
        "resourcesTotal": int(link_block.get("resourcesTotal") or len(link_rows)),
        "linkKinds": list(link_block.get("kinds") or []),
        "linkTopics": list(link_block.get("topics") or []),
        "restrictedCount": int(link_block.get("restrictedCount") or 0),
        "restrictedResources": [str(value) for value in (link_block.get("restrictedResources") or [])],
        "activity": {
            "chronotype": str(activity.get("chronotype") or "не определён") if not chat_scope else "не применимо",
            "chronotypeConfidence": _pct(activity.get("chronotypeConfidence")),
            "window": str(activity.get("activeWindow") or "—"),
            "peakHours": ", ".join(f"{int(h):02d}:00" for h in (activity.get("peakHours") or [])),
            "peakWeekdays": ", ".join(activity.get("peakWeekdays") or []),
            "hourly": list(hourly),
            "weekday": list(weekday),
            "note": str(activity.get("timezoneNote") or ""),
        },
    }
    redacted = _redact_export_value(model, _make_export_redactor(profile))
    # Дата создания документа не относится к ПДн из профиля.
    redacted["created"] = model["created"]
    return redacted


def safe_filename(username: str, extension: str) -> str:
    """ASCII-имя файла: кириллица в Content-Disposition требует RFC 5987."""
    cleaned = "".join(
        ch if (ch.isascii() and (ch.isalnum() or ch in "-_")) else "_" for ch in str(username)
    ).strip("_")
    return f"profile_{cleaned or 'report'}.{extension}"


# ---------------------------------------------------------------- графики


def _chart_png(values, labels, color, title: str, width: int = 720, height: int = 190) -> bytes | None:
    """Столбиковая диаграмма активности. Pillow уже есть (зависимость ST)."""
    if not values or not any(values):
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:  # pragma: no cover - Pillow есть в образе
        return None

    regular, _ = font_paths()
    try:
        font = ImageFont.truetype(regular, 13) if regular else ImageFont.load_default()
        title_font = ImageFont.truetype(regular, 15) if regular else font
    except Exception:  # pragma: no cover
        font = title_font = ImageFont.load_default()

    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((8, 6), title, fill="#0f172a", font=title_font)

    top, bottom = 34, height - 26
    left, right = 10, width - 10
    plot_h = bottom - top
    peak = max(values) or 1
    step = (right - left) / max(len(values), 1)
    bar_w = max(3.0, step * 0.62)

    draw.line((left, bottom, right, bottom), fill="#cbd5e1", width=1)
    for index, value in enumerate(values):
        bar_h = plot_h * (float(value) / float(peak))
        x0 = left + step * index + (step - bar_w) / 2
        draw.rectangle(
            (x0, bottom - bar_h, x0 + bar_w, bottom),
            fill=color,
        )
        if labels[index]:
            draw.text(
                (x0 + bar_w / 2, bottom + 4),
                str(labels[index]),
                fill="#475569",
                font=font,
                anchor="ma",
            )

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _hour_labels(values):
    labels = []
    for hour in range(len(values)):
        labels.append(f"{hour:02d}" if hour % 3 == 0 else "")
    return labels


WEEKDAYS = ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс")


# ---------------------------------------------------------------- DOCX


def _apply_table_style(table, name: str) -> None:
    """Стиль таблицы может отсутствовать в шаблоне python-docx — не падаем."""
    try:
        table.style = name
    except KeyError:  # pragma: no cover - зависит от версии шаблона
        table.style = "Table Grid"


def _source_anchor(fact: str) -> str:
    """Короткий bookmark-якорь Word; тот же FNV-1a считает frontend."""
    value = 2166136261
    for byte in str(fact).encode("utf-8"):
        value ^= byte
        value = (value * 16777619) & 0xFFFFFFFF
    return f"src_{value:08x}"


def _add_bookmark(paragraph, name: str, bookmark_id: int) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    start = OxmlElement("w:bookmarkStart")
    start.set(qn("w:id"), str(bookmark_id))
    start.set(qn("w:name"), name)
    end = OxmlElement("w:bookmarkEnd")
    end.set(qn("w:id"), str(bookmark_id))
    index = 1 if paragraph._p.pPr is not None else 0
    paragraph._p.insert(index, start)
    paragraph._p.append(end)


def _add_source_link(paragraph, fact: str, available_facts: set[str]) -> None:
    """«Источник» внутри документа ведёт к его разделу источников."""
    if not fact or fact not in available_facts:
        return
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("w:anchor"), _source_anchor(fact))
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "2563A6")
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "16")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.extend([color, size, underline])
    run.append(props)
    text = OxmlElement("w:t")
    text.text = "Источник"
    run.append(text)
    hyperlink.append(run)
    # Пробел перед ссылкой, а не после: иначе «Не определенИсточник».
    paragraph.add_run("  ")
    paragraph._p.append(hyperlink)


def render_report_docx(profile: dict) -> bytes:
    """Отчёт в .docx: python-docx, без внешних конвертеров."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Cm, Pt, RGBColor

    model = export_model(profile)
    document = Document()
    available_facts = {row["fact"] for row in model["sources"]}
    bookmark_id = 1

    section = document.sections[0]
    section.left_margin = Cm(2)
    section.right_margin = Cm(2)

    style = document.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)
    # Светло-голубой Accent 1 темы Word даёт контраст 4.03:1 на белом.
    # Итоговый документ должен проходить accessibility и в браузере, и в Word.
    for style_name in ("Title", "Heading 1", "Heading 2"):
        document.styles[style_name].font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    title = document.add_heading(f"{'Профиль чата' if model['scope'] == 'chat' else 'Профиль'}: {model['username']}", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.LEFT

    meta = document.add_paragraph()
    meta.add_run(
        f"Сообщений: {model['messages']} · язык: {model['language'] or '—'} · "
        f"с датами: {model['withDates']} · дата отчёта: {model['created']}"
    ).italic = True

    document.add_heading("Краткая сводка", level=1)
    summary_paragraph = document.add_paragraph(model["summary"] or "—")
    _add_source_link(summary_paragraph, "summary", available_facts)

    if model["llmSummary"]:
        document.add_heading("Версия от языковой модели", level=2)
        llm_paragraph = document.add_paragraph(model["llmSummary"])
        _add_source_link(llm_paragraph, "report.llm", available_facts)

    if model["scope"] == "chat":
        document.add_heading("Контекст чата", level=1)
        for note in model["contextNotes"]:
            paragraph = document.add_paragraph(note["text"], style="List Bullet")
            _add_source_link(paragraph, note["fact"], available_facts)
    else:
        document.add_heading("Демография и локация", level=1)
        table = document.add_table(rows=1, cols=3)
        _apply_table_style(table, "Light Grid Accent 1")
        header = table.rows[0].cells
        header[0].text = "Признак"
        header[1].text = "Значение"
        header[2].text = "Уверенность"
        for index, (name, value, confidence_value) in enumerate(model["demography"]):
            cells = table.add_row().cells
            cells[0].text = name
            cells[1].text = str(value)
            cells[2].text = confidence_value
            fact = model["demographyFacts"][index] if index < len(model["demographyFacts"]) else ""
            _add_source_link(cells[1].paragraphs[0], fact, available_facts)
        if len(model["locations"]) > 1:
            places = document.add_paragraph()
            places.add_run("Найденные места: ").bold = True
            places.add_run("; ".join(
                f"{item['name']} ({item['confidence']})" for item in model["locations"][:5]
            ) + ".")
            _add_source_link(places, "demographics.locations", available_facts)
        for note in model["contextNotes"]:
            paragraph = document.add_paragraph(note["text"])
            _add_source_link(paragraph, note["fact"], available_facts)

    activity = model["activity"]
    document.add_heading("Активность чата" if model["scope"] == "chat" else "Активность", level=1)
    activity_summary = (
        f"Окно активности: {activity['window']}; пик-часы: {activity['peakHours'] or '—'}; "
        f"пик-дни: {activity['peakWeekdays'] or '—'}."
        if model["scope"] == "chat"
        else f"Хронотип: {activity['chronotype']} ({activity['chronotypeConfidence']}); окно активности: {activity['window']}; "
             f"пик-часы: {activity['peakHours'] or '—'}; пик-дни: {activity['peakWeekdays'] or '—'}."
    )
    document.add_paragraph(activity_summary)
    _add_source_link(document.paragraphs[-1], "activity", available_facts)

    hours_png = _chart_png(
        activity["hourly"], _hour_labels(activity["hourly"]), "#0ea5e9", "Сообщения по часам"
    )
    if hours_png:
        hours_shape = document.add_picture(io.BytesIO(hours_png), width=Cm(16.5))
        hours_shape._inline.docPr.set("descr", "График активности: сообщения по часам")
        hours_shape._inline.docPr.set("title", "Сообщения по часам")
    days_png = _chart_png(activity["weekday"], WEEKDAYS, "#10b981", "Сообщения по дням недели")
    if days_png:
        days_shape = document.add_picture(io.BytesIO(days_png), width=Cm(16.5))
        days_shape._inline.docPr.set("descr", "График активности: сообщения по дням недели")
        days_shape._inline.docPr.set("title", "Сообщения по дням недели")
    if activity["note"]:
        note = document.add_paragraph()
        run = note.add_run(activity["note"])
        run.italic = True
        run.font.size = Pt(9)
        _add_source_link(note, "activity.timezone", available_facts)

    communication = model["communication"]
    document.add_heading("Коммуникация", level=1)
    if model["scope"] == "chat":
        style_text = "Персональный стиль общения для профиля чата не оценивался."
        style_fact = "demographics.context"
    else:
        style_text = f"Стиль общения: {communication['style']} ({communication['styleConfidence']})."
        style_fact = "communication.style"
    style_paragraph = document.add_paragraph(style_text)
    _add_source_link(style_paragraph, style_fact, available_facts)
    tone_label = "Тональность сообщений чата" if model["scope"] == "chat" else "Тональность"
    tone_text = f"{tone_label}: {communication['sentiment']}."
    if communication["sentimentConfidence"] != "0%":
        tone_text += f" Уверенность: {communication['sentimentConfidence']}."
    tone_paragraph = document.add_paragraph(tone_text)
    _add_source_link(tone_paragraph, "communication.sentiment", available_facts)
    if communication["profanity"]:
        paragraph = document.add_paragraph(f"Мат: {communication['profanity']} сообщений.")
        _add_source_link(paragraph, "communication.profanity", available_facts)
    if communication["aggression"]:
        paragraph = document.add_paragraph(f"Угрозы и прямые оскорбления: {communication['aggression']} сообщений.")
        _add_source_link(paragraph, "communication.aggression", available_facts)
    if communication["patterns"]:
        for item in communication["patterns"]:
            paragraph = document.add_paragraph(
                f"{item['text']} ({item['confidence']})", style="List Bullet"
            )
            _add_source_link(paragraph, item["fact"], available_facts)
    if communication["keywords"]:
        paragraph = document.add_paragraph(f"Ключевые слова: {communication['keywords']}.")
        _add_source_link(paragraph, "communication.keywords", available_facts)

    document.add_heading("Темы обсуждений" if model["scope"] == "chat" else "Интересы", level=1)
    if model["interests"]:
        for item in model["interests"]:
            source = f", {item['source']}" if item["source"] else ""
            paragraph = document.add_paragraph(
                f"{item['name']} ({item['confidence']}{source})", style="List Bullet"
            )
            _add_source_link(paragraph, item["fact"], available_facts)
    else:
        text = "Ярко выраженных тем обсуждений не найдено." if model["scope"] == "chat" else "Ярко выраженных интересов не найдено."
        paragraph = document.add_paragraph(text)
        _add_source_link(paragraph, "interests", available_facts)

    if model["scope"] != "chat":
        document.add_heading("Контакты и ссылки", level=1)
        if model["phoneCount"]:
            paragraph = document.add_paragraph(
                f"Телефоны: {model['phoneCount']} (значения не выводятся)."
            )
            _add_source_link(paragraph, "identifiers.phones", available_facts)
        for group in model["contactGroups"]:
            paragraph = document.add_paragraph()
            paragraph.add_run(f"{group['label']}:").bold = True
            for row in group["items"]:
                suffix = f" (×{row['count']})" if row["count"] > 1 else ""
                item = document.add_paragraph(f"— {row['value']}{suffix}", style="List Bullet")
                _add_source_link(item, row["fact"], available_facts)
        if not model["contactGroups"] and not model["phoneCount"]:
            paragraph = document.add_paragraph("Контактных данных не найдено.")
            _add_source_link(paragraph, "identifiers.empty", available_facts)

        document.add_heading("Ссылки и ресурсы", level=2)
        if model["linksTotal"] > 0:
            paragraph = document.add_paragraph(
                f"Ссылки: {model['linksTotal']} в {model['resourcesTotal']} ресурсах."
            )
            _add_source_link(paragraph, "links", available_facts)
            if model["linkKinds"]:
                kinds = ", ".join(
                    f"{item.get('label') or item.get('kind') or 'тип не указан'} ({int(item.get('count') or 0)})"
                    for item in model["linkKinds"][:4]
                )
                paragraph = document.add_paragraph(f"Типы ссылок: {kinds}.")
                _add_source_link(paragraph, "links", available_facts)
            if model["linkTopics"]:
                topics = ", ".join(
                    f"{item.get('name') or 'тема не указана'} ({int(item.get('count') or 0)})"
                    for item in model["linkTopics"][:4]
                )
                paragraph = document.add_paragraph(f"Темы ссылок: {topics}.")
                _add_source_link(paragraph, "links", available_facts)
            if model["links"]:
                paragraph = document.add_paragraph()
                paragraph.add_run("Ресурсы ссылок:").bold = True
                for row in model["links"]:
                    facts = [
                        row["type"] or "тип не указан",
                        f"тема: {row['topic']}" if row["topic"] else "",
                        f"ссылок: {row['count']}",
                        "в списке РБ" if row["restricted"] else "",
                    ]
                    item = document.add_paragraph(
                        f"— {row['name']} — {'; '.join(fact for fact in facts if fact)}",
                        style="List Bullet",
                    )
                    _add_source_link(item, row["fact"], available_facts)
        else:
            paragraph = document.add_paragraph("Ссылки: в сообщениях автора не найдены.")
            _add_source_link(paragraph, "links", available_facts)
        if model["restrictedCount"] > 0:
            paragraph = document.add_paragraph(f"Сверка со списком РБ выполнена: найдено совпадений — {model['restrictedCount']}.")
            _add_source_link(paragraph, "links.restricted", available_facts)
            if model["restrictedResources"]:
                paragraph = document.add_paragraph("Совпадения со списком РБ: " + ", ".join(model["restrictedResources"]) + ".")
                _add_source_link(paragraph, "links.restricted", available_facts)

    risk_heading = "Категории в сообщениях чата" if model["scope"] == "chat" else "Категории риска"
    if model["discoveryEnabled"]:
        document.add_heading(risk_heading, level=1)
        if model["discoveryStatus"] in {"completed", "partial"}:
            if model["discoveryTotal"]:
                paragraph = document.add_paragraph(
                    f"Найдено сообщений-кандидатов: {model['discoveryTotal']}. "
                    "Это релевантные сообщения для проверки, а не вывод об участии автора."
                )
                _add_source_link(paragraph, "risk.discovery", available_facts)
                if model["discoveryCategories"]:
                    paragraph = document.add_paragraph()
                    paragraph.add_run("Категории кандидатов:").bold = True
                    for row in model["discoveryCategories"]:
                        item = document.add_paragraph(
                            f"— {row['name']}: {row['count']}", style="List Bullet"
                        )
                        _add_source_link(item, row["fact"], available_facts)
            else:
                paragraph = document.add_paragraph("High-recall поиск не нашёл сообщений-кандидатов по категориям риска.")
                _add_source_link(paragraph, "risk.discovery", available_facts)
            if model["confirmedRiskNames"]:
                paragraph = document.add_paragraph(
                    f"Дополнительный каскад подтвердил категорий: {len(model['confirmedRiskNames'])} "
                    f"({', '.join(model['confirmedRiskNames'])})."
                )
                _add_source_link(paragraph, "risk.confirmed", available_facts)
        else:
            fallback = (
                "Поиск сообщений-кандидатов не завершился."
                if model["discoveryStatus"] == "error"
                else "Поиск сообщений-кандидатов отключён."
            )
            paragraph = document.add_paragraph(model["discoveryNote"] or fallback)
            _add_source_link(paragraph, "risk.discovery", available_facts)
    elif model["riskStatus"] != "completed":
        document.add_heading(risk_heading, level=1)
        paragraph = document.add_paragraph(model["riskNotPerformed"])
        _add_source_link(paragraph, "risk.status", available_facts)
    elif model["risks"]:
        document.add_heading(risk_heading, level=1)
        for row in model["risks"]:
            paragraph = document.add_paragraph(
                f"{row['name']} — {row['confidence']}; серьёзность: {row['severity']}; "
                f"упоминаний: {row['mentions']}.", style="List Bullet"
            )
            _add_source_link(paragraph, row["fact"], available_facts)
    else:
        document.add_heading(risk_heading, level=1)
        text = (
            "Подтверждённых категорий риска в сообщениях чата не выявлено."
            if model["scope"] == "chat" else "Подтверждённых категорий риска не выявлено."
        )
        paragraph = document.add_paragraph(text)
        _add_source_link(paragraph, "risk.empty", available_facts)

    # Источники — последний смысловой раздел: после риска, контактов и ссылок.
    if model["sources"]:
        document.add_heading("Источники", level=1)
        bookmarked = set()
        for row in model["sources"]:
            paragraph = document.add_paragraph(f"{row['fact']}: {row['source']}", style="List Bullet")
            if row["fact"] not in bookmarked:
                _add_bookmark(paragraph, _source_anchor(row["fact"]), bookmark_id)
                bookmark_id += 1
                bookmarked.add(row["fact"])
        note = document.add_paragraph()
        run = note.add_run("Интерактивные ссылки на сообщения доступны в веб-отчёте; в файле приведены координаты источников без цитат и авторов.")
        run.italic = True
        run.font.size = Pt(9)

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


# ---------------------------------------------------------------- PDF


def _register_pdf_fonts():
    """Регистрирует DejaVu/Arial в reportlab. Возвращает (regular, bold)."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    regular, bold = font_paths()
    if not regular:
        logger.warning("PDF: TTF с кириллицей не найден — кириллица может не отобразиться")
        return "Helvetica", "Helvetica-Bold"

    registered = set(pdfmetrics.getRegisteredFontNames())
    if "ReportSans" not in registered:
        pdfmetrics.registerFont(TTFont("ReportSans", regular))
    if "ReportSans-Bold" not in registered:
        pdfmetrics.registerFont(TTFont("ReportSans-Bold", bold or regular))
    return "ReportSans", "ReportSans-Bold"


def render_report_pdf(profile: dict) -> bytes:
    """Отчёт в PDF: reportlab platypus, без системных конвертеров."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        CondPageBreak,
        Image,
        ListFlowable,
        ListItem,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    from xml.sax.saxutils import escape

    model = export_model(profile)
    regular, bold = _register_pdf_fonts()
    available_facts = {row["fact"] for row in model["sources"]}

    base = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "TitleRu", parent=base["Title"], fontName=bold, fontSize=18, leading=22,
            alignment=TA_LEFT, spaceAfter=6, textColor=colors.HexColor("#0f172a"),
        ),
        "h1": ParagraphStyle(
            "H1Ru", parent=base["Heading1"], fontName=bold, fontSize=13, leading=16,
            spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#0f172a"),
        ),
        "body": ParagraphStyle(
            "BodyRu", parent=base["BodyText"], fontName=regular, fontSize=10, leading=14,
        ),
        "small": ParagraphStyle(
            "SmallRu", parent=base["BodyText"], fontName=regular, fontSize=8.5, leading=11,
            textColor=colors.HexColor("#475569"),
        ),
        "cell": ParagraphStyle(
            "CellRu", parent=base["BodyText"], fontName=regular, fontSize=9, leading=12,
        ),
    }

    def p(text, style="body"):
        return Paragraph(escape(str(text)), styles[style])

    def ps(text, fact, style="body"):
        safe = escape(str(text))
        if fact and fact in available_facts:
            safe += (
                f' <link href="#{_source_anchor(fact)}" color="#2563A6">'
                "Источник</link>"
            )
        return Paragraph(safe, styles[style])

    def bullets(items):
        return ListFlowable(
            [
                ListItem(item if hasattr(item, "getPlainText") else p(item), leftIndent=12)
                for item in items
            ],
            bulletType="bullet",
            start="•",
            leftIndent=14,
        )

    def source_bullets(items):
        return ListFlowable(
            [ListItem(ps(text, fact), leftIndent=12) for text, fact in items],
            bulletType="bullet",
            start="•",
            leftIndent=14,
        )

    story = [
        Paragraph(escape(f"{'Профиль чата' if model['scope'] == 'chat' else 'Профиль'}: {model['username']}"), styles["title"]),
        p(
            f"Сообщений: {model['messages']} · язык: {model['language'] or '—'} · "
            f"с датами: {model['withDates']} · дата отчёта: {model['created']}",
            "small",
        ),
        Spacer(1, 4 * mm),
    ]
    story.append(p("Краткая сводка", "h1"))
    story.append(ps(model["summary"] or "—", "summary"))

    if model["llmSummary"]:
        story.append(p("Версия от языковой модели", "h1"))
        story.append(ps(model["llmSummary"], "report.llm"))

    if model["scope"] == "chat":
        story.append(p("Контекст чата", "h1"))
        story.append(bullets([
            ps(item["text"], item["fact"]) for item in model["contextNotes"]
        ]))
    else:
        story.append(p("Демография и локация", "h1"))
        rows = [[p("Признак", "cell"), p("Значение", "cell"), p("Уверенность", "cell")]]
        for index, (name, value, conf) in enumerate(model["demography"]):
            fact = model["demographyFacts"][index] if index < len(model["demographyFacts"]) else ""
            rows.append([p(name, "cell"), ps(value, fact, "cell"), p(conf, "cell")])
        table = Table(rows, colWidths=[45 * mm, 95 * mm, 30 * mm], hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(table)
        if len(model["locations"]) > 1:
            story.append(ps(
                "Найденные места: " + "; ".join(
                    f"{item['name']} ({item['confidence']})" for item in model["locations"][:5]
                ) + ".",
                "demographics.locations",
            ))
        for note in model["contextNotes"]:
            story.append(ps(note["text"], note["fact"]))

    activity = model["activity"]
    story.append(p("Активность чата" if model["scope"] == "chat" else "Активность", "h1"))
    activity_summary = (
        f"Окно активности: {activity['window']}; пик-часы: {activity['peakHours'] or '—'}; "
        f"пик-дни: {activity['peakWeekdays'] or '—'}."
        if model["scope"] == "chat"
        else f"Хронотип: {activity['chronotype']} ({activity['chronotypeConfidence']}); окно активности: {activity['window']}; "
             f"пик-часы: {activity['peakHours'] or '—'}; пик-дни: {activity['peakWeekdays'] or '—'}."
    )
    story.append(ps(activity_summary, "activity"))
    for values, labels, color, title in (
        (activity["hourly"], _hour_labels(activity["hourly"]), "#0ea5e9", "Сообщения по часам"),
        (activity["weekday"], WEEKDAYS, "#10b981", "Сообщения по дням недели"),
    ):
        png = _chart_png(values, labels, color, title)
        if png:
            # Диаграмма не умеет разрываться между страницами: если у нижней
            # кромки осталось меньше её высоты — переносим на новую страницу,
            # иначе картинка обрезается.
            story.append(CondPageBreak(50 * mm))
            story.append(Image(io.BytesIO(png), width=165 * mm, height=42 * mm))
            story.append(Spacer(1, 3 * mm))
    if activity["note"]:
        story.append(ps(activity["note"], "activity.timezone", "small"))

    communication = model["communication"]
    story.append(p("Коммуникация", "h1"))
    if model["scope"] == "chat":
        story.append(ps(
            "Персональный стиль общения для профиля чата не оценивался.",
            "demographics.context",
        ))
    else:
        story.append(ps(
            f"Стиль общения: {communication['style']} ({communication['styleConfidence']}).",
            "communication.style",
        ))
    tone_label = "Тональность сообщений чата" if model["scope"] == "chat" else "Тональность"
    tone_text = f"{tone_label}: {communication['sentiment']}."
    if communication["sentimentConfidence"] != "0%":
        tone_text += f" Уверенность: {communication['sentimentConfidence']}."
    story.append(ps(tone_text, "communication.sentiment"))
    if communication["profanity"]:
        story.append(ps(f"Мат: {communication['profanity']} сообщений.", "communication.profanity"))
    if communication["aggression"]:
        story.append(ps(
            f"Угрозы и прямые оскорбления: {communication['aggression']} сообщений.",
            "communication.aggression",
        ))
    if communication["patterns"]:
        story.append(bullets([
            ps(f"{item['text']} ({item['confidence']})", item["fact"])
            for item in communication["patterns"]
        ]))
    if communication["keywords"]:
        story.append(ps(f"Ключевые слова: {communication['keywords']}.", "communication.keywords"))

    story.append(p("Темы обсуждений" if model["scope"] == "chat" else "Интересы", "h1"))
    if model["interests"]:
        story.append(bullets([
            ps(
                f"{item['name']} ({item['confidence']}{', ' + item['source'] if item['source'] else ''})",
                item["fact"],
            )
            for item in model["interests"]
        ]))
    else:
        text = "Ярко выраженных тем обсуждений не найдено." if model["scope"] == "chat" else "Ярко выраженных интересов не найдено."
        story.append(ps(text, "interests"))

    if model["scope"] != "chat":
        story.append(p("Контакты и ссылки", "h1"))
        if model["phoneCount"]:
            story.append(ps(
                f"Телефоны: {model['phoneCount']} (значения не выводятся).",
                "identifiers.phones",
            ))
        for group in model["contactGroups"]:
            story.append(p(f"{group['label']}:", "body"))
            story.append(source_bullets([
                (
                    f"— {row['value']}{(' (×' + str(row['count']) + ')') if row['count'] > 1 else ''}",
                    row["fact"],
                )
                for row in group["items"]
            ]))
        if not model["contactGroups"] and not model["phoneCount"]:
            story.append(ps("Контактных данных не найдено.", "identifiers.empty"))

        story.append(p("Ссылки и ресурсы", "h1"))
        if model["linksTotal"] > 0:
            story.append(ps(
                f"Ссылки: {model['linksTotal']} в {model['resourcesTotal']} ресурсах.",
                "links",
            ))
            if model["linkKinds"]:
                kinds = ", ".join(
                    f"{item.get('label') or item.get('kind') or 'тип не указан'} ({int(item.get('count') or 0)})"
                    for item in model["linkKinds"][:4]
                )
                story.append(ps(f"Типы ссылок: {kinds}.", "links"))
            if model["linkTopics"]:
                topics = ", ".join(
                    f"{item.get('name') or 'тема не указана'} ({int(item.get('count') or 0)})"
                    for item in model["linkTopics"][:4]
                )
                story.append(ps(f"Темы ссылок: {topics}.", "links"))
            if model["links"]:
                story.append(p("Ресурсы ссылок:", "body"))
                resource_items = []
                for row in model["links"]:
                    facts = [
                        row["type"] or "тип не указан",
                        f"тема: {row['topic']}" if row["topic"] else "",
                        f"ссылок: {row['count']}",
                        "в списке РБ" if row["restricted"] else "",
                    ]
                    resource_items.append((
                        f"— {row['name']} — {'; '.join(fact for fact in facts if fact)}",
                        row["fact"],
                    ))
                story.append(source_bullets(resource_items))
        else:
            story.append(ps("Ссылки: в сообщениях автора не найдены.", "links"))
        if model["restrictedCount"] > 0:
            story.append(ps(
                f"Сверка со списком РБ выполнена: найдено совпадений — {model['restrictedCount']}.",
                "links.restricted",
            ))
            if model["restrictedResources"]:
                story.append(ps(
                    "Совпадения со списком РБ: " + ", ".join(model["restrictedResources"]) + ".",
                    "links.restricted",
                ))

    risk_heading = "Категории в сообщениях чата" if model["scope"] == "chat" else "Категории риска"
    if model["discoveryEnabled"]:
        story.append(p(risk_heading, "h1"))
        if model["discoveryStatus"] in {"completed", "partial"}:
            if model["discoveryTotal"]:
                story.append(ps(
                    f"Найдено сообщений-кандидатов: {model['discoveryTotal']}. "
                    "Это релевантные сообщения для проверки, а не вывод об участии автора.",
                    "risk.discovery",
                ))
                if model["discoveryCategories"]:
                    story.append(p("Категории кандидатов:", "body"))
                    story.append(source_bullets([
                        (f"— {row['name']}: {row['count']}", row["fact"])
                        for row in model["discoveryCategories"]
                    ]))
            else:
                story.append(ps("High-recall поиск не нашёл сообщений-кандидатов по категориям риска.", "risk.discovery"))
            if model["confirmedRiskNames"]:
                story.append(ps(
                    f"Дополнительный каскад подтвердил категорий: {len(model['confirmedRiskNames'])} "
                    f"({', '.join(model['confirmedRiskNames'])}).",
                    "risk.confirmed",
                ))
        else:
            fallback = (
                "Поиск сообщений-кандидатов не завершился."
                if model["discoveryStatus"] == "error"
                else "Поиск сообщений-кандидатов отключён."
            )
            story.append(ps(model["discoveryNote"] or fallback, "risk.discovery"))
    elif model["riskStatus"] != "completed":
        story.append(p(risk_heading, "h1"))
        story.append(ps(model["riskNotPerformed"], "risk.status"))
    elif model["risks"]:
        story.append(p(risk_heading, "h1"))
        story.append(source_bullets([
            (
                f"{row['name']} — {row['confidence']}; серьёзность: {row['severity']}; "
                f"упоминаний: {row['mentions']}.",
                row["fact"],
            )
            for row in model["risks"]
        ]))
    else:
        story.append(p(risk_heading, "h1"))
        text = (
            "Подтверждённых категорий риска в сообщениях чата не выявлено."
            if model["scope"] == "chat" else "Подтверждённых категорий риска не выявлено."
        )
        story.append(ps(text, "risk.empty"))

    # Порядок совпадает с DOCX: источники ниже риска, контактов и ссылок.
    if model["sources"]:
        story.append(p("Источники", "h1"))
        source_items = []
        bookmarked = set()
        for row in model["sources"]:
            anchor = ""
            if row["fact"] not in bookmarked:
                anchor = f'<a name="{_source_anchor(row["fact"])}"/>'
                bookmarked.add(row["fact"])
            source_items.append(ListItem(Paragraph(
                anchor + escape(f"{row['fact']}: {row['source']}"),
                styles["body"],
            )))
        story.append(ListFlowable(source_items, bulletType="bullet", start="•", leftIndent=14))
        story.append(p("Интерактивные ссылки на сообщения доступны в веб-отчёте; в файле приведены координаты источников без цитат и авторов.", "small"))

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"Профиль: {model['username']}",
        author="A-T profiler",
    )
    document.build(story)
    return buffer.getvalue()
