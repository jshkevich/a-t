"""P0: активность, местоположение, отчёт, даты экспорта."""

import io
import zipfile

import pytest

from app.importer.telegram_export import (
    get_user_datetimes,
    get_user_messages_with_dates,
    parse_message_date,
)
from app.services.activity import analyze_activity
from app.services.location import detect_location
from app.services.report import build_report
from app.services.report_export import (
    export_model,
    render_report_docx,
    render_report_pdf,
    safe_filename,
)


_EXPORT_PHONE = "+375 (29) 111-22-33"
_EXPORT_BIRTHDAY = "5.3.1990"
_OTHER_PHONE = "8 (029) 222-33-44"


def test_parse_message_date_iso():
    dt = parse_message_date("2024-01-05T22:10:00")
    assert dt is not None and dt.hour == 22 and dt.day == 5
    assert parse_message_date("") is None
    assert parse_message_date(None) is None
    assert parse_message_date("not-a-date") is None


def test_user_messages_with_dates_keeps_order_and_text():
    chat = {
        "messages": [
            {"type": "message", "from": "A", "from_id": "1",
             "text": "привет", "date": "2024-01-05T22:10:00"},
            {"type": "service", "from": "A", "from_id": "1",
             "text": "x", "date": "2024-01-05T22:11:00"},
            {"type": "message", "from": "A", "from_id": "1",
             "text": "  ", "date": "2024-01-05T22:12:00"},
            {"type": "message", "from": "B", "from_id": "2",
             "text": "чужое", "date": "2024-01-05T23:00:00"},
        ]
    }
    pairs = get_user_messages_with_dates(chat, "1")
    assert len(pairs) == 1
    assert pairs[0][0] == "привет"
    assert pairs[0][1] is not None and pairs[0][1].hour == 22
    assert len(get_user_datetimes(chat, "1")) == 1


def test_activity_hourly_and_weekday():
    activity = analyze_activity(["2024-01-05T22:10:00", "2024-01-06T23:00:00"])
    assert activity["totalWithDates"] == 2
    assert activity["hourlyCounts"][22] == 1
    assert activity["hourlyCounts"][23] == 1
    assert sum(activity["weekdayCounts"]) == 2
    assert activity["activeWindow"] != "—"
    assert activity["chronotypeConfidence"] >= 0.0


def test_activity_no_dates_stub():
    activity = analyze_activity([])
    assert activity["totalWithDates"] == 0
    assert activity["chronotype"].startswith("Не определён")
    assert activity["chronotypeConfidence"] == 0.0


def test_location_self_mention_kazan():
    loc = detect_location(["Привет всем!", "Я живу в Казани уже три года"], language="ru")
    assert loc["value"] == "Казань"
    assert loc["confidence"] >= 0.6
    assert loc["method"] == "self-mention"
    assert loc["evidence"]


def test_location_no_geo_returns_unknown_with_zero_confidence():
    loc = detect_location(["купил хлеб", "пошли гулять"], language="ru")
    assert loc["confidence"] == 0.0
    assert "Не определ" in loc["value"]


def test_location_rejects_capitalized_verbs():
    """«Перестань» и «Стоит» — глаголы, а не города, даже с заглавной."""
    from app.services.location import _looks_like_place

    for word in ("Перестань", "Стоит", "Хватит", "Давай", "Смотри"):
        assert not _looks_like_place(word), f"«{word}» не должно быть местом"
    for word in ("Барановичи", "Питер", "Минск", "Казань"):
        assert _looks_like_place(word), f"«{word}» — место"


def test_location_named_entities_do_not_become_cities():
    """NER-ошибка не должна добавлять место без подтверждения морфологией."""
    loc = detect_location(["Перестань", "Стоит", "Хватит это делать"], language="ru")
    names = [item["name"].lower() for item in loc["locations"]]
    assert "перестань" not in names
    assert "стоит" not in names


def test_location_does_not_take_any_word_for_a_city():
    """«Я в слезах» — не местоположение.

    Шаблон «я в <слово>» раньше объявлял городом любое существительное:
    «слезах», «шоке», «итоге» давали локацию с уверенностью 0.6.
    """
    for text in (
        "сука я в слезах ты хоть слово мне по факту сказал",
        "я в шоке от этой новости",
        "я в итоге не пошёл",
        "я в курсе, спасибо",
    ):
        loc = detect_location([text], language="ru")
        assert loc["confidence"] == 0.0, (text, loc)
        assert "Не определ" in loc["value"], (text, loc)


def test_location_street_name_is_not_a_city():
    """Название улицы в адресе не должно становиться местоположением."""
    from app.services.location import is_plausible_location

    quote = "Живу на ул. Ленина, д. 5, кв. 12"
    assert not is_plausible_location("Ленина", quote)
    assert not is_plausible_location("Минск", quote)
    assert is_plausible_location("Минск", "живу в Минске")
    loc = detect_location([quote], language="ru")
    assert loc["confidence"] == 0.0
    assert loc["locations"] == []
    assert "Не определ" in loc["value"]


def test_location_keeps_city_from_full_address():
    loc = detect_location(["Живу в Минске на ул. Ленина, д. 5"], language="ru")
    assert loc["value"] == "Минск"
    names = [item["name"] for item in loc["locations"]]
    assert "Минск" in names
    assert "Ленина" not in names


def test_location_accepts_lowercase_city_and_proper_noun():
    """Город без заглавной буквы находится, имя собственное — тоже."""
    kazan = detect_location(["живу в казани уже три года"], language="ru")
    assert kazan["value"] == "Казань"
    assert kazan["method"] == "self-mention"

    piter = detect_location(["я в Питере на выходных"], language="ru")
    # Имя собственное вне газетира приводится к именительному падежу.
    assert piter["value"] == "Питер"
    # NER подтверждает имя собственное и добавляет 0.05 к базовым 0.6.
    assert 0.6 <= piter["confidence"] <= 0.7


def _sample_profile():
    activity = analyze_activity(["2024-01-05T22:10:00"])
    return {
        "username": "Test",
        "demographics": {"age": "Молодой (18-25)", "ageConfidence": 0.5,
                         "gender": "Мужской", "genderConfidence": 0.6,
                         "occupation": "Разработчик", "occupationConfidence": 0.7},
        "topicsAndInterests": [{"name": "IT", "confidence": 0.9}],
        "nlpAnalysis": {
            "tonality": {"positive": 60, "neutral": 30, "negative": 10, "confidence": 0.6},
            "emotions": [{"label": "радость", "percentage": 60, "confidence": 0.8}],
            "communicationStyle": "Спокойный", "communicationStyleConfidence": 0.7,
            "speechPatterns": [], "keywords": [{"keyword": "код", "confidence": 1.0}],
        },
        "activity": activity,
        "location": detect_location(["Я из Москвы"], language="ru"),
        "meta": {"usedCache": False, "processedMessages": 5,
                 "messagesUsedForPatterns": 5, "messagesUsedForInterests": 5,
                 "sentimentSampleSize": 5, "language": "ru", "languageConfidence": 0.9},
    }


def _docx_text(payload: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        return archive.read("word/document.xml").decode("utf-8")


def _pdf_text(monkeypatch, profile: dict) -> str:
    """Текст PDF-story без разбора шрифтового потока ReportLab."""
    from reportlab import platypus

    captured = []

    class CaptureDocument:
        def __init__(self, *args, **kwargs):
            pass

        def build(self, story):
            def capture(value, seen):
                if id(value) in seen:
                    return
                seen.add(id(value))
                if hasattr(value, "getPlainText"):
                    captured.append(value.getPlainText())
                elif hasattr(value, "text"):
                    captured.append(getattr(value, "text"))
                if isinstance(value, dict):
                    for item in value.values():
                        capture(item, seen)
                elif isinstance(value, (list, tuple)):
                    for item in value:
                        capture(item, seen)
                else:
                    for attr in ("_content", "_cellvalues"):
                        capture(getattr(value, attr, None), seen)

            capture(story, set())

    monkeypatch.setattr(platypus, "SimpleDocTemplate", CaptureDocument)
    render_report_pdf(profile)
    return "\n".join(captured)


def test_report_has_summary_details_and_empty_disclaimer():
    report = build_report(_sample_profile())
    assert "Test" in report["summary"]
    assert report["disclaimer"] == ""
    assert len(report["details"]) >= 3
    # Методологические ограничения в отчёт не выводятся (остались в README).
    assert "limitations" not in report


def test_report_tonality_counts_render_as_percentages():
    profile = _sample_profile()
    profile["nlpAnalysis"]["tonality"] = {"positive": 21, "neutral": 123, "negative": 6, "confidence": 0.8}
    profile["report"] = build_report(profile)
    assert any("позитив 14%, нейтрально 82%, негатив 4%" in line for line in profile["report"]["details"])
    assert export_model(profile)["communication"]["sentiment"] == "позитив 14%, нейтрально 82%, негатив 4%"


@pytest.mark.parametrize("scope", ["user", "chat"])
@pytest.mark.parametrize("status,phrase", [
    ("disabled", "не выполнялась"),
    ("error", "не завершилась из-за ошибки"),
])
def test_report_and_exports_mark_risk_as_not_performed(monkeypatch, scope, status, phrase):
    profile = _sample_profile()
    profile["meta"]["scope"] = scope
    profile["meta"]["riskStatus"] = status
    profile["meta"]["riskNote"] = "краткая неконфиденциальная причина"
    # Даже несовместимый старый payload с категориями не должен превращаться
    # в таблицу «чистого/опасного профиля», если meta говорит, что скан не завершён.
    profile["riskCategories"] = [{
        "category": "drugs", "name": "Наркотики", "severity": "high",
        "confidence": 0.9, "mentions": 1, "evidence": ["купил закладку"],
    }]
    profile["report"] = build_report(profile)

    assert phrase in profile["report"]["summary"]
    assert any(phrase in line for line in profile["report"]["details"])
    assert "не выявлены" not in profile["report"]["summary"]
    assert "сигналов не обнаружено" not in " ".join(profile["report"]["details"])

    model = export_model(profile)
    assert model["riskStatus"] == status
    assert model["risks"] == []
    assert phrase in model["riskNotPerformed"]
    assert profile["meta"]["riskNote"] in model["riskNotPerformed"]
    assert "disclaimer" not in model

    docx_text = _docx_text(render_report_docx(profile))
    pdf_text = _pdf_text(monkeypatch, profile)
    for text in (docx_text, pdf_text):
        assert phrase in text
        assert profile["meta"]["riskNote"] in text
        assert "ОГРАНИЧЕНИЯ" not in text
        assert "Учебно-исследовательский прототип" not in text


@pytest.mark.parametrize("scope,expected", [
    ("user", "категории риска не выявлены"),
    ("chat", "подтверждённых категорий в сообщениях не выявлено"),
])
def test_completed_empty_risk_wording_is_a_scan_result(scope, expected):
    profile = _sample_profile()
    profile["meta"]["scope"] = scope
    profile["meta"]["riskStatus"] = "completed"
    profile["riskCategories"] = []
    report = build_report(profile)
    assert expected in report["summary"]
    model = export_model(profile)
    assert model["riskStatus"] == "completed"
    assert model["riskNotPerformed"] == ""


def test_chat_risk_export_is_aggregate_not_participant_verdict(monkeypatch):
    profile = _sample_profile()
    profile["meta"]["scope"] = "chat"
    profile["meta"]["riskStatus"] = "completed"
    profile["riskCategories"] = [{
        "category": "drugs", "name": "Наркотики", "severity": "high",
        "confidence": 0.9, "mentions": 1, "evidence": ["купил закладку"],
        "legalBasis": "УК РБ: ст. 328",
    }]
    profile["report"] = build_report(profile)
    docx_text = _docx_text(render_report_docx(profile))
    pdf_text = _pdf_text(monkeypatch, profile)
    for text in (docx_text, pdf_text):
        assert "Категории в сообщениях чата" in text
        assert "коллективные сообщения нельзя приписывать одному человеку" in text
        assert "Наркотики — 90%" in text
        assert "УК РБ" not in text
        assert "Оценка вероятностная" not in text
        assert "не обвинение" not in text


@pytest.mark.parametrize("scope", ["user", "chat"])
def test_quote_text_is_omitted_from_report_and_exports_but_sources_remain(monkeypatch, scope):
    profile = _sample_profile()
    profile["meta"]["scope"] = scope
    profile["meta"]["riskStatus"] = "completed"
    profile["location"]["evidence"] = ["LOCATION_QUOTE_SENTINEL"]
    profile["demographics"]["genderConsistency"] = {
        "mismatch": True,
        "source": "morphology",
        "confidence": 0.8,
        "quote": "GENDER_QUOTE_SENTINEL",
        "note": "причина без текста цитаты",
    }
    profile["riskCategories"] = [{
        "category": "drugs", "name": "Наркотики", "severity": "high",
        "confidence": 0.9, "mentions": 1,
        "evidence": ["RISK_QUOTE_SENTINEL"], "legalBasis": "УК РБ",
    }]
    profile["reportSources"] = {
        "demographics.locations": [{
            "kind": "message", "chatIndex": 0, "messageId": 7, "messageIndex": 3,
            "author": "AUTHOR_SENTINEL", "quote": "LOCATION_QUOTE_SENTINEL",
            "date": "2026-11-24T10:00:00",
        }],
        "demographics.genderConsistency": [{
            "kind": "message", "chatIndex": 0, "messageId": 8, "messageIndex": 4,
            "author": "AUTHOR_SENTINEL", "quote": "GENDER_QUOTE_SENTINEL",
        }],
        "risk.drugs": [
            {
                "kind": "message", "chatIndex": 0, "messageId": 9, "messageIndex": 5,
                "author": "AUTHOR_SENTINEL", "quote": "RISK_QUOTE_SENTINEL",
            },
            {
                "kind": "policy", "field": "legalBasis",
                "label": "LEGAL_BASIS_LABEL_SENTINEL", "quote": "LEGAL_BASIS_QUOTE_SENTINEL",
            },
        ],
        "limitations": [{
            "kind": "policy", "field": "report.disclaimer",
            "label": "Методические ограничения профайлера",
        }],
    }
    profile["report"] = build_report(profile)

    report_text = " ".join([profile["report"]["summary"], *profile["report"]["details"]])
    assert profile["report"]["disclaimer"] == ""
    for sentinel in ("LOCATION_QUOTE_SENTINEL", "GENDER_QUOTE_SENTINEL", "RISK_QUOTE_SENTINEL"):
        assert sentinel not in report_text

    model = export_model(profile)
    assert "disclaimer" not in model
    assert "evidence" not in model["risks"][0]
    assert not any(row["fact"] == "limitations" for row in model["sources"])
    serialized = repr(model)
    for sentinel in (
        "LOCATION_QUOTE_SENTINEL", "GENDER_QUOTE_SENTINEL", "RISK_QUOTE_SENTINEL",
        "AUTHOR_SENTINEL", "LEGAL_BASIS_LABEL_SENTINEL", "LEGAL_BASIS_QUOTE_SENTINEL",
    ):
        assert sentinel not in serialized
    assert "Чат №0, сообщение №7" in serialized
    assert "Чат №0, сообщение №9" in serialized

    docx_text = _docx_text(render_report_docx(profile))
    pdf_text = _pdf_text(monkeypatch, profile)
    for text in (docx_text, pdf_text):
        for sentinel in (
            "LOCATION_QUOTE_SENTINEL", "GENDER_QUOTE_SENTINEL", "RISK_QUOTE_SENTINEL",
            "AUTHOR_SENTINEL", "LEGAL_BASIS_LABEL_SENTINEL", "LEGAL_BASIS_QUOTE_SENTINEL",
            "УК РБ", "Оценка вероятностная", "не обвинение",
        ):
            assert sentinel not in text
        assert "ОГРАНИЧЕНИЯ" not in text
        assert "Учебно-исследовательский прототип" not in text
        assert "приведённые цитаты" not in text
        assert "Чат №0, сообщение №7" in text
        assert "Чат №0, сообщение №9" in text

    assert 'w:anchor="src_' in _docx_text(render_report_docx(profile))
    assert 'w:bookmarkStart' in _docx_text(render_report_docx(profile))

    # Исходные evidence/quote остаются в API и используются для message resolution.
    assert profile["location"]["evidence"] == ["LOCATION_QUOTE_SENTINEL"]
    assert profile["demographics"]["genderConsistency"]["quote"] == "GENDER_QUOTE_SENTINEL"
    assert profile["riskCategories"][0]["evidence"] == ["RISK_QUOTE_SENTINEL"]
    assert profile["riskCategories"][0]["legalBasis"] == "УК РБ"
    assert profile["reportSources"]["risk.drugs"][0]["quote"] == "RISK_QUOTE_SENTINEL"
    assert profile["reportSources"]["risk.drugs"][1]["field"] == "legalBasis"


def test_discovery_export_shows_category_counts_and_has_no_quotes_or_authors(monkeypatch):
    profile = _sample_profile()
    profile["meta"]["riskMode"] = "high-recall"
    profile["meta"]["riskStatus"] = "completed"
    profile["riskCategories"] = []
    hits = [
        {
            "id": f"risk-discovery:fraud:0:{index}",
            "category": "fraud",
            "name": "Мошенничество",
            "severity": "high",
            "messageIndex": index,
            "messageId": index,
            "relevanceScore": 1.0 - index / 100.0,
            "agreement": 3,
            "methods": ["lexical", "semantic", "gliner"],
            "quote": "DISCOVERY_QUOTE_SENTINEL",
            "author": "DISCOVERY_AUTHOR_SENTINEL",
        }
        for index in range(75)
    ]
    profile["riskDiscovery"] = {
        "status": "completed",
        "mode": "high-recall",
        "returned": 75,
        "hits": hits,
    }
    profile["reportSources"] = {
        "risk.discovery.risk-discovery:fraud:0:0": [{
            "kind": "message",
            "chatIndex": 0,
            "messageId": 0,
            "messageIndex": 0,
            "author": "DISCOVERY_AUTHOR_SENTINEL",
            "quote": "DISCOVERY_QUOTE_SENTINEL",
        }],
    }
    profile["report"] = build_report(profile)
    model = export_model(profile)
    assert model["discoveryTotal"] == 75
    assert model["discoveryCategories"] == [{
        "name": "Мошенничество",
        "category": "fraud",
        "count": 75,
        "fact": "risk.discovery.category.fraud",
    }]
    assert "discoveryRows" not in model
    serialized = repr(model)
    assert "DISCOVERY_QUOTE_SENTINEL" not in serialized
    assert "DISCOVERY_AUTHOR_SENTINEL" not in serialized
    assert "Чат №0, сообщение №0" in serialized
    for text in (_docx_text(render_report_docx(profile)), _pdf_text(monkeypatch, profile)):
        assert "Найдено сообщений-кандидатов: 75" in text
        assert "Категории кандидатов:" in text
        assert "Мошенничество: 75" in text
        assert "первые 70" not in text
        assert "DISCOVERY_QUOTE_SENTINEL" not in text
        assert "DISCOVERY_AUTHOR_SENTINEL" not in text
        assert "Чат №0, сообщение №0" in text


@pytest.mark.parametrize("checked", [False, True])
def test_clean_links_do_not_write_empty_list_verdict(checked):
    profile = _sample_profile()
    profile["links"] = {
        "total": 1,
        "resourcesTotal": 1,
        "resources": [{"name": "example.org", "host": "example.org", "count": 1}],
        "restrictedCount": 0,
        "checked": checked,
        "listEntries": 617,
        "note": "",
    }
    report = build_report(profile)
    text = " ".join([report["summary"], *report["details"]])
    assert "совпадений с Республиканским списком нет" not in text
    assert "список не загружен" not in text
    assert "617" not in text


def test_export_links_match_text_report_and_omit_internal_note(monkeypatch):
    profile = _sample_profile()
    profile["links"] = {
        "total": 1,
        "resourcesTotal": 1,
        "resources": [{"name": "example.org", "host": "example.org", "count": 1}],
        "restrictedCount": 0,
        "checked": True,
        "listEntries": 617,
        "note": "CLEAN_LIST_NOTE_SENTINEL",
    }
    profile["report"] = build_report(profile)

    clean_model = export_model(profile)
    assert "linksNote" not in clean_model
    for text in (_docx_text(render_report_docx(profile)), _pdf_text(monkeypatch, profile)):
        assert "Ссылки: 1 в 1 ресурсах." in text
        assert "— example.org — тип не указан; ссылок: 1" in text
        assert "CLEAN_LIST_NOTE_SENTINEL" not in text
        assert "617" not in text
        assert "Сверка со списком РБ" not in text

    profile["links"]["restrictedCount"] = 1
    profile["links"]["note"] = "POSITIVE_LIST_NOTE_SENTINEL"
    profile["links"]["restrictedResources"] = ["example.org"]
    positive_model = export_model(profile)
    assert positive_model["restrictedCount"] == 1
    assert "linksNote" not in positive_model
    for text in (_docx_text(render_report_docx(profile)), _pdf_text(monkeypatch, profile)):
        assert "Сверка со списком РБ выполнена: найдено совпадений — 1." in text
        assert "Совпадения со списком РБ: example.org." in text
        assert "POSITIVE_LIST_NOTE_SENTINEL" not in text
        assert "617" not in text


def test_export_sections_match_plain_text_risk_contacts_and_links(monkeypatch):
    profile = _sample_profile()
    profile["meta"]["riskMode"] = "high-recall"
    profile["meta"]["riskStatus"] = "completed"
    profile["identifiers"] = {
        "phones": [{"value": _EXPORT_PHONE, "count": 2}],
        "emails": [{"value": "demo@example.org", "count": 2}],
        "addresses": [{"value": "Минск, Примерная 10", "count": 1}],
        "socials": [{"value": "https://github.com/example/demo", "count": 1}],
        "messengers": [{"value": "t.me/demo", "count": 1}],
        "links": [{"value": "https://example.org/article", "count": 1}],
    }
    profile["links"] = {
        "total": 3,
        "resourcesTotal": 2,
        "kinds": [{"kind": "code", "label": "код", "count": 2}, {"kind": "video", "label": "видео", "count": 1}],
        "topics": [{"name": "backend", "count": 1}, {"name": "путешествия", "count": 1}],
        "resources": [
            {"name": "GitHub", "path": "example/demo", "kindLabel": "код", "topic": "backend", "count": 2, "restricted": True},
            {"name": "YouTube", "path": "watch", "kind": "video", "topic": "путешествия", "count": 1},
        ],
        "restrictedCount": 1,
        "restrictedResources": ["GitHub"],
        "note": "INTERNAL_LINK_NOTE_SENTINEL",
    }
    profile["riskCategories"] = [{
        "category": "drugs", "name": "Наркотики", "severity": "high",
        "confidence": 0.86, "mentions": 1, "evidence": ["RISK_QUOTE_SENTINEL"],
        "legalBasis": "LEGAL_BASIS_SENTINEL",
    }]
    profile["riskDiscovery"] = {
        "status": "completed",
        "hits": [
            {"category": "fraud", "name": "Мошенничество", "quote": "DISCOVERY_QUOTE_SENTINEL"},
            {"category": "fraud", "name": "Мошенничество", "quote": "DISCOVERY_QUOTE_SENTINEL"},
            {"category": "drugs", "name": "Наркотики", "quote": "DISCOVERY_QUOTE_SENTINEL"},
        ],
    }
    profile["report"] = build_report(profile)

    expected = (
        "Телефоны: 2 (значения не выводятся).",
        "Email:",
        "— demo@example.org (×2)",
        "Адреса:",
        "— Минск, Примерная 10",
        "Соцсети:",
        "— https://github.com/example/demo",
        "Мессенджеры:",
        "— t.me/demo",
        "Ссылки:",
        "— https://example.org/article",
        "Ссылки: 3 в 2 ресурсах.",
        "Типы ссылок: код (2), видео (1).",
        "Темы ссылок: backend (1), путешествия (1).",
        "— GitHub / example/demo — код; тема: backend; ссылок: 2; в списке РБ",
        "— YouTube / watch — video; тема: путешествия; ссылок: 1",
        "Найдено сообщений-кандидатов: 3.",
        "Категории кандидатов:",
        "— Мошенничество: 2",
        "— Наркотики: 1",
        "Дополнительный каскад подтвердил категорий: 1 (Наркотики).",
    )
    for text in (_docx_text(render_report_docx(profile)), _pdf_text(monkeypatch, profile)):
        for fragment in expected:
            assert fragment in text
        for forbidden in (
            _EXPORT_PHONE, "RISK_QUOTE_SENTINEL", "DISCOVERY_QUOTE_SENTINEL",
            "LEGAL_BASIS_SENTINEL", "INTERNAL_LINK_NOTE_SENTINEL",
            "Оценка вероятностная", "не обвинение",
        ):
            assert forbidden not in text


def _export_profile():
    profile = _sample_profile()
    profile["identifiers"] = {
        "phones": [{"kind": "phone", "value": _EXPORT_PHONE, "count": 2,
                    "firstSeen": "2026-10-01", "lastSeen": "2026-10-05", "examples": []}],
        "emails": [{"kind": "email", "value": "a.petrov@example.com", "count": 1,
                    "firstSeen": "2026-10-02", "lastSeen": "2026-10-02", "examples": []}],
        "addresses": [], "socials": [], "messengers": [], "links": [],
        "total": 2, "scannedMessages": 5, "skippedForwarded": 0,
    }
    profile["profileHistory"] = {
        "available": True,
        "fields": {"birthday": _EXPORT_BIRTHDAY, "phone_number": "+375 25 333-44-55"},
        "avatarCount": 0, "avatarFirstDate": "", "avatarLastDate": "",
        "usernames": [], "note": "поля профиля",
    }
    profile["report"] = build_report(profile)
    profile["report"]["summary"] += (
        f" Телефон: {_EXPORT_PHONE}; дата рождения: 05.03.1990; "
        f"дополнительный телефон: {_OTHER_PHONE}."
    )
    profile["report"]["details"].append(
        f"Контакт: {_EXPORT_PHONE}; телефон профиля: +375 25 333-44-55; "
        "родился 1990-03-05. "
        "Обычные даты: 2026-10-01, 05.10.2026, 2026-10-01 12:00; "
        "год: 2026; заказ: 1234567890. "
        "Телефон без известного значения: 123-456-78-90; "
        "международный: +1 234 567 890 123 45."
    )
    profile["report"]["llmSummary"] = (
        f"В переписке указан телефон {_EXPORT_PHONE} и дата рождения {_EXPORT_BIRTHDAY}."
    )
    profile["report"]["llmUsed"] = True
    profile["riskCategories"] = [
        {
            "category": "drugs",
            "name": "Наркотики",
            "severity": "high",
            "confidence": 0.8,
            "mentions": 2,
            "evidence": [
                "продаю мефедрон, пишите в личку",
                f"Телефон {_EXPORT_PHONE}, дата рождения 5 марта 1990 года",
            ],
            "legalBasis": "УК РБ: ст. 328",
        }
    ]
    profile["links"] = {
        "total": 1,
        "resourcesTotal": 1,
        "restrictedCount": 1,
        "restrictedResources": [f"Ресурс {_OTHER_PHONE}"],
        "resources": [{
            "host": "example.com", "path": "topic", "name": f"Ресурс {_EXPORT_PHONE}",
            "kindLabel": "сайт", "topic": f"Тема {_EXPORT_BIRTHDAY}", "count": 1,
            "restricted": True,
        }],
        "note": f"Заметка {_OTHER_PHONE}",
    }
    return profile


def test_export_model_only_uses_computed_facts():
    model = export_model(_export_profile())
    assert model["username"] == "Test"
    assert model["risks"][0]["name"] == "Наркотики"
    assert "evidence" not in model["risks"][0]
    assert "legal" not in model["risks"][0]
    assert any("Пол" == name for name, _, _ in model["demography"])


def test_document_omits_age_occupation_and_location_method_notes(monkeypatch):
    profile = _export_profile()
    profile["demographics"]["ageDebug"] = {"source": "markers"}
    profile["demographics"]["occupationSource"] = "text"
    profile["location"]["method"] = "ner+llm"
    profile["report"] = build_report(profile)

    model = export_model(profile)
    forbidden = (
        "Источник возраста:",
        "Источник занятости:",
        "Метод определения места:",
        "источник: маркеры этапа",
        "источник: текст",
        "(метод: ner+llm)",
    )
    assert all(label not in repr(model) for label in forbidden)
    assert any(row[0] == "Возраст" for row in model["demography"])
    assert any(row[0] == "Занятость" for row in model["demography"])
    assert any(row[0] == "Местоположение" for row in model["demography"])
    for text in (_docx_text(render_report_docx(profile)), _pdf_text(monkeypatch, profile)):
        assert all(label not in text for label in forbidden)


def test_export_model_redacts_phones_and_birthday_from_all_text():
    profile = _export_profile()
    profile["username"] = f"Test {_OTHER_PHONE}"
    profile["demographics"]["occupation"] = f"Разработчик {_EXPORT_PHONE}"
    profile["location"]["value"] = f"Москва, {_EXPORT_BIRTHDAY}"
    profile["activity"]["timezoneNote"] = f"Часовой пояс; телефон {_OTHER_PHONE}; дата 1.1.26 и телефон 123-456-7890"

    model = export_model(profile)
    serialized = repr(model)

    # Строки телефонов не экспортируются, агрегированное количество остаётся
    # в уже посчитанных деталях отчёта.
    assert all(row["group"] != "Телефон" for row in model["contacts"])
    assert any("телефоны — 1" in item for item in model["details"])

    for forbidden in (
        _EXPORT_PHONE, "375291111223", "+375253334455", "375253334455",
        _OTHER_PHONE, "80292223344", "123-456-78-90", "+1 234 567 890 123 45",
        "123-456-7890",
        _EXPORT_BIRTHDAY, "05.03.1990", "1990-03-05", "5 марта 1990",
    ):
        assert forbidden not in serialized

    # Фильтр применён и к сводке, и к прочим свободным полям модели.
    for field in ("summary", "llmSummary"):
        assert "[телефон скрыт]" in model[field]
    assert any("[телефон скрыт]" in item for item in model["restrictedResources"])
    assert any("[дата рождения скрыта]" in item for item in model["details"])
    assert "продаю мефедрон, пишите в личку" not in serialized
    assert "evidence" not in model["risks"][0]
    assert "[телефон скрыт]" in model["links"][0]["name"]
    assert "[дата рождения скрыта]" in model["links"][0]["topic"]
    assert "[телефон скрыт]" in model["activity"]["note"]

    # Обычные даты, год и голый номер заказа не становятся PII-маской.
    assert "2026-10-01" in serialized
    assert "05.10.2026" in serialized
    assert "2026-10-01 12:00" in serialized
    assert "дата 1.1.26" in model["activity"]["note"]
    assert "год: 2026" in serialized
    assert "заказ: 1234567890" in serialized

    # Исходный профиль не мутирует: API продолжает отдавать данные владельцу.
    assert _EXPORT_PHONE in profile["report"]["summary"]
    assert "05.03.1990" in profile["report"]["summary"]


def test_chat_report_and_export_omit_personal_demography():
    profile = _sample_profile()
    profile["username"] = "Рабочая группа"
    profile["meta"]["scope"] = "chat"
    profile["meta"]["authorCount"] = 4
    profile["demographics"] = {"gender": "Не применимо к профилю чата", "age": "Не применимо к профилю чата", "occupation": "Не применимо к профилю чата"}
    profile["location"] = {"value": "Не применимо к профилю чата", "method": "not-applicable"}
    profile["riskCategories"] = [{"category": "drugs", "name": "Наркотики", "severity": "high", "confidence": 0.9, "mentions": 1, "evidence": ["купил закладку"], "legalBasis": "УК РБ"}]
    profile["identifiers"] = {}
    profile["report"] = build_report(profile)
    model = export_model(profile)
    assert model["scope"] == "chat"
    assert model["demography"] == []
    assert "Категории в сообщениях чата" in " ".join(model["details"])
    payload = render_report_docx(profile)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        document = archive.read("word/document.xml").decode("utf-8")
    assert "Профиль чата" in document
    assert "Демография и локация" not in document
    assert "Категории в сообщениях чата" in document
    assert "УК РБ" not in document


def test_export_sources_are_sanitized_locators():
    profile = _export_profile()
    profile["reportSources"] = {
        "demographics.occupation": [{
            "kind": "message", "chatIndex": 0, "messageId": 7, "messageIndex": 3,
            "author": "Секретное Имя", "quote": f"работаю врачом, телефон {_EXPORT_PHONE}",
            "date": "2026-11-24T10:00:00",
        }],
    }
    model = export_model(profile)
    serialized = repr(model["sources"])
    assert "Чат №0, сообщение №7" in serialized
    assert "Секретное Имя" not in serialized
    assert "работаю врачом" not in serialized
    assert _EXPORT_PHONE not in serialized


def test_report_docx_is_a_real_document_with_cyrillic():
    profile = _export_profile()
    profile["report"] = build_report(profile)
    assert any("Оценка вероятностная" in item for item in profile["report"]["details"])
    payload = render_report_docx(profile)
    assert payload.startswith(b"PK")  # docx = zip
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        assert "word/document.xml" in names
        document = archive.read("word/document.xml").decode("utf-8")
        styles = archive.read("word/styles.xml").decode("utf-8")
    assert "Профиль" in document
    assert "Наркотики" in document
    assert 'descr="График активности: сообщения по часам"' in document
    assert 'descr="График активности: сообщения по дням недели"' in document
    assert "0F172A" in styles
    assert _EXPORT_PHONE not in document
    assert "375291111223" not in document
    assert _EXPORT_BIRTHDAY not in document
    assert "05.03.1990" not in document
    assert "1990-03-05" not in document
    assert "[телефон скрыт]" in document
    assert "[дата рождения скрыта]" in document
    assert "a.petrov@example.com" in document
    assert "Email:" in document
    assert "Ссылки: 1 в 1 ресурсах." in document
    assert "Ресурсы ссылок:" in document
    assert "в списке РБ" in document
    assert "УК РБ" not in document
    assert "Оценка вероятностная" not in document
    assert "не обвинение" not in document


def test_document_sources_are_after_contacts_links_and_risk(monkeypatch):
    profile = _export_profile()
    profile["reportSources"] = {
        "summary": [{"kind": "conversation", "chatIndex": 0, "count": 5, "label": "Вся переписка"}],
    }
    docx_text = _docx_text(render_report_docx(profile))
    pdf_text = _pdf_text(monkeypatch, profile)
    for text in (docx_text, pdf_text):
        assert text.index("Контакты и ссылки") < text.index("Ссылки и ресурсы")
        assert text.index("Ссылки и ресурсы") < text.rindex("Категории риска")
        assert text.rindex("Категории риска") < text.index("Источники")


def test_report_pdf_has_pages_and_cyrillic_font(monkeypatch):
    from app.services import report_export

    captured = {}
    original = report_export.export_model

    def capture(profile):
        model = original(profile)
        captured.update(model)
        return model

    monkeypatch.setattr(report_export, "export_model", capture)
    payload = render_report_pdf(_export_profile())
    assert payload.startswith(b"%PDF")
    raw = payload.decode("latin-1")
    # Встроенный TrueType — иначе reportlab рисует вместо кириллицы пустые
    # прямоугольники; DejaVu подставляется из fonts-dejavu-core.
    assert "FontFile2" in raw
    assert "DejaVu" in raw or "Arial" in raw or "Segoe" in raw
    assert len(payload) > 5000
    # Оба рендерера получают одну и ту же уже отфильтрованную модель.
    serialized = repr(captured)
    assert _EXPORT_PHONE not in serialized
    assert _EXPORT_BIRTHDAY not in serialized
    assert "[телефон скрыт]" in serialized
    assert "[дата рождения скрыта]" in serialized


def test_report_filename_is_ascii():
    # Кириллица в Content-Disposition ломает заголовок: остаются только
    # ASCII-символы, остальное — подчёркивания.
    assert safe_filename("Александр (Demo)", "pdf") == "profile_Demo.pdf"
    assert safe_filename("Иван", "docx") == "profile_report.docx"
    assert safe_filename("", "docx") == "profile_report.docx"

