"""Тесты LLM-проверки профиля и нескольких мест.

Модель не загружается: `risk_llm.generate_chat` подменяется каноническим
JSON-ответом. Проверяется разбор, обязательная цитата и слияние с правилами.
"""

from __future__ import annotations

import json

import pytest

from app.config import settings
from app.services import profile_llm as P
from app.services.demographics import gender_consistency_report
from app.services.location import detect_location
from app.services.occupation import extract_occupation


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    P._CACHE.clear()
    monkeypatch.setattr(settings, "profile_llm_enabled", True)
    monkeypatch.setattr(settings, "profile_llm_cache", True)
    monkeypatch.setattr(settings, "profile_llm_min_confidence", 0.6)
    monkeypatch.setattr(settings, "risk_llm_model_name", "Qwen/Qwen3.5-0.8B")
    yield
    P._CACHE.clear()


def _answer(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _fake(monkeypatch, raw: str):
    from app.services import risk_llm

    monkeypatch.setattr(
        risk_llm, "generate_chat", lambda *args, **kwargs: [raw]
    )


def test_profile_llm_extracts_facts_with_quotes(monkeypatch):
    raw = _answer(
        {
            "age": {"years": 34, "confidence": 0.9, "quote": "мне 34 года"},
            "locations": [
                {"name": "Минск", "confidence": 0.9, "quote": "живу в Минске"},
                {"name": "Гомель", "confidence": 0.7, "quote": "родом из Гомеля"},
            ],
            "occupation": {
                "title": "врач",
                "confidence": 0.9,
                "quote": "работаю врачом",
            },
            "genderConsistency": {
                "mismatch": True,
                "direction": "male_verdict_female_forms",
                "confidence": 0.8,
                "quote": "я пошла в магазин",
                "note": "женская форма от первого лица",
            },
        }
    )
    _fake(monkeypatch, raw)
    result = P.analyze(
        [
            "мне 34 года, живу в Минске, работаю врачом",
            "родом из Гомеля",
            "я пошла в магазин",
        ]
    )
    assert result["age"]["years"] == 34
    assert [item["name"] for item in result["locations"]] == ["Минск", "Гомель"]
    assert result["occupation"]["title"] == "врач"
    assert result["genderConsistency"]["mismatch"] is True
    assert result["genderChecked"] is True


def test_profile_llm_rejects_quote_not_in_text(monkeypatch):
    """Модель не может «вспомнить» факт, которого нет в переданных цитатах."""
    raw = _answer(
        {
            "age": {"years": 40, "confidence": 0.9, "quote": "мне 40 лет"},
            "locations": [{"name": "Сочи", "confidence": 0.9, "quote": "живу в Сочи"}],
            "occupation": None,
            "genderConsistency": {
                "mismatch": True,
                "direction": "male_verdict_female_forms",
                "confidence": 0.9,
                "quote": "я пошла",
                "note": "",
            },
        }
    )
    _fake(monkeypatch, raw)
    result = P.analyze(["мне 34 года", "живу в Минске"])
    assert result["age"] is None
    assert result["locations"] == []
    assert result["genderConsistency"] is None


def test_profile_llm_rejects_fact_that_contradicts_quote(monkeypatch):
    """Сама цитата есть, но возраст/профессия/город в ней не подтверждены."""
    raw = _answer(
        {
            "age": {"years": 99, "confidence": 0.99, "quote": "МНЕ 34 ГОДА"},
            "locations": [
                {"name": "Сочи", "confidence": 0.99, "quote": "живу в Минске"}
            ],
            "occupation": {
                "title": "кот",
                "confidence": 0.99,
                "quote": "мне 34 года",
            },
            "genderConsistency": None,
        }
    )
    _fake(monkeypatch, raw)
    result = P.analyze(["мне 34 года, живу в Минске"])
    assert result["age"] is None
    assert result["locations"] == []
    assert result["occupation"] is None


def test_profile_llm_accepts_inflected_occupation_and_location(monkeypatch):
    raw = _answer(
        {
            "age": None,
            "locations": [
                {"name": "Гомель", "confidence": 0.9, "quote": "родом из Гомеля"}
            ],
            "occupation": {
                "title": "врач",
                "confidence": 0.9,
                "quote": "работаю врачом",
            },
            "genderConsistency": None,
        }
    )
    _fake(monkeypatch, raw)
    result = P.analyze(["родом из Гомеля", "работаю врачом"])
    assert result["locations"][0]["name"] == "Гомель"
    assert result["occupation"]["title"] == "врач"


def test_profile_llm_validates_event_age_against_reference_year(monkeypatch):
    raw = _answer(
        {
            "age": {
                "years": 27,
                "confidence": 0.9,
                "quote": "в 2015 году закончил школу",
            },
            "locations": [],
            "occupation": None,
            "genderConsistency": None,
        }
    )
    _fake(monkeypatch, raw)
    accepted = P.analyze(
        ["в 2015 году закончил школу"], reference_year=2026
    )
    assert accepted["age"]["years"] == 27
    P._CACHE.clear()
    raw = _answer(
        {
            "age": {
                "years": 99,
                "confidence": 0.9,
                "quote": "в 2015 году закончил школу",
            },
            "locations": [],
            "occupation": None,
            "genderConsistency": None,
        }
    )
    _fake(monkeypatch, raw)
    rejected = P.analyze(
        ["в 2015 году закончил школу"], reference_year=2026
    )
    assert rejected["age"] is None


def test_profile_llm_rejects_interest_hidden_by_prompt_budget(monkeypatch):
    """Валидатор не знает кандидата, которого модель не видела в промпте."""
    monkeypatch.setattr(settings, "profile_llm_text_max_chars", 1000)
    raw = _answer(
        {
            "age": None,
            "locations": [],
            "occupation": None,
            "genderConsistency": None,
            "interests": [
                {"id": 2, "keep": True, "name": "крипта", "confidence": 0.9}
            ],
        }
    )
    _fake(monkeypatch, raw)
    interests = [
        {
            "name": ("тема" + str(index) + "ы" * 70)[:80],
            "evidence": ["ы" * 180, "ы" * 180],
        }
        for index in range(8)
    ]
    content, visible_quotes, visible_interests = P._prepare_content(
        ["мне 34 года"],
        1000,
        gender_debug=None,
        occupation="",
        age="34",
        locations=[],
        person_name="",
        interests=interests,
    )
    assert len(content) <= 1000
    assert visible_quotes == ["мне 34 года"]
    assert len(visible_interests) < len(interests)
    result = P.analyze(["мне 34 года"], interests=interests)
    assert result["interests"] == []


def test_profile_llm_rejects_meta_occupation(monkeypatch):
    """«Срок обучения 5 лет» — не профессия, даже если ответила модель."""
    raw = _answer(
        {
            "age": None,
            "locations": [],
            "occupation": {
                "title": "срок обучения 5 лет",
                "confidence": 0.95,
                "quote": "срок обучения 5 лет",
            },
            "genderConsistency": None,
        }
    )
    _fake(monkeypatch, raw)
    result = P.analyze(["учусь на срок обучения 5 лет"])
    assert result["occupation"] is None


def test_profile_llm_reviews_interests_by_id(monkeypatch):
    """LLM убирает «ахахаха» и может уточнить название темы, но не добавить новую."""
    raw = _answer(
        {
            "age": None,
            "locations": [],
            "occupation": None,
            "genderConsistency": None,
            "interests": [
                {"id": 1, "keep": False, "name": "", "confidence": 0.0},
                {"id": 2, "keep": True, "name": "рыбалка", "confidence": 0.9},
            ],
        }
    )
    _fake(monkeypatch, raw)
    result = P.analyze(
        ["ахахаха", "ездил на рыбалку с отцом"],
        interests=[
            {"name": "ахахах", "confidence": 0.5, "evidence": ["ахахаха"]},
            {
                "name": "река, удочка",
                "confidence": 0.6,
                "evidence": ["ездил на рыбалку с отцом"],
            },
        ],
    )
    assert result["interestsChecked"] is True
    entries = {item["candidate"]: item for item in result["interests"]}
    assert entries["ахахах"]["keep"] is False
    assert entries["река, удочка"]["keep"] is True
    assert entries["река, удочка"]["name"] == "рыбалка"


def test_profile_llm_rejects_junk_interest_name(monkeypatch):
    """Переименование не должно вернуть смех вместо темы."""
    raw = _answer(
        {
            "age": None,
            "locations": [],
            "occupation": None,
            "genderConsistency": None,
            "interests": [
                {"id": 1, "keep": True, "name": "ахахаха", "confidence": 0.9}
            ],
        }
    )
    _fake(monkeypatch, raw)
    result = P.analyze(
        ["ездил на рыбалку с отцом"],
        interests=[
            {
                "name": "река, удочка",
                "confidence": 0.6,
                "evidence": ["ездил на рыбалку с отцом"],
            }
        ],
    )
    assert result["interests"][0]["name"] == "река, удочка"


def test_profile_llm_cannot_keep_laughter_as_interest(monkeypatch):
    """Даже если модель сказала keep=true, смех темой не становится."""
    raw = _answer(
        {
            "age": None,
            "locations": [],
            "occupation": None,
            "genderConsistency": None,
            "interests": [
                {"id": 1, "keep": True, "name": "ахахах", "confidence": 0.8}
            ],
        }
    )
    _fake(monkeypatch, raw)
    result = P.analyze(
        ["ахахаха", "хаха ну ты даёшь"],
        interests=[
            {"name": "ахахах", "confidence": 0.5, "evidence": ["ахахаха"]}
        ],
    )
    assert result["interests"][0]["keep"] is False


def test_profile_llm_disabled_returns_empty(monkeypatch):
    monkeypatch.setattr(settings, "profile_llm_enabled", False)
    assert P.analyze(["мне 34 года"]) == {}


def test_location_returns_up_to_five_places():
    loc = detect_location(
        [
            "живу в Минске",
            "родом из Гомеля",
            "лечу в Париж",
            "в отпуске был в Стамбуле",
            "мечтаю о Праге",
            "работал в Варшаве",
        ],
        language="ru",
    )
    names = [item["name"] for item in loc["locations"]]
    assert 1 <= len(names) <= 5
    assert "Минск" in names
    assert loc["value"] == names[0]
    assert all(item["evidence"] for item in loc["locations"] if item["method"] != "ner")


def test_location_deduplicates_forms():
    loc = detect_location(["живу в Казани", "Казань красивый город"], language="ru")
    names = [item["name"].lower() for item in loc["locations"]]
    assert names.count("казань") == 1


def test_occupation_meta_phrase_is_not_a_job():
    assert extract_occupation(["я учусь на срок обучения 5 лет"]) == (
        "Не определена (мало данных)",
        0.0,
    )


def test_occupation_stops_at_clause_boundary():
    """«врач, работаю в поликлинике» — профессия «врач», а не «врач работаю»."""
    occupation, confidence = extract_occupation(
        ["по профессии я врач, работаю в поликлинике"]
    )
    assert occupation == "врач"
    assert confidence > 0


def test_gender_consistency_flags_conflicting_author_forms():
    """Мужской вердикт + «я сказала» — конфликт виден без LLM."""
    debug = {
        "forms": [
            {"word": "купил", "gender": "Мужской", "author": True, "weight": 3.0,
             "clause": "я купил машину"},
            {"word": "сказала", "gender": "Женский", "author": True, "weight": 3.0,
             "clause": "я сказала что приду"},
        ]
    }
    report = gender_consistency_report("Мужской", debug)
    assert report["mismatch"] is True
    assert report["direction"] == "male_verdict_female_forms"
    assert report["quote"] == "я сказала что приду"
    assert report["source"] == "morphology"


def test_gender_consistency_ignores_third_party_forms():
    debug = {
        "forms": [
            {"word": "сказала", "gender": "Женский", "author": False, "weight": 0.5,
             "clause": "моя жена сказала"},
            {"word": "купил", "gender": "Мужской", "author": True, "weight": 3.0,
             "clause": "я купил"},
        ]
    }
    assert gender_consistency_report("Мужской", debug) == {}
