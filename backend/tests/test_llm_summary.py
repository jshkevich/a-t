"""LLM-модуль (Qwen3): промпт, факты, fallback — без скачивания модели."""

from unittest.mock import patch

from app.config import settings
from app.services import llm, runtime
from app.services.llm import (
    build_llm_prompt,
    collect_facts,
    generate_profile_summary,
    get_llm,
    is_llm_available,
    reset_llm_cache,
)
from app.services.report import attach_llm_summary


def _profile():
    return {
        "username": "Test",
        "demographics": {"gender": "Мужской", "age": "Молодой (18-25)",
                         "occupation": "Разработчик"},
        "topicsAndInterests": [{"name": "IT", "confidence": 0.9}],
        "nlpAnalysis": {
            "tonality": {"positive": 60, "neutral": 30, "negative": 10},
            "emotions": [{"label": "радость", "percentage": 60}],
            "communicationStyle": "Спокойный",
        },
        "activity": {"chronotype": "вечерний тип"},
        "location": {"value": "Минск", "confidence": 0.9, "evidence": ["LOCATION_EVIDENCE_SENTINEL"]},
        "meta": {"processedMessages": 42},
        "report": {"summary": "s", "details": [], "limitations": [],
                   "disclaimer": "", "lowDataWarning": False},
    }


def test_collect_facts_aggregates():
    facts = collect_facts(_profile())
    assert "IT" in facts["interests"]
    assert facts["tone"] == "позитивная"
    assert facts["total"] == 42
    assert "радость" in facts["emotion"]


def test_prompt_has_no_raw_messages_or_quotes_but_has_facts():
    facts = collect_facts(_profile())
    prompt = build_llm_prompt(facts)
    assert "IT" in prompt and "позитивная" in prompt
    assert "Минск" in prompt
    assert "LOCATION_EVIDENCE_SENTINEL" not in prompt
    assert "quotes" not in facts
    assert "цитаты" not in prompt.casefold()
    # Даже legacy-поле quotes не должно повторно попадать в промпт.
    facts["quotes"] = "LEGACY_QUOTE_SENTINEL"
    assert "LEGACY_QUOTE_SENTINEL" not in build_llm_prompt(facts)
    assert prompt.strip().endswith("Характеристика:")


def test_disabled_llm_returns_none_without_download():
    reset_llm_cache()
    with patch.object(settings, "llm_enabled", False):
        assert is_llm_available() is False
        assert get_llm() == (None, None)
        assert generate_profile_summary(_profile()) is None
    reset_llm_cache()


def test_failed_flag_short_circuits_without_network():
    reset_llm_cache()
    llm._LLM_FAILED.add(runtime.fingerprint())
    try:
        with patch.object(settings, "llm_enabled", True):
            assert is_llm_available() is False
            assert get_llm() == (None, None)
    finally:
        reset_llm_cache()


def test_attach_noop_when_disabled():
    reset_llm_cache()
    profile = _profile()
    with patch.object(settings, "llm_enabled", False):
        out = attach_llm_summary(profile)
    assert out["report"].get("llmUsed") in (False, None)
    assert not out["report"].get("llmSummary")
    reset_llm_cache()


def test_attach_uses_generated_text(monkeypatch=None):
    reset_llm_cache()
    profile = _profile()
    with patch.object(settings, "llm_enabled", True), \
         patch("app.services.llm.generate_profile_summary", return_value="Вероятно, тест."):
        out = attach_llm_summary(profile)
    assert out["report"]["llmUsed"] is True
    assert out["report"]["llmSummary"] == "Вероятно, тест."
    reset_llm_cache()
