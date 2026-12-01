"""Laya-слой: парсинг, калибровка, честные «не определено».

Пол, возраст и занятость из модуля убраны: они считаются морфологией и
извлечением из текста (tests/test_profile_extraction.py). Здесь остаётся
то, чем Laya всё ещё занят: стиль общения, произвольные вопросы и
поиск по смыслу.
"""

import app.services.laya_decide as L
from app.services import analysis


class _FakeChoiceAgent:
    def predict(self, state, questions):
        assert "q" in questions
        return {
            "answers": {
                "q": {
                    "choice": "youth",
                    "probabilities": {"teen": 0.1, "youth": 0.7, "adult": 0.15, "senior": 0.05},
                    "confidence": 0.7,
                }
            }
        }


class _FakeNoulAgent:
    def predict(self, state, questions):
        return {"answers": {k: {"noul": 0.9 if k == "c0" else 0.1} for k in questions}}


def _use_fake(agent, monkeypatch):
    monkeypatch.setattr(L, "_LAYA_AGENT", agent)
    monkeypatch.setattr(L, "_LAYA_FAILED", False)
    monkeypatch.setattr(L, "_LAYA_MODEL_KEY", L._model_key())


def test_calibrate_damps_overconfidence():
    assert L.calibrate(1.0) == 0.85
    assert L.calibrate(0.5) == 0.5
    assert L.calibrate(0.0) == 0.15


def test_laya_choice_returns_calibrated(monkeypatch):
    _use_fake(_FakeChoiceAgent(), monkeypatch)
    best, probs = L.laya_choice("я студент, сессия", "возраст?", {"teen": "t", "youth": "y", "adult": "a", "senior": "s"})
    assert best == "youth"
    assert probs["youth"] == L.calibrate(0.7)


def test_laya_choice_rejects_guessing(monkeypatch):
    class Guess:
        def predict(self, state, questions):
            return {"answers": {"q": {"choice": "youth", "probabilities": {"youth": 0.3, "adult": 0.28}}}}
    _use_fake(Guess(), monkeypatch)
    assert L.laya_choice("...", "возраст?", {"youth": "y", "adult": "a"}) is None


def test_laya_unavailable_returns_none(monkeypatch):
    monkeypatch.setattr(L, "_LAYA_AGENT", None)
    monkeypatch.setattr(L, "_LAYA_FAILED", True)
    monkeypatch.setattr(L, "_LAYA_MODEL_KEY", L._model_key())
    assert L.laya_predict("text", {"q": {"type": "noul", "instructions": "x"}}) is None
    assert L.laya_noul("text", {"a": "x"}) is None


def test_demographics_no_longer_route_through_laya(monkeypatch):
    """Контракт: пол, возраст и занятость больше не проходят через Laya.

    Раньше эти три вызова возвращали вердикт от модели, когда правила молчали.
    Теперь при отсутствии сигнала — честное «Не определено».
    """
    from app.services import demographics
    from app.services import occupation

    _use_fake(_FakeChoiceAgent(), monkeypatch)
    assert demographics._detect_age_by_rubert(["какой-то нейтральный текст"] * 5) == ("Не определен", 0.0)
    assert demographics._detect_gender_smart(["привет всем, как дела"] * 5) == ("Не определен", 0.0)
    assert occupation.extract_occupation(["ок", "привет", "норм"] * 5) == (occupation._UNKNOWN, 0.0)


def test_interests_have_no_laya_path(monkeypatch):
    """Интересы извлекаются из текста; переключателя `laya` больше нет."""
    from app.config import settings
    from app.services import interests as I

    monkeypatch.setattr(settings, "interests_decider", "laya")
    # Значение `laya` более не выбирает модель: путь остаётся текстовым.
    result = I._extract_interests_dynamic([{"text": "бегу по утрам в парке", "author": "u", "date": ""}])
    assert len(result) == 1  # слишком короткий текст — честное «не выражены»
    assert result[0].name == I.UNKNOWN_INTEREST


def test_style_still_uses_laya(monkeypatch):
    """Стиль общения остаётся на модели: у него нет морфологического сигнала."""
    from app.services import style as S

    class StyleAgent:
        def predict(self, state, questions):
            return {"answers": {
                "style": {"choice": "friendly", "probabilities": {"friendly": 0.8, "neutral": 0.1, "skeptic": 0.05, "aggressive": 0.05}},
                "toxic": {"noul": 0.05},
            }}
    _use_fake(StyleAgent(), monkeypatch)
    text, conf = S._analyze_communication_style_detailed(["привет, спасибо!"] * 3, {"positive": 10, "neutral": 80, "negative": 10})
    assert "Доброжелательный" in text
    assert conf == L.calibrate(0.8)


def test_style_laya_only(monkeypatch):
    from app.services import style as S

    class StyleAgent:
        def predict(self, state, questions):
            return {"answers": {
                "style": {"choice": "friendly", "probabilities": {"friendly": 0.8, "neutral": 0.1, "skeptic": 0.05, "aggressive": 0.05}},
                "toxic": {"noul": 0.05},
            }}
    _use_fake(StyleAgent(), monkeypatch)
    text, conf = S._analyze_communication_style_detailed(["привет, спасибо!"] * 3, {"positive": 10, "neutral": 80, "negative": 10})
    assert "Доброжелательный" in text
    assert conf == L.calibrate(0.8)


def test_style_no_laya_is_neutral(monkeypatch):
    from app.services import style as S

    monkeypatch.setattr(L, "laya_predict_full", lambda *a, **k: None)
    text, conf = S._analyze_communication_style_detailed(["привет"] * 3, {"positive": 10, "neutral": 80, "negative": 10})
    assert conf == 0.0


def test_registry_exposes_laya(monkeypatch):
    _use_fake(_FakeChoiceAgent(), monkeypatch)
    import app.services.model_registry as R

    R._MODELS["laya"] = None
    assert R.get_model("laya") is not None
    assert analysis.get_laya_agent is R.get_laya_agent


def test_removed_models_unknown():
    import app.services.model_registry as R

    for dead in ("age", "zero_shot", "qa", "toxicity", "ner"):
        try:
            R.get_model(dead)
        except KeyError:
            continue
        raise AssertionError(f"expected KeyError for {dead}")
