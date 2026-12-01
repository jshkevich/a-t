"""Подсистема произвольных запросов («Спросить у профайла») — без скачивания моделей."""

import app.services.laya_decide as L
from app.services import custom_query as Q


class _NoulAgent:
    def predict(self, state, questions):
        return {"answers": {"q": {"noul": 0.9, "confidence": 0.9}}}


class _ChoiceAgent:
    def predict(self, state, questions):
        return {"answers": {"q": {"choice": "linux",
                                  "probabilities": {"windows": 0.1, "linux": 0.8, "macos": 0.1}}}}


class _ScoreAgent:
    def predict(self, state, questions):
        return {"answers": {"q": {"type": "score", "score": 1.8,
                                  "probabilities": {"0": 0.0, "1": 0.2, "2": 0.8},
                                  "confidence": 0.8}}}


def _use_fake(agent, monkeypatch):
    monkeypatch.setattr(L, "_LAYA_AGENT", agent)
    monkeypatch.setattr(L, "_LAYA_FAILED", False)
    monkeypatch.setattr(L, "_LAYA_MODEL_KEY", L._model_key())


def test_expand_tag_needs_no_manual_criteria():
    question, criteria = Q.expand_tag("машина")
    assert "машина" in question and criteria is None


def test_ask_noul(monkeypatch):
    _use_fake(_NoulAgent(), monkeypatch)
    r = Q.ask_custom(["купил машину"] * 5, "Касается ли автор темы?")
    assert r["kind"] == "noul" and r["verdict"] is True
    assert r["probability"] == L.calibrate(0.9) and r["note"] == "ok"


def test_ask_choice(monkeypatch):
    _use_fake(_ChoiceAgent(), monkeypatch)
    r = Q.ask_custom(["поставил ubuntu"] * 5, "Какая ОС?",
                     {"windows": "Windows", "linux": "Linux", "macos": "macOS"})
    assert r["kind"] == "choice" and r["verdict"] == "linux"
    assert r["confidence"] == L.calibrate(0.8)


def test_ask_score(monkeypatch):
    _use_fake(_ScoreAgent(), monkeypatch)
    r = Q.ask_custom(["устал"] * 5, "Усталость?", score_levels=["бодр", "обычно", "выгорел"])
    assert r["kind"] == "score" and r["verdict"] == 1.8
    assert r["levels"] == ["бодр", "обычно", "выгорел"]


def test_empty_and_unavailable_are_honest(monkeypatch):
    assert Q.ask_custom([], "вопрос?")["note"] == "no-data"
    monkeypatch.setattr(L, "_LAYA_AGENT", None)
    monkeypatch.setattr(L, "_LAYA_FAILED", True)
    monkeypatch.setattr(L, "_LAYA_MODEL_KEY", L._model_key())
    r = Q.ask_custom(["текст"] * 3, "вопрос?")
    assert r["verdict"] is None and r["confidence"] == 0.0


def test_ask_tag_wraps_template(monkeypatch):
    _use_fake(_NoulAgent(), monkeypatch)
    r = Q.ask_tag(["чиню двигатель"] * 5, "машина")
    assert r["tag"] == "машина" and r["verdict"] is True


def test_ask_accepts_rich_items(monkeypatch):
    _use_fake(_NoulAgent(), monkeypatch)
    r = Q.ask_custom(
        [{"text": "чиню двигатель", "author": "Alex", "date": "2024-01-05T22:10:00"}] * 3,
        "Касается ли автор темы?",
    )
    assert r["verdict"] is True and r["note"] == "ok"


def test_suggest_tags_proposes_without_claims():
    tags = Q.suggest_tags(["программирую на python, пишу код"] * 10)
    assert any(t["mentions"] >= 3 for t in tags)
    assert all("tag" in t for t in tags)


def test_schemas_roundtrip():
    from app.schemas import CustomQueryResponse

    out = CustomQueryResponse(username="u", result={"kind": "noul", "question": "q",
                                                   "verdict": True, "confidence": 0.7})
    assert out.result.verdict is True
