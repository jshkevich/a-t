"""Чанкинг всей истории: нарезка, агрегация, full-обёртки (фейковый агент)."""

import app.services.laya_decide as L


class _ContentAwareAgent:
    """Возвращает вероятности по содержимому чанка (проверяем агрегацию)."""

    def __init__(self):
        self.calls = 0

    def predict(self, state, questions):
        self.calls += 1
        body = state.get("body", "") if isinstance(state, dict) else str(state)
        out = {}
        for qid, q in questions.items():
            if q["type"] == "choice":
                if "teen" in body:
                    out[qid] = {"choice": "teen",
                                "probabilities": {"teen": 0.8, "adult": 0.2}}
                else:
                    out[qid] = {"choice": "adult",
                                "probabilities": {"teen": 0.2, "adult": 0.8}}
            elif q["type"] == "score":
                out[qid] = {"type": "score", "score": 2.0,
                            "probabilities": {"0": 0.0, "1": 0.0, "2": 1.0}}
            else:
                out[qid] = {"noul": 0.9 if "bmw" in body else 0.1}
        return {"answers": out}


def _use_fake(agent, monkeypatch):
    monkeypatch.setattr(L, "_LAYA_AGENT", agent)
    monkeypatch.setattr(L, "_LAYA_FAILED", False)
    monkeypatch.setattr(L, "_LAYA_MODEL_KEY", L._model_key())


def test_chunk_small_history_single_chunk():
    chunks = L.chunk_messages(["a", "bb", "ccc"])
    assert chunks == ["a bb ccc"]


def test_chunk_keeps_whole_messages():
    msgs = ["x" * 2000, "y" * 2000, "z" * 2000]
    chunks = L.chunk_messages(msgs, max_chunks=8, char_limit=3000)
    assert len(chunks) == 3
    assert all(len(c) <= 3000 for c in chunks)


def test_chunk_splits_giant_message():
    chunks = L.chunk_messages(["q" * 7000], max_chunks=8, char_limit=3000)
    assert len(chunks) == 3
    assert "".join(chunks) == "q" * 7000


def test_chunk_merges_long_history_covering_all_periods():
    msgs = [f"msg-{i:03d} " + "w" * 50 for i in range(200)]
    chunks = L.chunk_messages(msgs, max_chunks=4, char_limit=3000)
    assert len(chunks) == 4
    joined = " ".join(chunks)
    assert "msg-000" in joined and "msg-199" in joined


def test_chunk_empty():
    assert L.chunk_messages([]) == []
    assert L.chunk_messages(["  ", ""]) == []


def test_predict_full_choice_means(monkeypatch):
    agent = _ContentAwareAgent()
    _use_fake(agent, monkeypatch)
    teen = ["teen школа домашка " + "слово " * 300] * 2
    adult = ["работа ипотека " + "дело " * 300] * 2
    answers = L.laya_predict_full(
        teen + adult, {"q": {"type": "choice", "instructions": "возраст?",
                             "criteria": {"teen": "t", "adult": "a"}}}, max_chunks=8)
    # чанки разных типов усреднились: ~0.5/0.5
    assert abs(answers["q"]["probabilities"]["teen"] - 0.5) < 0.15
    assert agent.calls >= 2  # реально прошлись по нескольким чанкам, а не по хвосту


def test_predict_full_noul_takes_max(monkeypatch):
    agent = _ContentAwareAgent()
    _use_fake(agent, monkeypatch)
    msgs = ["просто текст " * 400] * 3 + ["купил bmw e34"]
    answers = L.laya_predict_full(msgs, {"c0": {"type": "noul", "instructions": "машина?"}})
    assert answers["c0"]["noul"] == 0.9
    assert agent.calls >= 2


def test_predict_full_score_means(monkeypatch):
    agent = _ContentAwareAgent()
    _use_fake(agent, monkeypatch)
    answers = L.laya_predict_full(["a", "b"], {"s": {"type": "score", "instructions": "s",
                                                     "criteria": ["x", "y", "z"]}})
    assert answers["s"]["score"] == 2.0


def test_predict_full_empty(monkeypatch):
    _use_fake(_ContentAwareAgent(), monkeypatch)
    assert L.laya_predict_full([], {"q": {"type": "noul", "instructions": "x"}}) is None
    assert L.laya_predict_full(["a"], {}) is None


def test_choice_full_margin_on_aggregated(monkeypatch):
    _use_fake(_ContentAwareAgent(), monkeypatch)
    # 50/50 среднее по чанкам → margin 0 → честный None
    mixed = ["teen школа " + "слово " * 300] * 2 + ["работа дело " + "обычно " * 300] * 2
    assert L.laya_choice_full(mixed, "возраст?", {"teen": "t", "adult": "a"}) is None
    # явный перевес → ответ с калибровкой
    res = L.laya_choice_full(["teen школа"] * 10, "возраст?", {"teen": "t", "adult": "a"})
    assert res[0] == "teen" and res[1]["teen"] == L.calibrate(0.8)


def test_noul_full_calibrated(monkeypatch):
    _use_fake(_ContentAwareAgent(), monkeypatch)
    out = L.laya_noul_full(["текст"] * 5 + ["bmw"], {"c0": "машина?"})
    assert out == {"c0": L.calibrate(0.9)}


def test_noul_full_unavailable(monkeypatch):
    monkeypatch.setattr(L, "_LAYA_AGENT", None)
    monkeypatch.setattr(L, "_LAYA_FAILED", True)
    monkeypatch.setattr(L, "_LAYA_MODEL_KEY", L._model_key())
    assert L.laya_noul_full(["a"], {"c0": "x"}) is None
    assert L.laya_choice_full(["a"], "q?", {"a": "a"}) is None


def test_format_message_markup():
    assert L.message_text({"text": " hi "}) == "hi"
    assert L.message_text(" plain ") == "plain"
    assert L.format_message({"text": "t", "author": "A", "date": "2024-01-05T22:10:00"}) == "[A · 2024-01-05 22:10] t"
    assert L.format_message({"text": "t"}) == "t"
    assert L.format_message("s") == "s"


def test_chunk_keeps_markup():
    chunks = L.chunk_messages([
        {"text": "первое", "author": "Alex", "date": "2024-01-05T22:10:00"},
        {"text": "второе", "author": "Alex", "date": ""},
        "третье без меты",
    ])
    assert len(chunks) == 1
    assert "[Alex · 2024-01-05 22:10] первое" in chunks[0]
    assert "[Alex] второе" in chunks[0]
    assert "третье без меты" in chunks[0]


def test_choice_full_with_rich_items(monkeypatch):
    seen = []

    class MarkupAgent:
        def predict(self, state, questions):
            body = state.get("body", "")
            seen.append(body)
            return {"answers": {"q": {"choice": "adult",
                                              "probabilities": {"teen": 0.1, "adult": 0.9}}}}

    _use_fake(MarkupAgent(), monkeypatch)
    res = L.laya_choice_full(
        [{"text": "сессия", "author": "Alex", "date": "2024-01-05T22:10:00"}],
        "Возраст?", {"teen": "t", "adult": "a"})
    assert res[0] == "adult"
    assert "[Alex" in seen[0] and "2024-01-05" in seen[0]
