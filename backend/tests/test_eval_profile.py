"""Eval-контур: математика метрик + раннер на замоканных модулях (без моделей)."""

from eval import metrics as M
from eval import run_eval as R


def test_accuracy_ignores_unknown_and_null_expected():
    out = M.accuracy([
        ("Мужской", "Мужской"),      # hit
        ("Женский", "Мужской"),      # miss
        ("Не определен", "Мужской"),  # молчание — не ошибка
        ("Мужской", None),            # нет разметки — вне метрики
    ])
    assert out["n"] == 3
    assert out["accuracy"] == 0.5
    assert out["unknown_rate"] == round(1 / 3, 3)


def test_ece_perfect_and_terrible():
    perfect = [(True, 0.95), (True, 0.85), (False, 0.05), (False, 0.15)]
    assert M.ece(perfect) < 0.15
    terrible = [(False, 0.9), (False, 0.85), (True, 0.1)]
    assert M.ece(terrible) > 0.5


def test_ece_empty():
    assert M.ece([]) == 0.0


def test_interest_recall():
    r = M.interest_recall(["Программирование", "Футбол"], ["программирование", "Кино"])
    assert r["recall"] == 0.5
    assert r["missed"] == ["кино"]
    assert M.interest_recall(["x"], []) == {"n": 0, "recall": 1.0}


def test_load_cases_validation(tmp_path):
    ok = tmp_path / "ok.json"
    ok.write_text('{"id": "a", "messages": ["hi"], "expected": {"age": "x"}}', encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text('{"messages": []}', encoding="utf-8")
    broken = tmp_path / "broken.json"
    broken.write_text('{oops', encoding="utf-8")
    cases, errors = R.load_cases(tmp_path)
    assert [c["id"] for c in cases] == ["a"]
    assert len(errors) == 2


def test_summarize_counts_mistakes():
    evaluations = [
        {"id": "c1",
         "age": {"got": "Молодой (18-25)", "confidence": 0.8, "expected": "Молодой (18-25)"},
         "gender": {"got": "Не определен", "confidence": 0.0, "expected": "Мужской"},
         "interests": {"got": ["Программирование"], "expected": ["Программирование", "Кино"]},
         "occupation": {"got": "Не определена (мало данных)", "confidence": 0.0, "expected": None}},
        {"id": "c2",
         "age": {"got": "Взрослый (25-45)", "confidence": 0.7, "expected": "Молодой (18-25)"},
         "gender": {"got": "Мужской", "confidence": 0.6, "expected": "Мужской"},
         "interests": {"got": [], "expected": []},
         "occupation": {"got": "Разработчик", "confidence": 0.5, "expected": "Разработчик"}},
    ]
    report = R.summarize(evaluations)
    assert report["n_cases"] == 2
    assert report["age"]["accuracy"] == 0.5
    assert report["gender"]["accuracy"] == 1.0
    assert report["occupation"]["accuracy"] == 1.0
    assert report["interests"]["recall"] == 0.5
    assert {e["id"] for e in report["errors"]} == {"c1", "c2"}


def test_evaluate_case_uses_fake_laya(monkeypatch):
    """Сквозной прогон кейса: боевые функции + замоканная Laya."""
    import app.services.laya_decide as L

    class Fake:
        def predict(self, state, questions):
            out = {}
            for qid, q in questions.items():
                if q["type"] == "choice":
                    keys = list(q["criteria"].keys())
                    out[qid] = {"choice": keys[0],
                                "probabilities": {k: (0.8 if k == keys[0] else 0.2 / max(len(keys) - 1, 1)) for k in keys}}
                else:
                    out[qid] = {"noul": 0.9, "confidence": 0.9}
            return {"answers": out}

    monkeypatch.setattr(L, "_LAYA_AGENT", Fake())
    monkeypatch.setattr(L, "_LAYA_FAILED", False)
    monkeypatch.setattr(L, "_LAYA_MODEL_KEY", L._model_key())
    case = {"id": "t",
            "messages": ["текст про python и код"] * 10,
            "expected": {"age": "Молодой (18-25)", "gender": "Мужской",
                         "interests": [], "occupation": None}}
    out = R.evaluate_case(case)
    assert out["id"] == "t"
    assert out["age"]["got"] and out["gender"]["got"]
    assert isinstance(out["interests"]["got"], list)
