"""Метрики eval-контура (чистые функции, без моделей — unit-тестируемы).

- accuracy: доля точных совпадений (по ненулевым предсказаниям отдельно).
- unknown_rate: доля честных «не определено» — высокое значение при хорошей
  accuracy нормально, высокое при плохой accuracy = модель молчит вместо ошибок.
- ece: Expected Calibration Error — насколько confidence врёт.
  ECE > 0.2 = вероятности нельзя показывать пользователям как есть.
- interest_recall: доля ожидаемых интересов, найденных в топ-K предсказанных.
"""

from __future__ import annotations


def accuracy(pairs: list[tuple[str | None, str | None]]) -> dict:
    """pairs: (predicted, expected). «Не определено» = молчание, не ошибка."""
    scored = [(p, e) for p, e in pairs if e]
    answered = [(p, e) for p, e in scored if not is_unknown_prediction(p)]
    return {
        "n": len(scored),
        "unknown_rate": round(1.0 - len(answered) / max(len(scored), 1), 3),
        "accuracy": round(
            sum(1 for p, e in answered if _norm(p) == _norm(e)) / max(len(answered), 1), 3
        )
        if answered
        else 0.0,
    }


def _norm(value: str | None) -> str:
    return str(value or "").strip().lower()


_UNKNOWN_PREFIXES = (
    "не определен",  # «Не определен»
    "не определена",  # «Не определена (мало данных)»
    "интересы не выражены",
    "мало данных",
)


def is_unknown_prediction(value: str | None) -> bool:
    """Честное «не знаю» (строка-плейсхолдер, а не None) — молчание, не ошибка."""
    if value is None:
        return True
    s = str(value).strip().lower()
    return not s or s.startswith(_UNKNOWN_PREFIXES)


def ece(flags: list[tuple[bool, float]], n_bins: int = 10) -> float:
    """flags: (correct: bool, confidence: float). Возвращает ECE 0..1."""
    if not flags:
        return 0.0
    bins: list[list[float]] = [[] for _ in range(n_bins)]
    accs: list[list[float]] = [[] for _ in range(n_bins)]
    for correct, conf in flags:
        try:
            c = max(0.0, min(1.0, float(conf)))
        except (TypeError, ValueError):
            continue
        idx = min(int(c * n_bins), n_bins - 1)
        bins[idx].append(c)
        accs[idx].append(1.0 if correct else 0.0)
    total = sum(len(b) for b in bins) or 1
    err = 0.0
    for b, a in zip(bins, accs):
        if not b:
            continue
        err += len(b) / total * abs(sum(a) / len(a) - sum(b) / len(b))
    return round(err, 3)


def interest_recall(predicted: list[str], expected: list[str]) -> dict:
    """Recall ожидаемых интересов в предсказанных (регистронезависимо)."""
    exp = {_norm(e) for e in expected if str(e).strip()}
    if not exp:
        return {"n": 0, "recall": 1.0}
    pred = {_norm(p) for p in predicted}
    hit = exp & pred
    return {
        "n": len(exp),
        "recall": round(len(hit) / len(exp), 3),
        "missed": sorted(exp - pred),
        "extra": sorted(pred - exp),
    }
