"""Стиль коммуникации — Laya-only (choice + noul за 1 forward pass).

Политика: никаких вторых моделей (rubert-toxicity убран).
Недоступность Laya честно даёт нейтральный стиль с 0.0.
"""

from __future__ import annotations


_STYLE_MAP = {
    "friendly": "Доброжелательный, вежливый и позитивный стиль.",
    "neutral": "Спокойный, нейтральный и информативный стиль общения.",
    "skeptic": "Скептичный, критикующий, но в рамках приличия.",
    "aggressive": "Агрессивный стиль, возможны оскорбления.",
}


def _analyze_communication_style_detailed(messages: list, tonality: dict) -> tuple[str, float]:
    if not messages:
        return "Нейтральный стиль общения.", 0.0

    from app.services import laya_decide
    from app.services.laya_decide import message_text

    items = [m for m in messages if message_text(m)]
    if not items:
        return "Нейтральный стиль общения.", 0.0
    try:
        answers = laya_decide.laya_predict_full(
            items,
            {
                "style": {
                    "type": "choice",
                    "instructions": "Какой стиль общения у автора текста?",
                    "criteria": {
                        "friendly": "доброжелательный, вежливый, позитивный",
                        "neutral": "спокойный, нейтральный, информативный",
                        "skeptic": "скептичный, критикующий, но в рамках приличия",
                        "aggressive": "агрессивный, оскорбительный, угрожающий",
                    },
                },
                "toxic": {"type": "noul", "instructions": "Содержит ли текст оскорбления, мат или угрозы?"},
            },
        )
    except Exception:
        return "Нейтральный стиль общения.", 0.0
    if not answers:
        return "Нейтральный стиль общения.", 0.0

    s = answers.get("style") or {}
    probs = s.get("probabilities") or {}
    best = s.get("choice") or (max(probs, key=probs.get) if probs else None)
    if best not in _STYLE_MAP or not probs:
        return "Нейтральный стиль общения.", 0.0
    # Отсев «угадывания» (те же пороги, что в laya_choice): топ-1 обязан
    # быть уверенным и с отрывом, иначе — честный нейтральный.
    ordered = sorted((float(v) for v in probs.values()), reverse=True)
    if ordered[0] < 0.28 or (ordered[0] - (ordered[1] if len(ordered) > 1 else 0.0)) < 0.05:
        return "Нейтральный стиль общения.", 0.0
    conf = laya_decide.calibrate(probs[best])

    t = answers.get("toxic") or {}
    if "noul" in t and best == "aggressive":
        conf = max(conf, laya_decide.calibrate(t["noul"]))
    return _STYLE_MAP[best], round(float(conf), 2)
