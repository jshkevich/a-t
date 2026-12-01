"""Подсистема произвольных запросов к профилю — «Спросить у профайла».

Laya-only, zero-shot: вопросы заранее прописывать НЕ нужно.
Короткий тег («машина», «кофе») или свободный вопрос пользователя
разворачиваются в Laya-вопрос по шаблону и считаются за 1 forward pass.

- `expand_tag(tag)` — тег → готовый вопрос (noul).
- `ask_custom(messages, question, criteria=None, score_levels=None)` —
  универсальный опрос: noul по умолчанию, choice при заданных критериях,
  score при заданной шкале. Всегда возвращает verdict + confidence +
  цитаты-доказательства из чата.
- `suggest_tags(messages)` — авто-гипотезы из частых существительных
  («похоже, тут есть тема X — спросить?»), без автоматических утверждений.

Недоступность Laya / пустые сообщения / неуверенность — честный
verdict None с confidence 0.0, а не угадывание.
"""

from __future__ import annotations

import logging
from collections import Counter

logger = logging.getLogger(__name__)

# Лимит цитат-доказательств на ответ
_EVIDENCE_LIMIT = 3


def expand_tag(tag: str) -> tuple[str, dict | None]:
    """Развернуть короткий тег в готовый вопрос.

    Возвращает (question_text, criteria|None). Пока всегда noul:
    «касается ли автора тема» — самый честный zero-shot формат,
    не требующий выдуманных вариантов ответа.
    """
    t = (tag or "").strip().strip("«»\"'")[:80]
    question = (
        f"Касается ли автор темы «{t}»: владеет, пользуется, "
        f"интересуется или регулярно упоминает это в своих сообщениях?"
    )
    return question, None


def _evidence_terms(*texts: str) -> list[str]:
    """Леммы для подбора цитат-доказательств (без стоп-слов и мусора)."""
    try:
        from app.nlp.preprocess import preprocess_text
        from app.services.text_utils import _is_noise_lemma
    except Exception:
        return []
    terms: list[str] = []
    for text in texts:
        for lemma in preprocess_text(str(text or "")):
            if len(lemma) > 3 and not _is_noise_lemma(lemma) and lemma not in terms:
                terms.append(lemma)
    return terms[:12]


def _evidence(messages: list, terms: list[str]) -> list[str]:
    try:
        from app.services.evidence import _find_evidence_messages
        from app.services.laya_decide import message_text

        flat = [message_text(m) for m in (messages or [])]
        return _find_evidence_messages([t for t in flat if t], terms, limit=_EVIDENCE_LIMIT)
    except Exception:
        logger.exception("Custom query evidence search failed")
        return []


def ask_custom(
    messages: list,
    question: str,
    criteria: dict[str, str] | None = None,
    score_levels: list[str] | None = None,
) -> dict:
    """Задать произвольный вопрос по ВСЕМ сообщениям пользователя (чанки).

    Принимает строки или dict {text, author?, date?} — в чанки идёт
    разметка [автор · дата], evidence подбирается по плоскому тексту.
    - criteria={key: описание} → choice (среднее чанков + отсев угадывания);
    - score_levels=[ур0, ур1, ...] → score (средний уровень по чанкам);
    - иначе → noul P(true) (максимум по чанкам).
    """
    from app.services import laya_decide
    from app.services.laya_decide import message_text
    from app.services.text_utils import _clamp_confidence

    question = (question or "").strip()[:500]
    texts = [m for m in (messages or []) if message_text(m)]
    if not question or not texts:
        return {
            "kind": "noul" if not criteria and not score_levels else ("choice" if criteria else "score"),
            "question": question,
            "verdict": None,
            "confidence": 0.0,
            "evidence": [],
            "note": "no-data",
        }

    terms = _evidence_terms(question, *[c for c in (criteria or {}).values()], * (score_levels or []))

    if criteria:
        try:
            res = laya_decide.laya_choice_full(texts, question, dict(criteria))
        except Exception:
            logger.exception("Custom choice query failed")
            res = None
        if not res:
            return {"kind": "choice", "question": question, "verdict": None,
                    "probabilities": {}, "confidence": 0.0,
                    "evidence": _evidence(messages, terms), "note": "unsure-or-unavailable"}
        best, probs = res
        return {"kind": "choice", "question": question, "verdict": best,
                "probabilities": probs, "confidence": round(float(probs[best]), 2),
                "evidence": _evidence(messages, terms), "note": "ok"}

    if score_levels:
        try:
            answers = laya_decide.laya_predict_full(
                texts,
                {"q": {"type": "score", "instructions": question, "criteria": list(score_levels)}},
            )
        except Exception:
            logger.exception("Custom score query failed")
            answers = None
        node = (answers or {}).get("q") or {}
        if "score" not in node:
            return {"kind": "score", "question": question, "verdict": None,
                    "distribution": {}, "confidence": 0.0,
                    "evidence": _evidence(messages, terms), "note": "unsure-or-unavailable"}
        dist = {str(k): _clamp_confidence(v, 0.0) for k, v in (node.get("probabilities") or {}).items()}
        score_conf = laya_decide.calibrate(max(dist.values())) if dist else 0.0
        return {"kind": "score", "question": question, "verdict": round(float(node["score"]), 2),
                "levels": list(score_levels), "distribution": dist,
                "confidence": score_conf,
                "evidence": _evidence(messages, terms), "note": "ok"}

    try:
        probs = laya_decide.laya_noul_full(texts, {"q": question})
    except Exception:
        logger.exception("Custom noul query failed")
        probs = None
    if not probs or "q" not in probs:
        return {"kind": "noul", "question": question, "verdict": None,
                "probability": 0.0, "confidence": 0.0,
                "evidence": _evidence(messages, terms), "note": "unsure-or-unavailable"}
    p = float(probs["q"])
    return {"kind": "noul", "question": question, "verdict": p >= 0.5,
            "probability": p, "confidence": laya_decide.calibrate(max(p, 1.0 - p)),
            "evidence": _evidence(messages, terms), "note": "ok"}


def ask_tag(messages: list, tag: str) -> dict:
    """Короткий путь для тега: развернуть по шаблону и спросить."""
    question, criteria = expand_tag(tag)
    out = ask_custom(messages, question, criteria)
    out["tag"] = (tag or "").strip()[:80]
    return out


def suggest_tags(messages: list, top_n: int = 8) -> list[dict]:
    """Авто-гипотезы тем из частых существительных (без утверждений).

    Возвращает [{tag, mentions}] — фронт показывает «похоже, тут есть
    тема X — спросить?», решение принимает пользователь + Laya.
    """
    from app.services.laya_decide import message_text

    texts = [message_text(m) for m in (messages or [])[-500:]]
    texts = [t for t in texts if t]
    if not texts:
        return []
    try:
        from app.nlp.preprocess import preprocess_text
        from app.services.text_utils import _is_noise_lemma

        counts: Counter[str] = Counter()
        for text in texts:
            for lemma in set(preprocess_text(message_text(text))):
                if len(lemma) > 3 and not _is_noise_lemma(lemma):
                    counts[lemma] += 1
    except Exception:
        logger.exception("Tag suggestion failed")
        return []
    total = max(len(texts), 1)
    out = []
    for lemma, cnt in counts.most_common(top_n * 2):
        if cnt / total < 0.03 or cnt < 3:
            continue
        out.append({"tag": lemma.capitalize(), "mentions": int(cnt)})
        if len(out) >= top_n:
            break
    return out
