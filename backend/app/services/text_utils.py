"""Общие текстовые хелперы (P1): вынесены из analysis.py без изменений логики."""

from __future__ import annotations

# spaCy handles language stop words. These sets only remove chat/domain noise
# that is often meaningful syntactically but not useful as profile evidence.
CHAT_NOISE_WORDS = frozenset({
    "согл", "жиза", "норма", "капец", "блин", "кстати", "вообще", "типа",
    "ок", "оке", "ясно", "пон", "понятно", "плз", "спс", "привет", "пока",
    "чел", "челик", "туда", "сюда", "тупо", "реально", "ща", "щас", "щаз",
    "че", "чо", "ладно", "короче",
})
DOMAIN_GENERIC_WORDS = frozenset({
    "это", "который", "человек", "мочь", "свой", "просто", "спасибо",
    "сегодня", "вчера", "завтра", "тип", "слово", "дело", "время", "день",
    "хотеть", "делать", "сказать", "говорить", "идти", "взять", "режим",
})
CUSTOM_NOISE_WORDS = CHAT_NOISE_WORDS | DOMAIN_GENERIC_WORDS


def _clamp_confidence(value, default: float = 0.0) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return default


def _is_noise_lemma(lemma: str) -> bool:
    return len(lemma) <= 2 or lemma.lower() in CUSTOM_NOISE_WORDS
