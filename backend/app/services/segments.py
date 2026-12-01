"""Тематические сегменты переписки: единица контекста для моделей.

Зачем. Риск-категории по одиночному сообщению теряют эпизод: «купил вчера»,
«хватило на неделю» — это одно событие, а не две строки. Модель, которая
видит только одну строку, либо не находит самоуказание, либо находит его там,
где его нет. Поэтому кандидату на проверку передаётся сегмент целиком;
цитатой в отчёте остаётся исходное сообщение.

Как режем:

1. **Ход (turn).** Подряд идущие сообщения с паузой до
   `turn_gap_seconds` — одна вспышка: люди дробят мысль на «привет» /
   «как дела» / «что нового». Внутри вспышки тема не проверяется: слова в
   коротких репликах слишком разные («закладку» / «хватило»), чтобы дешёвая
   мера близости их связала, а терять контекст дороже, чем добавить лишнюю
   строку.
2. **Сегмент.** Вспышка добавляется к текущему сегменту, если:
   - пауза от конца сегмента не больше `max_gap_seconds`;
   - при паузе больше `turn_gap_seconds` тема не ушла: косинус TF-IDF ниже
     `topic_threshold` — тогда начинается новый сегмент;
   - сегмент не превысил `max_messages` сообщений и `max_chars` символов.

Почему не эмбеддинги. Замер в этом контейнере: granite-97m на коротких
репликах даёт 0.67–0.80 косинуса и на «кокаин» ↔ «сериал про Рим», то есть
абсолютный порог не разделяет темы, а кодирование 300 сообщений стоит ~26 с.
TF-IDF решает задачу «продолжается ли разговор о том же» за миллисекунды и
объяснимо: общие редкие слова держат эпизод вместе, их исчезновение — сигнал
границы.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime

_TOKEN_RE = re.compile(r"[0-9a-zа-яё]{3,}", re.IGNORECASE)

# Вспышка длиннее этого числа сообщений режется: иначе «20 сообщений за
# минуту» становится одним неделимым куском и потолок контекста не работает.
_MAX_TURN_MESSAGES = 4


@dataclass
class Segment:
    """Непрерывный эпизод переписки."""

    indexes: list[int] = field(default_factory=list)
    start: str = ""
    end: str = ""

    def text(self, messages: list[str], max_chars: int) -> str:
        """Склейка исходных сообщений для входа модели."""
        parts = [str(messages[i] or "").strip()[:300] for i in self.indexes]
        parts = [part for part in parts if part]
        return "\n".join(parts)[:max_chars]


def _timestamp(value) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, datetime):
        return value.timestamp()
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return None


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


def _idf(messages: list[str]) -> dict[str, float]:
    document_frequency: dict[str, int] = {}
    for message in messages:
        for token in set(_tokens(message)):
            document_frequency[token] = document_frequency.get(token, 0) + 1
    total = max(1, len(messages))
    return {
        token: math.log((1 + total) / (1 + frequency)) + 1.0
        for token, frequency in document_frequency.items()
    }


def _weighted(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    vector: dict[str, float] = {}
    for token in tokens:
        vector[token] = vector.get(token, 0.0) + idf.get(token, 1.0)
    return vector


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    dot = sum(value * right.get(token, 0.0) for token, value in left.items())
    if dot <= 0:
        return 0.0
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return dot / (left_norm * right_norm)


def build_segments(
    messages: list[str],
    dates: list | None = None,
    *,
    turn_gap_seconds: float = 180.0,
    max_gap_seconds: float = 4 * 3600.0,
    max_messages: int = 12,
    max_chars: int = 1200,
    topic_threshold: float = 0.12,
) -> list[Segment]:
    """Разбить сообщения на тематические сегменты (порядок сохраняется)."""
    texts = [str(message or "") for message in (messages or [])]
    if not texts:
        return []
    stamps = [
        _timestamp(dates[index]) if dates and index < len(dates) else None
        for index in range(len(texts))
    ]
    idf = _idf(texts)

    # 1. Вспышки: подряд идущие сообщения с короткой паузой. Без дат каждая
    # реплика — своя вспышка, иначе склеилась бы вся переписка.
    turns: list[list[int]] = []
    for index in range(len(texts)):
        if turns:
            previous = turns[-1][-1]
            gap = None
            if stamps[index] is not None and stamps[previous] is not None:
                gap = stamps[index] - stamps[previous]
            if (
                gap is not None
                and 0 <= gap <= turn_gap_seconds
                and len(turns[-1]) < _MAX_TURN_MESSAGES
            ):
                turns[-1].append(index)
                continue
        turns.append([index])

    segments: list[Segment] = []
    current = Segment()
    current_vector: dict[str, float] = {}
    current_chars = 0
    segment_end_stamp: float | None = None

    def flush() -> None:
        nonlocal current, current_vector, current_chars, segment_end_stamp
        if current.indexes:
            segments.append(current)
        current = Segment()
        current_vector = {}
        current_chars = 0
        segment_end_stamp = None

    for turn in turns:
        turn_tokens = [token for index in turn for token in _tokens(texts[index])]
        turn_vector = _weighted(turn_tokens, idf)
        turn_chars = sum(len(texts[index]) for index in turn)
        turn_start = stamps[turn[0]]
        turn_end = stamps[turn[-1]]
        gap = None
        if turn_start is not None and segment_end_stamp is not None:
            gap = turn_start - segment_end_stamp

        if current.indexes:
            split = False
            if gap is not None and gap > max_gap_seconds:
                split = True  # другая сессия, контекст не общий
            elif (
                gap is not None
                and gap > turn_gap_seconds
                and _cosine(turn_vector, current_vector) < topic_threshold
            ):
                split = True  # пауза и сменилась тема
            elif gap is None and _cosine(turn_vector, current_vector) < topic_threshold:
                split = True  # без дат единственный сигнал — тема
            elif (
                len(current.indexes) + len(turn) > max_messages
                or current_chars + turn_chars > max_chars
            ):
                split = True  # потолок контекста модели
            if split:
                flush()

        if not current.indexes:
            current.start = (
                str(dates[turn[0]]) if dates and turn[0] < len(dates) else ""
            )
        current.indexes.extend(turn)
        current.end = str(dates[turn[-1]]) if dates and turn[-1] < len(dates) else ""
        for token, value in turn_vector.items():
            current_vector[token] = current_vector.get(token, 0.0) + value
        current_chars += turn_chars
        if turn_end is not None:
            segment_end_stamp = turn_end

    flush()
    return segments


__all__ = ["Segment", "build_segments"]
