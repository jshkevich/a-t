"""Тематические сегменты: модель видит эпизод, а не одну строку.

Проверяем ровно те свойства, от которых зависит риск-каскад:
- реплики одного эпизода склеиваются;
- большая пауза и смена темы рвут сегмент;
- потолок контекста соблюдается;
- без дат сегментация не слипается в один кусок.
"""

from app.services.segments import build_segments


def _iso(hour: int, minute: int = 0) -> str:
    return f"2026-09-01T{hour:02d}:{minute:02d}:00"


def test_same_episode_is_one_segment():
    messages = [
        "вчера купил закладку на казанской",
        "хватило на неделю",
        "но качество так себе",
    ]
    dates = [_iso(21), _iso(21, 1), _iso(21, 2)]
    segments = build_segments(messages, dates, topic_threshold=0.05)
    assert len(segments) == 1
    assert segments[0].indexes == [0, 1, 2]
    assert segments[0].text(messages, 1200).count("\n") == 2


def test_big_pause_splits_segment():
    messages = ["привет, как дела", "завтра встреча в шесть"]
    dates = [_iso(9), _iso(23)]
    segments = build_segments(messages, dates)
    assert [segment.indexes for segment in segments] == [[0], [1]]


def test_topic_shift_after_pause_splits_segment():
    """После паузы сегмент рвётся, если тема ушла.

    Внутри вспышки (реплики идут подряд) тема не проверяется — слова в
    коротких сообщениях слишком разные, чтобы дешёвая близость их связала.
    """
    messages = [
        "продаю кокаин, пишите в личку",
        "есть закладки и порошок",
        "смотрел новый сериал про римскую империю",
    ]
    dates = [_iso(21), _iso(21, 1), _iso(21, 40)]
    segments = build_segments(messages, dates, topic_threshold=0.12)
    assert [segment.indexes for segment in segments] == [[0, 1], [2]]


def test_message_cap_limits_context():
    messages = [f"сообщение про закладку номер {i}" for i in range(20)]
    dates = [_iso(21, i) for i in range(20)]
    segments = build_segments(messages, dates, max_messages=5, topic_threshold=0.0)
    assert all(len(segment.indexes) <= 5 for segment in segments)
    assert sum(len(segment.indexes) for segment in segments) == 20


def test_no_dates_does_not_glue_unrelated_text():
    messages = ["купил хлеб", "погода испортилась"]
    segments = build_segments(messages, None)
    assert len(segments) == 2


def test_empty_input():
    assert build_segments([], []) == []
