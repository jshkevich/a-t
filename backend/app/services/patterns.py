"""Речевые паттерны: устойчивые связки и пунктуационные привычки.

Раньше здесь считались все пары частых лемм внутри сообщения: слова
сортировались по алфавиту, поэтому «https», «com» и «status» из ссылок
попадали в «связки», а порядок речи терялся. Такой метод даёт мусор на
любом чате со ссылками или английскими вставками.

Новый способ — два независимых и объяснимых сигнала:

1. **Устойчивые речевые связки** — заранее заданный список русских
   дискурсивных маркеров («потому что», «на самом деле», «как бы»,
   «в принципе», «короче говоря»). Считается доля сообщений, где маркер
   встретился. Список конечен и проверяем: пользователь видит конкретную
   конструкцию, а не случайную пару слов.
2. **Пунктуационные и форматные привычки** — доля сообщений с вопросом,
   многоточием, восклицанием, капсом; доля коротких/длинных сообщений.

Confidence — это доля сообщений, где привычка проявилась (0..1), а не
«вероятность характера». Порог показа — `pattern_min_confidence`
(по умолчанию 0.1: хотя бы каждое десятое сообщение).

Метод не претендует на психологическую диагностику: это наблюдаемые
особенности речи, а не утверждение о личности.
"""

from __future__ import annotations

import logging
import re

from app.config import settings

logger = logging.getLogger(__name__)

# Дискурсивные маркеры, которые действительно характеризуют речь.
# Порядок не важен: длинные проверяются первыми, чтобы «короче говоря»
# не дублировалось коротким «короче».
_DISCOURSE_MARKERS: tuple[str, ...] = (
    "короче говоря",
    "иными словами",
    "другими словами",
    "с одной стороны",
    "с другой стороны",
    "в любом случае",
    "вообще говоря",
    "так сказать",
    "на самом деле",
    "в принципе",
    "в общем",
    "то есть",
    "так как",
    "потому что",
    "как бы",
    "вроде бы",
    "как будто",
    "всё равно",
    "всё-таки",
    "тем не менее",
    "при этом",
    "в частности",
    "по сути",
    "фактически",
    "может быть",
    "наверное",
    "например",
    "во-первых",
    "во-вторых",
    "по-моему",
    "кстати",
    "вообще",
    "реально",
    "короче",
    "типа",
    "блин",
    "капец",
    "ну",
    "вот",
)


def _marker_regex(marker: str) -> re.Pattern[str]:
    """Границы слова, но с учётом дефиса внутри маркера."""
    pattern = re.escape(marker)
    return re.compile(rf"(?<![а-яёa-z0-9]){pattern}(?![а-яёa-z0-9])", re.IGNORECASE)


_COMPILED_MARKERS = tuple(
    (marker, _marker_regex(marker)) for marker in _DISCOURSE_MARKERS
)


def _share(values: list[bool]) -> float:
    return sum(1 for value in values if value) / max(len(values), 1)


def _style_patterns(messages: list[str], processed: list[list[str]]) -> list[dict]:
    """Пунктуационные и форматные привычки по сырым сообщениям."""
    if not messages:
        return []
    total = len(messages)
    if total < int(settings.min_pattern_messages):
        return []

    question = _share([("?" in message) for message in messages])
    ellipsis = _share([
        ("..." in message or "…" in message) for message in messages
    ])
    exclamation = _share([("!" in message) for message in messages])
    caps = _share([
        len(message) > 5
        and sum(1 for char in message if char.isupper())
        >= 0.5 * max(1, sum(1 for char in message if char.isalpha()))
        for message in messages
    ])
    word_counts = [len(lemma_list) for lemma_list in processed]
    short = _share([0 < count <= 5 for count in word_counts])
    long = _share([count >= 20 for count in word_counts])

    candidates = [
        ("Часто задаёт вопросы", question),
        ("Часто ставит многоточие", ellipsis),
        ("Часто пишет с восклицаниями", exclamation),
        ("Пишет капсом", caps),
        ("Пишет короткими сообщениями", short),
        ("Пишет длинными сообщениями", long),
    ]
    return [
        {"pattern": label, "confidence": round(value, 2)}
        for label, value in candidates
        if value >= float(settings.pattern_min_confidence)
    ]


def _extract_patterns(
    processed_messages: list[list[str]], messages: list[str] | None = None
) -> list:
    """Вернуть до пяти наблюдаемых речевых паттернов автора.

    processed_messages — леммы по сообщениям (для длины сообщений),
    messages — исходный текст (для связок и пунктуации). Если исходного
    текста нет (старые вызовы/тесты), остаются только форматные привычки
    по леммам, а связки не считаются.
    """
    from app.schemas import SpeechPatternScore

    total = len(processed_messages)
    if total < int(settings.min_pattern_messages):
        return []

    limit = min(total, int(settings.max_messages_for_patterns))
    processed = processed_messages[:limit]
    raw = list(messages or [])[:limit]

    candidates: list[dict] = []

    # 1. Устойчивые связки — только по исходному тексту: леммы теряют
    #    пунктуацию и порядок, а «потому что» без границ слова даёт мусор.
    if raw:
        min_share = max(
            float(settings.pattern_min_support),
            float(settings.pattern_min_confidence),
        )
        min_count = max(2, round(len(raw) * float(settings.pattern_min_support)))
        matched: list[tuple[int, str, float]] = []
        for marker, regex in _COMPILED_MARKERS:
            count = sum(1 for message in raw if regex.search(message))
            if count < min_count:
                continue
            share = count / len(raw)
            if share < min_share:
                continue
            matched.append((len(marker), marker, share))

        # Длинный маркер выигрывает у короткого вхождения:
        # «короче говоря» не дублируется «короче».
        matched.sort(key=lambda item: (-item[0], -item[2]))
        selected_markers: list[str] = []
        for _length, marker, share in matched:
            if any(marker in longer for longer in selected_markers):
                continue
            selected_markers.append(marker)
            candidates.append(
                {
                    "pattern": f"Часто говорит: «{marker}»",
                    "confidence": round(share, 2),
                    "kind": "marker",
                }
            )

    # 2. Пунктуация и длина сообщений.
    candidates.extend(
        {**item, "kind": "style"} for item in _style_patterns(raw, processed)
    )

    # Связки важнее формата: «Пишет короткими сообщениями» верно почти для
    # любого чата и иначе вытесняет содержательные маркеры. До трёх связок
    # и до двух привычек, затем добираем оставшимися по уверенности.
    markers = [item for item in candidates if item["kind"] == "marker"]
    styles = [item for item in candidates if item["kind"] == "style"]
    markers.sort(key=lambda item: item["confidence"], reverse=True)
    styles.sort(key=lambda item: item["confidence"], reverse=True)
    selected = markers[:3] + styles[:2]
    if len(selected) < 5:
        rest = [item for item in markers[3:] + styles[2:] if item not in selected]
        rest.sort(key=lambda item: item["confidence"], reverse=True)
        selected.extend(rest[: 5 - len(selected)])

    patterns = []
    seen: set[str] = set()
    for item in selected:
        label = item["pattern"]
        if label in seen:
            continue
        seen.add(label)
        patterns.append(
            SpeechPatternScore(
                pattern=label,
                confidence=round(float(item["confidence"]), 2),
            )
        )
        if len(patterns) >= 5:
            break
    return patterns
