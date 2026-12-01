"""Профиль тональности: распределение pos/neu/neg, динамика и грубость.

Считается по разметке модели эмоций (`emotions._emotion_details`), сведённой
к трём классам, плюс словарные проверки мата и угроз. Эмоции как отдельные
категории (радость/гнев/страх…) в профиль больше не выносятся.

Инварианты:
- тональность — распределение по сообщениям выборки, а не «настроение» человека;
- мат и угрозы считаются по всей переписке автора, а не по выборке;
- примеры всегда цитаты автора, без чужих реплик и форвардов.
"""

from __future__ import annotations

import re

from app.config import settings

# Корни мата. Сознательно узкий список: ложное «сук» (дерево) или «хер»
# (Херсон) в отчёте хуже, чем пропущенное редкое ругательство.
_PROFANITY_RE = re.compile(
    r"\b(?:бляд\w*|блят\w*|хуй\w*|хуё\w*|хуя\w*|пизд\w*|пиздец|"
    r"ебал\w*|ебан\w*|ёбан\w*|ебать|ебёт|ебут|"
    r"сука|суки|сукабля\w*|мудак\w*|мудил\w*|"
    r"пидор\w*|пидар\w*|гандон\w*|шлюх\w*|дроч\w*|залуп\w*)\b",
    re.IGNORECASE,
)

# Угрозы и прямые оскорбления. Это не юридическая квалификация, а маркер
# резкости речи для отчёта.
_AGGRESSION_RE = re.compile(
    r"\b(?:убью|убьёт|прибью|зарежу|замочу|покалечу|изобью|отпизжу|"
    r"сдохни|сдох|сдохни\w*|"
    r"заткнись|заткни\w*|закрой рот|"
    r"иди нахуй|пошёл нахуй|пошла нахуй|пошли нахуй|"
    r"тварь|мразь|ублюдок|урод\w*|дебил\w*|идиот\w*)\b",
    re.IGNORECASE,
)

_SENTIMENT_LABELS = {
    "positive": "позитивная",
    "neutral": "нейтральная",
    "negative": "негативная",
}

# Лексические подсказки — не второй классификатор, а проверка ответа модели
# на противоречие. Модель `rubert-tiny2-cedr` обучена на книжном CEDR и на
# коротких репликах уверенно ошибается: «Наконец-то всё починил» → anger
# 0.34, «Не могу сегодня, давай завтра» → joy 0.95. Показывать такое в
# «самых негативных» нельзя. Поэтому метка модели принимается, только если
# ей не противоречат явные слова; при противоречии или без слов — нейтрально.
_POSITIVE_CUES = re.compile(
    r"(?i)\b(?:спасибо|благодар\w*|отличн\w*|супер|круто|класс\w*|"
    r"рад(?:а|ы)?\b|радост\w*|любл\w*|нравит\w*|получил\w*|получилось|"
    r"наконец(?:-то)?|ура\b|хорош\w*|приятн\w*|счастлив\w*|довол\w*|"
    r"кайф\w*|молодец|поздравл\w*|удалось|справил\w*|починил\w*|"
    r"заработал\w*|выиграл\w*|отдохнул\w*|весел\w*)\b"
)

_NEGATIVE_CUES = re.compile(
    r"(?i)\b(?:плохо|ужас\w*|кошмар\w*|бесит\w*|злюсь|злит\w*|грустн\w*|"
    r"печаль\w*|тревог\w*|страшн\w*|боюсь|ненавиж\w*|сломал\w*|сломалось|"
    r"провал\w*|проблем\w*|устал\w*|достал\w*|надоел\w*|обидн\w*|больно|"
    r"тяжело|депресс\w*|паник\w*|истерик\w*|раздража\w*|расстро\w*|"
    r"провалил\w*|ошибк\w*|долг\w*|болит\w*|скучно|одинок\w*)\b"
)

# Служебные реплики: приветствия, договорённости, подтверждения. В них
# модель часто видит «радость» или «грусть» там, где человек просто пишет
# «привет, как дела?» или «давай завтра».
_FUNCTIONAL_RE = re.compile(
    r"(?i)(?:\bпривет\w*|\bздравствуй\w*|\bдоброе утро|\bкак дела|"
    r"\bдавай\w*|\bсозвон\w*|\bвстрет\w*|\bво сколько|"
    r"\bсегодня\b|\bзавтра\b|\bпослезавтра\b|"
    r"\b\d{1,2}[:.]\d{2}\b|\bнапиши\w*|\bскинь\w*|\bперешл\w*|"
    r"\bокей|\bок\b|\bага\b|\bпонял\w*|\bпринял\w*)"
)

# «Не могу сегодня» — отказ по расписанию, а не эмоция. Фраза выделена
# отдельно, потому что без неё модель ставит «Не могу сегодня, давай завтра»
# в позитив с уверенностью 0.95.
_DECLINE_RE = re.compile(
    r"(?i)\bне могу\s+(?:сегодня|завтра|сейчас|прийти|приехать|встретиться)"
)


def _cue_hits(text: str, pattern: re.Pattern) -> list[str]:
    """Совпадения без отрицания: «не плохо» — не негативная подсказка."""
    hits: list[str] = []
    for match in pattern.finditer(text or ""):
        prefix = (text or "")[max(0, match.start() - 4) : match.start()].lower()
        if re.search(r"(?:\bне|\bни)\s*$", prefix):
            continue
        hits.append(match.group(0))
    return hits


def refine_sentiment_label(text: str, sentiment: str, score: float = 0.0) -> str:
    """Свести ответ модели к метке, которую можно показать.

    Модель предлагает positive/negative, а лексика проверяет, нет ли в той же
    реплике противоположных слов. Спорная метка становится нейтральной, а не
    переворачивается: «Наконец-то всё починил» — не негатив, но и уверенно
    позитивным по одному слову его делать не надо.

    Если слов-подсказок нет, метка модели сохраняется только при высокой
    уверенности и для неслужебной реплики. Это ограничение, а не калибровка:
    размеченной выборки тональности нет.
    """
    label = str(sentiment or "neutral")
    if label not in {"positive", "negative"}:
        return "neutral"
    text = str(text or "")
    positive = _cue_hits(text, _POSITIVE_CUES)
    negative = _cue_hits(text, _NEGATIVE_CUES)
    if positive and negative:
        return "neutral"
    if label == "negative":
        if positive:
            return "neutral"
        if negative or _DECLINE_RE.search(text):
            return "negative"
        if float(score or 0.0) >= 0.85 and not _FUNCTIONAL_RE.search(text):
            return "negative"
        return "neutral"
    # label == "positive"
    if negative or _DECLINE_RE.search(text):
        return "neutral"
    if positive:
        return "positive"
    if float(score or 0.0) >= 0.85 and not _FUNCTIONAL_RE.search(text):
        return "positive"
    return "neutral"


def _match_examples(messages: list[str], pattern: re.Pattern, limit: int) -> list[str]:
    examples: list[str] = []
    for message in messages:
        text = str(message or "").strip()
        if not text or not pattern.search(text):
            continue
        quote = text[:160]
        if quote not in examples:
            examples.append(quote)
        if len(examples) >= limit:
            break
    return examples


def _rudeness(messages: list[str], pattern: re.Pattern, limit: int) -> dict:
    hits = sum(1 for message in messages if pattern.search(str(message or "")))
    total = max(1, len([m for m in messages if str(m or "").strip()]))
    return {
        "messages": hits,
        "share": round(hits / total, 2),
        "examples": _match_examples(messages, pattern, limit),
    }


def build_sentiment(
    messages: list[str],
    dates: list | None = None,
    details: list[dict] | None = None,
) -> dict:
    """Собрать профиль тональности из разметки по сообщениям.

    details — `[{index, sentiment, label, score}]` из emotions._emotion_details.
    Пустой список (модель недоступна) даёт честное «не определена», а не
    выдуманные проценты.
    """
    texts = [str(message or "") for message in (messages or [])]
    date_list = list(dates or [])
    entries = details or []

    counts = {"positive": 0, "neutral": 0, "negative": 0}
    for entry in entries:
        label = str(entry.get("sentiment") or "neutral")
        if label not in counts:
            continue
        counts[label] += 1
    total = sum(counts.values())

    if total:
        score = round((counts["positive"] - counts["negative"]) / total, 2)
        share_positive = counts["positive"] / total
        share_negative = counts["negative"] / total
        if share_negative >= 0.4:
            label = "Преимущественно негативная"
        elif share_positive >= 0.4:
            label = "Преимущественно позитивная"
        elif share_positive >= 0.25 and share_negative >= 0.25:
            label = "Смешанная"
        else:
            label = "Преимущественно нейтральная"
    else:
        score = 0.0
        label = "Не определена"

    # Динамика по дням: только сообщения выборки, у которых есть дата.
    by_day: dict[str, dict] = {}
    for entry in entries:
        index = int(entry.get("index") or 0)
        if index >= len(date_list):
            continue
        day = str(date_list[index] or "")[:10]
        if not day:
            continue
        bucket = by_day.setdefault(
            day, {"date": day, "positive": 0, "neutral": 0, "negative": 0}
        )
        bucket[str(entry.get("sentiment") or "neutral")] += 1
    timeline = []
    for day in sorted(by_day)[-40:]:
        bucket = by_day[day]
        day_total = max(1, bucket["positive"] + bucket["neutral"] + bucket["negative"])
        bucket["score"] = round(
            (bucket["positive"] - bucket["negative"]) / day_total, 2
        )
        timeline.append(bucket)

    # Примеры негативных сообщений — самые уверенные, не первые попавшиеся.
    negative = [
        entry for entry in entries if entry.get("sentiment") == "negative"
    ]
    negative.sort(key=lambda item: -float(item.get("score") or 0.0))
    negative_examples = []
    for entry in negative[:3]:
        index = int(entry.get("index") or 0)
        if index >= len(texts):
            continue
        negative_examples.append(
            {
                "text": texts[index][:160],
                "date": str(date_list[index])[:10]
                if index < len(date_list)
                else "",
                "label": _SENTIMENT_LABELS.get("negative", "негативная"),
            }
        )

    limit = max(1, int(settings.sentiment_examples_limit))
    return {
        "positive": counts["positive"],
        "neutral": counts["neutral"],
        "negative": counts["negative"],
        "score": score,
        "label": label,
        "timeline": timeline,
        "negativeExamples": negative_examples,
        "profanity": _rudeness(texts, _PROFANITY_RE, limit),
        "aggression": _rudeness(texts, _AGGRESSION_RE, limit),
    }


__all__ = ["build_sentiment", "refine_sentiment_label"]
