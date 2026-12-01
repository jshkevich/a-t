"""Тональность и грубость: распределение, динамика, мат и угрозы.

Инварианты:
- нет разметки модели → «Не определена», а не выдуманные проценты;
- примеры — только цитаты автора, длина ограничена;
- мат и угрозы считаются по всей переписке, а не по выборке;
- словари не ловят «сук» (дерево) и «Херсон».
"""

from app.services.sentiment import build_sentiment, refine_sentiment_label


def _details(*sentiments: str) -> list[dict]:
    return [
        {"index": i, "sentiment": label, "label": "нейтральное", "score": 0.8}
        for i, label in enumerate(sentiments)
    ]


def test_distribution_and_label():
    messages = ["отлично", "супер", "так себе", "ужасно"]
    dates = ["2026-09-01T10:00:00"] * 2 + ["2026-09-02T10:00:00"] * 2
    result = build_sentiment(
        messages, dates, _details("positive", "positive", "neutral", "negative")
    )

    assert result["positive"] == 2
    assert result["neutral"] == 1
    assert result["negative"] == 1
    assert result["score"] == 0.25
    assert result["label"] == "Преимущественно позитивная"
    assert [day["date"] for day in result["timeline"]] == ["2026-09-01", "2026-09-02"]
    assert result["timeline"][0]["positive"] == 2
    assert result["timeline"][1]["negative"] == 1


def test_no_model_output_is_honest():
    result = build_sentiment(["привет"], ["2026-09-01T10:00:00"], [])
    assert result["positive"] == result["neutral"] == result["negative"] == 0
    assert result["label"] == "Не определена"
    assert result["score"] == 0.0
    assert result["timeline"] == []


def test_negative_examples_are_quotes():
    messages = ["всё плохо", "ненавижу эту работу"]
    dates = ["2026-09-01T10:00:00", "2026-09-01T11:00:00"]
    result = build_sentiment(messages, dates, _details("negative", "negative"))
    assert result["negativeExamples"]
    assert all(item["text"] in messages for item in result["negativeExamples"])
    assert all(len(item["text"]) <= 160 for item in result["negativeExamples"])


def test_profanity_and_aggression():
    messages = [
        "да блядь, опять не работает",
        "заткнись уже",
        "нормально всё",
    ]
    result = build_sentiment(messages, [], _details("negative", "negative", "neutral"))

    assert result["profanity"]["messages"] == 1
    assert result["profanity"]["share"] == 0.33
    assert "блядь" in result["profanity"]["examples"][0]
    assert result["aggression"]["messages"] == 1
    assert "заткнись" in result["aggression"]["examples"][0]
    # Примеры не дублируются и не берутся из чужих реплик.
    assert len(result["profanity"]["examples"]) <= 3


def test_confident_wrong_negative_is_neutral():
    """«Наконец-то всё починил» — не негатив, хотя модель так решила."""
    assert (
        refine_sentiment_label("Наконец-то всё починил", "negative", 0.339)
        == "neutral"
    )
    assert (
        refine_sentiment_label("Всё сломалось перед дедлайном", "negative", 0.638)
        == "negative"
    )


def test_confident_joy_on_decline_is_neutral():
    """«Не могу сегодня, давай завтра» — служебная реплика, а не радость."""
    assert (
        refine_sentiment_label("Не могу сегодня, давай завтра", "positive", 0.951)
        == "neutral"
    )
    assert (
        refine_sentiment_label("Погода сегодня хорошая", "positive", 0.978)
        == "positive"
    )


def test_greeting_is_not_positive():
    assert refine_sentiment_label("привет, как дела?", "positive", 0.99) == "neutral"


def test_conflicting_cues_are_neutral():
    assert (
        refine_sentiment_label("устал, но всё нормально", "positive", 0.82)
        == "neutral"
    )


def test_negation_does_not_create_a_cue():
    """«не плохо» — не негативная подсказка."""
    assert refine_sentiment_label("не плохо, нормально", "negative", 0.4) == "neutral"


def test_rude_dictionaries_do_not_false_positive():
    messages = ["сломал сук у дерева", "поеду в Херсон летом", "херня какая-то"]
    result = build_sentiment(messages, [], _details("neutral", "neutral", "negative"))
    assert result["profanity"]["messages"] == 0
    assert result["aggression"]["messages"] == 0
