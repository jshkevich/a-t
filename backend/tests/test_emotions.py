"""Тональность: CEDR baseline и native 3-class backend без загрузки весов."""

from app.config import settings
from app.services import emotions


def _pipe(rows, monkeypatch):
    monkeypatch.setattr(emotions, "get_emotion_pipeline", lambda: lambda texts: rows)


def test_default_backend_remains_cedr_with_pinned_revision():
    assert settings.sentiment_backend == "cedr"
    assert settings.active_sentiment_model_name == settings.emotion_model_name
    assert settings.emotion_model_revision


def test_cedr_mapping_is_unchanged(monkeypatch):
    labels = ["joy", "surprise", "sadness", "fear", "anger", "no_emotion"]
    _pipe([[{"label": label, "score": 0.99}] for label in labels], monkeypatch)
    tonality, emotion_list, details = emotions._emotion_details(
        [f"сообщение {index}" for index in range(len(labels))]
    )
    assert tonality["positive"] == 33
    assert tonality["neutral"] == 17
    assert tonality["negative"] == 50
    assert [item["label"] for item in details] == [
        "радость", "удивление", "грусть", "страх", "гнев", "нейтральное"
    ]
    assert emotion_list


def test_cedr_adapter_uses_top_emotion_not_score_sum():
    result = [
        {"label": "no_emotion", "score": 0.40},
        {"label": "anger", "score": 0.35},
        {"label": "sadness", "score": 0.35},
    ]
    decision = emotions.sentiment_from_result(result, "обычное сообщение", "cedr")
    assert decision["proposedSentiment"] == "neutral"
    assert decision["score"] == 0.40


def test_native_labels_map_directly_and_do_not_invent_emotions(monkeypatch):
    monkeypatch.setattr(settings, "sentiment_backend", "native")
    rows = [
        [{"label": "positive", "score": 0.95}],
        [{"label": "neutral", "score": 0.95}],
        [{"label": "negative", "score": 0.95}],
    ]
    _pipe(rows, monkeypatch)
    tonality, emotion_list, details = emotions._emotion_details(
        ["мне нравится", "сегодня вторник", "мне плохо"]
    )
    assert tonality["positive"] == 33
    assert tonality["neutral"] == 33
    assert tonality["negative"] == 33
    assert emotion_list == []
    assert [item["sentiment"] for item in details] == [
        "positive", "neutral", "negative"
    ]


def test_native_keeps_lexical_contradiction_guard(monkeypatch):
    monkeypatch.setattr(settings, "sentiment_backend", "native")
    _pipe(
        [
            [{"label": "negative", "score": 0.99}],
            [{"label": "positive", "score": 0.99}],
        ],
        monkeypatch,
    )
    _tonality, _emotion_list, details = emotions._emotion_details(
        ["Наконец-то всё починил", "Не могу сегодня, давай завтра"]
    )
    assert [item["sentiment"] for item in details] == ["neutral", "neutral"]


def test_native_sampling_preserves_original_indexes(monkeypatch):
    monkeypatch.setattr(settings, "sentiment_backend", "native")
    monkeypatch.setattr(settings, "emotion_sample_size", 2)
    _pipe(
        [
            [{"label": "negative", "score": 0.99}],
            [{"label": "neutral", "score": 0.99}],
        ],
        monkeypatch,
    )
    _tonality, _emotion_list, details = emotions._emotion_details(
        ["первое", "второе", "третье", "четвёртое"]
    )
    assert [item["index"] for item in details] == [2, 3]


def test_unknown_native_label_is_neutral(monkeypatch):
    monkeypatch.setattr(settings, "sentiment_backend", "native")
    _pipe([[{"label": "surprise", "score": 0.99}]], monkeypatch)
    tonality, emotion_list, details = emotions._emotion_details(["сообщение"])
    assert details[0]["sentiment"] == "neutral"
    assert tonality["neutral"] == 100
    assert emotion_list == []


def test_model_failure_keeps_honest_fallback(monkeypatch):
    monkeypatch.setattr(settings, "sentiment_backend", "native")
    monkeypatch.setattr(emotions, "get_emotion_pipeline", lambda: None)
    assert emotions._emotion_details(["сообщение"]) == (
        {"positive": 33, "neutral": 34, "negative": 33, "confidence": 0.0},
        [],
        [],
    )
