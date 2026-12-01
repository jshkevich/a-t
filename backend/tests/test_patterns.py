"""Речевые паттерны: связки и привычки, а не пары случайных слов."""

from app.services.patterns import _extract_patterns


def _processed(messages: list[str]) -> list[list[str]]:
    return [message.lower().replace("?", "").replace("!", "").split() for message in messages]


def test_patterns_do_not_use_url_or_english_tokens():
    """Старый метод давал «com + https»; новый не смотрит на ссылки."""
    messages = [
        "смотри https://example.com/status и https://site.ru/page",
        "статус https://example.com/status обновился",
        "открой https://site.ru/status и скажи",
        "ссылка https://example.com/page и всё",
        "https://example.com/status снова",
        "проверь https://site.ru/status",
        "там https://example.com/page",
        "https://example.com/status",
        "статус https://site.ru/status",
        "ещё https://example.com/status",
    ]
    patterns = _extract_patterns(_processed(messages), messages)
    text = " ".join(item.pattern.lower() for item in patterns)
    for token in ("https", "com", "status", "http"):
        assert token not in text


def test_patterns_find_repeated_discourse_marker():
    messages = [
        "я не пришёл, потому что проспал",
        "он злится, потому что не понял",
        "мы не поехали, потому что дождь",
        "она молчит, потому что обиделась",
        "я устал, потому что мало спал",
        "сегодня обычный день",
        "завтра встреча",
        "позвони вечером",
        "всё нормально",
        "до связи",
    ]
    patterns = _extract_patterns(_processed(messages), messages)
    marker = next((item for item in patterns if "потому что" in item.pattern), None)
    assert marker is not None
    assert marker.confidence == 0.5


def test_patterns_find_punctuation_habits():
    messages = [
        "ты придёшь?",
        "почему так?",
        "а завтра?",
        "серьёзно?",
        "ладно...",
        "подумаю...",
        "не знаю...",
        "хорошо...",
        "окей",
        "договорились",
    ]
    patterns = _extract_patterns(_processed(messages), messages)
    labels = {item.pattern for item in patterns}
    assert "Часто задаёт вопросы" in labels
    assert "Часто ставит многоточие" in labels


def test_patterns_need_minimum_history():
    patterns = _extract_patterns(_processed(["привет", "как дела"]), ["привет", "как дела"])
    assert patterns == []
