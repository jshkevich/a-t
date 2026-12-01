"""Занятость и интересы: извлечение из текста, без таксономии и без моделей.

Контракт изменился. Занятость берётся из конструкций самоуказания, интересы
выводятся кластеризацией эмбеддингов и называются словами самой переписки.
Закрытые перечни (`occupations_list.json`, `interests_list.json`) в этих
путях больше не участвуют, а Laya не вызывается ни разу.
"""

from app.services import demographics as D
from app.services import interests as I
from app.services import occupation as O


# ---------------------------------------------------------------------------
# Занятость
# ---------------------------------------------------------------------------

def test_occupation_from_self_reference():
    msgs = [
        "сегодня приняла 12 пациентов в поликлинике",
        "я работаю врачом в поликлинике",
        "по профессии я врач",
        "ок",
    ]
    name, confidence = O.extract_occupation(msgs)
    assert name == "врач"
    assert confidence >= 0.45


def test_occupation_display_is_nominative():
    """«работаю врачом» -> в профиле «врач», а не «врачом»."""
    msgs = ["по профессии я врач", "я работаю врачом в поликлинике"]
    assert O.extract_occupation(msgs)[0] == "врач"


def test_occupation_instrumental_forms_merge():
    """Словоформы одной профессии не плодят разных кандидатов."""
    candidates = O.collect_candidates(["по профессии я врач", "я работаю врачом", "ок"])
    assert "врач" in candidates
    assert candidates["врач"]["count"] == 2


def test_occupation_cuts_trailing_context():
    """Обстоятельство места/роли не входит в название занятости."""
    candidates = O.collect_candidates(["я работаю учителем в школе"])
    assert "учитель" in candidates


def test_occupation_skips_places_and_verbs():
    """Место работы и задача — не занятость."""
    assert O.extract_occupation(["учусь в университете"]) == (O._UNKNOWN, 0.0)
    assert O.extract_occupation(["моя работа: учить детей"]) == (O._UNKNOWN, 0.0)


def test_occupation_without_signal_is_unknown():
    assert O.extract_occupation(["ок", "привет", "какая погода", "да", "норм"]) == (O._UNKNOWN, 0.0)


def test_occupation_accepts_rich_messages():
    """Сообщения приходят как dict {text, author, date}: берётся именно текст."""
    messages = [{"text": "по профессии я врач", "author": "u", "date": ""}]
    assert O.extract_occupation(messages)[0] == "врач"


def test_occupation_evidence_cites_text():
    msgs = ["по профессии я врач", "я работаю врачом в поликлинике"]
    evidence = O.occupation_evidence(msgs, "врач")
    assert evidence and all("врач" in item for item in evidence)


def test_occupation_does_not_use_laya(monkeypatch):
    import app.services.laya_decide as L

    def _boom(*args, **kwargs):
        raise AssertionError("занятость не должна вызывать Laya")

    monkeypatch.setattr(L, "laya_choice_full", _boom)
    assert O.extract_occupation(["ок", "привет"] * 5) == (O._UNKNOWN, 0.0)


# ---------------------------------------------------------------------------
# Интересы
# ---------------------------------------------------------------------------

def _topic_messages() -> list[str]:
    return (
        ["бегу по утрам в парке пять километров"] * 6
        + ["купил кроссовки для бега и тренировки в зале"] * 5
        + ["играю в доту, ранга на серебре, много пушу"] * 5
        + ["играю в доту вечерами, сегодня серебряный ранг"] * 5
    )


def test_interests_from_text_not_taxonomy(monkeypatch):
    """Темы называются словами переписки, а не рубриками из перечня."""
    from app.services import interests_free as F

    themes = F.extract_interests(_topic_messages())
    assert themes, "из явно тематических сообщений должны выделиться темы"
    for theme in themes:
        assert theme["evidence"], "у каждой темы обязана быть цитата"
        # ни одна тема не совпадает с названием рубрики из перечня
        assert theme["name"] not in ("Программирование", "Спорт", "Игры")


def test_interests_labels_are_nouns():
    """Метка темы — существительное: числа в подпись не попадают."""
    from app.services import interests_free as F

    for theme in F.extract_interests(_topic_messages()):
        for term in theme["name"].split(", "):
            assert F._is_labelable_term(term), f"подпись не имя существительное: {term}"


def test_interest_label_is_single_term_not_a_pair():
    """Метка — одно слово, а не «майн, режим» из двух соседних терминов."""
    from app.services import interests_free as F

    docs = [
        ["майн", "сервер", "режим", "выживание"],
        ["майн", "режим", "хардкор", "крафт"],
        ["майн", "режим", "игра"],
        ["майн", "сервер", "режим", "дом"],
        ["майнкрафт", "режим", "крафт", "игра"],
        ["майн", "режим", "сервер", "игра"],
    ]
    label = F._cluster_terms(docs, [0] * len(docs), 0)
    assert label == ["майн"], f"ожидалось одно слово, получено {label}"


def test_interest_labels_drop_laughter_and_interjections():
    """Смех и междометия — не темы, даже если pymorphy3 зовёт их существительными."""
    from app.services import interests_free as F

    for junk in ("ахахах", "хахах", "хаха", "ммм", "ааа", "лола", "кек", "ржу"):
        assert not F._is_labelable_term(junk), f"«{junk}» не должно быть меткой темы"
    for real in ("рыбалка", "программирование", "футбол"):
        assert F._is_labelable_term(real), f"«{real}» — нормальная тема"


def test_interests_deduplicate_overlapping_clusters():
    """Одна тема, разрезанная надвое, не даёт двух интересов."""
    from app.services import interests_free as F

    themes = F.extract_interests(_topic_messages())
    names = [theme["name"] for theme in themes]
    assert len(names) == len(set(names))


def test_interests_short_history_is_unknown():
    """Слишком мало материала — честное «не выражены», а не выдуманная тема."""
    from app.services import interests_free as F

    assert F.extract_interests(["ок", "привет"]) == []


def test_interests_placeholder_when_no_clusters():
    assert I._unknown_interest().name == "Интересы не выражены"


def test_no_citations_lowers_confidence():
    """Вердикт без цитат не тянет на порог «уверенного интереса»."""
    with_cit = I._finalize([("тема", 0.6, ["цитата"])])
    without = I._finalize([("тема", 0.6, [])])
    assert with_cit[0].name == "тема"
    assert without[0].name == I.UNKNOWN_INTEREST or without[0].confidence < with_cit[0].confidence


def test_decider_off_hides_interests(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "interests_decider", "off")
    assert I._extract_interests_dynamic([{"text": "бегу по утрам", "author": "u", "date": ""}])[0].name == \
        "Интересы не выражены"


def test_profile_path_does_not_use_laya(monkeypatch):
    """Пол, возраст и занятость не обращаются к модели (инвариант проекта)."""
    import app.services.laya_decide as L

    def _boom(*args, **kwargs):
        raise AssertionError("профиль не должен вызывать Laya для пола/возраста/занятости")

    monkeypatch.setattr(L, "laya_choice_full", _boom)
    monkeypatch.setattr(L, "laya_predict_full", _boom)
    monkeypatch.setattr(L, "laya_noul_full", _boom)

    messages = [{"text": "по профессии я врач", "author": "u", "date": ""}] * 4
    assert O.extract_occupation(messages)[0] == "врач"
    assert D._detect_gender_smart(["ок", "понятно"] * 5) == ("Не определен", 0.0)
    assert D._detect_age_by_rubert(["нейтрально"] * 5) == ("Не определен", 0.0)