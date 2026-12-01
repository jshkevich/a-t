"""Демография: пол по морфологии и возраст по явным маркерам.

Контракт модуля изменился: пол и возраст больше не проходят через Laya.
Фолбэка на модель нет — без сигнала вердикт не выносится, а называется
«Не определено». Тесты ниже фиксируют именно этот контракт.
"""

from app.services import demographics as D


# ---------------------------------------------------------------------------
# Пол
# ---------------------------------------------------------------------------

def test_gender_explicit_self():
    assert D._detect_gender_smart(["всем привет, я девушка, люблю читать"] * 2)[0] == "Женский"
    assert D._detect_gender_smart(["я парень простой"] * 2)[0] == "Мужской"
    # «жена» не должна матчиться внутри «женат»
    assert D._detect_gender_smart(["я женат уже 5 лет"] * 2)[0] == "Мужской"
    assert D._detect_gender_smart(["я замужем давно"] * 2)[0] == "Женский"


def test_gender_from_morphology_verbs():
    masc = ["я сказал ему", "я был занят", "я ходил в магазин", "я рад помочь", "я сам разберусь"]
    assert D._detect_gender_smart(masc)[0] == "Мужской"
    femn = ["я сказала ему", "я была занята", "я ходила в магазин", "я устала", "я купила хлеб"]
    assert D._detect_gender_smart(femn)[0] == "Женский"


def test_gender_ignores_nouns_and_ambiguous_forms():
    """Существительные не дают рода: «малый»/«вода»/«привет» — не сигнал."""
    msgs = ["малый стакан воды", "привет всем", "вода в бутылке"] * 4
    assert D._detect_gender_smart(msgs) == ("Не определен", 0.0)


def test_gender_ambiguous_forms_are_unknown():
    """Ровно поровну мужских и женских форм — вердикт не выносится."""
    assert D._detect_gender_smart(["он сказал", "она сказала", "я сказал", "я сказала"]) == ("Не определен", 0.0)


# ---------------------------------------------------------------------------
# Регрессии: мужчина не должен определяться как женщина
#
# Дефект был в двух местах, оба найдены сверкой со старым spaCy-билдом:
#   1. формы третьих лиц («моя жена сказала») считались наравне с формами
#      автора («я забрал») — теперь авторам вес 3.0, чужим 0.5;
#   2. «моя жена» матчилась как «я жена» из-за отсутствия просмотра назад,
#      а «жена»/«бабушка» вообще считались формой автора.
# ---------------------------------------------------------------------------

def test_gender_male_talking_about_wife_is_male():
    """Мужчина, пересказывающий жену, — мужчина, а не женщина."""
    msgs = [
        "моя жена сказала что передумала",
        "дочка работала в садике целый день",
        "она устала и рано легла",
        "она читала книгу весь вечер",
        "я забрал детей из садика",
        "я отвёз их к бабушке",
        "я помыл посуду после ужина",
    ]
    gender, _conf = D._detect_gender_smart(msgs)
    assert gender == "Мужской"


def test_gender_male_among_female_speech_is_male():
    """Короткая авторская речь окружена женским третьим лицом."""
    msgs = [
        "я устал",
        "я работаю",
        "она сказала что пойдёт завтра",
        "она работала до ночи",
        "она рассказала про свои планы",
        "она считала что так лучше",
    ]
    assert D._detect_gender_smart(msgs)[0] == "Мужской"


def test_gender_family_nouns_are_not_author_forms():
    """«моя жена» и «бабушка» не должны срабатывать как самоопределение.

    Проверяется механизм, а не итоговый вердикт: раньше эти слова объявляли
    автора женщиной напрямую, минуя морфологию вообще.
    """
    from app.nlp.gender import explicit_gender

    assert explicit_gender("моя жена закончила работу") is None
    assert explicit_gender("бабушка звонила") is None
    assert explicit_gender("созвонились с сестрой") is None
    # а настоящее самоопределение по-прежнему работает
    assert explicit_gender("я мужчина") == "Мужской"
    assert explicit_gender("я девушка") == "Женский"
    assert explicit_gender("я женат") == "Мужской"
    assert explicit_gender("я замужем") == "Женский"


def test_gender_known_limitation_third_party_only():
    """Задокументированное ограничение обеих реализаций.

    Если говорящий не сказал о себе ничего родового, а все родовые формы
    принадлежат третьим лицам, система не может отличить свой пол от чужого.
    Старая spaCy-версия ведёт себя точно так же — расхождения здесь нет.
    """
    msgs = ["моя жена закончила работу", "созвонились с сестрой", "бабушка звонила"] * 3
    assert D._detect_gender_smart(msgs) == ("Женский", 1.0)


def test_gender_explicit_still_works():
    """Явное самоопределение должно работать и при наличии «моя жена»."""
    msgs = ["я мужчина", "моя жена сказала что передумала"] * 3
    assert D._detect_gender_smart(msgs)[0] == "Мужской"
    msgs2 = ["я девушка", "мой муж сказал что опоздает"] * 3
    assert D._detect_gender_smart(msgs2)[0] == "Женский"


def test_gender_author_weight_dominates():
    """Форма автора перевешивает несколько форм чужой речи."""
    from app.nlp.gender import AUTHOR_WEIGHT, THIRD_PARTY_WEIGHT, count_gender_forms

    masc, femn = count_gender_forms("я сказал. она сказала. она сказала. она сказала.")
    assert masc == AUTHOR_WEIGHT
    assert femn == THIRD_PARTY_WEIGHT * 3
    assert masc > femn


# ---------------------------------------------------------------------------
# Самоопределение не должно перебивать морфологию
#
# Регрессия со скриншота: морфология давала 8626 мужских против 1551 женских
# форм, но где-то в тексте находилось одно «я жена», и явный слой как
# переключатель возвращал «Женский». Теперь самоопределение — такой же
# взвешенный сигнал, как и форма глагола.
# ---------------------------------------------------------------------------

def test_single_explicit_match_does_not_override_strong_morphology():
    base = ["я забрал детей из садика", "я отвёз их к бабушке", "я помыл посуду"] * 40
    msgs = base + ["я девушка"]
    gender, _conf = D._detect_gender_smart(msgs)
    assert gender == "Мужской", "одна цитата не должна перебивать морфологию"


def test_explicit_alone_still_decides():
    """Если морфологического сигнала нет, самоопределение решает само."""
    assert D._detect_gender_smart(["я девушка"] * 4)[0] == "Женский"
    assert D._detect_gender_smart(["я мужчина"] * 4)[0] == "Мужской"


def test_explicit_adds_to_morphological_score():
    """Самоопределение видно в раскладке и увеличивает вес своей стороны."""
    msgs = ["я забрал детей", "я отвёз их"] * 5 + ["я женат давно"]
    report = D.gender_debug_report("\n".join(msgs))
    assert report["explicitMatches"], "совпадение должно попасть в разбор"
    assert any(m["phrase"] == "я женат" for m in report["explicitMatches"])
    assert report["source"] == "morphology+explicit"


def test_gender_debug_source_reflects_real_path():
    """Источник обязан совпадать с тем, откуда реально пришёл вердикт."""
    assert D.gender_debug_report("я мужчина")["source"] == "morphology+explicit"
    assert D.gender_debug_report("я забрал детей из садика")["source"] == "morphology"
    assert D.gender_debug_report("ок привет понятно")["source"] == "none"


# ---------------------------------------------------------------------------
# Диагностика вердикта
# ---------------------------------------------------------------------------

def test_gender_debug_report_explains_weights():
    """Раскладка показывает, какие слова и в каких клаузах дали вес."""
    msgs = [
        {"text": "моя жена сказала что передумала"},
        {"text": "я забрал детей"},
    ]
    report = D.gender_debug_report("\n".join(m["text"] for m in msgs))
    assert report["mascScore"] > report["femaleScore"]
    assert report["authorForms"] >= 1
    assert report["thirdPartyForms"] >= 1
    assert report["source"] == "morphology"

    words = {form["word"] for form in report["forms"]}
    assert "забрал" in words and "сказала" in words

    author_form = next(form for form in report["forms"] if form["word"] == "забрал")
    assert author_form["author"] is True
    assert author_form["weight"] > 1.0


def test_gender_debug_report_lists_skipped():
    """Пропущенные формы видны: по ним понятно, где сигнал потерян."""
    report = D.gender_debug_report("села в кресло, вода закончилась")
    assert report["skipped"], "пропущенные слова должны попадать в отчёт"


def test_gender_debug_present_in_api_response():
    """Диагностика доезжает до ответа /analyze (schemas.GenderDebug)."""
    from app.schemas import GenderDebug

    report = D.gender_debug_report("я сказал что приду")
    debug = GenderDebug(**report)
    assert debug.source == "morphology"
    assert debug.totalScore >= 0.0


def test_gender_no_signal_is_unknown():
    assert D._detect_gender_smart(["ок", "понятно", "привет всем"] * 5) == ("Не определен", 0.0)


def test_gender_does_not_use_laya(monkeypatch):
    """Нет ни одного обращения к модели: пол — только морфология."""
    import app.services.laya_decide as L

    def _boom(*args, **kwargs):
        raise AssertionError("демография не должна вызывать Laya")

    monkeypatch.setattr(L, "laya_choice_full", _boom)
    monkeypatch.setattr(L, "laya_predict_full", _boom)
    assert D._detect_gender_smart(["ок", "понятно"] * 5) == ("Не определен", 0.0)
    assert D._detect_gender_smart(["я сказала", "я устала", "я купила"] * 2)[0] == "Женский"


def test_first_person_state_prefers_ya_messages():
    from app.nlp.gender import first_person_texts

    msgs = ["какая погода"] * 30 + ["я сказала маме", "я была там", "я устала",
                                   "я купила хлеб", "я ждала долго", "я спешила"]
    pool = first_person_texts(msgs)
    assert any("сказала" in t for t in pool) and not any("погода" in t for t in pool)
    # мало first-person сообщений — берём всю историю
    pool2 = first_person_texts(["какая погода"] * 30 + ["я сказала маме"])
    assert any("погода" in t for t in pool2)


# ---------------------------------------------------------------------------
# Возраст
# ---------------------------------------------------------------------------

def test_age_bands_do_not_overlap():
    """Категории не пересекаются: каждое число попадает ровно в одну."""
    for age in range(14, 101):
        matches = [label for low, high, label in D.AGE_BANDS if low <= age <= high]
        assert len(matches) == 1, f"возраст {age} попал в {matches}"


def test_age_number_variants():
    assert D._detect_age_by_rubert(["мне стукнуло 30"]) == ("Начало карьеры (25-34)", 0.95)
    assert D._detect_age_by_rubert(["мне 22"])[0] == "Молодой (18-24)"
    assert D._detect_age_by_rubert(["привет, я 17-летний школьник"])[0] == "Подросток (14-17)"
    assert D._detect_age_by_rubert(["мне 68"])[0] == "Пожилой (60+)"
    # вне осмысленного диапазона — честное «не определено», а не «Подросток»
    assert D._detect_age_by_rubert(["мне 101 год"]) == ("Не определен", 0.0)
    assert D._detect_age_by_rubert(["мне 5 лет"]) == ("Не определен", 0.0)


def test_age_life_markers():
    assert D._detect_age_by_rubert(["готовлюсь к егэ, ненавижу математику"])[0] == "Подросток (14-17)"
    assert D._detect_age_by_rubert(["я на 3 курсе, живу в общаге"])[0] == "Молодой (18-24)"
    assert D._detect_age_by_rubert(["я получила повышение, первая квартира"])[0] == "Начало карьеры (25-34)"
    assert D._detect_age_by_rubert(["мои дети в школе, родительское собрание"])[0] == "Зрелый (35-44)"
    assert D._detect_age_by_rubert(["я на пенсии, врач запретил нагрузки"])[0] == "Пожилой (60+)"


def test_age_markers_accumulate_instead_of_first_match():
    """Вердикт определяется суммой весов, а не первым совпавшим маркером.

    Прежний алгоритм перебирал категории по порядку и возвращал первую
    сработавшую: «сын женился» (Старший 45-59) перебивал «мои дети в школе»
    (Зрелый 35-44) только потому, что стоял в кортеже раньше.
    """
    msgs = ["мои дети в школе", "родительское собрание", "управляю командой",
            "сын женился", "почти пенсия"]
    band, confidence = D._detect_age_by_rubert(msgs)
    assert band == "Зрелый (35-44)"
    # Сигналы смешанные: «управляю» и «почти пенсия» тянут в 45-59. Доля
    # 35-44 остаётся решающей, но не подавляющей — 0.57 честнее, чем 0.9.
    assert confidence > 0.55

    report = D.age_report(" ".join(msgs))
    assert report["scores"]["Зрелый (35-44)"] > report["scores"]["Старший (45-59)"]


def test_age_ambiguous_markers_do_not_decide():
    """Признак, общий для двух этапов, не должен решать в одиночку."""
    # «мои внуки» бывают и в 45, и в 65 — без других признаков это ничья.
    assert D._detect_age_by_rubert(["мои внуки приезжали на выходные"]) == ("Не определен", 0.0)
    # Но с пенсией исход решается однозначно.
    assert D._detect_age_by_rubert(["мои внуки", "я на пенсии"])[0] == "Пожилой (60+)"
    # И с признаком проходящей пенсии — в сторону 45-59.
    assert D._detect_age_by_rubert(["мои внуки", "почти пенсия"])[0] == "Старший (45-59)"


def test_age_weak_marker_needs_support():
    """Нейтральная активность сама по себе возраст не определяет."""
    assert D._detect_age_by_rubert(["универ", "дача", "повышение", "привет"]) == ("Не определен", 0.0)
    # А вот специфичный признак в том же наборе — определяет.
    assert D._detect_age_by_rubert(["универ", "дача", "я на пенсии"])[0] == "Пожилой (60+)"


def test_age_about_someone_else_does_not_count():
    """Пенсия мужа — не признак возраста автора."""
    msgs = ["мои дети в школе", "родительское собрание", "муж вышел на пенсию"]
    band, confidence = D._detect_age_by_rubert(msgs)
    assert band == "Зрелый (35-44)"
    assert confidence > 0.8


def test_age_repeated_marker_is_capped():
    """Одно слово, повторённое десять раз, не должно весить десять раз больше."""
    report = D.age_report("я студент " * 40)
    assert report["scores"]["Молодой (18-24)"] <= 2.0 * D._AGE_MARKER_REPEAT_CAP + 1e-9


def test_age_out_of_range_number_does_not_block_markers():
    """«мне 101 год» — не сигнал, но рядом может быть «я на пенсии»."""
    assert D._detect_age_by_rubert(["мне 101 год", "я на пенсии"])[0] == "Пожилой (60+)"


def test_age_from_graduation_year():
    """«В 2015 закончил школу» — число, а не рубрика: 27–30 лет в 2026."""
    events = D.age_events_report("в 2015 закончил школу", reference_year=2026)
    assert events["years"] == 28
    assert events["low"] == 27
    assert events["high"] <= 30
    assert events["confidence"] >= 0.7

    band, confidence = D._detect_age_by_rubert(
        [{"text": "в 2015 закончил школу", "date": "2026-09-01"}]
    )
    assert band == "Начало карьеры (25-34)"
    assert confidence >= 0.7


def test_age_from_university_year():
    events = D.age_events_report("в 2010 закончил университет", reference_year=2026)
    assert 37 <= events["years"] <= 41
    assert D._detect_age_by_rubert(
        [{"text": "в 2010 закончил университет", "date": "2026-09-01"}]
    )[0] == "Зрелый (35-44)"


def test_age_from_tenure_and_army():
    assert D._detect_age_by_rubert(["работаю 20 лет"])[0] == "Зрелый (35-44)"
    # Настоящая служба — 18–27; «служил» в прошлом ничего не говорит.
    assert D._detect_age_by_rubert(["я в армии"])[0] == "Молодой (18-24)"
    assert D._detect_age_by_rubert(["служил в армии"]) == ("Не определен", 0.0)


def test_age_from_child_age():
    band, confidence = D._detect_age_by_rubert(["сыну 10 лет"])
    assert band == "Зрелый (35-44)"
    assert 0.45 <= confidence <= 0.8


def test_age_does_not_take_relative_events():
    """«Сын закончил школу» и «мой сын студент» — не возраст автора."""
    assert D._detect_age_by_rubert(["сын в 2015 закончил школу"]) == ("Не определен", 0.0)
    assert D._detect_age_by_rubert(["мой сын школьник"]) == ("Не определен", 0.0)
    assert D._detect_age_by_rubert(["мой сын студент"]) == ("Не определен", 0.0)


def test_age_weak_job_title_does_not_decide():
    """«Директор» бывает и в 27, и в 55 — один титул возраст не решает."""
    assert D._detect_age_by_rubert(["я директор"]) == ("Не определен", 0.0)


def test_age_conflicting_events_are_unknown():
    """Школа в 2024 и «я на пенсии» не усредняются в бессмысленный возраст."""
    band, confidence = D._detect_age_by_rubert(
        [{"text": "в 2024 закончил школу", "date": "2026-09-01"}, "я на пенсии"]
    )
    assert (band, confidence) == ("Не определен", 0.0)


def test_age_no_signal_is_unknown():
    assert D._detect_age_by_rubert(["нейтральный текст"] * 5) == ("Не определен", 0.0)


def test_age_does_not_use_laya(monkeypatch):
    import app.services.laya_decide as L

    def _boom(*args, **kwargs):
        raise AssertionError("демография не должна вызывать Laya")

    monkeypatch.setattr(L, "laya_choice_full", _boom)
    assert D._detect_age_by_rubert(["нейтральный текст"] * 5) == ("Не определен", 0.0)


def test_age_accepts_rich_messages():
    """Сообщения приходят как dict {text, author, date}: берётся именно текст."""
    messages = [{"text": "мне 34 года", "author": "u", "date": ""}]
    assert D._detect_age_by_rubert(messages) == ("Начало карьеры (25-34)", 0.95)