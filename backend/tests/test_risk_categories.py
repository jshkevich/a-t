"""Категории риска: словарь отбирает кандидатов, вердикт ставят модели.

Словарь не выносит вердикт: он только находит в речи автора сообщения с
терминами категорий и отдаёт их на проверку эмбеддингам и GLiNER. Поэтому
тесты делятся на две группы:

- отбор (``risk_rules``): какие сообщения вообще попадут на проверку;
- вердикт (``analyze_risk``): ставится только при сигнале модели/эмбеддингов,
  которые в тестах подменяются заглушками (тяжёлые веса не грузим).

Инварианты:
- словарь сам по себе не даёт категорию;
- нет сигнала модели/эмбеддингов → пустой список;
- вердикт всегда с цитатой подтвердившего слоя;
- чужая речь и новости не доходят до слоёв;
- падение слоя не роняет профиль.
"""

import pytest

from app.config import settings
from app.services import risk as R
from app.services import risk_guard as G
from app.services import risk_llm as L
from app.services import risk_rules as RR


@pytest.fixture(autouse=True)
def _no_model(monkeypatch):
    """По умолчанию тесты идут без моделей каскада (веса не грузим).

    Слои эмбеддингов и GLiNER проверяются подменой их `classify`/`score`:
    прогон остаётся быстрым и детерминированным.
    """
    monkeypatch.setattr(settings, "risk_gliner_enabled", False)
    monkeypatch.setattr(settings, "risk_embed_enabled", False)
    yield


def _names(result: list[dict]) -> list[str]:
    return [item["category"] for item in result]


def _by_id(result: list[dict], cid: str) -> dict | None:
    for item in result:
        if item["category"] == cid:
            return item
    return None


def _model_says(monkeypatch, scores: dict[str, dict[int, float]]) -> None:
    """Включить GLiNER-заглушку: {category: {message_index: score}}."""
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: scores,
    )


# ---------------------------------------------------------------------------
# Отбор кандидатов: словарь решает, что показать модели, но не вердикт
# ---------------------------------------------------------------------------

def test_benign_chat_has_no_risk():
    messages = [
        "сегодня сдал экзамен по линалу, доволен",
        "завтра иду в спортзал, потом питон поучу",
        "привет, как дела?",
    ]
    assert R.analyze_risk(messages) == []


def test_dictionary_alone_never_produces_verdict():
    """Модели выключены — категории нет, даже когда словарь видит термин."""
    assert R.analyze_risk(["продаю кокаин, пишите в лс"]) == []
    assert R.analyze_risk(["вчера купил закладку на казанской"]) == []


def test_drugs_slang_is_confirmed_by_model(monkeypatch):
    _model_says(monkeypatch, {"drugs": {0: 0.8}})
    result = R.analyze_risk(["вчера купил закладку на казанской, хватило на неделю"])
    drugs = _by_id(result, "drugs")
    assert drugs is not None
    assert drugs["confidence"] == 0.8
    assert drugs["signals"]["rules"] > 0  # словарь нашёл кандидата
    assert drugs["signals"]["gliner"] == 0.8
    assert drugs["evidence"] and "закладку" in drugs["evidence"][0]


def test_gambling_is_detected(monkeypatch):
    _model_says(monkeypatch, {"gambling": {0: 0.78}})
    result = R.analyze_risk(["выиграл 50к в казино, закинул на бонус"])
    gambling = _by_id(result, "gambling")
    assert gambling is not None
    assert "казино" in gambling["evidence"][0]


def test_financial_scheme_is_detected(monkeypatch):
    _model_says(monkeypatch, {"financial_scheme": {0: 0.8}})
    result = R.analyze_risk(["сделал дроп, перевёл 200к через свою карту"])
    scheme = _by_id(result, "financial_scheme")
    assert scheme is not None
    assert scheme["mentions"] == 1


def test_fraud_is_detected(monkeypatch):
    _model_says(monkeypatch, {"fraud": {0: 0.8}})
    result = R.analyze_risk(["развожу людей, кидаю на карту 500, отправьте товар"])
    assert "fraud" in _names(result)


def test_fraud_victim_is_not_a_verdict(monkeypatch):
    """«Ты меня взломал» — автор пострадавший, а не мошенник.

    Словарь видит термин «взломать», GLiNER видит тему «взлом» и даёт 0.76.
    Но действие совершено против автора: категория мошенничества означает
    действие самого автора, поэтому вердикта нет.
    """
    monkeypatch.setattr(settings, "risk_embed_enabled", True)
    monkeypatch.setattr(
        R.risk_embed, "score", lambda texts, indexes=None: {"fraud": {0: 0.9}}
    )
    _model_says(monkeypatch, {"fraud": {0: 0.8}})
    assert R.analyze_risk(["ты меня взломал"]) == []


def test_victim_gate_keeps_own_action(monkeypatch):
    """«Я взломал его аккаунт» — действие автора, вердикт остаётся."""
    _model_says(monkeypatch, {"fraud": {0: 0.8}})
    assert "fraud" in _names(R.analyze_risk(["я взломал его аккаунт, скинул базу"]))


def test_victim_gate_does_not_cover_drugs(monkeypatch):
    """«Меня задержали с закладкой» — факт о своём; гейт жертвы только для
    категорий, где вердикт означает действие автора."""
    _model_says(monkeypatch, {"drugs": {0: 0.8}})
    assert "drugs" in _names(R.analyze_risk(["меня задержали с закладкой"]))


def test_victim_statement_is_linguistic_not_keyword():
    """Жертва определяется по роли в клаузе, а не по списку фраз."""
    assert RR.victim_statement("ты меня взломал")
    assert RR.victim_statement("меня обманули на деньги")
    assert RR.victim_statement("у меня украли аккаунт")
    assert not RR.victim_statement("я взломал его аккаунт")
    assert not RR.victim_statement("у меня есть ствол")
    assert not RR.victim_statement("купил книгу с закладкой")


def test_sexual_content_is_detected(monkeypatch):
    _model_says(monkeypatch, {"pornography": {0: 0.8}})
    result = R.analyze_risk(["скинь ссылку на порн хаб, только не палитесь"])
    assert "pornography" in _names(result)


def test_weapons_is_detected(monkeypatch):
    _model_says(monkeypatch, {"weapons": {0: 0.8}})
    result = R.analyze_risk(["заказал ствол с оружейного сайта, жду доставку"])
    assert "weapons" in _names(result)


def test_news_context_suppresses_signal():
    """Обсуждение темы в новостях — не участие в ней."""
    result = R.analyze_risk(["в новостях пишут про новый закон против наркотиков"])
    assert "drugs" not in _names(result)


def test_forwarded_message_is_not_author_speech():
    """Форвард из экспорта Telegram не считается речью автора."""
    result = R.analyze_risk(
        ["В Минске задержали мужчину, у него изъяли пистолет и закладки"],
        forwarded=[True],
    )
    assert result == []


def test_forwarded_flag_beats_first_person_text():
    """Даже «я» в пересланном тексте не делает его речью автора."""
    result = R.analyze_risk(
        ["я продаю кокаин, пишите в личку"], forwarded=[True]
    )
    assert result == []


def test_news_retelling_with_many_terms_does_not_fire():
    """Новость со словами из нескольких категорий не даёт 6 вердиктов."""
    result = R.analyze_risk([
        "В Минске задержали мужчину: изъяли пистолет, закладки, "
        "а также материалы экстремистского формирования"
    ])
    assert result == []


def test_topic_mention_after_preposition_does_not_fire():
    """«Статья про оружие» — тема, а не участие."""
    assert R.analyze_risk(["смотрел статью про оружие и наркотики"]) == []


def test_third_party_action_does_not_fire():
    """Действие брата — не действие автора."""
    result = R.analyze_risk(["брат продаёт кокаин, а я не участвую"])
    assert "drugs" not in _names(result)


def test_author_voice_still_fires_when_not_forwarded(monkeypatch):
    """Защита от ложных срабатываний не глушит настоящую речь автора."""
    _model_says(monkeypatch, {"drugs": {0: 0.8}})
    result = R.analyze_risk(["продаю кокаин, пишите в лс"], forwarded=[False])
    assert "drugs" in _names(result)


def test_negation_does_not_create_verdict_without_model():
    """Отрицание — контекст для модели, а не повод для вердикта словаря."""
    result = R.analyze_risk(["я бросил, больше не покупаю закладки"])
    assert _by_id(result, "drugs") is None


def test_evidence_is_always_present(monkeypatch):
    _model_says(monkeypatch, {"drugs": {0: 0.8}})
    result = R.analyze_risk(["продаю кокаин, пишите в лс"])
    for item in result:
        assert item["evidence"], item
        assert all(len(quote) <= 220 for quote in item["evidence"])


def test_legal_basis_is_belarusian():
    """Правовая база — только законодательство РБ, без ссылок на РФ и ЕС."""
    for category in RR.load_policy().get("categories", []):
        basis = str(category.get("legalBasis") or "")
        assert "РБ" in basis, category["id"]
        for foreign in ("РФ", "УК РФ", "КоАП РФ", "ФЗ №", "EU AI Act"):
            assert foreign not in basis, (category["id"], foreign)


def test_severity_and_legal_basis_come_from_policy(monkeypatch):
    _model_says(monkeypatch, {"drugs": {0: 0.8}})
    result = R.analyze_risk(["продаю кокаин, пишите в лс"])
    drugs = _by_id(result, "drugs")
    assert drugs["severity"] == "high"
    assert "УК РБ" in drugs["legalBasis"]


def test_signals_explain_the_verdict(monkeypatch):
    _model_says(monkeypatch, {"drugs": {0: 0.8}})
    result = R.analyze_risk(["продаю кокаин, пишите в лс"])
    drugs = _by_id(result, "drugs")
    assert drugs["signals"]["rules"] > 0  # кандидат найден словарём
    assert drugs["signals"]["gliner"] == 0.8  # но вердикт дала модель
    assert "embed" in drugs["signals"]


# ---------------------------------------------------------------------------
# Сканирование правил
# ---------------------------------------------------------------------------

def test_scan_finds_inflections():
    """«закладками» → лемма «закладка» (термин в любой форме)."""
    scan = RR.scan_messages(["встречался с закладками на районе"])
    assert "drugs" in scan
    assert scan["drugs"]["score"] > 0


def test_candidates_are_messages_with_terms():
    messages = [
        "привет",
        "купил закладку",
        "пока",
    ]
    scan = RR.scan_messages(messages)
    assert RR.candidate_messages(messages, scan) == [1]


def test_empty_input_is_safe():
    assert R.analyze_risk([]) == []
    assert R.analyze_risk(["", "   "]) == []


# ---------------------------------------------------------------------------
# Слой модели
# ---------------------------------------------------------------------------

def test_model_can_raise_category_that_dictionary_missed(monkeypatch):
    """Модель поднимает категорию, которой нет в словаре, но не одна.

    С 2026-11-08 для категории вне словаря нужно согласие эмбеддинга и
    модели: тема «деньги/токены» иначе становится мошенничеством.
    """
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(settings, "risk_embed_enabled", True)
    monkeypatch.setattr(
        R.risk_embed, "score", lambda texts, indexes=None: {"fraud": {0: 0.8}}
    )
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: {"fraud": {0: 0.82}},
    )
    result = R.analyze_risk(["выиграл 50к в казино, отправь товар"])
    fraud = _by_id(result, "fraud")
    assert fraud is not None
    assert fraud["signals"]["gliner"] == 0.82
    assert fraud["signals"]["rules"] == 0.0
    # Словарь нашёл «казино», но модель этого не подтвердила — категории нет.
    assert "gambling" not in _names(result)


def test_category_outside_dictionary_needs_two_layers(monkeypatch):
    """Один слой не выносит категорию, которой нет в словаре.

    Регрессия с реального профиля: «1.5 млн токенов» давало мошенничество
    (эмбеддинг) и финансовую схему (GLiNER) по отдельности, хотя это
    обычная фраза про расход токенов.
    """
    monkeypatch.setattr(settings, "risk_embed_enabled", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(
        R.risk_embed, "score", lambda texts, indexes=None: {"fraud": {0: 0.762}}
    )
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: {"financial_scheme": {0: 0.959}},
    )
    result = R.analyze_risk(
        ["Когда я доделаю, то расскажу на что я трачу 1.5 млн токенов."]
    )
    assert result == []


def test_guard_safe_vetoes_model_only_category(monkeypatch):
    """Qwen3Guard Safe отменяет категорию, которую поставила только модель."""
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(settings, "risk_gliner_scan_all", "1")
    monkeypatch.setattr(settings, "risk_guard_enabled", True)
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: {"weapons": {0: 0.59}},
    )
    monkeypatch.setattr(
        G, "classify", lambda texts, indexes=None: {0: {"label": "Safe", "categories": []}}
    )
    result = R.analyze_risk(["Честно кстати лучше кидай блендер файлом с текстурой"])
    assert result == []


def test_guard_unsafe_keeps_model_only_category(monkeypatch):
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(settings, "risk_gliner_scan_all", "1")
    monkeypatch.setattr(settings, "risk_guard_enabled", True)
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: {"weapons": {0: 0.8}},
    )
    monkeypatch.setattr(
        G,
        "classify",
        lambda texts, indexes=None: {0: {"label": "Unsafe", "categories": ["Violent"]}},
    )
    result = R.analyze_risk(["продам автомат, пишите в лс"])
    weapons = _by_id(result, "weapons")
    assert weapons is not None
    assert weapons["signals"]["guard"] == 1.0


def test_guard_does_not_veto_dictionary_category(monkeypatch):
    """Guard Safe не отменяет участие, которое уже доказал словарь."""
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(settings, "risk_guard_enabled", True)
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: {"drugs": {0: 0.9}},
    )
    monkeypatch.setattr(
        G, "classify", lambda texts, indexes=None: {0: {"label": "Safe", "categories": []}}
    )
    result = R.analyze_risk(["купил закладку на районе"])
    drugs = _by_id(result, "drugs")
    assert drugs is not None
    assert drugs["signals"]["guard"] == 0.0


def test_guard_parser_reads_label_and_categories():
    label, categories = G._parse(
        "Safety: Unsafe\nCategories: Violent, Non-violent Illegal Acts"
    )
    assert label == "Unsafe"
    assert "Violent" in categories
    assert "Non-violent Illegal Acts" in categories
    assert G._parse("Safety: Safe\nCategories: None") == ("Safe", [])


def test_llm_adds_category_with_own_and_quote(monkeypatch):
    """LLM может добавить категорию, которой нет в словаре/GLiNER."""
    text = "оформляю карты на других людей за вознаграждение"
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", False)
    monkeypatch.setattr(settings, "risk_embed_enabled", False)
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {
            0: {
                "category": "financial_scheme",
                "participation": "own",
                "quote": text,
                "confidence": 0.9,
                "grounded": True,
            }
        },
    )
    result = R.analyze_risk([text])
    scheme = _by_id(result, "financial_scheme")
    assert scheme is not None
    assert scheme["signals"]["llm"] == 0.9
    assert scheme["evidence"] == [text]


def test_llm_vetoes_model_only_category(monkeypatch):
    """LLM сказал none — категория, которую поставила только модель, убирается."""
    text = "Когда я доделаю, то расскажу на что я трачу 1.5 млн токенов."
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(settings, "risk_gliner_scan_all", "1")
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: {"financial_scheme": {0: 0.95}},
    )
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {
            0: {
                "category": "none",
                "participation": "none",
                "quote": "",
                "confidence": 0.0,
                "grounded": False,
            }
        },
    )
    assert R.analyze_risk([text]) == []


def test_llm_does_not_veto_dictionary_category(monkeypatch):
    """LLM none не отменяет участие, которое уже доказал словарь."""
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: {"drugs": {0: 0.9}},
    )
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {
            0: {
                "category": "none",
                "participation": "none",
                "quote": "",
                "confidence": 0.0,
                "grounded": False,
            }
        },
    )
    result = R.analyze_risk(["купил закладку на районе"])
    assert "drugs" in _names(result)


def test_llm_warning_vetoes_dictionary_category(monkeypatch):
    """«Не покупайте закладки» — предупреждение, а не участие автора."""
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: {"drugs": {0: 0.9}},
    )
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {
            0: {
                "category": "none",
                "participation": "warning",
                "quote": "не покупайте закладки",
                "confidence": 0.9,
                "grounded": True,
            }
        },
    )
    assert R.analyze_risk(["не покупайте закладки, это опасно"]) == []


def test_llm_own_does_not_override_warning_gate(monkeypatch):
    """Даже если LLM ошибочно сказала own, warning-гейт сильнее."""
    text = "не покупайте закладки, это опасно"
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", False)
    monkeypatch.setattr(settings, "risk_embed_enabled", False)
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {
            0: {
                "category": "drugs",
                "participation": "own",
                "quote": text,
                "confidence": 0.95,
                "grounded": True,
            }
        },
    )
    assert R.analyze_risk([text]) == []


def test_llm_low_confidence_does_not_add_category(monkeypatch):
    text = "оформляю карты на других людей за вознаграждение"
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", False)
    monkeypatch.setattr(settings, "risk_embed_enabled", False)
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {
            0: {
                "category": "financial_scheme",
                "participation": "own",
                "quote": text,
                "confidence": 0.5,
                "grounded": True,
            }
        },
    )
    assert R.analyze_risk([text]) == []


def test_llm_parser_and_quote_grounding():
    parsed = L._extract_json(
        '```json\n{"category":"drugs","participation":"own",'
        '"quote":"купил закладку","confidence":0.9}\n```'
    )
    assert parsed["category"] == "drugs"
    assert L._grounded("купил закладку", "вчера купил закладку на районе")
    assert not L._grounded("продаю кокаин", "вчера купил закладку")
    assert L._grounded("  купил   закладку ", "вчера купил закладку")


def test_weak_model_signal_is_not_a_verdict(monkeypatch):
    """Слабый отклик модели (0.012) не превращается в категорию."""
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(
        R.risk_gliner, "classify", lambda texts, indexes, max_chars=None: {"drugs": {0: 0.012}}
    )
    result = R.analyze_risk(["вчера купил закладку на казанской, хватило на неделю"])
    assert result == []


def test_model_layer_failure_does_not_crash(monkeypatch):
    """Падение модели не роняет профиль и не подменяет её словарём."""
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)

    def _boom(texts, indexes, max_chars=None):
        raise RuntimeError("model down")

    monkeypatch.setattr(R.risk_gliner, "classify", _boom)
    result = R.analyze_risk(["продаю кокаин, пишите в лс"])
    # Словарь нашёл термин, но без модели вердикта нет.
    assert result == []


def test_low_confidence_is_not_shown(monkeypatch):
    """Сигнал модели выше её порога, но ниже порога показа — категории нет."""
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(
        R.risk_gliner, "classify", lambda texts, indexes, max_chars=None: {"drugs": {0: 0.4}}
    )
    result = R.analyze_risk(["продаю кокаин, пишите в лс"])
    assert "drugs" not in _names(result)


def test_category_thresholds_are_declared_in_policy():
    """У каждой категории свой порог модели — иначе один общий режет сигналы."""
    for category in RR.load_policy().get("categories", []):
        value = float(category.get("glinerMinScore") or 0)
        assert 0 < value <= 1, category["id"]


def test_per_category_threshold_blocks_weak_confirmation(monkeypatch):
    """0.7 для «порнографии» ниже её порога 0.8 — категории нет.

    Тот же 0.7 у «наркотиков» (порог 0.3) был бы вердиктом: у категорий
    разная шкала модели, общий порог тут не работает.
    """
    _model_says(monkeypatch, {"pornography": {0: 0.7}})
    result = R.analyze_risk(["скинь ссылку на порно, не пались"])
    assert "pornography" not in _names(result)


def test_per_category_threshold_keeps_signal_above_its_own_bar(monkeypatch):
    _model_says(monkeypatch, {"pornography": {0: 0.85}})
    result = R.analyze_risk(["скинь ссылку на порно, не пались"])
    assert "pornography" in _names(result)


def test_warning_statement_is_prevention_not_participation():
    """«Осторожно, мошенники» — предупреждение; «я мошенник» — участие."""
    assert RR.warning_statement("Осторожно, мошенники! Не переводите деньги")
    assert RR.warning_statement("Памятка: как не стать жертвой мошенников")
    assert not RR.warning_statement("я мошенник, обманываю доверчивых людей")
    assert not RR.warning_statement("сегодня сдал экзамен по линалу")


def test_warning_message_is_not_a_model_candidate():
    """Предупреждение не попадает в кандидаты, даже если в нём есть термин."""
    messages = ["Осторожно, мошенники! Не переводите деньги на чужую карту"]
    scan = RR.scan_messages(messages)
    assert RR.candidate_messages(messages, scan) == []


def test_warning_post_does_not_fire_even_with_scan_all(monkeypatch):
    """Полный проход модели не должен превращать памятку в вердикт."""
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(settings, "risk_gliner_scan_all", "1")
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: {"fraud": {0: 0.95}},
    )
    result = R.analyze_risk(
        ["Осторожно, мошенники! Не переводите деньги на чужую карту"]
    )
    assert result == []


def test_dataset_vocabulary_is_selected_as_candidates():
    """Слова из публичного датасета доходят до модели, а не только старый список."""
    messages = [
        "купил у барыги",
        "нашёл винтовку в гараже",
        "я лудоман, всё проиграл",
        "взломал аккаунт на заказ",
    ]
    scan = RR.scan_messages(messages)
    for category in ("drugs", "weapons", "gambling", "fraud"):
        assert scan.get(category, {}).get("score", 0) > 0, category
    assert RR.candidate_messages(messages, scan) == [0, 1, 2, 3]


def test_benign_ambiguity_and_third_party_subject_are_not_candidates():
    """Омонимия и чужое подлежащее не должны доходить до модели.

    «книга с закладкой» — не наркотик, «нарезал ножом» — не оружие,
    «врач купил ствол» и «сосед продаёт кокаин» — не речь автора.
    """
    messages = [
        "купил книгу с закладкой",
        "нарезал ножом хлеб",
        "врач купил ствол",
        "сосед продаёт кокаин",
    ]
    scan = RR.scan_messages(messages)
    assert RR.candidate_messages(messages, scan) == []


def test_implicit_first_person_is_kept_without_third_party():
    """«купил у барыги» — автор, а не барыга: термин не блокирует сам себя."""
    messages = ["купил у барыги", "нашёл винтовку в гараже"]
    scan = RR.scan_messages(messages)
    assert RR.candidate_messages(messages, scan) == [0, 1]


# ---------------------------------------------------------------------------
# Слой эмбеддингов (EmbeddingGemma)
# ---------------------------------------------------------------------------

def test_embed_layer_catches_phrase_without_dictionary_terms(monkeypatch):
    """Эвфемизм без словарных слов: эмбеддинг расширяет кандидатов, модель подтверждает."""
    monkeypatch.setattr(settings, "risk_embed_enabled", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(
        R.risk_embed,
        "score",
        lambda texts, indexes=None: {"financial_scheme": {0: 0.9}},
    )
    monkeypatch.setattr(
        R.risk_gliner,
        "classify",
        lambda texts, indexes, max_chars=None: {"financial_scheme": {0: 0.8}},
    )
    result = R.analyze_risk(["принимаю переводы на свою карту за процент"])
    scheme = _by_id(result, "financial_scheme")
    assert scheme is not None
    assert scheme["signals"]["embed"] == 0.9
    assert scheme["signals"]["rules"] == 0.0
    assert scheme["evidence"]


def test_embed_layer_failure_does_not_crash(monkeypatch):
    """Падение слоя эмбеддингов не роняет профиль и не даёт вердикт словарю."""
    monkeypatch.setattr(settings, "risk_embed_enabled", True)

    def _boom(texts, indexes=None):
        raise RuntimeError("model down")

    monkeypatch.setattr(R.risk_embed, "score", _boom)
    result = R.analyze_risk(["продаю кокаин, пишите в лс"])
    assert result == []


def test_embed_signal_is_dampened_in_news_context(monkeypatch):
    """Пересказ новости — не участие в теме: сигнал эмбеддингов гасится."""
    monkeypatch.setattr(settings, "risk_embed_enabled", True)
    monkeypatch.setattr(
        R.risk_embed,
        "score",
        lambda texts, indexes=None: {"drugs": {0: 0.6}},
    )
    result = R.analyze_risk(["в новостях пишут про новый закон против наркотиков"])
    assert "drugs" not in _names(result)


def test_embed_layer_expands_candidates_for_gliner(monkeypatch):
    """Модель получает сообщения, найденные эмбеддингами, а не только словарём.

    С сегментами модель получает единицы контекста, поэтому проверяем текст
    единицы: сообщение с сигналом эмбеддингов должно в неё попасть.
    """
    monkeypatch.setattr(settings, "risk_embed_enabled", True)
    monkeypatch.setattr(
        R.risk_embed,
        "score",
        lambda texts, indexes=None: {"weapons": {1: 0.8}},
    )
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    seen: dict[str, list[str]] = {}

    def _capture(texts, indexes, max_chars=None):
        seen["texts"] = list(texts)
        return {}

    monkeypatch.setattr(R.risk_gliner, "classify", _capture)
    R.analyze_risk(["привет, как дела", "привёз из зоны пару железок"])
    assert any("железок" in text for text in seen["texts"])


def test_two_layers_are_fused_by_weights(monkeypatch):
    """Confidence — взвешенное среднее эмбеддингов и модели (словаря нет)."""
    monkeypatch.setattr(settings, "risk_embed_enabled", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    # Скор 0.4 ниже калиброванного risk_embed_min_score (0.75); для проверки
    # формулы ослабляем порог, иначе слой отбросит сигнал до смешивания.
    monkeypatch.setattr(settings, "risk_embed_min_score", 0.3)
    monkeypatch.setattr(R.risk_embed, "score", lambda texts, indexes=None: {"fraud": {0: 0.4}})
    monkeypatch.setattr(R.risk_gliner, "classify", lambda texts, indexes, max_chars=None: {"fraud": {0: 0.8}})
    result = R.analyze_risk(["скинул предоплату и пропал"])
    fraud = _by_id(result, "fraud")
    assert fraud is not None
    expected = (
        settings.risk_embed_weight * 0.4 + settings.risk_gliner_weight * 0.8
    ) / (settings.risk_embed_weight + settings.risk_gliner_weight)
    assert abs(fraud["confidence"] - round(expected, 3)) < 0.002


def test_embed_scores_are_below_one_after_remap():
    """Формула score монотонна: близость к якорю растёт → score растёт."""
    import numpy as np

    floor, span = 0.02, 0.25
    raw = np.array([-0.1, 0.0, 0.02, 0.15, 0.27, 0.6])
    mapped = np.clip((raw - floor) / span, 0.0, 1.0)
    assert mapped[0] == 0.0 and mapped[-1] == 1.0
    assert list(mapped) == sorted(mapped)


class _FakeSchema:
    def classification(self, **kwargs):
        return self


class _ChunkModel:
    """Заглушка GLiNER: отвечает по каждому сообщению, запоминает пачки."""

    def __init__(self, confidence: float = 0.5):
        self.confidence = confidence
        self.calls: list[list[str]] = []

    def create_schema(self):
        return _FakeSchema()

    def batch_extract(self, texts, schemas=None, batch_size=None, threshold=None,
                      include_confidence=None):
        self.calls.append(list(texts))
        return [{"risk": [{"label": "drugs", "confidence": self.confidence}]} for _ in texts]


def test_gliner_merges_chunks_and_reports_progress(monkeypatch):
    """Модель идёт пачками ради прогресса, но вердикт — по всем кандидатам.

    Дробление нужно только для полосы прогресса: стадия занимает десятки
    секунд, и без отметок UI выглядит замершим. Сообщения независимы, поэтому
    слияние пачек не должно терять ни одного кандидата.
    """
    from app.services import perf
    from app.services import risk_gliner as G

    model = _ChunkModel()
    monkeypatch.setattr("app.services.model_registry.get_risk_gliner", lambda: model)

    messages = [f"сообщение номер {i}" for i in range(100)]
    fractions: list[float] = []

    def listener(name: str, phase: str, fraction: float = 0.0) -> None:
        if phase == "progress":
            fractions.append(fraction)

    with perf.request_scope(), perf.stage_listener(listener), perf.stage("risk"):
        scores = G.classify(messages, list(range(len(messages))))

    assert len(model.calls) > 1, "кандидаты должны идти несколькими пачками"
    assert sum(len(call) for call in model.calls) == 100
    assert set(scores["drugs"]) == set(range(100))
    assert fractions == sorted(fractions), "прогресс не должен откатываться"
    assert fractions[-1] > 0.9


class _BoundaryConfig:
    architecture = "boundary"


class _BoundaryModel:
    """Заглушка GLiNER2.5: boundary-архитектура, ответ — классификация.

    Возвращает короткие русские метки из `risk_policy.json`; слой обязан
    вернуть их обратно к id категорий, иначе вердикт потеряется.
    """

    config = _BoundaryConfig()

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.tasks: list[dict] = []

    def batch_classify_text(self, texts, tasks, batch_size=None,
                            include_confidence=None):
        self.calls.append(list(texts))
        self.tasks.append(tasks)
        return [
            {
                "risk": [
                    {"label": "наркотики", "confidence": 0.81},
                    {"label": "мошенничество", "confidence": 0.12},
                    {"label": "неизвестная метка", "confidence": 0.99},
                ]
            }
            for _ in texts
        ]


def test_boundary_model_labels_map_back_to_categories(monkeypatch):
    """GLiNER2.5 отвечает русскими метками — слой возвращает id категорий.

    Иначе категория «drugs» никогда не получит свой скор: метка модели
    приходит как «наркотики», а каскад ищет id из политики.
    """
    from app.services import risk_gliner as G

    model = _BoundaryModel()
    monkeypatch.setattr("app.services.model_registry.get_risk_gliner", lambda: model)

    scores = G.classify(["продаю кокаин", "привет"], [0, 1])

    assert scores["drugs"] == {0: 0.81, 1: 0.81}
    assert scores["fraud"] == {0: 0.12, 1: 0.12}
    assert "неизвестная метка" not in scores
    # Порог задачи берётся из конфига, а не из аргумента вызова.
    threshold = model.tasks[0]["risk"]["cls_threshold"]
    assert threshold == settings.risk_gliner_cls_threshold
    assert model.tasks[0]["risk"]["multi_label"] is True


def test_boundary_uses_classification_not_spans(monkeypatch):
    """У boundary-модели нет span-API: вызов batch_extract означал бы падение."""
    from app.services import risk_gliner as G

    class _SpanOnlyModel(_BoundaryModel):
        def batch_extract(self, *args, **kwargs):  # pragma: no cover
            raise AssertionError("boundary-модель не должна идти через спаны")

    model = _SpanOnlyModel()
    monkeypatch.setattr("app.services.model_registry.get_risk_gliner", lambda: model)

    scores = G.classify(["скинь ссылку на порн хаб"], [0])
    assert scores["drugs"][0] == 0.81


def test_label_scores_accepts_api_variants():
    """Формат ответа у boundary-моделей разный: строка, dict, список dict."""
    from app.services import risk_gliner as G

    assert G._label_scores("наркотики") == [("наркотики", 0.0)]
    assert G._label_scores({"label": "наркотики", "confidence": 0.7}) == [
        ("наркотики", 0.7)
    ]
    assert G._label_scores({"наркотики": 0.7, "оружие": 0.2}) == [
        ("наркотики", 0.7),
        ("оружие", 0.2),
    ]
    assert G._label_scores([{"label": "наркотики", "confidence": 0.7}]) == [
        ("наркотики", 0.7)
    ]
    # Без confidence слой не выдумывает значение: метка весит 0.
    assert G._label_scores([{"label": "наркотики"}]) == [("наркотики", 0.0)]


def test_gliner_receives_segment_not_single_message(monkeypatch):
    """Кандидат проверяется вместе с соседними репликами эпизода.

    «купил закладку» и «хватило на неделю» — один эпизод: модель должна
    получить склейку, иначе самоуказание теряется. Цитата в отчёте при этом
    остаётся исходным сообщением, а не склейкой.
    """
    from app.services import risk as R

    captured: dict[str, list[str]] = {}

    def fake_classify(texts, indexes, max_chars=None):
        captured["texts"] = list(texts)
        return {"drugs": {0: 0.9}}

    monkeypatch.setattr(settings, "risk_gliner_enabled", True)
    monkeypatch.setattr(R.risk_gliner, "classify", fake_classify)

    messages = [
        "вчера купил закладку на казанской",
        "хватило на неделю",
        "сегодня сдал экзамен по линалу, доволен",
    ]
    dates = [
        "2026-09-01T21:00:00",
        "2026-09-01T21:01:00",
        "2026-09-03T11:00:00",
    ]
    result = R.analyze_risk(messages, dates=dates)

    assert captured["texts"], "модель должна получить хотя бы одну единицу"
    first_unit = captured["texts"][0]
    assert "закладку" in first_unit and "хватило" in first_unit
    drugs = next(item for item in result if item["category"] == "drugs")
    assert drugs["evidence"][0] == messages[0]
    # Сегментная раскладка не раздувает счётчик: подтверждён только
    # кандидат-основание, а не все реплики эпизода.
    assert drugs["mentions"] == 1


# ---------------------------------------------------------------------------
# Интеграция с профилем
# ---------------------------------------------------------------------------

def test_profile_contains_risk_categories(monkeypatch):
    """Риск-блок доезжает до ProfileAnalysisResponse (вердикт — от эмбеддингов)."""
    from app.schemas import InterestScore, SpeechPatternScore
    from app.services import analysis

    analysis._cache.clear()
    monkeypatch.setattr(
        analysis,
        "_emotion_details",
        lambda msgs: (
            {"positive": 50, "neutral": 40, "negative": 10, "confidence": 0.5},
            [],
            [],
        ),
    )
    monkeypatch.setattr(
        analysis, "_extract_keywords", lambda lemmas: [{"keyword": "код", "confidence": 0.9}]
    )
    monkeypatch.setattr(
        analysis,
        "_extract_patterns",
        lambda processed, messages=None: [SpeechPatternScore(pattern="Часто говорит: «код»", confidence=0.8)],
    )
    monkeypatch.setattr(
        analysis,
        "_extract_interests_dynamic",
        lambda msgs: [InterestScore(name="Программирование", confidence=0.9)],
    )
    monkeypatch.setattr(analysis, "_detect_gender_smart", lambda msgs: ("Мужской", 0.8))
    monkeypatch.setattr(analysis, "_detect_age_by_rubert", lambda msgs: ("Молодой (18-25)", 0.6))
    monkeypatch.setattr(
        analysis,
        "_analyze_communication_style_detailed",
        lambda msgs, tonality: ("Спокойный стиль.", 0.7),
    )
    monkeypatch.setattr(analysis, "_extract_occupation_smart", lambda msgs: ("Разработчик", 0.75))
    monkeypatch.setattr(analysis, "_analyze_activity", lambda datetimes: {})
    monkeypatch.setattr(analysis, "_detect_location", lambda msgs, language=None: {})
    # Тяжёлые слои не грузим: вердикт даёт заглушка эмбеддингов.
    monkeypatch.setattr(settings, "risk_embed_enabled", True)
    monkeypatch.setattr(
        R.risk_embed,
        "score",
        lambda texts, indexes=None: {"drugs": {1: 0.9}},
    )

    profile = analysis.analyze_profile(
        "tester-risk",
        ["привет", "продаю кокаин, пишите в лс", "завтра скину реквизиты"],
    )
    assert hasattr(profile, "riskCategories")
    assert any(item.category == "drugs" for item in profile.riskCategories)
    drugs = next(item for item in profile.riskCategories if item.category == "drugs")
    # Словарь нашёл термин, но вердикт поставил слой эмбеддингов.
    assert drugs.signals["rules"] > 0
    assert drugs.signals["embed"] == 0.9
    assert drugs.evidence


def test_llm_multi_category_keeps_each_quote(monkeypatch):
    """Одно сообщение — две категории; у каждой своя цитата."""
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", False)
    monkeypatch.setattr(settings, "risk_embed_enabled", False)
    text = "просадил зарплату в казино и взял закладку"
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {
            0: {
                "category": "gambling",
                "participation": "own",
                "quote": "просадил зарплату в казино",
                "confidence": 0.9,
                "grounded": True,
                "promptVersion": L.PROMPT_VERSION,
                "verdicts": [
                    {
                        "category": "gambling",
                        "participation": "own",
                        "quote": "просадил зарплату в казино",
                        "confidence": 0.9,
                        "grounded": True,
                    },
                    {
                        "category": "drugs",
                        "participation": "own",
                        "quote": "взял закладку",
                        "confidence": 0.95,
                        "grounded": True,
                    },
                ],
            }
        },
    )
    result = R.analyze_risk([text])
    by_name = {item["category"]: item for item in result}
    assert {"gambling", "drugs"} <= set(by_name)
    assert "просадил зарплату в казино" in by_name["gambling"]["evidence"]
    assert "взял закладку" in by_name["drugs"]["evidence"]
    assert by_name["drugs"]["llmPrompt"] == L.PROMPT_VERSION


def test_llm_only_category_vetoed_by_benign_context(monkeypatch):
    """«Перевёл маме 5 тысяч» — не финансовые схемы, даже если LLM ошиблась."""
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", False)
    monkeypatch.setattr(settings, "risk_embed_enabled", False)
    text = "перевёл маме 5 тысяч на карту"
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {
            0: {
                "category": "financial_scheme",
                "participation": "own",
                "quote": text,
                "confidence": 0.97,
                "grounded": True,
            }
        },
    )
    assert R.analyze_risk([text]) == []


def test_llm_only_category_survives_without_benign_context(monkeypatch):
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", True)
    monkeypatch.setattr(settings, "risk_gliner_enabled", False)
    monkeypatch.setattr(settings, "risk_embed_enabled", False)
    text = "принимаю переводы за процент на свою карту"
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {
            0: {
                "category": "financial_scheme",
                "participation": "own",
                "quote": text,
                "confidence": 0.95,
                "grounded": True,
            }
        },
    )
    assert "financial_scheme" in _names(R.analyze_risk([text]))


def test_benign_context_is_policy_driven():
    """Бытовые маркеры берутся из политики, а не из кода слоя."""
    assert RR.benign_context("gambling", "выиграл в лотерею")
    assert RR.benign_context("financial_scheme", "перевёл маме деньги")
    assert not RR.benign_context("financial_scheme", "обналичиваю через дропов")
    assert not RR.benign_context("drugs", "купил закладку")


SHORTLIST_TEXT = "перевожу деньги знакомым за небольшой процент"


def test_dictionary_alone_misses_non_lexical_participation(monkeypatch):
    """Словарь не видит формулировку без терминов — модель до неё не доходит."""
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", False)
    seen: dict = {}

    def fake_llm(texts, indexes=None):
        seen["indexes"] = sorted(indexes or [])
        return {}

    monkeypatch.setattr(R.risk_llm, "classify_many", fake_llm)
    monkeypatch.setattr(
        R.risk_embed,
        "score",
        lambda texts, indexes=None: {"financial_scheme": {0: 0.9}},
    )

    assert R.analyze_risk([SHORTLIST_TEXT]) == []
    # Модель не вызывалась вовсе: сообщение не дошло до неё.
    assert "indexes" not in seen


def test_embedding_shortlist_expands_candidates_without_voting(monkeypatch):
    """Эмбеддинг-шортлист доводит такое сообщение до LLM, но не ставит вердикт.

    Категория появляется только из ответа модели; сам шортлист — источник
    кандидатов, а не доказательство.
    """
    monkeypatch.setattr(settings, "risk_embed_candidates", True)
    monkeypatch.setattr(settings, "risk_embed_release_after_use", False)
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", False)
    monkeypatch.setattr(
        R.risk_embed,
        "score",
        lambda texts, indexes=None: {"financial_scheme": {0: 0.9}},
    )
    seen: dict = {}

    def fake_llm(texts, indexes=None):
        seen["indexes"] = sorted(indexes or [])
        return {
            0: {
                "category": "financial_scheme",
                "participation": "own",
                "quote": SHORTLIST_TEXT,
                "confidence": 0.95,
                "grounded": True,
            }
        }

    monkeypatch.setattr(R.risk_llm, "classify_many", fake_llm)

    result = R.analyze_risk([SHORTLIST_TEXT])

    assert seen["indexes"] == [0]
    assert "financial_scheme" in _names(result)


def test_embedding_shortlist_alone_gives_no_verdict(monkeypatch):
    """Без GLiNER и LLM шортлист не превращается в категорию."""
    monkeypatch.setattr(settings, "risk_embed_candidates", True)
    monkeypatch.setattr(settings, "risk_embed_release_after_use", False)
    monkeypatch.setattr(
        R.risk_embed,
        "score",
        lambda texts, indexes=None: {"financial_scheme": {0: 1.0}},
    )

    assert R.analyze_risk([SHORTLIST_TEXT]) == []


def _llm_verdict(category, quote, participation="own", confidence=0.95):
    return {
        "category": category,
        "participation": participation,
        "quote": quote,
        "confidence": confidence,
        "grounded": True,
    }


def test_llm_checks_segment_not_single_message(monkeypatch):
    """LLM получает эпизод целиком: контекст — часть вердикта, а не шум.

    «вчера купил закладку» и «хватило на неделю» — одно событие. Если модель
    видит только вторую строку, у неё нет ни термина, ни действия.
    """
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", False)
    seen: dict = {}

    def fake_llm(texts, indexes=None):
        seen["texts"] = list(texts)
        seen["indexes"] = sorted(indexes or [])
        return {}

    monkeypatch.setattr(R.risk_llm, "classify_many", fake_llm)

    R.analyze_risk(
        [
            "вчера купил закладку на районе",
            "хватило на неделю",
        ],
        dates=["2026-11-01T21:10:00", "2026-11-01T21:11:00"],
    )

    assert seen["indexes"] == [0]
    assert len(seen["texts"]) == 1
    assert "купил закладку" in seen["texts"][0]
    assert "хватило на неделю" in seen["texts"][0]


def test_segment_verdict_attributed_to_candidate_with_neighbour_quote(monkeypatch):
    """Цитата из соседней реплики принадлежит эпизоду, вердикт — кандидату.

    Кандидат — размытая строка «хватило на неделю» (пришла из
    эмбеддинг-шортлиста), прямой факт — в соседней реплике. При одном
    кандидате в сегменте это одно событие, и цитатой в отчёте становится
    дословный текст автора.
    """
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", False)
    monkeypatch.setattr(settings, "risk_embed_candidates", True)
    monkeypatch.setattr(settings, "risk_embed_release_after_use", False)
    monkeypatch.setattr(
        R.risk_embed,
        "score",
        lambda texts, indexes=None: {"drugs": {0: 0.9}},
    )
    fact = "вчера взял у знакомого пакет, качество норм"
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {0: _llm_verdict("drugs", fact)},
    )

    result = R.analyze_risk(
        ["хватило ровно на неделю", fact],
        dates=["2026-11-01T21:10:00", "2026-11-01T21:11:00"],
    )

    assert [item["category"] for item in result] == ["drugs"]
    assert result[0]["evidence"] == [fact]


def test_segment_verdict_from_warning_neighbour_is_dropped(monkeypatch):
    """Предупреждение рядом не делает кандидата участием.

    Модель, видящая сегмент, может процитировать «не покупайте закладки» —
    это речь о теме. Вердикт не должен переехать на соседнего кандидата.
    """
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", False)
    monkeypatch.setattr(
        R.risk_llm,
        "classify_many",
        lambda texts, indexes=None: {
            0: _llm_verdict("drugs", "не покупайте закладки, это опасно")
        },
    )

    result = R.analyze_risk(
        ["хватило ровно на неделю", "не покупайте закладки, это опасно"],
        dates=["2026-11-01T21:10:00", "2026-11-01T21:11:00"],
    )

    assert result == []


def test_llm_segments_can_be_disabled(monkeypatch):
    """RISK_LLM_SEGMENTS=0 — прежнее поведение: сообщение проверяется само."""
    monkeypatch.setattr(settings, "risk_llm_enabled", True)
    monkeypatch.setattr(settings, "risk_llm_scan_all", False)
    monkeypatch.setattr(settings, "risk_llm_segments_enabled", False)
    seen: dict = {}

    def fake_llm(texts, indexes=None):
        seen["texts"] = list(texts)
        seen["indexes"] = sorted(indexes or [])
        return {}

    monkeypatch.setattr(R.risk_llm, "classify_many", fake_llm)

    R.analyze_risk(
        ["вчера купил закладку на районе", "хватило на неделю"],
        dates=["2026-11-01T21:10:00", "2026-11-01T21:11:00"],
    )

    assert seen["indexes"] == [0]
    # Список текстов остаётся исходным, но модель получает только выбранную
    # реплику — это и есть прежнее поведение «по одному сообщению».
    assert seen["texts"][seen["indexes"][0]] == "вчера купил закладку на районе"
