import pytest

from app.config import settings
from app.schemas import InterestScore, SpeechPatternScore
from app.services import analysis, restricted_sources


@pytest.fixture(autouse=True)
def clear_analysis_cache():
    analysis._cache.clear()
    analysis._semantic_embeddings_cache.clear()


def _stub_profile_dependencies(monkeypatch):
    monkeypatch.setattr(
        analysis,
        "_emotion_details",
        lambda msgs: (
            {"positive": 50, "neutral": 40, "negative": 10, "confidence": 0.5},
            [],
            [],
        ),
    )
    # Флаг включён явно, чтобы проверить модуль и его влияние на профиль
    # независимо от default autouse-изоляции.
    monkeypatch.setattr(settings, "interests_enabled", True)
    monkeypatch.setattr(
        analysis,
        "_extract_keywords",
        lambda lemmas: [{"keyword": "код", "confidence": 1.0}, {"keyword": "тест", "confidence": 0.7}],
    )
    monkeypatch.setattr(
        analysis,
        "_extract_patterns",
        lambda processed, messages=None: [SpeechPatternScore(pattern="Часто говорит: «код»", confidence=0.8)],
    )
    monkeypatch.setattr(analysis, "_detect_gender_smart", lambda msgs: ("Мужской", 0.8))
    monkeypatch.setattr(
        analysis,
        "_analyze_communication_style_detailed",
        lambda msgs, tonality: ("Спокойный стиль.", 0.7),
    )
    monkeypatch.setattr(analysis, "_detect_age_by_rubert", lambda msgs: ("Молодой (18-25)", 0.6))


def test_profile_cache_key_separates_compute_modes(monkeypatch):
    from app.services import runtime

    monkeypatch.setattr(runtime, "cuda_available", lambda: True)
    monkeypatch.setattr(runtime.settings, "compute_dtype", "float32")
    with runtime.compute_scope("cpu"):
        cpu_key = analysis._profile_cache_key("alex", ["Я писал код"])
    with runtime.compute_scope("cuda"):
        gpu_key = analysis._profile_cache_key("alex", ["Я писал код"])
    assert cpu_key != gpu_key


def test_profile_cache_key_separates_scope_and_source_identity():
    user = analysis._profile_cache_key("same", ["текст"], message_meta=[{"chatIndex": 0, "messageId": 1, "messageIndex": 0, "authorId": "u1"}])
    chat = analysis._profile_cache_key("same", ["текст"], message_meta=[{"chatIndex": 0, "messageId": 1, "messageIndex": 0, "authorId": "u1"}], scope="chat", chat_id="group")
    other_message = analysis._profile_cache_key("same", ["текст"], message_meta=[{"chatIndex": 0, "messageId": 2, "messageIndex": 0, "authorId": "u1"}])
    renamed_author = analysis._profile_cache_key("same", ["текст"], message_meta=[{"chatIndex": 0, "messageId": 1, "messageIndex": 0, "authorId": "u1", "author": "Новое имя"}])
    assert len({user, chat, other_message, renamed_author}) == 4


def test_profile_cache_key_preserves_subscription_boundaries():
    first = analysis._profile_cache_key(
        "alex", ["привет"], subscriptions=["a|b", "c"]
    )
    second = analysis._profile_cache_key(
        "alex", ["привет"], subscriptions=["a", "b|c"]
    )
    assert first != second


def test_chat_profile_skips_personal_stages_but_checks_risk(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(settings, "profile_llm_enabled", False)
    monkeypatch.setattr(settings, "risk_enabled", True)
    for name in (
        "_detect_gender_smart", "_detect_age_by_rubert", "_extract_occupation_smart",
        "_detect_location", "_analyze_profile_llm",
        "_analyze_communication_style_detailed", "_extract_identifiers", "_analyze_links",
        "_estimate_timezone",
    ):
        monkeypatch.setattr(analysis, name, lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError(f"personal stage called: {name}")))
    monkeypatch.setattr(analysis, "_analyze_risk", lambda *args, **kwargs: [{
        "category": "drugs", "name": "Наркотики", "severity": "high",
        "confidence": 0.9, "mentions": 1, "evidence": ["купил закладку"],
        "signals": {"rules": 1.0}, "legalBasis": "УК РБ",
    }])
    messages = ["я сказала", "я сказал", "мне 20 лет", "работаю врачом", "живу в Минске", "купил закладку"]
    meta = [
        {"messageId": index + 1, "messageIndex": index, "chatIndex": 0, "authorId": f"u{index % 2}", "author": f"Автор {index % 2}", "rawDate": f"2026-11-24T10:0{index}:00"}
        for index in range(len(messages))
    ]
    result = analysis.analyze_profile(
        "Группа", messages,
        datetimes=["2026-11-24T10:00:00"] * len(messages),
        dates=["2026-11-24T10:00:00"] * len(messages),
        message_meta=meta,
        use_cache=False,
        source_chat_index=0,
        scope="chat",
        chat_id="group-1",
        activity_event_count=len(messages),
        corpus_stats={"chatId": "group-1", "authorCount": 2, "activityEventCount": len(messages), "disabledPersonalStages": ["demographics", "style"]},
    )
    assert result.meta.scope == "chat"
    assert result.meta.chatId == "group-1"
    assert result.meta.authorCount == 2
    assert result.demographics.gender == "Не применимо к профилю чата"
    assert result.demographics.age == "Не применимо к профилю чата"
    assert result.demographics.occupationSource == "not-applicable"
    assert result.location.method == "not-applicable"
    assert result.nlpAnalysis.communicationStyle == "Не применимо к профилю чата"
    assert [item.category for item in result.riskCategories] == ["drugs"]
    assert result.reportSources["risk.drugs"][0].messageId == 6
    assert result.identifiers.total == 0
    assert result.links.total == 0
    assert result.report.summary.startswith("Чат «Группа»")
    assert result.reportSources["summary"][0].chatIndex == 0


def test_analyze_profile_uses_qa_local_detectors(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(
        analysis,
        "_extract_interests_dynamic",
        lambda msgs: [
            InterestScore(name="Программирование", confidence=0.86),
            InterestScore(name="Тестирование", confidence=0.7),
        ],
    )
    monkeypatch.setattr(
        analysis,
        "_extract_occupation_smart",
        lambda msgs: ("Разработчик", 0.75),
    )

    result = analysis.analyze_profile("alex", ["Я писал код", "Я люблю тесты"])

    assert result.username == "alex"
    assert [k.keyword for k in result.nlpAnalysis.keywords] == ["код", "тест"]
    assert [i.name for i in result.topicsAndInterests] == ["Программирование", "Тестирование"]
    assert [i.confidence for i in result.topicsAndInterests] == [0.86, 0.7]
    assert result.demographics.occupation == "Разработчик"
    assert result.demographics.occupationConfidence == 0.75
    assert result.meta.usedCache is False


def test_risk_disabled_is_not_a_completed_empty_scan(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(settings, "profile_llm_enabled", False)
    monkeypatch.setattr(settings, "risk_enabled", False)

    def forbidden(*args, **kwargs):
        raise AssertionError("risk analysis must not run when disabled")

    monkeypatch.setattr(analysis, "_analyze_risk", forbidden)
    result = analysis.analyze_profile("alex", ["Я писал код"], use_cache=False)

    assert result.meta.riskStatus == "disabled"
    assert "отключена настройками" in result.meta.riskNote
    assert result.riskCategories == []
    assert "не выполнялась" in result.report.summary
    assert any("не выполнялась" in line for line in result.report.details)
    assert "risk.empty" not in result.reportSources
    assert result.reportSources["risk"][0].kind == "policy"


def test_risk_error_is_not_cached_and_next_attempt_can_complete(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(settings, "profile_llm_enabled", False)
    monkeypatch.setattr(settings, "risk_enabled", True)

    def fail(*args, **kwargs):
        raise RuntimeError("secret /private/path from model backend")

    monkeypatch.setattr(analysis, "_analyze_risk", fail)
    failed = analysis.analyze_profile("alex", ["Я писал код"], use_cache=False)
    assert failed.meta.riskStatus == "error"
    assert failed.meta.riskNote == "Проверка категорий риска не завершилась из-за ошибки."
    assert "secret" not in failed.meta.riskNote
    assert failed.riskCategories == []
    assert "не завершилась из-за ошибки" in failed.report.summary
    assert "risk.empty" not in failed.reportSources
    assert analysis.profile_cache_status("alex", ["Я писал код"])["available"] is False

    monkeypatch.setattr(analysis, "_analyze_risk", lambda *args, **kwargs: [])
    recovered = analysis.analyze_profile("alex", ["Я писал код"])
    assert recovered.meta.riskStatus == "completed"
    assert recovered.meta.usedCache is False
    cached = analysis.analyze_profile("alex", ["Я писал код"])
    assert cached.meta.riskStatus == "completed"
    assert cached.meta.usedCache is True


def test_completed_empty_risk_is_reported_as_scan_result(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(settings, "profile_llm_enabled", False)
    monkeypatch.setattr(settings, "risk_enabled", True)
    monkeypatch.setattr(analysis, "_analyze_risk", lambda *args, **kwargs: [])

    result = analysis.analyze_profile("alex", ["Я писал код"], use_cache=False)
    assert result.meta.riskStatus == "completed"
    assert result.meta.riskNote == ""
    assert result.riskCategories == []
    assert "категории риска не выявлены" in result.report.summary
    assert any("явных сигналов не обнаружено" in line for line in result.report.details)
    assert result.reportSources["risk.empty"][0].kind == "conversation"


def test_profile_cache_separates_disabled_and_completed_risk(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(settings, "profile_llm_enabled", False)
    monkeypatch.setattr(settings, "risk_enabled", True)
    monkeypatch.setattr(analysis, "_analyze_risk", lambda *args, **kwargs: [])

    completed = analysis.analyze_profile("alex", ["Я писал код"])
    monkeypatch.setattr(settings, "risk_enabled", False)
    disabled = analysis.analyze_profile("alex", ["Я писал код"])
    assert completed.meta.riskStatus == "completed"
    assert disabled.meta.riskStatus == "disabled"
    assert disabled.meta.usedCache is False

    monkeypatch.setattr(settings, "risk_enabled", True)
    completed_again = analysis.analyze_profile("alex", ["Я писал код"])
    assert completed_again.meta.riskStatus == "completed"
    assert completed_again.meta.usedCache is True


def test_high_recall_discovery_maps_raw_indexes_and_leads_report(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(settings, "profile_llm_enabled", False)
    monkeypatch.setattr(settings, "risk_enabled", True)
    monkeypatch.setattr(settings, "risk_discovery_enabled", True)
    monkeypatch.setattr(settings, "risk_verdict_enabled", False)
    monkeypatch.setattr(
        analysis,
        "_discover_risk",
        lambda *args, **kwargs: {
            "hits": [{
                "category": "fraud",
                "name": "Мошенничество",
                "severity": "high",
                "messageIndex": 1,
                "contextIndexes": [0, 1],
                "quote": "осторожно, мошенники",
                "relevanceScore": 0.82,
                "rrfScore": 0.01,
                "agreement": 3,
                "signals": {"lexical": 1.0, "semantic": 0.2, "gliner": 0.9},
                "methods": ["lexical", "semantic", "gliner"],
                "forwarded": False,
            }],
            "meta": {
                "scannedMessages": 2,
                "scannedSegments": 2,
                "glinerCandidates": 2,
                "totalHits": 3,
                "topKPerCategory": 1,
                "truncated": True,
                "channels": {"lexical": "ready", "semantic": "ready", "gliner": "ready"},
                "elapsedMs": 12,
            },
        },
    )
    monkeypatch.setattr(
        analysis,
        "_analyze_risk",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("legacy verdict disabled")),
    )
    messages = ["привет", "осторожно, мошенники"]
    meta = [
        {"chatIndex": 0, "messageId": 10, "messageIndex": 0, "authorId": "u1"},
        {"chatIndex": 0, "messageId": 11, "messageIndex": 5, "authorId": "u1"},
    ]
    result = analysis.analyze_profile(
        "alex",
        messages,
        dates=["2026-11-24T10:00:00", "2026-11-24T10:01:00"],
        message_meta=meta,
        use_cache=False,
        source_chat_index=0,
    )
    assert result.meta.riskMode == "high-recall"
    assert result.meta.riskStatus == "completed"
    assert result.riskCategories == []
    assert result.riskDiscovery.status == "partial"
    assert result.riskDiscovery.totalHits == 3
    assert result.riskDiscovery.returned == 1
    hit = result.riskDiscovery.hits[0]
    assert hit.messageIndex == 5
    assert hit.messageId == 11
    assert hit.contextIndexes == [0, 5]
    assert result.reportSources["risk.discovery.risk-discovery:fraud:0:11"][0].messageIndex == 5
    assert "risk.empty" not in result.reportSources
    assert "Найдено сообщений-кандидатов: 1" in result.report.summary


def test_chat_discovery_can_include_forwarded_messages_without_changing_profile_corpus(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(settings, "profile_llm_enabled", False)
    monkeypatch.setattr(settings, "risk_enabled", True)
    monkeypatch.setattr(settings, "risk_discovery_enabled", True)
    monkeypatch.setattr(settings, "risk_verdict_enabled", False)
    monkeypatch.setattr(analysis, "_analyze_risk", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        analysis,
        "_discover_risk",
        lambda messages, **kwargs: {
            "hits": [{
                "category": "drugs", "name": "Наркотики", "severity": "high",
                "messageIndex": 1, "contextIndexes": [1], "quote": "пересланный кокаин",
                "relevanceScore": 0.9, "rrfScore": 0.01, "agreement": 3,
                "methods": ["lexical", "semantic", "gliner"], "forwarded": True,
            }],
            "meta": {
                "scannedMessages": 2, "scannedSegments": 2, "glinerCandidates": 2,
                "totalHits": 1, "topKPerCategory": 100, "truncated": False,
                "channels": {"lexical": "ready", "semantic": "ready", "gliner": "ready"},
                "elapsedMs": 5,
            },
        },
    )
    result = analysis.analyze_profile(
        "Группа",
        ["привет"],
        dates=["2026-11-24T10:00:00"],
        message_meta=[{"chatIndex": 0, "messageId": 10, "messageIndex": 0}],
        discovery_messages=["привет", "пересланный кокаин"],
        discovery_dates=["2026-11-24T10:00:00", "2026-11-24T10:01:00"],
        discovery_message_meta=[
            {"chatIndex": 0, "messageId": 10, "messageIndex": 0, "forwarded": False},
            {"chatIndex": 0, "messageId": 11, "messageIndex": 2, "forwarded": True},
        ],
        use_cache=False,
        source_chat_index=0,
        scope="chat",
        chat_id="group-1",
        corpus_stats={"chatId": "group-1", "activityEventCount": 2},
    )
    assert result.meta.processedMessages == 1
    assert result.riskDiscovery.scannedMessages == 2
    hit = result.riskDiscovery.hits[0]
    assert hit.messageIndex == 2
    assert hit.forwarded is True
    ref = result.reportSources["risk.discovery.risk-discovery:drugs:0:11"][0]
    assert ref.messageId == 11
    assert ref.messageIndex == 2


def test_profile_cache_key_includes_discovery_only_corpus():
    base = analysis._profile_cache_key("group", ["привет"], scope="chat")
    with_forward = analysis._profile_cache_key(
        "group",
        ["привет"],
        scope="chat",
        discovery_messages=["привет", "пересланный кокаин"],
        discovery_dates=["2026-11-24T10:00:00", "2026-11-24T10:01:00"],
        discovery_message_meta=[
            {"messageId": 10, "messageIndex": 0, "forwarded": False},
            {"messageId": 11, "messageIndex": 2, "forwarded": True},
        ],
    )
    assert with_forward != base


def test_discovery_error_is_not_cached(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(settings, "profile_llm_enabled", False)
    monkeypatch.setattr(settings, "risk_enabled", True)
    monkeypatch.setattr(settings, "risk_discovery_enabled", True)
    monkeypatch.setattr(settings, "risk_verdict_enabled", False)
    monkeypatch.setattr(
        analysis,
        "_discover_risk",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("secret model path")),
    )
    failed = analysis.analyze_profile("alex", ["Я писал код"], use_cache=False)
    assert failed.meta.riskStatus == "error"
    assert failed.riskDiscovery.status == "error"
    assert "secret" not in failed.riskDiscovery.note
    assert analysis.profile_cache_status("alex", ["Я писал код"])["available"] is False


def test_profile_llm_fixes_occupation_and_fills_age(monkeypatch):
    """LLM правит «Срок обучения 5 лет» и выносит возраст по цитате."""
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(settings, "profile_llm_enabled", True)
    monkeypatch.setattr(settings, "profile_llm_free_models", False)
    monkeypatch.setattr(settings, "profile_llm_release_after_use", False)
    monkeypatch.setattr(
        analysis, "_extract_occupation_smart", lambda msgs: ("Срок обучения 5 лет", 0.66)
    )
    monkeypatch.setattr(
        analysis,
        "_analyze_profile_llm",
        lambda *args, **kwargs: {
            "age": {"years": 34, "confidence": 0.9, "quote": "мне 34 года"},
            "locations": [
                {"name": "Минск", "confidence": 0.9, "quote": "живу в Минске"},
                {"name": "Гомель", "confidence": 0.7, "quote": "родом из Гомеля"},
                {"name": "Ленина", "confidence": 0.99, "quote": "Живу на ул. Ленина, д. 5, кв. 12"},
                {"name": "Москва", "confidence": 0.99, "quote": "Живу на ул. Ленина, д. 5, кв. 12"},
            ],
            "occupation": {"title": "врач", "confidence": 0.9, "quote": "работаю врачом"},
            "genderConsistency": None,
            "genderChecked": True,
        },
    )

    result = analysis.analyze_profile(
        "alex", ["мне 34 года", "живу в Минске", "родом из Гомеля", "работаю врачом", "Живу на ул. Ленина, д. 5, кв. 12"]
    )

    assert result.demographics.occupation == "врач"
    assert result.demographics.occupationSource == "llm"
    assert result.demographics.occupationEvidence == ["работаю врачом"]
    assert result.demographics.ageDebug.source == "llm"
    assert result.demographics.ageDebug.llmYears == 34
    names = [item.name for item in result.location.locations]
    assert names[:2] == ["Минск", "Гомель"]
    assert "Ленина" not in names
    assert "Москва" not in names
    assert result.location.value == "Минск"
    assert result.demographics.genderConsistency is not None


def test_analyze_profile_clamps_detector_confidence(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(
        analysis,
        "_extract_interests_dynamic",
        lambda msgs: [InterestScore(name="Программирование", confidence=0.9)],
    )
    monkeypatch.setattr(
        analysis,
        "_extract_occupation_smart",
        lambda msgs: ("QA-инженер", 1.36),
    )

    result = analysis.analyze_profile("alex", ["Я писал код", "Я люблю тесты"])

    assert result.demographics.occupation == "QA-инженер"
    assert result.demographics.occupationConfidence == 1.0


def test_timezone_follows_detected_location(monkeypatch):
    """Пояс выводится по месту, а не спрашивается у человека."""
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(settings, "profile_llm_enabled", False)
    monkeypatch.setattr(
        analysis,
        "_detect_location",
        lambda msgs, language=None: {
            "value": "Минск",
            "confidence": 0.95,
            "evidence": ["живу в Минске"],
            "method": "self-mention",
            "locations": [
                {
                    "name": "Минск",
                    "confidence": 0.95,
                    "evidence": ["живу в Минске"],
                    "method": "self-mention",
                }
            ],
        },
    )

    result = analysis.analyze_profile("alex", ["живу в Минске уже три года"])

    assert result.location.value == "Минск"
    assert result.location.timezoneZone == "Europe/Minsk"
    assert result.location.timezoneOffsetHours == 3


def test_age_debug_exposes_events(monkeypatch):
    """В разборе возраста видно, по каким событиям он посчитан."""
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    monkeypatch.setattr(
        analysis,
        "_detect_age_by_rubert",
        lambda msgs: ("Начало карьеры (25-34)", 0.85),
    )

    result = analysis.analyze_profile(
        "alex", ["в 2015 закончил школу"], dates=["2026-09-01"]
    )

    debug = result.demographics.ageDebug
    assert debug.source == "events"
    assert debug.eventsMedian == 28
    assert debug.eventsLow >= 27
    assert debug.eventsHigh <= 30
    assert debug.eventsSignals
    assert "2015" in debug.eventsSignals[0]["quote"]


def test_links_block_is_in_profile(monkeypatch, tmp_path):
    """Ссылки входят в ответ профиля: тип, тема, группировка по ресурсу."""
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(settings, "interests_enabled", False)
    # Копия списка у разработчика может лежать локально: тест не должен
    # зависеть от его машины.
    monkeypatch.setenv("RESTRICTED_SOURCES_PATH", str(tmp_path / "absent.json"))
    restricted_sources.reset_cache()

    result = analysis.analyze_profile(
        "alex",
        ["смотри https://youtube.com/watch?v=abc", "и ещё ozon.ru/product/1"],
    )

    assert result.links.total == 2
    assert result.links.resourcesTotal == 2
    kinds = {item.host: item.kind for item in result.links.resources}
    assert kinds["youtube.com"] == "video"
    assert kinds["ozon.ru"] == "marketplace"
    assert result.links.checked is False
    assert result.links.listEntries == 0
    assert result.links.note == ""


def test_analyze_profile_uses_cache(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(
        analysis,
        "_extract_interests_dynamic",
        lambda msgs: [InterestScore(name="Программирование", confidence=0.9)],
    )
    monkeypatch.setattr(analysis, "_extract_occupation_smart", lambda msgs: ("Разработчик", 0.75))

    first = analysis.analyze_profile("alex", ["Я писал код"])
    second = analysis.analyze_profile("alex", ["Я писал код"])

    assert first.meta.usedCache is False
    assert second.meta.usedCache is True


def test_cache_hit_rebuilds_report_with_current_clean_renderer(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(
        analysis,
        "_extract_interests_dynamic",
        lambda msgs: [InterestScore(name="Программирование", confidence=0.9)],
    )
    monkeypatch.setattr(analysis, "_extract_occupation_smart", lambda msgs: ("Разработчик", 0.75))

    first = analysis.analyze_profile("alex", ["Я писал код"])
    key = analysis._profile_cache_key("alex", ["Я писал код"])
    cached = analysis._cache_get(key)
    assert cached is not None
    cached.report.summary += " LEGACY_QUOTE_SENTINEL"
    cached.report.details.append("LEGACY_DISCLAIMER_SENTINEL")
    cached.report.disclaimer = "LEGACY_DISCLAIMER_SENTINEL"

    second = analysis.analyze_profile("alex", ["Я писал код"])

    assert first.meta.usedCache is False
    assert second.meta.usedCache is True
    assert second.report.disclaimer == ""
    assert "LEGACY_QUOTE_SENTINEL" not in second.report.summary
    assert "LEGACY_DISCLAIMER_SENTINEL" not in " ".join(second.report.details)


def test_profile_cache_status_reports_saved_profile(monkeypatch):
    """UI узнаёт до расчёта, что профиль уже есть, и показывает время."""
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(
        analysis,
        "_extract_interests_dynamic",
        lambda msgs: [InterestScore(name="Программирование", confidence=0.9)],
    )
    monkeypatch.setattr(analysis, "_extract_occupation_smart", lambda msgs: ("Разработчик", 0.75))

    before = analysis.profile_cache_status("alex", ["Я писал код"])
    analysis.analyze_profile("alex", ["Я писал код"])
    after = analysis.profile_cache_status("alex", ["Я писал код"])

    assert before["available"] is False
    assert after["available"] is True
    assert after["createdAt"]
    assert after["ageSeconds"] >= 0


def test_force_recompute_bypasses_cache(monkeypatch):
    """use_cache=False считает заново и перезаписывает сохранённый профиль."""
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(
        analysis,
        "_extract_interests_dynamic",
        lambda msgs: [InterestScore(name="Программирование", confidence=0.9)],
    )
    monkeypatch.setattr(analysis, "_extract_occupation_smart", lambda msgs: ("Разработчик", 0.75))

    first = analysis.analyze_profile("alex", ["Я писал код"])
    forced = analysis.analyze_profile("alex", ["Я писал код"], use_cache=False)
    cached = analysis.analyze_profile("alex", ["Я писал код"])

    assert first.meta.usedCache is False
    assert forced.meta.usedCache is False
    assert cached.meta.usedCache is True


def test_cache_status_ignores_other_participant(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(
        analysis,
        "_extract_interests_dynamic",
        lambda msgs: [InterestScore(name="Программирование", confidence=0.9)],
    )
    monkeypatch.setattr(analysis, "_extract_occupation_smart", lambda msgs: ("Разработчик", 0.75))

    analysis.analyze_profile("alex", ["Я писал код"])

    assert analysis.profile_cache_status("alex", ["Я писал код"])["available"] is True
    assert analysis.profile_cache_status("maria", ["Я писала код"])["available"] is False


def test_model_loader_returns_none_when_laya_unavailable(monkeypatch):
    from app.services import laya_decide

    monkeypatch.setattr(laya_decide, "_LAYA_AGENT", None)
    monkeypatch.setattr(laya_decide, "_LAYA_FAILED", True)
    monkeypatch.setattr(laya_decide, "_LAYA_MODEL_KEY", laya_decide._model_key())
    analysis._MODELS["laya"] = None

    assert analysis.get_model("laya") is None


def test_age_comes_from_birthday_in_profile(monkeypatch):
    """Дата рождения из профиля сильнее текстовых маркеров.

    Маркеры в тесте дают «Молодой (18-25)», профиль — 1990 год. Вердикт
    обязан прийти из профиля, а ageDebug — сказать, что источник birthday,
    иначе два одинаковых вывода выглядят одинаково надёжными.
    """
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(analysis, "_extract_interests_dynamic", lambda msgs: [])
    history = {"available": True, "fields": {"birthday": "5.3.1990"}}

    result = analysis.analyze_profile(
        "alex",
        ["Я писал код"],
        datetimes=["2024-01-05T10:00:00"],
        dates=["2024-01-05"],
        profile_history=history,
    )

    assert result.demographics.age == "Начало карьеры (25-34)"
    assert result.demographics.ageConfidence == 0.98
    assert result.demographics.ageDebug.source == "birthday"
    assert result.demographics.ageDebug.ageYears == 33


def test_age_falls_back_to_markers_without_birthday(monkeypatch):
    _stub_profile_dependencies(monkeypatch)
    monkeypatch.setattr(analysis, "_extract_interests_dynamic", lambda msgs: [])

    result = analysis.analyze_profile("alex", ["Я писал код"], dates=["2024-01-05"])

    assert result.demographics.age == "Молодой (18-25)"
    assert result.demographics.ageDebug.source == "markers"
