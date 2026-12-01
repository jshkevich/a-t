import pytest

from app.services.sources import SOURCE_SCHEMA_VERSION, SourceRegistry, build_report_sources


def _meta():
    return [
        {"chatIndex": 0, "messageId": 10, "messageIndex": 0, "authorId": "u1", "author": "Иван", "rawDate": "2026-11-24T10:00:00+03:00"},
        {"chatIndex": 0, "messageId": 11, "messageIndex": 2, "authorId": "u2", "author": "Пётр", "rawDate": "2026-11-24T10:02:00+03:00"},
    ]


def test_source_registry_resolves_quotes_and_duplicates_without_guessing():
    registry = SourceRegistry(["работаю врачом", "работаю врачом"], _meta(), [], [], {}, 0)
    refs = registry.resolve(["работаю врачом"])
    assert [item["messageId"] for item in refs] == [10, 11]
    assert refs[0]["messageIndex"] == 0
    assert refs[1]["messageIndex"] == 2
    assert refs[0]["date"].endswith("+03:00")
    assert refs[0]["quote"] == "работаю врачом"
    assert SOURCE_SCHEMA_VERSION == "a-t/report-sources/v7"


def test_source_registry_returns_every_duplicate_without_silent_cap():
    registry = SourceRegistry(["одна и та же цитата"] * 15, [
        {"chatIndex": 0, "messageId": index, "messageIndex": index, "authorId": "u1", "author": "Иван"}
        for index in range(15)
    ], [], [], {}, 0)
    refs = registry.resolve(["одна и та же цитата"])
    assert len(refs) == 15
    assert [item["messageId"] for item in refs] == list(range(15))


def test_subscription_evidence_is_not_attributed_to_an_unrelated_message():
    registry = SourceRegistry(["смотрим канал про рыбалку"], [
        {"chatIndex": 0, "messageId": 1, "messageIndex": 0, "authorId": "u1", "author": "Иван"}
    ], [], ["Рыбалка"], {}, 0)
    refs = registry.resolve(["Рыбалка"], prefer_subscriptions=True)
    assert refs[0]["kind"] == "subscription"
    assert refs[0]["field"] == "subscriptions"


def test_chat_activity_source_counts_only_events_used_by_charts():
    profile = {
        "meta": {"scope": "chat", "activityEventCount": 2},
        "activity": {"totalWithDates": 1},
        "nlpAnalysis": {},
        "demographics": {"occupationEvidence": ["первая"], "genderDebug": {}, "ageDebug": {}, "genderConsistency": {"quote": "вторая"}},
        "location": {"evidence": ["первая"], "locations": [{"name": "Минск", "evidence": ["вторая"]}]},
        "topicsAndInterests": [{"name": "тесты", "evidence": ["первая"]}],
        "riskCategories": [],
    }
    sources = build_report_sources(
        profile, ["первая", "вторая"],
        [{"chatIndex": 0, "messageId": 1, "messageIndex": 0}, {"chatIndex": 0, "messageId": 2, "messageIndex": 1}],
        ["2026-11-24", ""], [], {}, 0,
        activity_datetimes=["2026-11-24T10:00:00", ""],
        activity_event_count=2,
    )
    assert sources["activity"][0]["count"] == 1
    assert sources["activity"][0]["filter"]["validDate"] is True
    personal_keys = {
        "demographics.gender", "demographics.age", "demographics.occupation",
        "demographics.genderConsistency", "demographics.locations",
    }
    assert personal_keys.isdisjoint(sources)
    assert not any(key == "location" or key.startswith("location.") for key in sources)
    for shared_key in (
        "summary", "meta", "demographics.context", "activity",
        "communication.sentiment", "interests", "interests.0", "risk",
    ):
        assert shared_key in sources
    assert sources["interests.0"][0]["messageId"] == 1
    assert sources["risk"][0]["kind"] == "conversation"
    assert sources["risk.empty"][0]["kind"] == "conversation"
    assert "identifiers" not in sources
    assert "profileHistory" not in sources
    assert "report.llm" not in sources


@pytest.mark.parametrize("scope", ["user", "chat"])
def test_completed_empty_risk_keeps_scan_aggregate_source(scope):
    profile = {
        "meta": {"scope": scope, "riskStatus": "completed"},
        "nlpAnalysis": {},
        "demographics": {},
        "location": {},
        "riskCategories": [],
    }
    sources = build_report_sources(profile, ["привет"], _meta()[:1], [], [], {}, 0)
    assert sources["risk"][0]["kind"] == "conversation"
    assert sources["risk.empty"] == sources["risk"]
    assert "risk.notPerformed" not in sources


@pytest.mark.parametrize("scope", ["user", "chat"])
@pytest.mark.parametrize("status", ["disabled", "error"])
def test_uncompleted_risk_has_policy_source_not_empty_scan(scope, status):
    profile = {
        "meta": {"scope": scope, "riskStatus": status, "riskNote": "краткая причина"},
        "nlpAnalysis": {},
        "demographics": {},
        "location": {},
        "riskCategories": [],
    }
    sources = build_report_sources(profile, ["привет"], _meta()[:1], [], [], {}, 0)
    assert "risk.empty" not in sources
    assert sources["risk"][0]["kind"] == "policy"
    assert sources["risk"][0]["field"] == "risk.status"
    assert sources["risk.notPerformed"] == sources["risk"]
    assert sources["risk.status"] == sources["risk"]
    assert any(source["kind"] == "policy" for source in sources["summary"])
    if scope == "chat":
        assert "demographics.gender" not in sources
        assert "location.timezone" not in sources


def test_report_sources_cover_exact_facts_and_aggregates():
    profile = {
        "username": "Иван",
        "meta": {"processedMessages": 2, "sentimentSampleSize": 2},
        "demographics": {"occupationEvidence": ["работаю врачом"], "genderDebug": {}, "ageDebug": {}, "genderConsistency": {}},
        "location": {"evidence": [], "locations": []},
        "topicsAndInterests": [{"name": "медицина", "evidence": ["работаю врачом"]}],
        "nlpAnalysis": {
            "sentiment": {"negativeExamples": [], "profanity": {"examples": []}, "aggression": {"examples": []}},
            "speechPatterns": [{"pattern": "Часто задаёт вопросы", "confidence": 0.5}],
            "keywords": [{"keyword": "врач", "confidence": 1.0}],
        },
        "activity": {},
        "riskCategories": [{"category": "fraud", "name": "Мошенничество", "evidence": ["работаю врачом"], "legalBasis": "УК РБ"}],
        "identifiers": {},
        "links": {},
    }
    sources = build_report_sources(profile, ["работаю врачом", "вопрос?"], _meta(), ["2026-11-24", "2026-11-24"], [], {"available": True}, 0)
    assert sources["demographics.occupation"][0]["messageId"] == 10
    assert sources["interests.0"][0]["messageId"] == 10
    assert sources["risk.fraud"][0]["messageId"] == 10
    assert any(item["kind"] == "policy" for item in sources["risk.fraud"])
    assert sources["risk.confirmed"] == sources["risk.fraud"]
    assert sources["communication.pattern.0"][0]["messageId"] == 11
    assert sources["activity"][0]["kind"] == "conversation"
    assert sources["activity"][0]["count"] == 2
    assert sources["summary"][0]["chatIndex"] == 0
    assert sources["profileHistory"][0]["kind"] == "profile"
    assert sources["profileHistory"][0]["field"] == "profileHistory"
    assert sources["report.llm"] == sources["summary"]


def test_clean_links_have_no_restricted_source_but_keep_message_quote():
    message = "https://example.org/ok"
    profile = {
        "meta": {"processedMessages": 1, "sentimentSampleSize": 1},
        "demographics": {},
        "location": {},
        "nlpAnalysis": {},
        "riskCategories": [],
        "identifiers": {},
        "links": {
            "total": 1,
            "checked": True,
            "listEntries": 617,
            "restrictedCount": 0,
            "resources": [{"name": "example.org", "host": "example.org", "quotes": [message]}],
        },
    }
    sources = build_report_sources(profile, [message], _meta()[:1], [], [], {}, 0)
    assert "links.restricted" not in sources
    resource_source = sources["links.resource.0"][0]
    assert resource_source["kind"] == "message"
    assert resource_source["messageId"] == 10
    assert resource_source["quote"] == message


def test_restricted_links_keep_positive_source_and_record_quote():
    message = "https://bad.example/x"
    profile = {
        "meta": {"processedMessages": 1, "sentimentSampleSize": 1},
        "demographics": {},
        "location": {},
        "nlpAnalysis": {},
        "riskCategories": [],
        "identifiers": {},
        "links": {
            "total": 1,
            "checked": True,
            "listEntries": 617,
            "restrictedCount": 1,
            "resources": [{
                "name": "bad.example", "host": "bad.example", "quotes": [message],
                "restricted": True, "restrictedRecord": "запись списка",
            }],
        },
    }
    sources = build_report_sources(profile, [message], _meta()[:1], [], [], {}, 0)
    assert any(source["kind"] == "restricted-list" for source in sources["links.restricted"])
    resource_sources = sources["links.resource.0"]
    assert resource_sources[0]["kind"] == "message"
    assert resource_sources[0]["messageId"] == 10
    assert resource_sources[0]["quote"] == message
    restricted_record = next(source for source in resource_sources if source["kind"] == "restricted-list")
    assert restricted_record["quote"] == "запись списка"


def test_missing_telegram_identity_is_marked_unavailable_not_invented():
    registry = SourceRegistry(["привет"], [], [], [], {}, None)
    source = registry.aggregate()
    assert source["kind"] == "conversation"
    assert source.get("chatIndex") is None
    assert source["filter"]["sourceScope"] == "unavailable"


def test_discovery_sources_resolve_raw_export_indexes_and_do_not_claim_empty_scan():
    profile = {
        "meta": {
            "scope": "user",
            "riskStatus": "completed",
            "riskMode": "high-recall",
            "processedMessages": 2,
            "sentimentSampleSize": 2,
        },
        "nlpAnalysis": {},
        "demographics": {},
        "location": {},
        "riskCategories": [],
        "riskDiscovery": {
            "status": "completed",
            "mode": "high-recall",
            "scannedMessages": 2,
            "scannedSegments": 2,
            "returned": 1,
            "hits": [{
                "id": "risk-discovery:fraud:0:11",
                "category": "fraud",
                "name": "Мошенничество",
                "messageIndex": 2,
                "messageId": 11,
                "quote": "осторожно, мошенники",
            }],
        },
    }
    sources = build_report_sources(
        profile,
        ["привет", "осторожно, мошенники"],
        [
            {"chatIndex": 0, "messageId": 10, "messageIndex": 0},
            {"chatIndex": 0, "messageId": 11, "messageIndex": 2},
        ],
        [],
        [],
        {},
        0,
    )
    ref = sources["risk.discovery.risk-discovery:fraud:0:11"][0]
    assert ref["kind"] == "message"
    assert ref["messageId"] == 11
    assert ref["messageIndex"] == 2
    assert ref["quote"] == "осторожно, мошенники"
    assert sources["risk.discovery"][0]["filter"]["method"] == "risk-discovery-v1"
    assert sources["risk.discovery.category.fraud"] == sources["risk.discovery.risk-discovery:fraud:0:11"]
    assert len(sources["risk.discovery"]) == 2
    assert sources["risk.discovery"][1]["messageId"] == 11
    assert sources["risk.unconfirmed"] == sources["risk.discovery.risk-discovery:fraud:0:11"]
    assert "risk.empty" not in sources
    assert any(source.get("filter", {}).get("method") == "risk-discovery-v1" for source in sources["summary"])


def test_discovery_sources_group_categories_and_confirmed_evidence():
    profile = {
        "meta": {
            "scope": "user",
            "riskStatus": "completed",
            "riskMode": "high-recall",
            "processedMessages": 4,
            "sentimentSampleSize": 4,
        },
        "nlpAnalysis": {},
        "demographics": {},
        "location": {},
        "riskCategories": [
            {"category": "fraud", "name": "Мошенничество", "evidence": ["осторожно, мошенники"], "legalBasis": "УК РБ"},
            {"category": "drugs", "name": "Наркотики", "evidence": ["новость о кокаине"], "legalBasis": "УК РБ"},
        ],
        "riskDiscovery": {
            "status": "completed",
            "mode": "high-recall",
            "scannedMessages": 4,
            "scannedSegments": 4,
            "returned": 3,
            "hits": [
                {"id": "fraud-11", "category": "fraud", "name": "Мошенничество", "messageIndex": 2, "messageId": 11, "quote": "осторожно, мошенники"},
                {"id": "fraud-12", "category": "fraud", "name": "Мошенничество", "messageIndex": 5, "messageId": 12, "quote": "меня обманули"},
                {"id": "drugs-13", "category": "drugs", "name": "Наркотики", "messageIndex": 9, "messageId": 13, "quote": "новость о кокаине"},
            ],
        },
    }
    sources = build_report_sources(
        profile,
        ["привет", "осторожно, мошенники", "меня обманули", "новость о кокаине"],
        [
            {"chatIndex": 0, "messageId": 10, "messageIndex": 0},
            {"chatIndex": 0, "messageId": 11, "messageIndex": 2},
            {"chatIndex": 0, "messageId": 12, "messageIndex": 5},
            {"chatIndex": 0, "messageId": 13, "messageIndex": 9},
        ],
        [],
        [],
        {},
        0,
    )

    assert [item["messageId"] for item in sources["risk.discovery.category.fraud"]] == [11, 12]
    assert [item["messageId"] for item in sources["risk.discovery.category.drugs"]] == [13]
    assert [item.get("messageId") for item in sources["risk.discovery"]] == [None, 11, 12, 13]
    assert [item["messageId"] for item in sources["risk.confirmed"] if item["kind"] == "message"] == [11, 13]
    assert sum(item["kind"] == "policy" for item in sources["risk.confirmed"]) == 1
    assert 12 not in [item.get("messageId") for item in sources["summary"]]
