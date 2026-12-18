def test_analyze_endpoint_validation(client):
    response = client.post("/analyze", json={"username": "alex", "messages": []})
    assert response.status_code == 400
    assert "Список сообщений пуст" in response.text


def test_semantic_search_endpoint_validation(client):
    response = client.post("/semantic-search", json={"query": "", "messages": ["test"]})
    assert response.status_code == 422


def test_cache_status_endpoint_reports_no_saved_profile(client):
    chat = {
        "messages": [
            {
                "id": 1,
                "type": "message",
                "from": "Alex",
                "from_id": "user1",
                "date": "2026-10-20T10:00:00",
                "text": "привет, как дела",
            }
        ]
    }
    response = client.post(
        "/telegram/cache-status",
        json={"chat": chat, "userId": "user1", "username": "Alex"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False
    assert body["messageCount"] == 1
    assert body["username"] == "Alex"


def test_cache_status_endpoint_requires_messages(client):
    response = client.post(
        "/telegram/cache-status",
        json={"chat": {"messages": []}, "userId": "user1", "username": "Alex"},
    )
    assert response.status_code == 400



def test_request_utc_offset_reaches_analysis(monkeypatch):
    """Часовой пояс из тела запроса доходит до анализа (п.3 ТЗ).

    Без этой проверки поле можно случайно потерять в цепочке
    request → _profile_for_request → _telegram_profile → analyze_profile,
    и профиль молча покажет «тихие часы» вместо окна в нужном поясе.
    """
    from app.api import routes
    from app.schemas import TelegramAnalyzeRequest

    captured = {}

    def fake_analyze(*args, **kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(routes, "analyze_profile", fake_analyze)
    data = TelegramAnalyzeRequest(
        chat={"messages": [
            {
                "id": 1,
                "type": "message",
                "from": "Alex",
                "from_id": "user1",
                "date": "2026-10-20T10:00:00",
                "text": "привет",
            }
        ]},
        userId="user1",
        username="Alex",
        utcOffset=3,
    )

    routes._profile_for_request(data)

    assert captured["utc_offset"] == 3


def test_request_rejects_impossible_utc_offset(client):
    from app.schemas import TelegramAnalyzeRequest

    try:
        TelegramAnalyzeRequest(
            chat={"messages": []}, userId="u", utcOffset=99
        )
    except Exception as error:  # pydantic ValidationError
        assert "utcOffset" in str(error)
    else:  # pragma: no cover - поле обязано ограничивать диапазон
        raise AssertionError("utcOffset=99 должен быть отклонён")


def test_cache_status_exposes_requested_compute_mode(client, monkeypatch):
    from app.api import routes
    from app.services import runtime

    monkeypatch.setattr(runtime, "cuda_available", lambda: True)
    captured = {}

    def fake_status(*args, **kwargs):
        captured["mode"] = runtime.mode()
        return {"available": False, "createdAt": None, "ageSeconds": None}

    monkeypatch.setattr(routes, "profile_cache_status", fake_status)
    chat = {"messages": [{"id": 1, "type": "message", "from": "Alex", "from_id": "u", "text": "привет"}]}
    response = client.post(
        "/telegram/cache-status",
        json={"chat": chat, "userId": "u", "computeMode": "cpu"},
    )
    assert response.status_code == 200
    assert captured["mode"] == "cpu"
    assert response.json()["computeRequested"] == "cpu"
    assert response.json()["computeMode"] == "cpu"
    assert response.json()["computeFingerprint"]


def test_analyze_request_passes_compute_scope_to_worker(client, monkeypatch):
    from app.api import routes
    from app.schemas import AnalysisMeta, Demographics, NlpAnalysis, ProfileAnalysisResponse, Tonality
    from app.services import runtime

    captured = {}

    def fake_profile(data, on_stage=None):
        captured["mode"] = runtime.mode()
        return ProfileAnalysisResponse(
            username="Alex",
            demographics=Demographics(age="Не определено", gender="Не определен", occupation="Не определена"),
            topicsAndInterests=[],
            nlpAnalysis=NlpAnalysis(
                tonality=Tonality(positive=0, neutral=100, negative=0), emotions=[], communicationStyle="", speechPatterns=[], keywords=[]
            ),
            meta=AnalysisMeta(
                usedCache=False, processedMessages=1, messagesUsedForPatterns=1,
                messagesUsedForInterests=0, sentimentSampleSize=1,
            ),
        )

    async def passthrough(profile):
        return profile

    monkeypatch.setattr(routes, "_profile_for_request", fake_profile)
    monkeypatch.setattr(routes, "_with_llm_summary", passthrough)
    chat = {"messages": [{"id": 1, "type": "message", "from": "Alex", "from_id": "u", "text": "привет"}]}
    response = client.post(
        "/telegram/analyze",
        json={"chat": chat, "userId": "u", "computeMode": "cpu", "useCache": False},
    )
    assert response.status_code == 200
    assert captured["mode"] == "cpu"


def test_chat_scope_selects_all_authors_and_excludes_forwarded_text():
    from app.api import routes

    raw = {"chats": {"list": [{
        "id": "group", "name": "Группа", "type": "supergroup",
        "messages": [
            {"id": 1, "type": "message", "from": "A", "from_id": "u1", "date": "2026-11-24T10:00:00", "text": "первая реплика"},
            {"id": 2, "type": "service", "action": "pin_message", "date": "2026-11-24T10:01:00"},
            {"id": 3, "type": "message", "from": "B", "from_id": "u2", "date": "2026-11-24T10:02:00", "text": "новость", "forwarded_from": "C"},
            {"id": 4, "type": "message", "from": "B", "from_id": "u2", "date": "2026-11-24T10:03:00", "photo": "photos/a.jpg"},
            {"id": 5, "type": "message", "from": "B", "from_id": "u2", "date": "2026-11-24T10:04:00", "text": "вторая реплика"},
            {"id": 6, "type": "message", "from": "C", "from_id": "u3", "date": "2026-11-24T10:05:00", "text": "пересланная реплика", "forwarded_from": "D"},
            {"id": 7, "type": "message", "date": "2026-11-24T10:06:00", "photo": "photos/unknown.jpg"},
        ],
    }]}}
    name, items, msgs, datetimes, dates, message_meta, stats = routes._telegram_items(raw, None, None, 0, "chat")
    assert name == "Группа"
    assert msgs == ["первая реплика", "вторая реплика"]
    assert {item["authorId"] for item in message_meta} == {"u1", "u2"}
    assert len(datetimes) == 6
    assert stats["sourceMessageCount"] == 6
    assert stats["activityEventCount"] == 6
    assert stats["skippedService"] == 1
    assert stats["skippedForwarded"] == 2
    assert stats["mediaOnlyCount"] == 2
    # Автор только пересланного текста и неизвестный автор медиа без подписи
    # попадают в активность, хотя в текстовый корпус не входят.
    assert stats["authorCount"] == 3
    assert stats["unknownAuthorCount"] == 1
    assert "risk" not in stats["disabledPersonalStages"]


def test_chat_scope_validation_and_query_guard(client):
    response = client.post("/telegram/cache-status", json={"chat": {"messages": []}, "scope": "chat", "userId": "u"})
    assert response.status_code == 422
    response = client.post("/telegram/cache-status", json={"chat": {"messages": []}, "scope": "user"})
    assert response.status_code == 422
    response = client.post("/telegram/query", json={
        "chat": {"messages": [{"id": 1, "type": "message", "from": "A", "from_id": "u1", "text": "привет"}]},
        "scope": "chat", "query": "чем занимается чат?",
    })
    assert response.status_code == 400
    assert "только для участника" in response.text


def test_chat_scope_reaches_analysis(monkeypatch):
    from app.api import routes
    from app.schemas import TelegramAnalyzeRequest

    captured = {}
    monkeypatch.setattr(routes, "analyze_profile", lambda *args, **kwargs: captured.update(kwargs))
    data = TelegramAnalyzeRequest(
        chat={"messages": [
            {"id": 1, "type": "message", "from": "A", "from_id": "u1", "text": "привет"},
            {"id": 2, "type": "message", "from": "B", "from_id": "u2", "text": "пока"},
        ]},
        scope="chat",
    )
    routes._profile_for_request(data)
    assert captured["scope"] == "chat"
    assert captured["chat_id"] == "0"
    assert captured["corpus_stats"]["authorCount"] == 2
    assert captured["profile_history"]["available"] is False


def test_request_rejects_unknown_compute_mode(client):
    response = client.post(
        "/telegram/cache-status",
        json={"chat": {"messages": []}, "userId": "u", "computeMode": "tpu"},
    )
    assert response.status_code == 422

def test_chat_scope_without_from_id_or_username_still_builds_group_corpus():
    from app.api import routes

    raw = {"messages": [
        {"id": 1, "type": "message", "from": "Иван", "text": "первая реплика"},
        {"id": 2, "type": "message", "from": "Мария", "text": "вторая реплика"},
        {"id": 3, "type": "message", "from": "Иван", "text": "третья реплика"},
        {"id": 4, "type": "service", "action": "pin_message"},
    ]}
    name, items, msgs, datetimes, dates, message_meta, stats = routes._telegram_items(
        raw, None, None, None, "chat"
    )
    assert msgs == ["первая реплика", "вторая реплика", "третья реплика"]
    assert {item["authorId"] for item in message_meta} == {"name:иван", "name:мария"}
    assert stats["authorCount"] == 2
    assert stats["unknownAuthorCount"] == 0
