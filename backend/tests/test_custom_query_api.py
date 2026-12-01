"""Эндпоинты custom-запросов: валидация, тег-шорткат, suggest-tags."""


def _chat(user="u1", texts=("купил машину", "чиню двигатель")):
    return {
        "messages": [
            {"type": "message", "from": "P", "from_id": user, "text": t,
             "date": "2024-01-05T22:10:00"}
            for t in texts
        ]
    }


def test_custom_query_needs_question_or_tag(client):
    r = client.post("/telegram/custom-query",
                    json={"chat": _chat(), "userId": "u1"})
    assert r.status_code == 400


def test_custom_query_empty_user_messages(client):
    r = client.post("/telegram/custom-query",
                    json={"chat": _chat(user="ghost", texts=("hi",)), "userId": "u1",
                          "question": "Есть ли машина?"})
    assert r.status_code == 400


def test_custom_query_tag(monkeypatch, client):
    from app.services import custom_query as cq

    monkeypatch.setattr(
        cq, "ask_tag",
        lambda msgs, tag: {"kind": "noul", "question": "q", "tag": tag,
                           "verdict": True, "probability": 0.78, "confidence": 0.7,
                           "evidence": ["купил машину"], "note": "ok"},
    )
    r = client.post("/telegram/custom-query",
                    json={"chat": _chat(), "userId": "u1", "tag": "машина"})
    assert r.status_code == 200
    body = r.json()
    assert body["result"]["verdict"] is True
    assert body["result"]["tag"] == "машина"
    assert body["result"]["evidence"] == ["купил машину"]


def test_custom_query_question(monkeypatch, client):
    from app.services import custom_query as cq

    monkeypatch.setattr(
        cq, "ask_custom",
        lambda msgs, q, c=None, s=None: {"kind": "choice", "question": q,
                                         "verdict": "linux",
                                         "probabilities": {"linux": 0.71},
                                         "confidence": 0.71, "evidence": [], "note": "ok"},
    )
    r = client.post("/telegram/custom-query",
                    json={"chat": _chat(), "userId": "u1",
                          "question": "Какая ОС?",
                          "criteria": {"linux": "Linux", "windows": "Windows"}})
    assert r.status_code == 200
    assert r.json()["result"]["verdict"] == "linux"


def test_suggest_tags(monkeypatch, client):
    from app.services import custom_query as cq

    monkeypatch.setattr(cq, "suggest_tags",
                        lambda msgs: [{"tag": "Машина", "mentions": 5}])
    r = client.post("/telegram/suggest-tags",
                    json={"chat": _chat(), "userId": "u1"})
    assert r.status_code == 200
    assert r.json() == [{"tag": "Машина", "mentions": 5}]
