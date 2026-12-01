"""Единый поиск: разбор запроса, BM25, слияние и медиа."""

from app.services.unified_search import (
    bm25_scores,
    parse_query,
    rrf,
    search_chat,
    semantic_scores,
)


def _chat() -> dict:
    return {
        "messages": [
            {
                "id": 1,
                "type": "message",
                "from": "Иван",
                "date": "2026-01-05T10:00:00",
                "text": "купил новую машину, очень доволен",
            },
            {
                "id": 2,
                "type": "message",
                "from": "Пётр",
                "date": "2026-01-06T10:00:00",
                "text": "а я вчера смотрел длинный сериал про машины и гонки",
            },
            {
                "id": 3,
                "type": "message",
                "from": "Иван",
                "date": "2026-02-01T10:00:00",
                "text": "",
                "photo": "photos/photo_1.jpg",
            },
            {
                "id": 4,
                "type": "message",
                "from": "Иван",
                "date": "2026-02-02T10:00:00",
                "text": "вот кот на фото, зовут Барсик",
                "photo": "photos/photo_2.jpg",
            },
            {
                "id": 5,
                "type": "message",
                "from": "Пётр",
                "date": "2026-02-03T10:00:00",
                "text": "",
                "media_type": "video_file",
                "file": "video_files/video_1.mp4",
            },
        ]
    }


def _fake_encoder(texts, query):
    """Детерминированная «смысловая» близость без модели."""
    return [1.0 if "машин" in text.lower() else 0.1 for text in texts]


def test_parse_query_extracts_filters_and_phrase():
    parsed = parse_query('машина from:Иван type:фото after:2026-01-01 "купил новую"')
    assert parsed["author"] == "иван"
    assert "photo" in parsed["types"]
    assert parsed["after"] == "2026-01-01"
    assert parsed["exact"] is True
    assert parsed["text"] == "машина купил новую"


def test_parse_query_keeps_unknown_tokens():
    parsed = parse_query("from: работа type:video")
    # `from:` без значения — не фильтр, остаётся в тексте? Нет: значение
    # склеивается со следующим токеном, поэтому проверяем только тип.
    assert "video" in parsed["types"]
    assert "работа" in parsed["text"]


def test_parse_query_slash_from_is_author_filter():
    """`/from:Иван` — та же форма, что from:Иван; слэш не попадает в текст."""
    parsed = parse_query("/from:Иван рыбалка")
    assert parsed["author"] == "иван"
    assert parsed["text"] == "рыбалка"


def test_parse_query_email_is_not_filtered():
    parsed = parse_query("пиши на a.petrov@example.com")
    assert parsed["author"] is None
    assert "a.petrov@example.com" in parsed["text"]


def test_bm25_ranks_short_relevant_message_first():
    docs = [["машина", "купил"], ["сериал", "машина", "гонки", "длинный", "смотрел"]]
    scores = bm25_scores(["машина"], docs)
    assert scores[0] > scores[1] > 0


def test_rrf_prefers_document_found_by_both_rankings():
    fused = rrf([[0, 1, 2], [1, 2, 0]])
    assert fused[1] > fused[0]
    assert fused[1] > fused[2]


def test_search_merges_keywords_and_semantics():
    result = search_chat(_chat(), "машина", mode="auto", encoder=_fake_encoder)
    assert result["used"]["keywords"] is True
    assert result["used"]["semantic"] is True
    texts = [hit["message"] for hit in result["hits"]]
    assert any("машину" in text for text in texts)
    assert any("сериал" in text for text in texts)
    top = result["hits"][0]
    assert set(top["sources"]) == {"keywords", "semantic"}


def test_search_author_filter():
    result = search_chat(_chat(), "машина from:Пётр", mode="keywords", encoder=_fake_encoder)
    assert result["hits"]
    assert all(hit["author"] == "Пётр" for hit in result["hits"])


def test_search_exact_phrase():
    result = search_chat(_chat(), '"новую машину"', mode="keywords", encoder=_fake_encoder)
    assert result["returned"] == 1
    assert "новую машину" in result["hits"][0]["message"]


def test_media_with_caption_is_found_by_text():
    result = search_chat(_chat(), "кот", mode="auto", encoder=_fake_encoder)
    assert result["hits"]
    assert result["hits"][0]["kind"] == "photo"
    assert result["hits"][0]["mediaPath"] == "photos/photo_2.jpg"


def test_media_mode_lists_attachments_even_without_caption():
    result = search_chat(_chat(), "", mode="media", encoder=_fake_encoder)
    assert result["media"]["total"] == 3
    assert result["media"]["withCaption"] == 1
    assert result["returned"] == 3
    kinds = {hit["kind"] for hit in result["hits"]}
    assert kinds == {"photo", "video"}


def test_type_filter_selects_only_video():
    result = search_chat(_chat(), "type:video", mode="media", encoder=_fake_encoder)
    assert result["returned"] == 1
    assert result["hits"][0]["kind"] == "video"
    assert result["hits"][0]["mediaPath"] == "video_files/video_1.mp4"


def test_empty_query_without_filters_returns_error():
    result = search_chat(_chat(), "   ", mode="auto")
    assert result["hits"] == []
    assert result["error"]


def test_recency_order_for_browse_without_query():
    result = search_chat(_chat(), "", mode="media", encoder=_fake_encoder)
    dates = [hit["date"] for hit in result["hits"]]
    assert dates == sorted(dates, reverse=True)


def test_search_endpoint_keyword_mode(client):
    response = client.post(
        "/telegram/search",
        json={"chat": _chat(), "query": "машина", "mode": "keywords"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["used"]["keywords"] is True
    assert data["hits"]
    assert data["hits"][0]["messageIndex"] in {0, 1}
    assert data["semanticText"]["enabled"] is False
    assert data["rerank"]["enabled"] is False
    assert data["hits"][0]["rerankScore"] is None


def test_semantic_scores_skip_empty_text_and_keep_alignment():
    seen: list[str] = []

    def encoder(texts, query):
        seen.extend(texts)
        return [0.9 for _ in texts]

    scores = semantic_scores("машина", ["новая машина", "", "   "], encoder=encoder)
    assert seen == ["новая машина"]
    assert scores == [0.9, 0.0, 0.0]


def test_uncaptioned_media_gets_no_semantic_text_source():
    def scorer(items, query):
        return [1.0 if item["kind"] == "video" else 0.0 for item in items]

    result = search_chat(
        _chat(),
        "кот",
        mode="auto",
        encoder=lambda texts, query: [0.9 for _ in texts],
        text_encoder=lambda texts, query: [0.9 for _ in texts],
        media_root="/tmp",
        media_scorer=scorer,
    )
    video_hit = next(hit for hit in result["hits"] if hit["kind"] == "video")
    assert video_hit["sources"] == ["media"]


def test_secondary_text_channel_adds_independent_rrf_ranking():
    result = search_chat(
        _chat(),
        "машина",
        mode="semantic",
        encoder=lambda texts, query: [0.2 for _ in texts],
        text_encoder=lambda texts, query: [
            0.9 if "сериал" in text else 0.2 for text in texts
        ],
    )
    assert result["used"]["semanticText"] is True
    assert result["semanticText"]["status"] == "ready"
    serial_hit = next(hit for hit in result["hits"] if "сериал" in hit["message"])
    assert "semantic_text" in serial_hit["sources"]


def test_secondary_text_channel_failure_keeps_baseline_order():
    baseline = search_chat(
        _chat(), "машина", mode="auto", encoder=_fake_encoder, top_k=20
    )

    def broken(texts, query):
        raise RuntimeError("offline test failure")

    result = search_chat(
        _chat(),
        "машина",
        mode="auto",
        encoder=_fake_encoder,
        text_encoder=broken,
        top_k=20,
    )
    assert [hit["messageIndex"] for hit in result["hits"]] == [
        hit["messageIndex"] for hit in baseline["hits"]
    ]
    assert result["used"]["semanticText"] is False
    assert result["semanticText"]["status"] == "error"


def test_reranker_reorders_text_slots_and_keeps_rrf_score():
    baseline = search_chat(_chat(), "машина", mode="keywords", top_k=2)

    def reranker(query, documents):
        return [0.9 if "сериал" in document else 0.1 for document in documents]

    result = search_chat(
        _chat(), "машина", mode="keywords", top_k=2, reranker=reranker
    )
    assert result["used"]["rerank"] is True
    assert result["rerank"]["scored"] == 2
    assert "сериал" in result["hits"][0]["message"]
    assert result["hits"][0]["rerankScore"] == 0.9
    assert result["hits"][0]["score"] == baseline["hits"][1]["score"]
    assert result["hits"][0]["sources"] == baseline["hits"][1]["sources"]


def test_reranker_can_promote_candidate_outside_baseline_top_k(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "search_reranker_candidates", 3)
    chat = {
        "messages": [
            {"id": index + 1, "type": "message", "text": f"тест вариант {index}"}
            for index in range(3)
        ]
    }
    result = search_chat(
        chat,
        "тест",
        mode="keywords",
        top_k=1,
        reranker=lambda query, documents: [0.1, 0.2, 0.99],
    )
    assert result["returned"] == 1
    assert result["hits"][0]["messageIndex"] == 2


def test_reranker_failure_preserves_exact_rrf_order():
    baseline = search_chat(_chat(), "машина", mode="auto", encoder=_fake_encoder)

    def broken(query, documents):
        raise RuntimeError("offline test failure")

    result = search_chat(
        _chat(),
        "машина",
        mode="auto",
        encoder=_fake_encoder,
        reranker=broken,
    )
    assert [hit["messageIndex"] for hit in result["hits"]] == [
        hit["messageIndex"] for hit in baseline["hits"]
    ]
    assert result["used"]["rerank"] is False
    assert result["rerank"]["status"] == "error"


def test_reranker_never_scores_uncaptioned_media():
    seen: list[str] = []

    def reranker(query, documents):
        seen.extend(documents)
        return [1.0 for _ in documents]

    search_chat(
        _chat(),
        "машина",
        mode="auto",
        encoder=_fake_encoder,
        media_root="/tmp",
        media_scorer=lambda items, query: [1.0 for _ in items],
        reranker=reranker,
    )
    assert seen
    assert all(document.strip() for document in seen)


def test_media_embeddings_add_uncaptioned_video():
    """С эмбеддингами медиа видео без подписи ищется по содержимому."""

    def scorer(items, query):
        return [1.0 if item["kind"] == "video" else 0.0 for item in items]

    result = search_chat(
        _chat(),
        "кот",
        mode="auto",
        encoder=_fake_encoder,
        media_root="/tmp",
        media_scorer=scorer,
    )
    kinds = [hit["kind"] for hit in result["hits"]]
    assert "video" in kinds
    assert result["media"]["embeddings"] is True
    video_hit = next(hit for hit in result["hits"] if hit["kind"] == "video")
    assert "media" in video_hit["sources"]


def test_media_filename_participates_in_keyword_search():
    result = search_chat(_chat(), "video", mode="keywords")
    assert result["returned"] == 1
    assert result["hits"][0]["kind"] == "video"


def test_semantic_mode_includes_media_content():
    def scorer(items, query):
        return [0.8 if item["kind"] == "video" else 0.0 for item in items]

    result = search_chat(
        _chat(),
        "машина",
        mode="semantic",
        encoder=lambda texts, query: [0.0 for _ in texts],
        media_root="/tmp",
        media_scorer=scorer,
    )
    assert result["used"]["media"] is True
    assert result["hits"][0]["kind"] == "video"
    assert result["hits"][0]["sources"] == ["media"]


def test_uncaptioned_media_hidden_without_embeddings():
    result = search_chat(_chat(), "кот", mode="auto", encoder=_fake_encoder)
    kinds = {hit["kind"] for hit in result["hits"]}
    assert "video" not in kinds
    assert result["media"]["embeddings"] is False


def test_color_query_filters_visual_media_and_adds_color_source(monkeypatch):
    from app.services import media_colors

    shares = {"photos/photo_1.jpg": 0.62, "video_files/video_1.mp4": 0.31}

    def fake_colors(media_root, query, items, *, resolver=None, stats=None):
        if stats is not None:
            stats.update(indexed=len(items), failed=0, missing=0)
        return {
            item["messageIndex"]: shares[item["path"]]
            for item in items
            if item["path"] in shares
        }

    monkeypatch.setattr(media_colors, "score_items", fake_colors)
    result = search_chat(
        _chat(),
        "красный",
        mode="auto",
        encoder=_fake_encoder,
        media_root="/tmp",
        media_scorer=lambda items, query: [0.0 for _ in items],
    )
    assert result["used"]["color"] is True
    assert result["media"]["colors"] is True
    assert result["media"]["colorIndexed"] == 3
    assert {hit["mediaPath"] for hit in result["hits"]} == set(shares)
    assert all("color" in hit["sources"] for hit in result["hits"])


def test_color_search_works_without_embedding_model(monkeypatch):
    from app.services import media_colors

    def fake_colors(media_root, query, items, *, resolver=None, stats=None):
        if stats is not None:
            stats.update(indexed=1, failed=0, missing=0)
        return {items[0]["messageIndex"]: 0.7}

    monkeypatch.setattr(media_colors, "score_items", fake_colors)
    result = search_chat(_chat(), "синий", mode="auto", media_root="/tmp")
    assert result["media"]["embeddings"] is False
    assert result["media"]["colors"] is True
    assert result["media"]["available"] is True
    assert result["hits"][0]["sources"] == ["color"]
