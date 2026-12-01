"""Zero-shot message discovery: словарь не является шлюзом."""

from __future__ import annotations

import numpy as np

from app.services import risk_discovery, risk_rules


class _Encoder:
    def encode(self, texts, **kwargs):
        rows = []
        for text in texts:
            lowered = text.lower()
            if "книг" in lowered:
                rows.append([0.5, 0.5])
            elif any(word in lowered for word in ("нарко", "заклад", "кокаин", "мефедрон")):
                rows.append([1.0, 0.0])
            elif any(word in lowered for word in ("оружи", "пистолет", "винтов")):
                rows.append([0.0, 1.0])
            else:
                rows.append([0.5, 0.5])
        return np.asarray(rows, dtype=np.float32)


def _gliner(texts, indexes, **kwargs):
    result = {}
    for position in indexes:
        text = texts[position].lower()
        if "заклад" in text or "кокаин" in text:
            result.setdefault("drugs", {})[position] = 0.9
        if "пистолет" in text:
            result.setdefault("weapons", {})[position] = 0.8
    return result


def test_discovery_includes_third_party_news_and_warning(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("discovery не должен применять participation-фильтры")

    monkeypatch.setattr(risk_rules, "author_voice", forbidden)
    monkeypatch.setattr(risk_rules, "is_external_text", forbidden)
    monkeypatch.setattr(risk_rules, "warning_statement", forbidden)
    monkeypatch.setattr(risk_rules, "victim_statement", forbidden)

    result = risk_discovery.discover_risk(
        [
            "брат продаёт кокаин",
            "новость про закладки",
            "осторожно, мошенники!",
            "купил хлеб и молоко",
        ],
        semantic_encoder=_Encoder(),
        gliner_classifier=_gliner,
        top_k=5,
    )
    quotes = {hit["quote"] for hit in result["hits"]}
    assert "брат продаёт кокаин" in quotes
    assert "новость про закладки" in quotes
    assert "осторожно, мошенники!" in quotes
    assert result["meta"]["channels"] == {
        "lexical": "ready",
        "semantic": "ready",
        "gliner": "ready",
    }


def test_discovery_finds_non_dictionary_category_from_model_channel():
    def classifier(texts, indexes, **kwargs):
        return {"financial_scheme": {index: 0.88 for index in indexes}}

    result = risk_discovery.discover_risk(
        ["принимаю переводы на свою карту за процент"],
        semantic_encoder=_Encoder(),
        gliner_classifier=classifier,
        top_k=5,
    )
    hit = next(item for item in result["hits"] if item["category"] == "financial_scheme")
    assert hit["methods"] == ["gliner"]
    assert hit["signals"]["lexical"] == 0.0


def test_discovery_marks_forward_and_keeps_context():
    result = risk_discovery.discover_risk(
        [
            "Где взять?",
            "Давай закладкой",
        ],
        dates=["2026-01-01T10:00:00", "2026-01-01T10:00:30"],
        forwarded=[False, True],
        semantic_encoder=_Encoder(),
        gliner_classifier=_gliner,
        top_k=3,
    )
    hit = next(item for item in result["hits"] if item["category"] == "drugs")
    assert hit["forwarded"] is True
    assert hit["contextIndexes"] == [0, 1]
    assert hit["messageIndex"] == 1
    assert set(hit["methods"]) == {"lexical", "semantic", "gliner"}
    assert hit["agreement"] == 3


def test_discovery_is_multilabel_and_respects_top_k():
    messages = ["кокаин и пистолет", "ещё одна закладка", "новость об оружии"]
    result = risk_discovery.discover_risk(
        messages,
        semantic_encoder=_Encoder(),
        gliner_classifier=_gliner,
        top_k=1,
    )
    by_category = {}
    for hit in result["hits"]:
        by_category.setdefault(hit["category"], []).append(hit)
    assert len(by_category["drugs"]) == 1
    assert len(by_category["weapons"]) == 1
    assert {hit["category"] for hit in result["hits"]} == {"drugs", "weapons"}


def test_raw_term_score_does_not_filter_warning_or_third_party():
    score, term = risk_rules.category_term_score("осторожно, мошенники!", "fraud")
    assert score > 0
    assert "мошен" in term


def test_optional_gliner_shortlist_is_explicit_and_marks_truncation(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "risk_discovery_gliner_per_category", 1)
    seen = []

    def classifier(texts, indexes, **kwargs):
        seen.extend(indexes)
        return {"drugs": {index: 0.9 for index in indexes}}

    result = risk_discovery.discover_risk(
        ["кокаин", "закладка", "хлеб"],
        semantic_encoder=_Encoder(),
        gliner_classifier=classifier,
        top_k=3,
    )
    assert result["meta"]["scannedSegments"] == 3
    assert result["meta"]["glinerCandidates"] < 3
    assert result["meta"]["truncated"] is True
    assert len(seen) == result["meta"]["glinerCandidates"]


def test_discovery_reports_channel_error_without_losing_lexical_hits():
    def broken(*args, **kwargs):
        raise RuntimeError("model failed")

    result = risk_discovery.discover_risk(
        ["продаю кокаин"],
        semantic_encoder=_Encoder(),
        gliner_classifier=broken,
        top_k=5,
    )
    assert result["meta"]["channels"]["gliner"] == "error"
    assert any(hit["category"] == "drugs" for hit in result["hits"])
