"""Единая сигнатура конфигурации: profile и LLM caches не смешиваются."""

from app.config import settings
from app.services import (
    analysis,
    profile_llm,
    restricted_sources,
    risk_llm,
    risk_rules,
    runtime,
)
from app.services.analysis_signature import analysis_signature


def test_profile_signature_changes_for_decision_settings(monkeypatch):
    base = analysis_signature("profile")
    monkeypatch.setattr(settings, "risk_confidence_threshold", 0.46)
    assert analysis_signature("profile") != base
    monkeypatch.setattr(settings, "risk_confidence_threshold", 0.45)
    monkeypatch.setattr(settings, "interests_enabled", False)
    assert analysis_signature("profile") != base


def test_profile_signature_changes_for_discovery_settings(monkeypatch):
    base = analysis_signature("profile")
    for name, value in (
        ("risk_discovery_enabled", True),
        ("risk_discovery_top_k", 20),
        ("risk_discovery_gliner_per_category", 40),
        ("risk_verdict_enabled", False),
    ):
        monkeypatch.setattr(settings, name, value)
        assert analysis_signature("profile") != base, name
        monkeypatch.undo()


def test_signature_includes_policy_fewshot_and_actual_prompts(monkeypatch):
    base = analysis_signature("profile")
    policy = risk_rules.load_policy()
    monkeypatch.setattr(
        risk_rules, "load_policy", lambda: {**policy, "version": "test-policy"}
    )
    assert analysis_signature("profile") != base
    monkeypatch.setattr(risk_rules, "load_policy", lambda: policy)

    rows = risk_llm._fewshot_rows()
    monkeypatch.setattr(risk_llm, "_fewshot_rows", lambda: rows + [{"text": "new"}])
    assert analysis_signature("profile") != base
    monkeypatch.setattr(risk_llm, "_fewshot_rows", lambda: rows)

    monkeypatch.setattr(risk_llm, "SYSTEM_PROMPT", risk_llm.SYSTEM_PROMPT + "\nTEST")
    assert analysis_signature("profile") != base


def test_risk_llm_key_includes_generation_and_segment_settings(monkeypatch):
    text = "вчера купил закладку"
    base = risk_llm._cache_key(text)
    for name, value in (
        ("risk_llm_temperature", 0.2),
        ("risk_llm_votes", 3),
        ("risk_llm_fewshot", 0),
        ("risk_llm_segments_enabled", False),
        ("risk_llm_model_revision", "another-commit"),
    ):
        monkeypatch.setattr(settings, name, value)
        assert risk_llm._cache_key(text) != base, name
        monkeypatch.undo()


def test_risk_llm_key_contains_actual_segment_content():
    assert risk_llm._cache_key("купил закладку") != risk_llm._cache_key(
        "купил закладку. Хватило на неделю"
    )


def test_profile_llm_key_includes_limits_and_revision(monkeypatch):
    base = profile_llm._cache_key("<msg>мне 30 лет</msg>")
    monkeypatch.setattr(settings, "profile_llm_max_new_tokens", 512)
    assert profile_llm._cache_key("<msg>мне 30 лет</msg>") != base
    monkeypatch.setattr(settings, "profile_llm_max_new_tokens", 384)
    monkeypatch.setattr(settings, "risk_llm_model_revision", "another-commit")
    assert profile_llm._cache_key("<msg>мне 30 лет</msg>") != base


def test_all_profile_keys_change_with_model_revision(monkeypatch):
    profile_before = analysis._profile_cache_key("alex", ["я писал код"])
    risk_before = risk_llm._cache_key("я писал код")
    profile_llm_before = profile_llm._cache_key("<msg>я писал код</msg>")
    monkeypatch.setattr(settings, "embedding_model_revision", "another-commit")
    assert analysis._profile_cache_key("alex", ["я писал код"]) != profile_before
    assert risk_llm._cache_key("я писал код") != risk_before
    assert profile_llm._cache_key("<msg>я писал код</msg>") != profile_llm_before


def test_old_disk_verdict_is_not_reused_after_revision_change(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "risk_llm_cache_dir", str(tmp_path))
    monkeypatch.setattr(settings, "risk_llm_cache", True)
    text = "купил закладку"
    old_key = risk_llm._cache_key(text)
    risk_llm._cache_put(old_key, {"category": "drugs", "cached": False})
    monkeypatch.setattr(settings, "risk_llm_model_revision", "new-commit")
    assert risk_llm._cache_get(risk_llm._cache_key(text)) is None


def test_native_backend_changes_fingerprint_and_profile_key(monkeypatch):
    monkeypatch.setattr(settings, "sentiment_backend", "cedr")
    cedr_fp = runtime.fingerprint()
    cedr_profile = analysis._profile_cache_key("alex", ["привет"])
    monkeypatch.setattr(settings, "sentiment_backend", "native")
    assert runtime.fingerprint() != cedr_fp
    assert analysis._profile_cache_key("alex", ["привет"]) != cedr_profile


def test_restricted_list_content_invalidates_profile_signature(monkeypatch):
    base = analysis_signature("profile")
    profile_before = analysis._profile_cache_key("alex", ["привет"])
    monkeypatch.setattr(
        restricted_sources,
        "content_signature",
        lambda: {"available": True, "sha256": "new-list-hash", "size": 123},
    )
    assert analysis_signature("profile") != base
    assert analysis._profile_cache_key("alex", ["привет"]) != profile_before


def test_search_only_settings_do_not_invalidate_profile_signature(monkeypatch):
    base = analysis_signature("profile")
    monkeypatch.setattr(settings, "search_text_enabled", True)
    monkeypatch.setattr(settings, "search_reranker_candidates", 99)
    assert analysis_signature("profile") == base


def test_risk_embed_anchor_cache_invalidates_policy_and_prompt(monkeypatch):
    import numpy as np

    from app.services import risk_embed

    calls = []

    class FakeModel:
        def encode(self, texts, **kwargs):
            calls.append(list(texts))
            return np.asarray(
                [[float(len(text)), 1.0] for text in texts], dtype=np.float32
            )

    policy = {
        "categories": [{"id": "drugs", "anchorPhrases": ["продаю наркотики"]}],
        "neutralAnchors": ["купил продукты"],
    }
    monkeypatch.setattr(risk_rules, "load_policy", lambda: policy)
    monkeypatch.setattr(risk_embed, "_ANCHOR_CACHE", None)
    model = FakeModel()
    first = risk_embed._anchor_matrix(model)
    assert len(calls) == 2
    assert risk_embed._anchor_matrix(model) is first
    assert len(calls) == 2

    monkeypatch.setattr(
        risk_rules,
        "load_policy",
        lambda: {
            "categories": [{"id": "drugs", "anchorPhrases": ["изменил якорь"]}],
            "neutralAnchors": ["купил продукты"],
        },
    )
    second = risk_embed._anchor_matrix(model)
    assert second is not first
    assert len(calls) == 4

    monkeypatch.setattr(settings, "risk_embed_prompt", "task: changed | query: ")
    third = risk_embed._anchor_matrix(model)
    assert third is not second
    assert len(calls) == 6
