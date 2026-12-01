"""Пины ревизий моделей и передача revision в production loaders."""

import sys
import types

from app.config import settings
from app.services import laya_decide, model_registry, risk_guard, risk_llm


def test_default_models_have_commit_pins():
    for name in (
        "embedding_model_revision",
        "emotion_model_revision",
        "laya_model_revision",
        "risk_gliner_model_revision",
        "risk_guard_model_revision",
        "risk_llm_model_revision",
        "llm_model_revision",
        "sentiment_model_revision",
        "search_text_model_revision",
        "search_reranker_model_revision",
    ):
        assert getattr(settings, name), name


def test_custom_checkpoint_does_not_receive_foreign_default_commit(monkeypatch):
    from app.config import _revision

    monkeypatch.delenv("EMBEDDING_MODEL_REVISION", raising=False)
    assert _revision("EMBEDDING_MODEL_REVISION", "example/custom-encoder") == "main"
    monkeypatch.setenv("EMBEDDING_MODEL_REVISION", "explicit-commit")
    assert _revision("EMBEDDING_MODEL_REVISION", "example/custom-encoder") == "explicit-commit"


def test_emotion_loader_receives_active_model_revision(monkeypatch):
    calls = []

    def fake_pipe(task, model, **kwargs):
        calls.append((task, model, kwargs))
        return object()

    monkeypatch.setattr(settings, "sentiment_backend", "native")
    monkeypatch.setattr(model_registry, "_load_transformers_pipeline", fake_pipe)
    model_registry.reset_models()
    try:
        assert model_registry.get_emotion_pipeline() is not None
        assert calls == [
            (
                "text-classification",
                settings.sentiment_model_name,
                {
                    "revision": settings.sentiment_model_revision,
                    "top_k": None,
                },
            )
        ]
    finally:
        model_registry.reset_models()


def test_embedding_loader_receives_revision(monkeypatch):
    calls = []

    class Fake:
        device = "cpu"

    def fake_loader(name, seq, **kwargs):
        calls.append((name, seq, kwargs))
        return Fake()

    monkeypatch.setattr(model_registry, "_load_sentence_transformer", fake_loader)
    model_registry.reset_models()
    try:
        assert model_registry.get_embedding_model() is not None
        assert calls[0][2]["revision"] == settings.embedding_model_revision
    finally:
        model_registry.reset_models()


def test_laya_load_uses_local_pinned_snapshot(monkeypatch):
    loaded = []
    downloads = []
    fake_laya = types.SimpleNamespace(load=lambda path: loaded.append(path) or object())

    def fake_download(repo_id, revision):
        downloads.append((repo_id, revision))
        return "/hf-cache/pinned-laya"

    monkeypatch.setitem(sys.modules, "laya", fake_laya)
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_download)
    monkeypatch.setattr(settings, "laya_model_revision", "pinned-commit")
    monkeypatch.setattr(laya_decide, "_LAYA_AGENT", None)
    monkeypatch.setattr(laya_decide, "_LAYA_FAILED", False)
    try:
        assert laya_decide.get_laya_agent() is not None
        assert downloads == [(settings.laya_model_name, "pinned-commit")]
        assert loaded == ["/hf-cache/pinned-laya"]
    finally:
        laya_decide.reset_laya_cache()


def test_gliner_loader_receives_revision(monkeypatch):
    from gliner2 import AutoExtractor

    calls = []

    class Fake:
        def to(self, device):
            return self

    def fake_load(name, **kwargs):
        calls.append((name, kwargs))
        return Fake()

    monkeypatch.setattr(AutoExtractor, "from_pretrained", fake_load)
    model_registry.reset_models()
    try:
        assert model_registry.get_risk_gliner() is not None
        assert calls[0][1]["revision"] == settings.risk_gliner_model_revision
    finally:
        model_registry.reset_models()


def test_model_variant_ignores_unrelated_role_revision(monkeypatch):
    embedding_before = model_registry._variant_key("embedding")
    emotion_before = model_registry._variant_key("emotion")
    monkeypatch.setattr(settings, "risk_llm_model_revision", "unrelated-new-commit")
    assert model_registry._variant_key("embedding") == embedding_before
    assert model_registry._variant_key("emotion") == emotion_before
    monkeypatch.setattr(settings, "embedding_model_revision", "embedding-new-commit")
    assert model_registry._variant_key("embedding") != embedding_before
    assert model_registry._variant_key("emotion") == emotion_before


def test_search_text_variant_changes_with_candidate_revision(monkeypatch):
    class Fake:
        device = "cpu"

    monkeypatch.setattr(
        model_registry,
        "_load_sentence_transformer",
        lambda name, seq, **kwargs: Fake(),
    )
    model_registry.reset_models()
    try:
        first = model_registry.get_search_text_encoder()
        monkeypatch.setattr(settings, "search_text_model_revision", "new-commit")
        second = model_registry.get_search_text_encoder()
        assert first is not None and second is not None
        assert first is not second
        assert second.revision == "new-commit"
    finally:
        model_registry.reset_models()


def test_guard_and_shared_llm_defaults_are_pinned():
    assert settings.risk_guard_model_revision
    assert settings.risk_llm_model_revision
    assert risk_guard._LOAD_LOCK is not None
    assert risk_llm._LOAD_LOCK is not None


def test_guard_and_laya_singletons_are_revision_aware(monkeypatch):
    guard_before = risk_guard._model_key()
    laya_before = laya_decide._model_key()
    monkeypatch.setattr(settings, "risk_guard_model_revision", "guard-new-commit")
    monkeypatch.setattr(settings, "laya_model_revision", "laya-new-commit")
    assert risk_guard._model_key() != guard_before
    assert laya_decide._model_key() != laya_before


def test_models_status_exposes_manifest_and_analysis_signature(client):
    response = client.get("/models/status")
    assert response.status_code == 200
    data = response.json()
    assert data["modelManifest"]["embedding"]["revision"] == settings.embedding_model_revision
    assert data["modelManifest"]["riskLlm"]["revision"] == settings.risk_llm_model_revision
    assert data["modelManifest"]["riskEmbed"]["revision"] == settings.risk_embed_model_revision
    assert len(data["analysisSignature"]) == 64
