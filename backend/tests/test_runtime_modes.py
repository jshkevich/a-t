"""Два режима вычислений: CPU и GPU.

Проверяется выбор режима (без torch), переключатель scan_all и то, что
режим виден снаружи — в /models/status. Реальный GPU в CI нет, поэтому
проверяем решения, а не железо.
"""

from app.services import runtime


def test_resolve_prefers_explicit_cpu():
    assert runtime.resolve("cpu", True) == "cpu"


def test_resolve_cuda_falls_back_without_gpu():
    assert runtime.resolve("cuda", False) == "cpu"
    assert runtime.resolve("cuda", True) == "cuda"


def test_resolve_auto_follows_hardware():
    assert runtime.resolve("auto", True) == "cuda"
    assert runtime.resolve("auto", False) == "cpu"


def test_resolve_unknown_value_is_auto():
    assert runtime.resolve("tpu", True) == "cuda"
    assert runtime.resolve("", False) == "cpu"


def test_mode_is_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(runtime.settings, "compute_mode", "cuda")
    monkeypatch.setattr(runtime, "cuda_available", lambda: False)
    runtime.reset_cache()
    try:
        assert runtime.mode() == "cpu"
        assert runtime.device() == "cpu"
        assert runtime.device_index() == -1
        assert runtime.torch_dtype() is None
    finally:
        runtime.reset_cache()


def test_scan_all_is_off_on_cpu_by_default(monkeypatch):
    monkeypatch.setattr(runtime.settings, "risk_gliner_scan_all", "auto")
    monkeypatch.setattr(runtime, "is_gpu", lambda: False)
    assert runtime.scan_all() is False


def test_scan_all_is_on_for_gpu_by_default(monkeypatch):
    monkeypatch.setattr(runtime.settings, "risk_gliner_scan_all", "auto")
    monkeypatch.setattr(runtime, "is_gpu", lambda: True)
    assert runtime.scan_all() is True


def test_scan_all_can_be_forced_on_cpu(monkeypatch):
    """Явный 1 включает полный проход модели на CPU — нужно для замеров."""
    monkeypatch.setattr(runtime.settings, "risk_gliner_scan_all", "1")
    monkeypatch.setattr(runtime, "is_gpu", lambda: False)
    assert runtime.scan_all() is True


def test_scan_all_can_be_disabled_on_gpu(monkeypatch):
    monkeypatch.setattr(runtime.settings, "risk_gliner_scan_all", "0")
    monkeypatch.setattr(runtime, "is_gpu", lambda: True)
    assert runtime.scan_all() is False


def test_models_status_exposes_compute_mode(client):
    response = client.get("/models/status")
    assert response.status_code == 200
    compute = response.json()["compute"]
    assert compute["mode"] in ("cpu", "cuda")
    assert compute["device"] in ("cpu", "cuda")
    assert compute["dtype"] in ("float16", "float32", "bfloat16")
    assert isinstance(compute["scanAll"], bool)


def test_models_status_exposes_risk_discovery(client):
    response = client.get("/models/status")
    assert response.status_code == 200
    discovery = response.json()["riskDiscovery"]
    assert isinstance(discovery["enabled"], bool)
    assert discovery["mode"] in ("gated", "high-recall")
    assert discovery["topKPerCategory"] >= 1
    assert discovery["rrfK"] >= 1


def test_models_status_exposes_risk_llm(client):
    """Quality-режим проверяется снаружи: включён ли LLM-адъюдикатор."""
    response = client.get("/models/status")
    assert response.status_code == 200
    risk_llm = response.json()["riskLlm"]
    assert isinstance(risk_llm["enabled"], bool)
    assert risk_llm["model"]
    assert isinstance(risk_llm["loaded"], bool)
    assert risk_llm["promptVersion"]


def test_models_status_exposes_profile_llm(client):
    """Проверка профиля — отдельный флаг, но та же модель."""
    response = client.get("/models/status")
    assert response.status_code == 200
    profile_llm = response.json()["profileLlm"]
    assert isinstance(profile_llm["enabled"], bool)
    assert profile_llm["model"]
    assert profile_llm["promptVersion"]


def test_resolve_dtype_rules():
    assert runtime.resolve_dtype("float32", True, True) == "float32"
    assert runtime.resolve_dtype("bfloat16", True, True) == "bfloat16"
    # bf16 без поддержки железом — честный fp32, а не тихая деградация.
    assert runtime.resolve_dtype("bfloat16", True, False) == "float32"
    assert runtime.resolve_dtype("float16", True, True) == "float16"
    assert runtime.resolve_dtype("bfloat16", False, True) == "float32"
    assert runtime.resolve_dtype("", True, True) == "float32"


def test_embedding_modalities_are_lazy_and_follow_config(monkeypatch):
    monkeypatch.setattr(runtime.settings, "media_search_enabled", True)
    monkeypatch.setattr(runtime.settings, "embedding_modalities", "auto")
    monkeypatch.setattr(runtime, "is_gpu", lambda: False)
    assert runtime.embedding_modalities() == "full"
    monkeypatch.setattr(runtime, "is_gpu", lambda: True)
    assert runtime.embedding_modalities() == "full"
    monkeypatch.setattr(runtime.settings, "media_search_enabled", False)
    assert runtime.embedding_modalities() == "text"
    monkeypatch.setattr(runtime.settings, "embedding_modalities", "image")
    assert runtime.embedding_modalities() == "image"


def test_media_embeddings_need_encoders(monkeypatch):
    """Медиа доступно только при включённом режиме и поддержке загрузчиком."""
    from app.services import model_registry as registry

    monkeypatch.setattr(runtime.settings, "media_search_enabled", True)
    monkeypatch.setattr(runtime.settings, "embedding_modalities", "auto")
    monkeypatch.setattr(runtime, "is_gpu", lambda: False)
    monkeypatch.setattr(registry, "embedding_media_support", lambda: False)
    assert runtime.media_embeddings_available() is False
    monkeypatch.setattr(registry, "embedding_media_support", lambda: True)
    assert runtime.media_embeddings_available() is True
    monkeypatch.setattr(runtime.settings, "embedding_modalities", "text")
    assert runtime.media_embeddings_available() is False
    monkeypatch.setattr(runtime.settings, "embedding_modalities", "audio")
    monkeypatch.setattr(registry, "embedding_media_support", lambda: False)
    assert runtime.media_embeddings_available() is False
    monkeypatch.setattr(runtime.settings, "media_search_enabled", False)
    assert runtime.media_embeddings_available() is False


def test_compute_scope_is_request_local_and_changes_fingerprint(monkeypatch):
    monkeypatch.setattr(runtime, "cuda_available", lambda: True)
    monkeypatch.setattr(runtime.settings, "compute_dtype", "float32")
    cpu = runtime.resolve_request("cpu")
    gpu = runtime.resolve_request("cuda")
    auto = runtime.resolve_request("auto")
    assert cpu.mode == "cpu"
    assert gpu.mode == "cuda"
    assert runtime.fingerprint(cpu) != runtime.fingerprint(gpu)
    assert runtime.fingerprint(auto) == runtime.fingerprint(gpu)

    with runtime.compute_scope(cpu):
        assert runtime.mode() == "cpu"
        with runtime.compute_scope(gpu):
            assert runtime.mode() == "cuda"
        assert runtime.mode() == "cpu"


def test_cuda_request_without_gpu_reports_fallback(monkeypatch):
    monkeypatch.setattr(runtime, "cuda_available", lambda: False)
    selection = runtime.resolve_request("cuda")
    assert selection.mode == "cpu"
    assert selection.fallback_reason
    assert runtime.describe(selection)["cudaAvailable"] is False
