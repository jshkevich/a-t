import os
import sys

import pytest
from fastapi.testclient import TestClient

BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

from app.main import app


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture(autouse=True)
def _heavy_risk_models_off(monkeypatch):
    """Unit-тесты не зависят от quality-флагов процесса.

    Иначе первый же вызов analyze_profile тянет ~600 МБ эмбеддингов и
    ~1.2 ГБ guard-модели. Слои проверяются подменой score/classify в
    test_risk_categories.py — код слоёв при этом исполняется.
    """
    from app.config import settings

    defaults = {
        "risk_discovery_enabled": False,
        "risk_verdict_enabled": True,
        "risk_embed_enabled": False,
        "risk_embed_candidates": False,
        "risk_embed_preload_on_startup": False,
        "risk_gliner_enabled": False,
        "risk_gliner_preload_on_startup": False,
        "risk_gliner_scan_all": "0",
        "risk_guard_enabled": False,
        "risk_llm_enabled": False,
        "risk_llm_cache_dir": "",
        "profile_llm_enabled": False,
        "llm_enabled": False,
        "sentiment_backend": "cedr",
        "search_text_enabled": False,
        "search_text_trust_remote_code": False,
        "search_reranker_enabled": False,
        "llm_preload_on_startup": False,
        "warmup_models_on_startup": False,
    }
    for name, value in defaults.items():
        monkeypatch.setattr(settings, name, value)
    yield

