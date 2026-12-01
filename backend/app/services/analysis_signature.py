"""Единая сигнатура конфигурации анализа и LLM-кэшей.

`runtime.fingerprint()` отвечает только за варианты моделей (device/dtype/
checkpoint). Здесь дополнительно фиксируются все настройки, которые меняют
результат профиля, фактическая risk-политика, few-shot примеры и тексты
системных промптов. Один и тот же ключ используется profile cache и LLM verdict
cache, поэтому смена флага не может вернуть старый ответ как свежий.
"""

from __future__ import annotations

import hashlib
import json

from app.config import settings

# Меняется вместе с несовместимым изменением алгоритмов/контрактов, которое не
# выражается настройками или промптами.
ANALYSIS_CONFIG_VERSION = 3

# Эти настройки не влияют на результат профиля/LLM. Search/media настройки
# исключаются автоматически по префиксу: профиль их не использует.
_EXCLUDED_EXACT = {
    "cors_origins",
    "log_level",
    "analysis_cache_size",
    "semantic_cache_size",
    "semantic_max_messages",
    "risk_llm_cache",
    "risk_llm_cache_dir",
    "risk_llm_cache_size",
    "profile_llm_cache",
    "warmup_models_on_startup",
    "llm_preload_on_startup",
    "risk_embed_preload_on_startup",
    "risk_gliner_preload_on_startup",
}
_EXCLUDED_PREFIXES = ("search_", "media_", "link_preview_")


def _settings_snapshot() -> dict:
    return {
        name: value
        for name, value in settings.model_dump(mode="json").items()
        if name not in _EXCLUDED_EXACT and not name.startswith(_EXCLUDED_PREFIXES)
    }


def analysis_signature(purpose: str, *, selection=None, extra: dict | None = None) -> str:
    """SHA-256 конфигурации для profile/LLM кэшей и manifest.

    `purpose` разделяет профиль, risk-LLM, profile-LLM и summary-LLM. `extra`
    добавляет фактически отрендеренный ввод: например сегмент сообщения или
    user content. Благодаря этому одинаковый target text в разных сегментах не
    получает один и тот же verdict.
    """
    from app.services import (
        profile_llm,
        restricted_sources,
        risk_llm,
        risk_rules,
        runtime,
    )
    from app.services.sources import SOURCE_SCHEMA_VERSION

    payload = {
        "analysisConfigVersion": ANALYSIS_CONFIG_VERSION,
        "purpose": purpose,
        "runtime": runtime.fingerprint(selection),
        "settings": _settings_snapshot(),
        "sourceSchema": SOURCE_SCHEMA_VERSION,
        "riskPolicy": risk_rules.load_policy(),
        "restrictedSources": restricted_sources.content_signature(),
        "riskFewshot": risk_llm._fewshot_rows(),
        "prompts": {
            "riskLlm": risk_llm.SYSTEM_PROMPT,
            "profileLlm": profile_llm.SYSTEM_PROMPT,
        },
        "extra": extra or {},
    }
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


__all__ = ["ANALYSIS_CONFIG_VERSION", "analysis_signature"]
