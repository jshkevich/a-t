"""Режим вычислений: процессный default и выбор для отдельного запроса.

`COMPUTE_MODE=auto|cpu|cuda` задаёт режим по умолчанию. Пользователь может
выбрать `auto|cpu|cuda` в настройках; тогда запрос получает собственный
`ComputeSelection`. Режим живёт в `ContextVar`, поэтому `asyncio.to_thread`
переносит его в рабочий поток, а соседние поиски и задачи не меняют выбор.

Важно: режим меняет устройство и точность моделей, но не правила. Полный
проход GLiNER по-прежнему выключен на обоих устройствах, если явно не включён
`RISK_GLINER_SCAN_ALL=1`. Кэш профилей, эмбеддингов и LLM разделён по
fingerprint конфигурации: результат CPU не выдаётся за результат GPU.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import hashlib
import json
import logging
from dataclasses import dataclass

from app.config import settings

logger = logging.getLogger(__name__)

MODES = ("auto", "cpu", "cuda")


@dataclass(frozen=True)
class ComputeSelection:
    """Неизменяемый выбор режима, сделанный один раз для запроса/задачи."""

    requested: str
    mode: str
    fallback_reason: str = ""


_SELECTION: contextvars.ContextVar[ComputeSelection | None] = contextvars.ContextVar(
    "compute_selection", default=None
)


def resolve(requested: str | None, cuda_available: bool) -> str:
    """Чистая функция выбора режима (тестируется без torch)."""
    mode = (requested or "auto").strip().lower()
    if mode not in MODES:
        mode = "auto"
    if mode == "cpu":
        return "cpu"
    if mode == "cuda":
        return "cuda" if cuda_available else "cpu"
    return "cuda" if cuda_available else "cpu"


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_request(requested: str | None = None) -> ComputeSelection:
    """Разрешить выбор запроса. None наследует `COMPUTE_MODE` процесса."""
    value = str(requested or settings.compute_mode or "auto").strip().lower()
    if value not in MODES:
        value = "auto"
    available = cuda_available()
    mode = resolve(value, available)
    reason = ""
    if value == "cuda" and mode != "cuda":
        reason = "CUDA недоступна на этом сервере; используется CPU"
    elif value == "auto" and mode == "cpu":
        reason = "CUDA недоступна; автоматический режим использует CPU"
    return ComputeSelection(requested=value, mode=mode, fallback_reason=reason)


@functools.lru_cache(maxsize=1)
def _resolved() -> ComputeSelection:
    selection = resolve_request(settings.compute_mode)
    logger.info(
        "Compute mode: %s (requested=%s, cuda=%s)",
        selection.mode,
        selection.requested,
        cuda_available(),
    )
    return selection


def reset_cache() -> None:
    """Сброс процессного решения (тесты и смена env без перезапуска)."""
    _resolved.cache_clear()


def current() -> ComputeSelection:
    return _SELECTION.get() or _resolved()


@contextlib.contextmanager
def compute_scope(selection: ComputeSelection | str | None = None):
    """Временный режим для запроса; вложенные scope восстанавливаются стеком."""
    value = selection if isinstance(selection, ComputeSelection) else resolve_request(selection)
    token = _SELECTION.set(value)
    try:
        yield value
    finally:
        _SELECTION.reset(token)


def mode() -> str:
    return current().mode


def is_gpu() -> bool:
    return current().mode == "cuda"


def device() -> str:
    """Строка для transformers/sentence-transformers."""
    return "cuda" if is_gpu() else "cpu"


def device_index() -> int:
    """Для `transformers.pipeline`: -1 — CPU, 0 — первая видеокарта."""
    return 0 if is_gpu() else -1


def resolve_dtype(value: str | None, gpu: bool, bf16_supported: bool) -> str:
    """Строка точности → 'float32' | 'bfloat16' | 'float16'."""
    mode = str(value or "float32").strip().lower()
    if not gpu:
        return "float32"
    if mode in ("bfloat16", "bf16"):
        return "bfloat16" if bf16_supported else "float32"
    if mode in ("float16", "fp16", "half"):
        return "float16"
    return "float32"


def _bf16_supported() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    except Exception:
        return False


def dtype_name() -> str:
    return resolve_dtype(
        getattr(settings, "compute_dtype", "float32"), is_gpu(), _bf16_supported()
    )


def torch_dtype():
    """Тип весов для моделей. fp32 на CPU, выбранный на GPU."""
    name = dtype_name()
    if name == "float32":
        return None
    try:
        import torch

        return torch.bfloat16 if name == "bfloat16" else torch.float16
    except Exception:
        return None


def embedding_modalities() -> str:
    """Сколько энкодеров доступно: text | image | audio | full.

    auto включает полный набор лениво: текстовый бэкбон грузится сразу, а
    vision/audio добавляются только при поиске по реально загруженным файлам.
    На CPU они считаются на CPU; VRAM освобождается перед LLM обычным
    `release_embedding()`.
    """
    value = str(getattr(settings, "embedding_modalities", "auto") or "auto").strip().lower()
    if value in ("text", "image", "audio", "full"):
        return value
    return "full" if bool(getattr(settings, "media_search_enabled", False)) else "text"


def media_embeddings_available() -> bool:
    """Можно ли кодировать картинки/аудио: энкодеры загружены и фича включена."""
    if not bool(getattr(settings, "media_search_enabled", False)):
        return False
    if embedding_modalities() not in ("image", "audio", "full"):
        return False
    try:
        from app.services.model_registry import embedding_media_support

        return embedding_media_support()
    except Exception:
        return False


def scan_all() -> bool:
    """Сканировать ли GLiNER всю речь автора, а не только кандидатов."""
    value = str(getattr(settings, "risk_gliner_scan_all", "auto") or "auto").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    return is_gpu()


@functools.lru_cache(maxsize=8)
def installed_model_version(package_name: str) -> str:
    """Версия установленной spaCy-модели (или явное отсутствие)."""
    try:
        from importlib import metadata

        return metadata.version(package_name)
    except Exception:
        return "not-installed"


def fingerprint(selection: ComputeSelection | None = None) -> str:
    """Отпечаток конфигурации для кэшей и вариантов моделей.

    Включает не только устройство, но и checkpoint/quantization: смена модели
    не должна переиспользовать векторы или ответы LLM от другой. `auto` и
    явный `cuda`, разрешённый в том же процессе, дают одинаковый fingerprint:
    иначе прогрев и запросы держали две копии модели в VRAM.
    """
    if selection is None:
        selection = current()
    with compute_scope(selection):
        payload = {
            "mode": selection.mode,
            "dtype": dtype_name(),
            "embeddingModalities": embedding_modalities(),
            "mediaEncoderDevice": getattr(settings, "media_encoder_device", "auto"),
            "mediaVideoMaxFrames": getattr(settings, "media_video_max_frames", 32),
            "mediaAudioWindowSeconds": getattr(settings, "media_audio_window_seconds", 10),
            "mediaAudioMaxWindows": getattr(settings, "media_audio_max_windows", 12),
            "scanAll": scan_all(),
            "embeddingModel": getattr(settings, "embedding_model_name", ""),
            "embeddingRevision": getattr(settings, "embedding_model_revision", ""),
            "emotionModel": getattr(settings, "active_sentiment_model_name", getattr(settings, "emotion_model_name", "")),
            "emotionRevision": getattr(settings, "active_sentiment_model_revision", getattr(settings, "emotion_model_revision", "")),
            "sentimentBackend": getattr(settings, "sentiment_backend", "cedr"),
            "riskEmbedModel": getattr(settings, "risk_embed_model_name", ""),
            "riskEmbedRevision": getattr(settings, "risk_embed_model_revision", ""),
            "layaModel": getattr(settings, "laya_model_name", ""),
            "layaRevision": getattr(settings, "laya_model_revision", ""),
            "spacyModel": getattr(settings, "spacy_model_name", ""),
            "spacyModelVersion": installed_model_version(
                getattr(settings, "spacy_model_name", "")
            ),
            "riskGlinerModel": getattr(settings, "risk_gliner_model_name", ""),
            "riskGlinerRevision": getattr(settings, "risk_gliner_model_revision", ""),
            "riskGlinerDevice": getattr(settings, "risk_gliner_device", "auto"),
            "riskGuardModel": getattr(settings, "risk_guard_model_name", ""),
            "riskGuardRevision": getattr(settings, "risk_guard_model_revision", ""),
            "riskLlmModel": getattr(settings, "risk_llm_model_name", ""),
            "riskLlmRevision": getattr(settings, "risk_llm_model_revision", ""),
            "riskLlmQuant": getattr(settings, "risk_llm_quant", ""),
            "llmModel": getattr(settings, "llm_model_name", ""),
            "llmRevision": getattr(settings, "llm_model_revision", ""),
            "llmDynamicQuantize": getattr(settings, "llm_dynamic_quantize", True),
        }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def describe(selection: ComputeSelection | None = None) -> dict:
    """Сводка для /models/status и логов: что реально включилось."""
    value = selection or current()
    with compute_scope(value):
        info = {
            "requested": value.requested,
            "mode": value.mode,
            "device": device(),
            "dtype": dtype_name(),
            "scanAll": scan_all(),
            "embeddingModalities": embedding_modalities(),
            "embeddingTextOnly": not media_embeddings_available(),
            "mediaEmbeddings": media_embeddings_available(),
            "cudaAvailable": cuda_available(),
            "fallbackReason": value.fallback_reason,
            "fingerprint": fingerprint(value),
        }
        if value.mode == "cuda":
            try:
                import torch

                props = torch.cuda.get_device_properties(0)
                info["gpu"] = props.name
                info["vramTotalMB"] = int(getattr(props, "total_memory", 0) // (1024 * 1024))
            except Exception:
                logger.exception("GPU properties read failed")
        return info
