"""Единый реестр ML/NLP моделей.

- emotion ...... CEDR или experimental native sentiment — только тональность.
- embedding .... EmbeddingGemma 2 (текст сразу, vision/audio лениво) —
                 единственная основная embedding-модель: поиск, интересы, риск.
- risk_gliner .. GLiNER2.5/Omni — проверка категорий риска по кандидатам.
- search_text .. optional Kasya/Giga text-only ранг, default-off.
- search_reranker .. optional Horizon post-RRF reranker, default-off.
- nlp .......... spaCy ru_core_news_md — опциональное подтверждение локации.
- laya ......... только стиль и legacy API; демография/занятость/интересы
                 определяются правилами и отдельными детерминированными слоями.

Каждая модель грузится один раз на role-specific конфигурацию (checkpoint,
ревизия, устройство, точность); CPU и GPU варианты разделены и не перемещаются
на ходу. Недоступность модели не роняет запрос (None → честный unknown).
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading

logger = logging.getLogger(__name__)

# Прогрев идёт в фоновой задаче, а запросы приходят сразу после /health.
# Две нити одновременно видели None и грузили одну модель — accelerate
# оставлял веса на meta-тензорах, и загрузка падала
# («Cannot copy out of meta tensor; no data!»). Загрузка — под замком,
# с повторной проверкой внутри.
_LOAD_LOCK = threading.Lock()

_SPACY_MODEL_KEY = ""

_MODELS: dict[str, object | None] = {
    "nlp": None,  # spaCy (опция для location)
    "emotion": None,
    "embedding": None,
    "laya": None,  # convaiinnovations/laya-multilingual (decision-слой)
    "risk_embed": None,  # EmbeddingGemma 2 (якоря категорий риска)
    "risk_gliner": None,  # hivetrace/gliner-guard-omni (zero-shot категории риска)
    "search_text": None,  # optional Kasya/Giga text-only channel
    "search_reranker": None,  # optional Horizon cross-encoder
}

# Варианты устройств не перемещаются на ходу: CPU и GPU живут раздельно.
# Ключ (role, compute fingerprint) также разделяет checkpoint/dtype/quant.
_VARIANTS: dict[tuple[str, str], object] = {}
_MODEL_DEVICES: dict[tuple[str, str], str] = {}
_VARIANT_ROLES = {
    "emotion",
    "embedding",
    "risk_embed",
    "risk_gliner",
    "search_text",
    "search_reranker",
}


def reset_models() -> None:
    """Сброс кэша (для тестов)."""
    global _SPACY_MODEL_KEY
    _SPACY_MODEL_KEY = ""
    for key in _MODELS:
        _MODELS[key] = None
    _VARIANTS.clear()
    _MODEL_DEVICES.clear()
    try:
        from app.services import laya_decide

        laya_decide.reset_laya_cache()
    except Exception:
        pass
    try:
        from app.nlp import models as _old

        _old.get_emotion_pipeline.cache_clear()
        _old.get_embedding_model.cache_clear()
    except Exception:
        pass


def _variant_key(role: str) -> tuple[str, str]:
    """Вариант модели зависит от её собственного checkpoint и compute.

    Общий runtime fingerprint намеренно широк: он инвалидирует profile/LLM
    кэши при любой смене конфигурации. Для живой памяти моделей он вреден —
    смена ревизии risk LLM создавала бы ещё один embedding/emotion variant.
    """
    from app.config import settings
    from app.services import runtime

    selection = runtime.current()
    with runtime.compute_scope(selection):
        compute = {
            "mode": selection.mode,
            "device": runtime.device(),
            "dtype": runtime.dtype_name(),
        }
        if role == "emotion":
            payload = {
                "model": settings.active_sentiment_model_name,
                "revision": settings.active_sentiment_model_revision,
            }
        elif role == "embedding":
            payload = {
                "model": settings.embedding_model_name,
                "revision": settings.embedding_model_revision,
                "modalities": runtime.embedding_modalities(),
                "maxSeqLength": settings.embedding_max_seq_length,
            }
        elif role == "risk_embed":
            payload = {
                "model": settings.risk_embed_model_name,
                "revision": settings.risk_embed_model_revision,
                "maxSeqLength": settings.risk_embed_max_seq_length,
            }
        elif role == "risk_gliner":
            payload = {
                "model": settings.risk_gliner_model_name,
                "revision": settings.risk_gliner_model_revision,
                "device": settings.risk_gliner_device,
            }
        elif role == "search_text":
            payload = {
                "model": settings.search_text_model_name,
                "revision": settings.search_text_model_revision,
                "queryPrompt": settings.search_text_query_prompt,
                "documentPrompt": settings.search_text_document_prompt,
                "maxSeqLength": settings.search_text_max_seq_length,
                "trustRemoteCode": settings.search_text_trust_remote_code,
            }
        elif role == "search_reranker":
            payload = {
                "model": settings.search_reranker_model_name,
                "revision": settings.search_reranker_model_revision,
                "maxSeqLength": settings.search_reranker_max_seq_length,
            }
        else:
            payload = {}
    raw = json.dumps({"compute": compute, **payload}, sort_keys=True).encode("utf-8")
    return role, hashlib.sha256(raw).hexdigest()[:20]


def _model_device(model) -> str:
    value = getattr(model, "device", None)
    if value is None:
        inner = getattr(model, "model", None)
        value = getattr(inner, "device", None)
    if value is None:
        try:
            value = next(model.parameters()).device
        except Exception:
            value = "cpu"
    return str(value)


def _get_variant(role: str, loader):
    """Модель текущей конфигурации; соседний режим получает свой экземпляр."""
    key = _variant_key(role)
    model = _VARIANTS.get(key)
    if model is None:
        with _LOAD_LOCK:
            model = _VARIANTS.get(key)
            if model is None:
                try:
                    model = loader()
                except Exception:
                    logger.exception("%s model load failed", role)
                    return None
                if model is not None:
                    _VARIANTS[key] = model
                    _MODEL_DEVICES[key] = _model_device(model)
    if model is not None:
        # Совместимость со старым диагностическим реестром и release-кодом.
        _MODELS[role] = model
    return model


def _current_model(role: str):
    return _VARIANTS.get(_variant_key(role))


def release_role(role: str) -> bool:
    """Выгрузить только вариант текущего compute fingerprint."""
    import gc

    key = _variant_key(role)
    model = _VARIANTS.pop(key, None)
    _MODEL_DEVICES.pop(key, None)
    if model is None:
        return False
    if _MODELS.get(role) is model:
        _MODELS[role] = None
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    return True


def model_devices() -> dict[str, str]:
    """Фактические устройства моделей текущей конфигурации запроса."""
    devices: dict[str, str] = {}
    for role in _MODELS:
        key = _variant_key(role)
        device = _MODEL_DEVICES.get(key)
        if device and _MODELS.get(role) is not None:
            devices[role] = device
    return devices


def loaded_variants() -> list[dict]:
    """Диагностика: какие конфигурации моделей сейчас находятся в памяти."""
    return [
        {"role": role, "fingerprint": fp, "device": _MODEL_DEVICES.get((role, fp), "")}
        for (role, fp) in sorted(_VARIANTS)
    ]


def loaded_roles() -> dict[str, bool]:
    return {
        role: bool(_MODELS.get(role)) or any(key_role == role for key_role, _ in _VARIANTS)
        for role in _MODELS
    }


def _load_transformers_pipeline(task: str, model_name: str, **kwargs):
    from transformers import pipeline

    from app.services import runtime

    logger.info("Loading model [%s]: %s (device=%s)", task, model_name, runtime.device())
    return pipeline(task, model=model_name, device=runtime.device_index(), **kwargs)


def _embedding_config_kwargs(model_name: str) -> dict:
    """Отключить лишние энкодеры EmbeddingGemma 2 (зрение/аудио).

    Вес модели: текст 270M, +зрение 440M, +аудио 570M, всё 740M. На CPU
    грузим только текст, на GPU — всё (см. runtime.embedding_modalities).
    Для других чекпоинтов ключи не передаём: у них таких конфигов нет.
    """
    if "embeddinggemma-2" not in str(model_name).lower():
        return {}
    from app.services import runtime

    modalities = runtime.embedding_modalities()
    if modalities == "text":
        return {"vision_config": None, "audio_config": None}
    if modalities == "image":
        return {"audio_config": None}
    if modalities == "audio":
        return {"vision_config": None}
    return {}


def _load_sentence_transformer(
    model_name: str,
    max_seq_length: int,
    revision: str = "",
    trust_remote_code: bool = False,
):
    """SentenceTransformer на устройстве из runtime, с откатом на CPU.

    Для `google/embeddinggemma-2` используется собственный текстовый
    `TextEmbedder`: sentence-transformers 6.1.0 требует torchvision даже при
    отключённых зрении/аудио, а проекту нужен только текст. Остальные
    чекпоинты идут прежним путём через sentence-transformers.

    На GPU просим выбранную точность (fp32/bf16). fp16 для EmbeddingGemma 2
    запрещён моделью: активации выходят за диапазон, и она молча возвращает
    NaN вместо ошибки — такой чекпоинт принудительно переводим в bf16/fp32.
    Если загрузка на GPU не удалась (нет колёс, OOM, драйвер), повторяем на
    CPU: молчаливая подмена устройства хуже честного медленного режима.
    """
    from app.services import runtime

    device = runtime.device()
    dtype = runtime.torch_dtype()

    if "embeddinggemma-2" in str(model_name).lower():
        import torch

        if dtype == torch.float16:
            dtype = torch.bfloat16 if runtime._bf16_supported() else None
            logger.warning(
                "EmbeddingGemma 2: float16 запрещён model card — используем %s",
                "bfloat16" if dtype is not None else "float32",
            )
        from app.services.text_embedder import TextEmbedder

        from app.config import settings

        return TextEmbedder(
            model_name,
            max_seq_length=max_seq_length,
            device=device,
            dtype=dtype,
            batch_size=int(getattr(settings, "embedding_batch_size", 32)),
            revision=revision,
        )

    from sentence_transformers import SentenceTransformer

    load_name = model_name
    if trust_remote_code and revision:
        # Custom-code checkpoint грузим из зафиксированного локального snapshot:
        # иначе ST/dynamic module могут повторно обратиться к mutable main и
        # offline-загрузка падает даже при наличии всех файлов в cache.
        from huggingface_hub import snapshot_download

        load_name = snapshot_download(model_name, revision=revision)

    model_kwargs = {}
    if dtype is not None:
        model_kwargs["torch_dtype"] = dtype
    extra = {
        "revision": None if load_name != model_name else (revision or None),
        "trust_remote_code": bool(trust_remote_code),
    }
    config_kwargs = _embedding_config_kwargs(model_name)
    if config_kwargs:
        extra["config_kwargs"] = config_kwargs

    try:
        model = SentenceTransformer(
            load_name, device=device, model_kwargs=model_kwargs, **extra
        )
    except TypeError:
        # Старый sentence-transformers не знает config_kwargs: грузим без
        # выборочных энкодеров, но с моделью (иначе поиск остался бы без
        # эмбеддингов вовсе).
        logger.warning(
            "sentence-transformers не принял config_kwargs — грузим все модальности"
        )
        retry_extra = {key: value for key, value in extra.items() if key != "config_kwargs"}
        try:
            model = SentenceTransformer(
                load_name, device=device, model_kwargs=model_kwargs, **retry_extra
            )
        except Exception:
            if device == "cpu":
                raise
            logger.exception("Модель не загрузилась на %s, повторяем на CPU", device)
            model = SentenceTransformer(
                load_name, device="cpu", model_kwargs=model_kwargs, **retry_extra
            )
    except Exception:
        if device == "cpu":
            raise
        logger.exception("Модель не загрузилась на %s, повторяем на CPU", device)
        model = SentenceTransformer(
            load_name, device="cpu", model_kwargs=model_kwargs, **extra
        )
    model.max_seq_length = int(max_seq_length)
    return model


def get_spacy():
    global _SPACY_MODEL_KEY
    from app.config import settings

    key = str(settings.spacy_model_name)
    if _MODELS["nlp"] is not None and _SPACY_MODEL_KEY == key:
        return _MODELS["nlp"]
    with _LOAD_LOCK:
        if _MODELS["nlp"] is not None and _SPACY_MODEL_KEY == key:
            return _MODELS["nlp"]
        try:
            import spacy

            logger.info("Loading spaCy model: %s", key)
            _MODELS["nlp"] = spacy.load(key)
            _SPACY_MODEL_KEY = key
        except Exception:
            logger.exception("spaCy model load failed")
            return None
    return _MODELS["nlp"]


def get_emotion_pipeline():
    def load():
        from app.config import settings

        return _load_transformers_pipeline(
            "text-classification",
            settings.active_sentiment_model_name,
            revision=settings.active_sentiment_model_revision or None,
            top_k=None,
        )

    return _get_variant("emotion", load)


def get_embedding_model():
    """EmbeddingGemma 2 для поиска, интересов и риска; вариант по устройству."""

    def load():
        from app.config import settings

        logger.info("Loading embedding model: %s", settings.embedding_model_name)
        return _load_sentence_transformer(
            settings.embedding_model_name,
            int(settings.embedding_max_seq_length),
            revision=settings.embedding_model_revision,
        )

    return _get_variant("embedding", load)


def get_search_text_encoder():
    """Optional Kasya/Giga encoder; не заменяет общий EmbeddingGemma."""

    def load():
        from app.config import settings
        from app.services.search_text import SecondaryTextEncoder

        logger.info("Loading search text encoder: %s", settings.search_text_model_name)
        model = _load_sentence_transformer(
            settings.search_text_model_name,
            int(settings.search_text_max_seq_length),
            revision=settings.search_text_model_revision,
            trust_remote_code=settings.search_text_trust_remote_code,
        )
        return SecondaryTextEncoder(
            model,
            query_prompt=settings.search_text_query_prompt,
            document_prompt=settings.search_text_document_prompt,
            batch_size=int(settings.search_text_batch_size),
            model_name=settings.search_text_model_name,
            revision=settings.search_text_model_revision,
        )

    return _get_variant("search_text", load)


def get_search_reranker():
    """Optional Horizon cross-encoder для shortlist после RRF."""

    def load():
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from app.config import settings
        from app.services import runtime
        from app.services.search_reranker import HorizonReranker

        name = settings.search_reranker_model_name
        revision = settings.search_reranker_model_revision or None
        logger.info("Loading search reranker: %s", name)
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(
            name,
            revision=revision,
            torch_dtype=runtime.torch_dtype() or torch.float32,
        )
        try:
            model.to(runtime.device())
        except Exception:
            logger.exception("Reranker .to(%s) failed, using CPU", runtime.device())
            model.to("cpu")
        model.eval()
        return HorizonReranker(
            tokenizer,
            model,
            device=str(next(model.parameters()).device),
            max_seq_length=int(settings.search_reranker_max_seq_length),
            batch_size=int(settings.search_reranker_batch_size),
            model_name=name,
            revision=settings.search_reranker_model_revision,
        )

    return _get_variant("search_reranker", load)


def embedding_media_support() -> bool:
    """Умеет ли текущий embedding-инстанс лениво кодировать медиа.

    TextEmbedder остаётся одним инстансом на всё: зрение/аудио добавляются к
    его текстовому бэкбону при первом медиа-запросе. `text` режим запрещает
    эту загрузку независимо от возможностей чекпоинта.
    """
    from app.services import runtime

    model = _current_model("embedding")
    if runtime.embedding_modalities() == "text":
        return False
    return bool(getattr(model, "supports_media", False))


def release_embedding() -> None:
    """Выгрузить общую embedding-модель перед LLM-стадией.

    Нужно для последовательного quality-режима: 2B-адъюдикатор (~4 ГБ) не
    влезает на GPU вместе с EmbeddingGemma (~1.1 ГБ) и GLiNER. После
    выгрузки поиск/интересы загрузят модель лениво при следующем запросе.
    """
    import gc

    try:
        from app.services import risk_embed

        risk_embed.release()
    except Exception:
        logger.exception("Risk embed release failed")
    release_role("embedding")
    release_role("risk_embed")
    # Optional search models also must not sit next to a 2B quality LLM.
    release_role("search_text")
    release_role("search_reranker")
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def get_laya_agent():
    """Laya для стиля/legacy; singleton key живёт в services.laya_decide."""
    try:
        from app.services import laya_decide

        agent = laya_decide.get_laya_agent()
        _MODELS["laya"] = agent
        return agent
    except Exception:
        logger.exception("Laya model load failed")
        return None


def get_risk_embed():
    """Текстовый EmbeddingGemma 2 — семантическая близость к якорям категорий.

    270M текстовый бэкбон, 768d, 100+ языков, ~1.1 ГБ в fp32,
    ~124 мс/сообщение на CPU. Медиа-энкодеры не грузятся.
    Слой ставит вердикт вместе с GLiNER: словарь лишь отбирает сообщения
    (services/risk.py). Недоступность → None → категории считаются без него.

    Когда чекпоинт совпадает с общим embedding-чекпоинтом (по умолчанию так
    и есть), возвращается ТОТ ЖЕ инстанс: держать две копии одной модели ради
    двух промптов незачем — это лишние ~1.1 ГБ. Отдельная загрузка остаётся
    только для случая явного `RISK_EMBED_MODEL=<другой чекпоинт>`.
    """
    from app.config import settings

    if (
        settings.risk_embed_model_name == settings.embedding_model_name
        and settings.risk_embed_model_revision == settings.embedding_model_revision
    ):
        return get_embedding_model()

    def load():
        logger.info("Loading risk embedding model: %s", settings.risk_embed_model_name)
        return _load_sentence_transformer(
            settings.risk_embed_model_name,
            int(settings.risk_embed_max_seq_length),
            revision=settings.risk_embed_model_revision,
        )

    return _get_variant("risk_embed", load)


def _move_model_to_device(model):
    """Перенести модель на GPU, если он выбран. Безопасно при любой ошибке."""
    from app.services import runtime

    if not runtime.is_gpu():
        return model
    to = getattr(model, "to", None)
    if to is None:
        logger.warning("Model has no .to(device) — остаётся на CPU")
        return model
    try:
        moved = to(runtime.device())
        # nn.Module.to() возвращает себя, но сторонние обёртки могут вернуть
        # None — тогда оставляем исходный объект, а не теряем модель.
        model = moved if moved is not None else model
        logger.info("Model moved to %s", runtime.device())
    except Exception:
        logger.exception("Model .to(cuda) failed — остаётся на CPU")
    return model


def get_risk_gliner():
    """Zero-shot классификатор категорий риска; вариант по compute fingerprint."""

    def load():
        from app.config import settings

        logger.info("Loading GLiNER Guard model: %s", settings.risk_gliner_model_name)
        from gliner2 import AutoExtractor

        try:
            model = AutoExtractor.from_pretrained(
                settings.risk_gliner_model_name,
                revision=settings.risk_gliner_model_revision or None,
            )
        except Exception:
            logger.exception("AutoExtractor failed, trying legacy GLiNER2 loader")
            from gliner2 import GLiNER2

            model = GLiNER2.from_pretrained(
                settings.risk_gliner_model_name,
                revision=settings.risk_gliner_model_revision or None,
            )
        if str(getattr(settings, "risk_gliner_device", "auto")).lower() == "cpu":
            try:
                model.to("cpu")
            except Exception:
                logger.exception("GLiNER: не удалось перевести на CPU")
        else:
            model = _move_model_to_device(model)
        logger.info(
            "Risk GLiNER loaded: %s (%s)",
            settings.risk_gliner_model_name,
            type(model).__name__,
        )
        return model

    return _get_variant("risk_gliner", load)


def get_model(name: str):
    """Единая точка доступа: get_model("laya"|"emotion"|"embedding"|"nlp"|"risk_embed"|"risk_gliner")."""
    mapping = {
        "nlp": get_spacy,
        "emotion": get_emotion_pipeline,
        "embedding": get_embedding_model,
        "laya": get_laya_agent,
        "risk_embed": get_risk_embed,
        "risk_gliner": get_risk_gliner,
        "search_text": get_search_text_encoder,
        "search_reranker": get_search_reranker,
    }
    if name not in mapping:
        raise KeyError(f"Unknown model: {name}")
    result = mapping[name]()
    try:
        import app.services.analysis as _analysis

        if hasattr(_analysis, "_MODELS") and name in _analysis._MODELS:
            _analysis._MODELS[name] = result
    except Exception:
        pass
    return result
