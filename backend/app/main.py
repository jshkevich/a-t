import asyncio
import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import settings
from app.services.model_registry import get_embedding_model, get_emotion_pipeline

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)


def _warmup_blocking() -> None:
    """Тяжёлый прогрев (скачивание + inference) — только в фоновой задаче."""
    started = perf_counter()
    logger.info("Model warmup started (emotion + embedding + risk guard)")
    try:
        emotion_pipe = get_emotion_pipeline()
        if emotion_pipe:
            logger.info("Emotion model warmup OK")
        else:
            logger.warning("Emotion model warmup skipped/fallback")
    except Exception:
        logger.exception("Emotion model warmup failed")
    try:
        embedding_model = get_embedding_model()
        embedding_model.encode(["warmup"], normalize_embeddings=True)
        logger.info("Embedding model warmup OK")
    except Exception:
        logger.exception("Embedding model warmup failed")

    if settings.llm_preload_on_startup and settings.llm_enabled:
        try:
            from app.services.llm import get_llm

            get_llm()
        except Exception:
            logger.exception("LLM preload failed")
    # Эмбеддинг-слой риска (EmbeddingGemma 2, текстовый бэкбон): нужен на
    # каждом запросе, поэтому греем заранее — иначе первый анализ платит
    # ~5–10 с за загрузку из кэша. ~1.1 ГБ fp32, влезает вместе с остальными.
    if settings.risk_embed_enabled and settings.risk_embed_preload_on_startup:
        try:
            from app.services import risk_embed
            from app.services.model_registry import get_risk_embed

            if get_risk_embed() is not None:
                risk_embed.score(["прогрев"])
                logger.info("Risk embed model warmup OK")
        except Exception:
            logger.exception("Risk embed model warmup failed")
    # GLiNER Guard: загрузка ~30 с и ~1.2 ГБ RAM. Прогревать на старте нельзя:
    # до первого запроса он занимал бы память рядом с остальными моделями
    # (в 7.4 ГБ VM это приводило к OOM). Включается флагом.
    if settings.risk_gliner_enabled and settings.risk_gliner_preload_on_startup:
        try:
            from app.services.model_registry import get_risk_gliner

            if get_risk_gliner():
                logger.info("Risk guard model warmup OK")
        except Exception:
            logger.exception("Risk guard model warmup failed")
    elapsed_ms = round((perf_counter() - started) * 1000)
    logger.info("Model warmup finished in %sms", elapsed_ms)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Backend startup initiated")
    if settings.warmup_models_on_startup:
        # Не блокируем старт: сервер сразу принимает запросы (/health, /models/status),
        # модели догреваются в фоне. Отключение: WARMUP_MODELS=0
        asyncio.create_task(asyncio.to_thread(_warmup_blocking))
        logger.info("Model warmup scheduled in background")
    else:
        logger.info("Model warmup disabled by config")
    yield
    logger.info("Backend shutdown complete")


app = FastAPI(title="Telegram Semantic Profiler API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

