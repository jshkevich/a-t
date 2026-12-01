import logging
from functools import lru_cache

from sentence_transformers import util

from app.config import settings

logger = logging.getLogger(__name__)


# Совместимость: раньше здесь были собственные загрузчики. Теперь источник
# правды — services/model_registry: он один знает про режим CPU/GPU, устройство
# и dtype. Дублировать загрузку нельзя — иначе часть кода тихо останется на
# CPU при включённом GPU. Обёртки с lru_cache сохранены: на них опирается
# reset_models().
@lru_cache(maxsize=1)
def get_emotion_pipeline():
    from app.services.model_registry import get_emotion_pipeline as _load

    logger.info("Emotion model via registry: %s", settings.active_sentiment_model_name)
    return _load()


@lru_cache(maxsize=1)
def get_embedding_model():
    from app.services.model_registry import get_embedding_model as _load

    logger.info("Embedding model via registry: %s", settings.embedding_model_name)
    return _load()


def cosine_similarity(a, b) -> float:
    return float(util.cos_sim(a, b).item())
