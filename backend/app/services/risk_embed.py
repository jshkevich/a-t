"""Уровень 1 каскада: семантическая близость к описаниям категорий.

Модель: **EmbeddingGemma 2** (Google, Apache 2.0, 740M всего: текстовый
бэкбон 270M + зрение 170M + аудио 300M, 768d, 100+ языков). Проект грузит
только текст через `services/text_embedder.py` (`AutoModel`, transformers
>=5.22); медиа-энкодеры не нужны и не загружаются.

Зачем слой нужен, если уже есть словарь и GLiNER:
- словарь видит только известные термины («закладка», «казино»), а GLiNER
  работает по кандидатам словаря — то есть оба не видят сообщение, где нет
  ни одного словарного слова. Эвфемизмы («принимаю переводы на карту за
  процент», «привёз из зоны пару железок») проходят мимо обоих;
- эмбеддинги ловят именно смысловую близость к описанию категории и стоят
  ~124 мс/сообщение на CPU — дешевле GLiNER в 7 раз, поэтому работают по
  ВСЕМ авторским сообщениям, а не только по кандидатам;
- вместе с GLiNER слой может ставить вердикт, но **по умолчанию выключен
  для вердикта** (`RISK_EMBED_ENABLED=0`): он меряет тему, а не участие
  автора. В эксперименте категория вне словаря требует согласия эмбеддинга
  и GLiNER; словарь в решении не участвует, он только отбирает сообщения
  на проверку (`risk_rules.candidate_messages`).

Как считается score (подбор по числам — `tools/risk_embed_probe.py`):
- якоря категории — короткие фразы участия («продаю мефедрон, пишите в
  личку»), а не названия темы: близость к теме ловит новости и фильмы;
- сленг тоже задаётся якорями («купил закладку с наркотиком»), иначе модель
  не связывает жаргон с категорией: в замере «купил закладку на казанской»
  без такого якоря давал 0, с якорем — 0.63;
- нейтральные якоря — тот же бытовой каркас («купил продукты», «перевёл маме
  деньги»), но без запрещённого содержания: они забирают на себя фон;
  неоднозначные бытовые фразы («купил книгу с закладкой») вынесены туда же,
  чтобы «закладка» в книге не становилась вердиктом;
- близость считается как среднее по трём лучшим якорям категории (top-3), а
  не по одному максимуму: один случайно близкий якорь не должен решать;
- score = clip((top3_cos − floor) / span), но только если категория выигрывает
  у нейтральных якорей на margin_min. Абсолютный cosine без второй проверки
  даёт ложные срабатывания, а чистый margin — тоже: у коротких бытовых фраз
  («не могу дозвониться до брата») он всплывает до +0.18;
- у сообщения остаётся одна, самая близкая категория: эмбеддинг меряет тему
  и иначе выдаёт 1.0 сразу нескольким категориям.

Пороги пересчитаны 2026-11-07 под текстовый EmbeddingGemma 2
(`services/text_embedder.py`): floor=0.74, span=0.14, margin_min=0.01,
min_score=0.75. У модели высокий базовый cosine (0.80–0.92), поэтому решение
даёт margin, а не абсолютная близость. На 12 своих риск-сообщениях и 37
бытовых: 9/12 попаданий, 3/37 ложных при лучшем F1 0.83 по сетке. Это не
калибровка на разметке — размеченной выборки нет, наборы написаны вручную.
Пересчитать: `tools/risk_embed_probe.py --calibrate`.

Границы (осознанные, не «недоделки»):
- словарь в вердикте не участвует: score слоя — самостоятельный сигнал, вместе
  с GLiNER он задаёт confidence (вес в config.py), порог отсекает слабые;
- floor/span/margin_min подобраны на собственных примерах — это формула,
  а не калиброванная вероятность; переобучаются в backend/eval;
- модель меряет ТЕМУ, а не намерение: «смотрел фильм про наркоторговцев»
  останется близким к категории, гасит такие случаи только новостной
  контекст (risk_rules.context) и порог.
"""

from __future__ import annotations

import hashlib
import json
import logging

import numpy as np

from app.config import settings
from app.services.perf import report_progress

logger = logging.getLogger(__name__)

# Кэш матриц якорей: пересчитывать эмбеддинги 100+ фраз на каждый запрос
# незачем. Привязан к id модели, policy и prompt — после выгрузки модели или
# смены политики/префикса кэш пересоберётся.
_ANCHOR_CACHE: dict | None = None


def _encode(model, texts: list[str]) -> np.ndarray:
    """Нормализованные эмбеддинги с промптом классификации/близости."""
    prompt = str(settings.risk_embed_prompt)
    vectors = model.encode(
        [prompt + text for text in texts],
        batch_size=int(settings.risk_embed_batch_size),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def _encode_messages(model, texts: list[str]) -> np.ndarray:
    """Эмбеддинги сообщений пачками — с отметкой хода для полосы прогресса.

    Стадия на большой переписке идёт секунды, а на 31k сообщений — десятки
    секунд. Дробление не меняет результат (сообщения независимы), но даёт
    промежуточные отметки, чтобы UI не показывал застывший процент.
    """
    total = len(texts)
    # Пачка — не меньше одного batch_size и не крупнее 1/8 выборки: иначе на
    # 150 сообщениях прогресс уместился бы в две отметки.
    chunk = max(int(settings.risk_embed_batch_size), -(-total // 8))
    parts: list[np.ndarray] = []
    for start in range(0, total, chunk):
        part = texts[start : start + chunk]
        parts.append(_encode(model, part))
        report_progress(min(1.0, (start + len(part)) / total))
    return np.vstack(parts)


def _anchor_matrix(model) -> dict | None:
    """Матрицы якорей категорий и нейтральных якорей (кэш на процесс)."""
    global _ANCHOR_CACHE

    from app.services.risk_rules import load_policy

    policy = load_policy()
    signature_raw = json.dumps(
        {
            "policy": policy,
            "prompt": str(settings.risk_embed_prompt),
            "model": str(settings.risk_embed_model_name),
            "revision": str(settings.risk_embed_model_revision),
        },
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")
    signature = hashlib.sha256(signature_raw).hexdigest()
    if (
        _ANCHOR_CACHE is not None
        and _ANCHOR_CACHE.get("model_id") == id(model)
        and _ANCHOR_CACHE.get("signature") == signature
    ):
        return _ANCHOR_CACHE

    categories = policy.get("categories", [])
    neutral = [str(item) for item in policy.get("neutralAnchors", []) or []]

    per_category: dict[str, np.ndarray] = {}
    for category in categories:
        phrases = [str(item) for item in category.get("anchorPhrases", []) or []]
        if phrases:
            per_category[str(category["id"])] = _encode(model, phrases)
    if not per_category:
        logger.info("Risk embed: в политике нет anchorPhrases — слой выключен")
        return None

    neutral_matrix = _encode(model, neutral) if neutral else None
    _ANCHOR_CACHE = {
        "model_id": id(model),
        "signature": signature,
        "categories": per_category,
        "neutral": neutral_matrix,
    }
    return _ANCHOR_CACHE


def _select_indexes(total: int, cap: int) -> list[int]:
    """Индексы для кодирования: все, если влезают в cap, иначе равномерно.

    Равномерная выборка, а не первые N: риск-сообщения размазаны по
    переписке, отрезать хвост значит систематически терять их.
    """
    if total <= 0:
        return []
    if cap <= 0 or total <= cap:
        return list(range(total))
    step = total / float(cap)
    return sorted({int(i * step) for i in range(cap)})


def score(messages: list[str], indexes: list[int] | None = None) -> dict[str, dict[int, float]]:
    """Оценки категорий для выбранных сообщений.

    Возвращает {category_id: {message_index: score}} в диапазоне 0..1.
    Пустой dict, если модель недоступна (graceful degradation, как у GLiNER).
    """
    if not messages:
        return {}

    from app.services.model_registry import get_risk_embed

    model = get_risk_embed()
    if model is None:
        return {}

    if indexes is None:
        indexes = _select_indexes(len(messages), int(settings.risk_embed_max_messages))
    if not indexes:
        return {}

    texts = [str(messages[i] or "")[:400] for i in indexes]
    if not any(text.strip() for text in texts):
        return {}

    anchors = _anchor_matrix(model)
    if not anchors:
        return {}

    try:
        message_vectors = _encode_messages(model, texts)
    except Exception:
        logger.exception("Risk embed: кодирование сообщений упало")
        return {}

    min_score = float(settings.risk_embed_min_score)
    floor = float(settings.risk_embed_cos_floor)
    span = max(1e-6, float(settings.risk_embed_cos_span))
    margin_min = float(settings.risk_embed_margin_min)
    topk = max(1, min(int(settings.risk_embed_topk), 5))

    neutral_similarity = None
    if anchors["neutral"] is not None:
        neutral_matrix = anchors["neutral"]
        k = min(topk, neutral_matrix.shape[0])
        neutral_similarity = np.sort(message_vectors @ neutral_matrix.T, axis=1)[:, -k:].mean(axis=1)

    scores: dict[str, dict[int, float]] = {}
    for category_id, matrix in anchors["categories"].items():
        similarity = message_vectors @ matrix.T
        k = min(topk, matrix.shape[0])
        similarity = np.sort(similarity, axis=1)[:, -k:].mean(axis=1)
        margin = similarity - neutral_similarity if neutral_similarity is not None else similarity
        raw = np.clip((similarity - floor) / span, 0.0, 1.0)
        raw = np.where(margin >= margin_min, raw, 0.0)
        for position, value in enumerate(raw):
            value = float(value)
            if value >= min_score:
                scores.setdefault(category_id, {})[indexes[position]] = round(value, 4)
    return _best_per_message(scores)


def _best_per_message(
    scores: dict[str, dict[int, float]]
) -> dict[str, dict[int, float]]:
    """Оставить у каждого сообщения одну, самую близкую категорию.

    Эмбеддинг меряет тему целиком и легко даёт 1.0 сразу нескольким
    категориям: «продадим твои данные» одновременно похоже на мошенничество,
    финансовую схему и порнографию. Вердикт должен быть один — самый
    сильный; остальные категории, если они действительно есть, подтвердит
    словарь или GLiNER. Это снижает кросс-категорийные ложные срабатывания,
    не отнимая у модели возможности найти категорию, которой нет в словаре.
    """
    best: dict[int, tuple[str, float]] = {}
    for category_id, bucket in scores.items():
        for index, value in bucket.items():
            index = int(index)
            value = float(value)
            previous = best.get(index)
            if previous is None or value > previous[1]:
                best[index] = (category_id, value)
    filtered: dict[str, dict[int, float]] = {}
    for index, (category_id, value) in best.items():
        filtered.setdefault(category_id, {})[index] = value
    return filtered


def release() -> None:
    """Выгрузить модель из памяти (флаг risk_embed_release_after_use)."""
    global _ANCHOR_CACHE
    _ANCHOR_CACHE = None

    import gc

    try:
        from app.config import settings
        from app.services.model_registry import release_role

        released = release_role("risk_embed")
        shared = (
            settings.risk_embed_model_name == settings.embedding_model_name
            and settings.risk_embed_model_revision == settings.embedding_model_revision
        )
        if shared:
            released = release_role("embedding") or released
        if released:
            logger.info("Risk embed model released from memory")
    except Exception:
        logger.exception("Risk embed release failed")
    try:
        gc.collect()
    except Exception:
        pass


__all__ = ["score", "release"]
