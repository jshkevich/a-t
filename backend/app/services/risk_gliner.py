"""Уровень 2 каскада риск-детекции: zero-shot модель по произвольным политикам.

Две архитектуры, один контракт `classify() -> {category: {message: score}}`:

- **span** (`hivetrace/gliner-guard-omni`, 307M, Apache-2.0, ru+en) — текущая
  по умолчанию. Схема собирается через `create_schema().classification(...)`,
  ответ приходит из `batch_extract`.
- **boundary** (`fastino/gliner2.5-multi-v1`, 287M, Apache-2.0, мультиязычная) —
  проверенная замена. Метки и порог задаются словарём задачи, ответ даёт
  `batch_classify_text` в виде `[{"risk": [{"label", "confidence"}]}]`.

Замер в этом контейнере (CPU, 12 ядер, короткие сообщения, 46 примеров
`tools/risk_embed_probe.py`):

| модель | мс/сообщение | попаданий в категорию (12) | ложных на бытовых (34) |
|---|---|---|---|
| Guard Omni (span) | 177 | 3 | 3 |
| GLiNER2.5 (boundary) | 89–141 | 8 | 12–17 (порог 0.7) |

GLiNER2.5 находит больше риск-сообщений, но его confidence на бытовом тексте
систематически завышен (0.95–1.0 на «болит голова, выпил таблетку»), поэтому
порог `risk_gliner_min_score` для него нужен свой, а не 0.3 от Guard Omni.
Решение о смене модели — только после прогона `tools/risk_probe.py`.

Модель работает ТОЛЬКО по кандидатам от уровня 0 (см.
risk_rules.candidate_messages): на полной переписке это минуты.
"""

from __future__ import annotations

import logging

from app.config import settings
from app.services.perf import report_progress

logger = logging.getLogger(__name__)

# Метки, у которых нет «родного» аналога в таксономии guard-модели:
# для них задаём собственное краткое описание (zero-shot).
_CUSTOM_LABEL_HINT = {
    "gambling": "казино, ставки, букмекер, выигрыш, бонус",
    "financial_scheme": "обнал, дроп, перевод денег, схема заработка",
}


def _labels() -> dict[str, str]:
    """{category_id: описание метки} для span-схемы GLiNER."""
    from app.services.risk_rules import load_policy

    labels: dict[str, str] = {}
    for category in load_policy().get("categories", []):
        cid = category["id"]
        label = str(category.get("glinerLabel") or cid)
        labels[cid] = _CUSTOM_LABEL_HINT.get(cid, label)
    return labels


def _classify_labels() -> dict[str, str]:
    """{category_id: короткая метка} для boundary-классификации.

    Длинные описания («обнал, дроп, перевод денег, схема заработка»)
    boundary-модель понимает как общую тему и ставит 0.7–0.9 почти любому
    бытовому сообщению — калибровка рассыпается. Короткие существительные
    дают рабочие оценки (замер — в шапке модуля).
    """
    from app.services.risk_rules import load_policy

    labels: dict[str, str] = {}
    for category in load_policy().get("categories", []):
        cid = category["id"]
        labels[cid] = str(
            category.get("classifyLabel")
            or category.get("glinerLabel")
            or cid
        )
    return labels


def _is_boundary(model) -> bool:
    """Boundary-архитектура (GLiNER2.5) отвечает классификацией, а не спанами."""
    architecture = getattr(getattr(model, "config", None), "architecture", None)
    if architecture:
        return str(architecture).strip().lower() == "boundary"
    return hasattr(model, "batch_classify_text")


def _boundary_tasks() -> dict:
    """Словарь задач для `batch_classify_text`."""
    return {
        "risk": {
            "labels": list(_classify_labels().values()),
            "multi_label": True,
            "cls_threshold": float(settings.risk_gliner_cls_threshold),
        }
    }


def _label_scores(value) -> list[tuple[str, float]]:
    """Нормализовать ответ классификации: строка, dict(label→score), список."""
    if value is None:
        return []
    if isinstance(value, str):
        return [(value, 0.0)]
    if isinstance(value, dict):
        if "label" in value:
            label = str(value.get("label") or "")
            confidence = value.get("confidence")
            if confidence is None:
                probabilities = value.get("probabilities")
                if isinstance(probabilities, dict):
                    confidence = probabilities.get(label)
            try:
                score = float(confidence)
            except (TypeError, ValueError):
                score = 0.0
            return [(label, score)] if label else []
        entries: list[tuple[str, float]] = []
        for label, confidence in value.items():
            try:
                entries.append((str(label), float(confidence)))
            except (TypeError, ValueError):
                continue
        return entries
    entries = []
    for item in value:
        entries.extend(_label_scores(item))
    return entries


def _schema(model):
    schema = model.create_schema()
    schema = schema.classification(task="risk", labels=_labels(), multi_label=True)
    return schema


def _merge(
    scores: dict[str, dict[int, float]], results, indexes: list[int]
) -> None:
    """Сложить ответы модели по пачке в общую таблицу {категория: {сообщение: score}}."""
    for position, result in enumerate(results or []):
        if position >= len(indexes):
            break
        message_index = indexes[position]
        for entry in (result or {}).get("risk", []) or []:
            label = str(entry.get("label") or "")
            try:
                confidence = float(entry.get("confidence") or 0.0)
            except (TypeError, ValueError):
                continue
            bucket = scores.setdefault(label, {})
            if confidence > bucket.get(message_index, 0.0):
                bucket[message_index] = confidence


def _merge_boundary(
    scores: dict[str, dict[int, float]], results, indexes: list[int]
) -> None:
    """То же для boundary-модели: метку возвращаем к id категории."""
    reverse = {label: cid for cid, label in _classify_labels().items()}
    for position, result in enumerate(results or []):
        if position >= len(indexes):
            break
        message_index = indexes[position]
        for label, confidence in _label_scores((result or {}).get("risk")):
            cid = reverse.get(label)
            if not cid:
                continue
            bucket = scores.setdefault(cid, {})
            if confidence > bucket.get(message_index, 0.0):
                bucket[message_index] = confidence


def classify(
    messages: list[str],
    indexes: list[int],
    max_chars: int | None = None,
    *,
    raise_on_error: bool = False,
) -> dict[str, dict[int, float]]:
    """Оценка категорий риска для выбранных сообщений.

    Возвращает {category_id: {message_index: score}}. Пустой dict, если модель
    недоступна (graceful degradation — как в остальных модулях реестра).

    messages здесь — уже единицы контекста: сообщение или сегмент. max_chars
    ограничивает длину единицы (сегмент длиннее одиночной реплики).
    raise_on_error=True нужен discovery, чтобы отличить недоступную модель от
    честного пустого ответа; старые вызовы сохраняют graceful degradation.
    """
    if not messages or not indexes:
        return {}

    text_limit = int(max_chars or settings.risk_gliner_text_max_chars)

    from app.services.model_registry import get_risk_gliner

    model = get_risk_gliner()
    if model is None:
        if raise_on_error:
            raise RuntimeError("GLiNER model unavailable")
        return {}
    # Загрузка модели стоит ~29 с (замер в этом контейнере). Отметка после неё
    # показывает UI, что стадия жива, а не встала.
    report_progress(0.08)

    torch = None
    previous_threads = None
    try:
        from app.services import runtime

        if not runtime.is_gpu():
            import torch as _torch

            torch = _torch
            previous_threads = _torch.get_num_threads()
            threads = max(1, int(settings.risk_gliner_threads))
            if previous_threads != threads:
                _torch.set_num_threads(threads)
    except Exception:
        torch = None

    scores: dict[str, dict[int, float]] = {}
    batch_size = max(1, int(settings.risk_gliner_batch_size))
    boundary = _is_boundary(model)
    tasks = _boundary_tasks() if boundary else None
    # Режем кандидатов на части, чтобы полоса прогресса двигалась, а не стояла
    # все 25 с. Замер на 150 сообщениях: дробление стоит 0.3 % (24.9 с против
    # 25.0 с), сообщения независимы, поэтому вердикт не меняется.
    chunk = max(batch_size * 4, 32)
    total = len(indexes)
    schema = None
    try:
        for start in range(0, total, chunk):
            part = indexes[start : start + chunk]
            texts = [str(messages[i] or "")[:text_limit] for i in part]
            if any(texts):
                try:
                    if boundary:
                        results = model.batch_classify_text(
                            texts,
                            tasks,
                            batch_size=batch_size,
                            include_confidence=True,
                        )
                        _merge_boundary(scores, results, part)
                    else:
                        if schema is None:
                            schema = _schema(model)
                        results = model.batch_extract(
                            texts,
                            schemas=schema,
                            batch_size=batch_size,
                            threshold=float(settings.risk_gliner_threshold),
                            include_confidence=True,
                        )
                        _merge(scores, results, part)
                except Exception:
                    logger.exception("GLiNER Guard classification failed")
                    if raise_on_error:
                        raise
                    return {}
            report_progress(0.08 + 0.92 * min(1.0, (start + len(part)) / total))
    finally:
        if torch is not None and previous_threads:
            try:
                torch.set_num_threads(previous_threads)
            except Exception:
                pass

    return scores


def release() -> None:
    """Выгрузить GLiNER из памяти.

    GLiNER в fp32 занимает ~1.2 ГБ. Вместе с Laya и Qwen3 он не влезает
    в 7.4 ГБ VM Docker Desktop — контейнер падает по OOM. Поэтому после
    risk-стадии модель выгружается (конфиг risk_gliner_release_after_use).
    """
    import gc

    try:
        from app.services.model_registry import release_role

        if release_role("risk_gliner"):
            logger.info("Risk guard model released from memory")
    except Exception:
        logger.exception("Risk guard release failed")
    try:
        gc.collect()
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            # Без empty_cache PyTorch держит освобождённые блоки в резерве,
            # и следующая модель (2B-адъюдикатор) снова получает OOM.
            torch.cuda.empty_cache()
    except Exception:
        pass


__all__ = ["classify", "release"]
