"""Фоновые задачи анализа: вместо «зависшего» запроса — стадия, процент, время.

Зачем: `/telegram/analyze` на большом экспорте считается десятки секунд
(замер: 291.8 с на реальном профиле, 31k сообщений). Пока один запрос висит,
клиент не знает, жив ли сервер, и показывает одну строку текста. Здесь анализ
запускается задачей, а клиент опрашивает её состояние: какая стадия идёт,
сколько процентов пройдено, сколько секунд прошло.

Устройство:

- `AnalysisJob` — состояние одной задачи; меняется и из event loop (старт,
  финал), и из рабочего потока (`perf.stage` сообщает о стадиях). Поэтому
  внутри `threading.Lock`, а не asyncio-примитив: callback приходит из потока.
- `create_job/get_job` — реестр в памяти процесса с TTL. После перезапуска
  бэкенда задачи исчезают, как и кэш профилей (`services/cache.py`).
- Прогресс — сумма весов завершённых стадий. Веса грубые (по замерам
  `meta.timingsMs`), точность здесь не нужна: важно, что полоса двигается и
  не откатывается назад. Вложенные стадии (`risk.embed`, `laya.*`) двигают
  подпись, а доля внутри стадии (`perf.report_progress`) — процент: иначе
  полоса стояла бы на одной цифре десятки секунд.

Задача сама ничего не решает: вердикты по-прежнему считает `analysis.py`.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Веса стадий верхнего уровня. Замеры (31k сообщений, CPU 12 ядер):
# style (Laya) ~55 с, risk ~20 с, интересы ~1.3 с на 290 сообщениях,
# profile.llm в quality-режиме — ещё один длинный шаг. Проценты нужны как
# индикатор движения, а не как обещание точного времени. interests включены
# по умолчанию (INTERESTS_ENABLED=1), поэтому имеют ненулевой вес.
STAGE_WEIGHTS: dict[str, int] = {
    "preprocess": 4,
    "emotions": 4,
    "keywords": 2,
    "interests": 10,
    "patterns": 2,
    "demographics": 4,
    "risk": 25,
    "style": 25,
    "occupation": 2,
    "activity": 2,
    "location": 2,
    "profile.llm": 10,
    "timezone": 1,
    "identifiers": 1,
    "links": 1,
    "sources": 1,
    "report": 2,
    "document": 2,
}

_TOTAL_WEIGHT = sum(STAGE_WEIGHTS.values()) or 1

# Для профиля чата персональные стадии не вызываются. Риск остаётся:
# он проверяет категории в сообщениях, но не приписывает их одному участнику.
CHAT_STAGE_WEIGHTS: dict[str, int] = {
    "preprocess": 10,
    "emotions": 12,
    "keywords": 5,
    "interests": 19,
    "patterns": 8,
    "activity": 8,
    "risk": 29,
    "sources": 4,
    "report": 3,
    "document": 2,
}

# Доля стадии верхнего уровня, которую занимает вложенная стадия. Модули
# сообщают «своя доля 0..1» (`perf.report_progress`), и без этой карты отметки
# эмбеддинг-слоя и GLiNER спорили бы за одну шкалу. Замеры (31k сообщений):
# в стадии risk эмбеддинги — примерно треть, модель — остальное.
SUBSTAGE_SHARES: dict[str, tuple[float, float]] = {
    "risk.embed": (0.0, 0.2),
    "risk.gliner": (0.2, 0.5),
    "risk.guard": (0.5, 0.65),
    "risk.llm": (0.65, 1.0),
}

# Подписи для UI. Вложенные стадии важны не меньше: «Проверяем кандидатов
# моделью GLiNER» объясняет, почему на этой секунде медленно.
STAGE_LABELS: dict[str, str] = {
    "preprocess": "Нормализуем текст",
    "emotions": "Считаем тональность и грубость",
    "keywords": "Считаем ключевые слова",
    "interests": "Ищем интересы по переписке",
    "interests.cluster": "Кластеризуем сообщения по темам",
    "interests.channels": "Смотрим тематику подписок",
    "patterns": "Ищем речевые паттерны",
    "demographics": "Определяем пол и возраст",
    "risk": "Проверяем категории риска",
    "risk.embed": "Сравниваем сообщения с категориями риска",
    "risk.gliner": "Проверяем сообщения по категориям",
    "risk.guard": "Сверяем спорные сообщения с политикой безопасности",
    "risk.llm": "Проверяем, о своём ли действии речь",
    "style": "Оцениваем стиль общения",
    "laya.predict_full": "Оцениваем стиль общения",
    "laya.choice_full": "Оцениваем стиль общения",
    "laya.noul_full": "Оцениваем стиль общения",
    "occupation": "Извлекаем занятость из текста",
    "activity": "Строим профиль активности",
    "location": "Определяем местоположение",
    "profile.llm": "Проверяем профиль по цитатам",
    "timezone": "Определяем часовой пояс",
    "identifiers": "Ищем контакты и ссылки",
    "links": "Разбираем ссылки и ресурсы",
    "report": "Собираем текстовый отчёт",
    "document": "Оформляем итоговый документ",
    "sources": "Связываем выводы с сообщениями",
    "evidence": "Подбираем цитаты-подтверждения",
    "evidence.keywords": "Подбираем цитаты-подтверждения",
    "evidence.embeddings": "Сравниваем сообщения с цитатами",
    "evidence.keyword_match": "Подбираем цитаты-подтверждения",
    "interests.cosine": "Сравниваем интересы с текстом",
}

# Сколько задач держим и как долго. Клиент опрашивает задачу раз в секунду,
# поэтому старые записи нужны только для «вернуться на вкладку позже».
JOB_TTL_SECONDS = 30 * 60
JOB_KEEP = 20

_JOBS: dict[str, "AnalysisJob"] = {}
_JOBS_LOCK = threading.Lock()


@dataclass
class AnalysisJob:
    """Состояние одной задачи анализа. Все изменения — под `lock`."""

    id: str
    status: str = "queued"  # queued | running | done | error
    stage: str = ""
    stage_label: str = "В очереди на расчёт"
    progress: float = 0.0
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    # Итоговый DOCX формируется в той же задаче, что и профиль. Base64 удобен
    # для JSON-опроса задачи; браузер сразу превращает его в Blob и сохраняет
    # в IndexedDB. Отдельный тяжёлый анализ ради файла больше не запускается.
    document: dict[str, Any] | None = None
    document_error: str | None = None
    compute_selection: Any | None = None
    scope: str = "user"
    weights: dict[str, int] = field(default_factory=lambda: dict(STAGE_WEIGHTS))
    _completed_weight: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # --- переходы состояния (вызываются из разных потоков) ---

    def waiting(self, reason: str = "Ждём, пока завершится другой анализ") -> None:
        with self.lock:
            if self.status in {"done", "error"}:
                return
            self.status = "queued"
            self.stage_label = reason

    def start(self) -> None:
        with self.lock:
            if self.status in {"done", "error"}:
                return
            self.status = "running"
            self.started_at = self.started_at or time.time()
            self.stage_label = "Готовим сообщения к анализу"

    def on_stage(self, name: str, phase: str, fraction: float = 0.0) -> None:
        """Callback для `perf.stage_listener` (рабочий поток)."""
        with self.lock:
            if self.status in {"done", "error"}:
                return
            if phase == "start":
                if name in self.weights:
                    self.stage = name
                    self.stage_label = STAGE_LABELS.get(name, name)
                    if self.scope == "chat" and name == "interests":
                        self.stage_label = "Ищем темы обсуждений"
                    elif self.scope == "chat" and name == "activity":
                        self.stage_label = "Строим активность чата"
                    elif self.scope == "chat" and name == "sources":
                        self.stage_label = "Связываем выводы с сообщениями"
                else:
                    # Вложенная стадия: процент не двигаем, но подпись уточняем.
                    self.stage_label = STAGE_LABELS.get(name, self.stage_label)
                return
            if phase == "progress":
                # Доля внутри текущей стадии: длинные шаги не выглядят замершими.
                weight = self.weights.get(self.stage) or self.weights.get(name)
                if weight is None:
                    return
                low, high = SUBSTAGE_SHARES.get(name, (0.0, 1.0))
                share = low + (high - low) * fraction
                done = self._completed_weight + weight * share
                self.progress = max(self.progress, min(0.99, done / (sum(self.weights.values()) or 1)))
                return
            weight = self.weights.get(name)
            if weight is None:
                return
            self._completed_weight += weight
            self.progress = max(self.progress, min(0.99, self._completed_weight / (sum(self.weights.values()) or 1)))
            if self.stage == name:
                self.stage = ""

    def finish(
        self,
        result: dict[str, Any],
        document: dict[str, Any] | None = None,
        document_error: str | None = None,
    ) -> None:
        with self.lock:
            self.result = result
            self.document = document
            self.document_error = document_error
            self.status = "done"
            self.progress = 1.0
            self.stage = ""
            self.stage_label = "Готово"
            self.finished_at = time.time()

    def fail(self, message: str) -> None:
        with self.lock:
            self.status = "error"
            self.error = message or "Ошибка расчёта профиля: сервер не вернул описание ошибки"
            self.stage_label = "Ошибка расчёта"
            self.finished_at = time.time()

    # --- чтение ---

    @property
    def elapsed_ms(self) -> int:
        start = self.started_at or self.created_at
        end = self.finished_at or time.time()
        return max(0, round((end - start) * 1000))

    def snapshot(self) -> dict[str, Any]:
        """Копия состояния для ответа API (результат отдаём целиком, если готов)."""
        with self.lock:
            data: dict[str, Any] = {
                "jobId": self.id,
                "status": self.status,
                "stage": self.stage,
                "stageLabel": self.stage_label,
                "progress": round(float(self.progress), 3),
                "elapsedMs": self.elapsed_ms,
                "error": self.error,
                "scope": self.scope,
            }
            if self.compute_selection is not None:
                data["computeRequested"] = self.compute_selection.requested
                data["computeMode"] = self.compute_selection.mode
                data["computeFallbackReason"] = self.compute_selection.fallback_reason
            if self.result is not None:
                data["profile"] = self.result
            if self.document is not None:
                data["document"] = self.document
            if self.document_error:
                data["documentError"] = self.document_error
            return data


def create_job(compute_selection: Any | None = None, scope: str = "user") -> AnalysisJob:
    """Зарегистрировать задачу и вернуть её."""
    chat_scope = scope == "chat"
    job = AnalysisJob(
        id=uuid.uuid4().hex,
        compute_selection=compute_selection,
        scope="chat" if chat_scope else "user",
        weights=dict(CHAT_STAGE_WEIGHTS if chat_scope else STAGE_WEIGHTS),
    )
    with _JOBS_LOCK:
        _prune_locked()
        _JOBS[job.id] = job
    return job


def get_job(job_id: str) -> AnalysisJob | None:
    with _JOBS_LOCK:
        return _JOBS.get(str(job_id or ""))


def _prune_locked() -> None:
    """Убрать просроченные и лишние задачи. Вызывается под `_JOBS_LOCK`."""
    now = time.time()
    expired = [
        job_id
        for job_id, job in _JOBS.items()
        if job.finished_at and now - job.finished_at > JOB_TTL_SECONDS
    ]
    for job_id in expired:
        _JOBS.pop(job_id, None)
    if len(_JOBS) <= JOB_KEEP:
        return
    # Сначала самые старые завершённые: незавершённую задачу не выбрасываем.
    finished = sorted(
        (job for job in _JOBS.values() if job.finished_at),
        key=lambda job: job.finished_at or 0.0,
    )
    for job in finished[: max(0, len(_JOBS) - JOB_KEEP)]:
        _JOBS.pop(job.id, None)
