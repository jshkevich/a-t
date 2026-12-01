"""Per-request scope: тайминги стадий + защита от повторного счёта.

Никакой логики профилирования: только измерение и мемо на один запрос.
Зачем:

1. Тайминги видны в ответе API (`AnalysisMeta.timingsMs`), а не только в
   логах — иначе «быстрее/медленнее» нечем доказать.
2. `_build_profile_signal_context` считается из интересов И из занятости;
   мемо в рамках запроса убирает второе вычисление целиком.

Использование:

    from app.services.perf import request_scope, stage

    with request_scope() as scope:
        with stage("evidence"):
            ctx = memo_get("signal_context", lambda: _build(...))
        response.meta.timingsMs = dict(scope.timings)

Вложенные стадии суммируются, повторные вызовы с одним именем — тоже.
Вне `request_scope()` все хелперы остаются no-op и просто считают.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable

logger = logging.getLogger(__name__)


# Слушатель стадий: нужен фоновым задачам (services/jobs.py), чтобы UI видел,
# что именно сейчас считается, а не одну неподвижную строку. Живёт в
# ContextVar, поэтому `asyncio.to_thread` переносит его в рабочий поток, а
# параллельные запросы не мешают друг другу.
_STAGE_LISTENER: ContextVar[Callable[[str, str], None] | None] = ContextVar(
    "stage_listener", default=None
)

# Стек открытых стадий: по нему `report_progress` понимает, к какой стадии
# относится доля, не требуя передавать имя руками.
_STAGE_STACK: ContextVar[tuple[str, ...]] = ContextVar("stage_stack", default=())


@dataclass
class RequestScope:
    """Состояние одного запроса: накопленные тайминги и мемо."""

    timings: dict[str, int] = field(default_factory=dict)
    memo: dict[str, object] = field(default_factory=dict)


_SCOPE: ContextVar[RequestScope | None] = ContextVar("request_scope", default=None)


def current_scope() -> RequestScope | None:
    return _SCOPE.get()


@contextmanager
def request_scope():
    """Открыть scope на время одного анализа. Вложенные scope не мешают."""
    scope = RequestScope()
    token = _SCOPE.set(scope)
    try:
        yield scope
    finally:
        _SCOPE.reset(token)


@contextmanager
def stage_listener(callback: Callable[..., None]):
    """Сообщать callback(имя, фаза, доля) о ходе каждой стадии.

    Фаза — "start", "end" или "progress" (доля 0..1 внутри стадии). Ошибки
    слушателя не должны ломать анализ.
    """
    token = _STAGE_LISTENER.set(callback)
    try:
        yield
    finally:
        _STAGE_LISTENER.reset(token)


def _notify(name: str, phase: str, fraction: float = 0.0) -> None:
    callback = _STAGE_LISTENER.get()
    if callback is None:
        return
    try:
        callback(name, phase, fraction)
    except Exception:  # pragma: no cover - слушатель не влияет на расчёт
        logger.debug("stage listener failed on %s/%s", name, phase, exc_info=True)


def report_progress(fraction: float) -> None:
    """Сообщить, какая доля текущей стадии пройдена (0..1).

    Нужно длинным стадиям: `style` идёт десятки секунд, и без промежуточных
    отметок полоса прогресса стоит на месте, хотя работа идёт.
    """
    try:
        value = max(0.0, min(1.0, float(fraction)))
    except (TypeError, ValueError):
        return
    stack = _STAGE_STACK.get()
    if not stack:
        return
    _notify(stack[-1], "progress", value)


@contextmanager
def stage(name: str):
    """Замереть стадию. Вне scope — только лог, без накопления."""
    started = perf_counter()
    token = _STAGE_STACK.set(_STAGE_STACK.get() + (name,))
    _notify(name, "start")
    try:
        yield
    finally:
        _notify(name, "end")
        _STAGE_STACK.reset(token)
        elapsed = round((perf_counter() - started) * 1000)
        scope = _SCOPE.get()
        if scope is not None:
            scope.timings[name] = scope.timings.get(name, 0) + elapsed
        logger.debug("stage=%s elapsed_ms=%s", name, elapsed)


def memo_get(key: str, factory: Callable[[], object]):
    """Вернуть значение из мемо текущего запроса, иначе вычислить и запомнить."""
    scope = _SCOPE.get()
    if scope is None:
        return factory()
    if key not in scope.memo:
        scope.memo[key] = factory()
    return scope.memo[key]


def timings_snapshot() -> dict[str, int]:
    scope = _SCOPE.get()
    if scope is None:
        return {}
    return dict(scope.timings)