"""Laya для стиля общения и legacy API вопросов.

Демография, занятость и интересы сюда не входят: typed-задачи Laya показали
chance-level качество, поэтому пол/возраст/занятость определяются правилами,
а интересы — кластеризацией EmbeddingGemma. Модель физически не генерирует
текст и используется только для стиля и обратной совместимости.

ЗАМЕРЕНО в этом репозитории (Docker, 12 CPU, чанк 3000 симв.):

    1 choice из 6 опций, один чанк       3 783 мс
    1 noul-вопрос, один чанк              3 739 мс
    12 noul-вопросов, один чанк          42 882 мс
    12 noul-вопросов, чанк 300 симв.      4 397 мс

Отсюда: стоимость ~ state_tokens x questions. Пакет noul НЕ батчит — каждый
вопрос заново кроссэнкодит весь state. Утверждения вида «30-70 мс на CPU»
из README модели завышены на 1-2 порядка; верь замерам, а не докстрингам.

Ограничения (см. model card laya + laya-multilingual):
- Базовые чекпоинты zero-shot без файн-тюнинга на нашем домене дают
  среднюю точность (~35-55% на сложных вопросах), на typed-decisions
  около chance (0.34 vs random 0.32). Поэтому Laya не определяет пол,
  возраст, занятость и интересы. Confidence проходит damping-калибровку
  0.15–0.85, а при недоступности модели возвращается None.
- choice держать <= 20 опций (бюджет head 256 токенов).
- MAX_CHUNKS=8: при более длинной истории соседние куски склеиваются и
  берётся ХВОСТ склейки, поэтому ранний период таймлайна в модель не
  попадает. Для пол/занятости это приемлемо (устойчивый портрет), для
  фактов «интерес проявился один раз» — нет; поэтому интересы и ушли
  с этого пути.
- LLM (Qwen3-0.6B, services/llm.py) НЕ трогаем: он нужен для генерации
  связного текста отчёта, чего Laya принципиально не умеет.

API:
    from app.services import laya_decide as L
    L.laya_choice(state, instructions, criteria) -> (best, probs) | None
    L.laya_noul(state, {name: instruction})     -> {name: p} | None
    L.laya_predict(state, questions)            -> dict | None (сырой ответ)
    # --- Вся история, а не хвост (чанки + агрегация, MAX_CHUNKS=8): ---
    L.chunk_messages(messages)                  -> list[str] (целыми сообщениями)
    L.laya_predict_full(messages, questions)    -> dict | None
    L.laya_choice_full(messages, ...)           -> (best, probs) | None (среднее чанков)
    L.laya_noul_full(messages, {...})           -> {name: p} | None (максимум чанков)
"""

from __future__ import annotations

import logging
import threading

from app.services.perf import report_progress, stage

logger = logging.getLogger(__name__)

_LAYA_LOCK = threading.Lock()
_LAYA_AGENT = None
_LAYA_FAILED = False
_LAYA_MODEL_KEY = ""

# Сколько символов state отдаём модели. Контекст multilingual = 1024 токена,
# из них 256 резервируется под вопрос+опции. ~3000 символов RU ~= 700-900
# токенов mmBERT (256k vocab) — влезает с запасом.
STATE_CHAR_LIMIT = 3000

# Максимум чанков на один _full-запрос. Вся история покрывается всегда:
# если кусков больше — соседние склеиваются равномерно (покрытие всего
# таймлайна важнее детализации каждого куска).
MAX_CHUNKS = 8


def message_text(item: str | dict) -> str:
    """Плоский текст сообщения (для regex/ключевых слов/evidence)."""
    if isinstance(item, dict):
        return str(item.get("text", "") or "").strip()
    return str(item or "").strip()


def format_message(item: str | dict) -> str:
    """Строка чанка с границами: `[автор · дата] текст`.

    Модель видит, где чьё сообщение и когда написано, — цитаты и
    разновременные куски больше не слипаются в один голос.
    """
    text = message_text(item)
    if not text:
        return ""
    if not isinstance(item, dict):
        return text
    meta = " · ".join(
        part for part in [
            str(item.get("author", "") or "").strip(),
            str(item.get("date", "") or "").strip().replace("T", " ")[:16],
        ] if part
    )
    return f"[{meta}] {text}" if meta else text


def chunk_messages(messages: list, max_chunks: int = MAX_CHUNKS,
                   char_limit: int = STATE_CHAR_LIMIT) -> list[str]:
    """Разбить ВСЕ сообщения на куски ≤ char_limit целыми сообщениями.

    Принимает строки или dict {text, author?, date?} — в чанки идёт
    размеченный формат (см. format_message).
    Короткие истории пакуются полностью без потерь; длинные равномерно
    сжимаются до max_chunks склейкой соседних (каждый период истории
    представлен, берётся хвост склейки — свежие важнее).
    """
    texts = [format_message(m) for m in (messages or [])]
    texts = [t for t in texts if t]
    if not texts:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for t in texts:
        if cur and cur_len + 1 + len(t) > char_limit:
            chunks.append(" ".join(cur))
            cur = []
            cur_len = 0
        # Одно гигантское сообщение режем само по себе
        while len(t) > char_limit:
            if cur:
                chunks.append(" ".join(cur))
                cur = []
                cur_len = 0
            chunks.append(t[:char_limit])
            t = t[char_limit:]
        if t:
            cur.append(t)
            cur_len += len(t) + 1
    if cur:
        chunks.append(" ".join(cur))
    if len(chunks) <= max_chunks:
        return chunks
    # Сжать до max_chunks равномерной склейкой соседних
    merged: list[str] = []
    size = len(chunks) / max_chunks
    for i in range(max_chunks):
        part = chunks[int(i * size):max( int((i + 1) * size), i + 1)]
        merged.append(" ".join(part)[-char_limit:])
    return merged


def _truncate_state(text: str, limit: int = STATE_CHAR_LIMIT) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    # Режем с конца не нужно: свежие сообщения важнее — берём хвост.
    return text[-limit:]


def calibrate(p: float) -> float:
    """Damping-калибровка сырой вероятности Laya.

    Модель из коробки систематически over-confident, temperatures не
    подогнаны ([1,1,1]). Отображаем p в [0.15, 0.85]:
      1.00 -> 0.85, 0.50 -> 0.50, 0.00 -> 0.15
    Пороги «уверен/не уверен» в вызывающем коде настроены уже под
    откалиброванную шкалу. После сбора разметки — refit temperature
    на своих данных (как рекомендуют авторы) и заменить эту функцию.
    """
    try:
        p = float(p)
    except (TypeError, ValueError):
        return 0.0
    p = max(0.0, min(1.0, p))
    return round(0.15 + 0.70 * p, 2)


def is_laya_available() -> bool:
    """True, если Laya включён в конфиге и не помечен как сломанный."""
    from app.config import settings

    return bool(getattr(settings, "laya_enabled", True)) and not _LAYA_FAILED


def reset_laya_cache() -> None:
    """Сброс синглтона (для тестов)."""
    global _LAYA_AGENT, _LAYA_FAILED, _LAYA_MODEL_KEY
    with _LAYA_LOCK:
        _LAYA_AGENT = None
        _LAYA_FAILED = False
        _LAYA_MODEL_KEY = ""


def _model_key() -> str:
    from app.config import settings

    return "|".join(
        [
            str(settings.laya_model_name),
            str(settings.laya_model_revision),
            "cpu",
        ]
    )


def get_laya_agent():
    """Ленивый laya-агент; смена model/revision создаёт новый экземпляр."""
    global _LAYA_AGENT, _LAYA_FAILED, _LAYA_MODEL_KEY
    from app.config import settings

    key = _model_key()
    if _LAYA_FAILED and _LAYA_MODEL_KEY != key:
        _LAYA_FAILED = False
    if not getattr(settings, "laya_enabled", True) or _LAYA_FAILED:
        return None
    if _LAYA_AGENT is not None and _LAYA_MODEL_KEY == key:
        return _LAYA_AGENT
    with _LAYA_LOCK:
        if _LAYA_AGENT is not None and _LAYA_MODEL_KEY == key:
            return _LAYA_AGENT
        if _LAYA_FAILED and _LAYA_MODEL_KEY != key:
            _LAYA_FAILED = False
        if _LAYA_FAILED or not getattr(settings, "laya_enabled", True):
            return None
        _LAYA_AGENT, _LAYA_MODEL_KEY = None, ""
        try:
            import os

            os.environ.setdefault("USE_TF", "0")  # dead-lock TF/abseil из README Laya
            import laya  # pip install laya

            model_id = getattr(settings, "laya_model_name", "convaiinnovations/laya-multilingual")
            revision = str(getattr(settings, "laya_model_revision", "") or "").strip()
            model_ref = model_id
            if revision:
                # laya==0.3.1 не принимает revision. Фиксируем snapshot и
                # передаём пакету локальный путь — main больше не меняется.
                from huggingface_hub import snapshot_download

                model_ref = snapshot_download(model_id, revision=revision)
            logger.info("Loading Laya decision model: %s (lazy, CPU)", model_ref)
            _LAYA_AGENT = laya.load(model_ref)
            _LAYA_MODEL_KEY = key
            logger.info("Laya loaded OK: %s", model_ref)
            return _LAYA_AGENT
        except Exception:
            logger.exception("Laya load failed, returning None (honest unknown)")
            _LAYA_FAILED = True
            _LAYA_MODEL_KEY = key
            return None


def laya_predict(state: str | dict, questions: dict) -> dict | None:
    """Сырой predict: все вопросы за один forward pass. None = честный unknown выше."""
    agent = get_laya_agent()
    if agent is None or not questions:
        return None
    try:
        if isinstance(state, str):
            state = {"body": _truncate_state(state)}
        else:
            state = {k: (_truncate_state(v) if isinstance(v, str) else v) for k, v in state.items()}
        fn = getattr(agent, "predict", None) or getattr(agent, "system_one", None)
        if fn is None:
            return None
        result = fn(state, questions)
        return result.get("answers") if isinstance(result, dict) else None
    except Exception:
        logger.exception("Laya predict failed, falling back")
        return None


def laya_choice(
    state: str,
    instructions: str,
    criteria: dict[str, str],
    min_margin: float = 0.05,
) -> tuple[str, dict[str, float]] | None:
    """Один choice-вопрос. Возвращает (best_key, {key: calibrated_p}).

    Отсев «угадывания»: если топ-1 < 0.28 (сырой) или margin топ1-топ2
    < min_margin — возвращаем None (вызывающий код даст «Не определен»).
    Пороги повторяют логику старого zero-shot, чтобы поведение не прыгало.
    """
    answers = laya_predict(state, {"q": {"type": "choice", "instructions": instructions, "criteria": criteria}})
    if not answers or "q" not in answers:
        return None
    try:
        return _parse_choice_node(answers["q"], min_margin)
    except Exception:
        logger.exception("Laya choice parse failed")
        return None


def laya_noul(state: str, instructions_map: dict[str, str]) -> dict[str, float] | None:
    """Батч noul-вопросов (P(true)) за один forward pass.

    Возвращает {name: calibrated_p}. None = модель недоступна (выше — honest unknown).
    Пустой/ошибочный батч — тоже None.
    """
    if not instructions_map:
        return None
    questions = {name: {"type": "noul", "instructions": instr} for name, instr in instructions_map.items()}
    answers = laya_predict(state, questions)
    if not answers:
        return None
    try:
        out: dict[str, float] = {}
        for name in instructions_map:
            node = answers.get(name)
            if not isinstance(node, dict):
                continue
            raw = node.get("noul")
            if raw is None:
                raw = node.get("probability", node.get("p", None))
            if raw is None:
                continue
            out[str(name)] = calibrate(raw)
        return out or None
    except Exception:
        logger.exception("Laya noul parse failed")
        return None


def laya_predict_full(messages: list, questions: dict,
                      max_chunks: int = MAX_CHUNKS) -> dict | None:
    """Опросить ВСЮ историю: чанки × вопросы, агрегация по типу.

    - choice: среднее распределение по чанкам (устойчивый портрет);
    - noul: максимум (факт достаточно увидеть один раз);
    - score: средний уровень.
    Формат ответа — как у laya_predict (агрегированные «сырые» вероятности,
    калибровка — на вызывающей стороне).
    """
    chunks = chunk_messages(messages, max_chunks=max_chunks)
    if not chunks or not questions:
        return None
    with stage("laya.predict_full"):
        return _predict_full_chunks(chunks, questions)


def _predict_full_chunks(chunks: list[str], questions: dict) -> dict | None:
    per_chunk: list[dict] = []
    total = max(len(chunks), 1)
    for index, chunk in enumerate(chunks):
        answers = laya_predict(chunk, questions)
        if answers:
            per_chunk.append(answers)
        # Laya идёт десятки секунд: без отметки по чанкам полоса прогресса
        # стояла бы на одной цифре весь этот шаг.
        report_progress((index + 1) / total)
    if not per_chunk:
        return None

    aggregated: dict = {}
    for qid, q in questions.items():
        qtype = q.get("type")
        nodes = [a.get(qid) for a in per_chunk if isinstance(a.get(qid), dict)]
        if not nodes:
            continue
        if qtype == "choice":
            keys: list[str] = []
            for node in nodes:
                for k in (node.get("probabilities") or {}):
                    if k not in keys:
                        keys.append(str(k))
            if not keys:
                continue
            mean = {k: sum(float(n.get("probabilities", {}).get(k, 0.0)) for n in nodes) / len(nodes)
                    for k in keys}
            best = max(mean, key=mean.get)
            aggregated[qid] = {"type": "choice", "choice": best,
                               "probabilities": {k: round(v, 4) for k, v in mean.items()}}
        elif qtype == "score":
            dist: dict[str, float] = {}
            for node in nodes:
                for k, v in (node.get("probabilities") or {}).items():
                    dist[str(k)] = dist.get(str(k), 0.0) + float(v)
            dist = {k: round(v / len(nodes), 4) for k, v in dist.items()}
            order = sorted(dist, key=lambda k: (int(k) if str(k).lstrip("-").isdigit() else k))
            score = round(sum(float(k) * dist[k] for k in order if str(k).lstrip("-").isdigit()), 4)
            legend = {}
            for node in nodes:
                if isinstance(node.get("legend"), dict):
                    legend = node["legend"]
                    break
            aggregated[qid] = {"type": "score", "score": score,
                               "legend": legend, "probabilities": dist}
        else:  # noul
            best_p = 0.0
            for node in nodes:
                raw = node.get("noul")
                if raw is None:
                    raw = node.get("probability", node.get("p", None))
                if raw is not None:
                    best_p = max(best_p, float(raw))
            aggregated[qid] = {"type": "noul", "noul": round(best_p, 4)}
    return aggregated or None


def _parse_choice_node(node: dict, min_margin: float) -> tuple[str, dict[str, float]] | None:
    """Margin-отсев + калибровка для choice-узла (одиночного или агрегированного)."""
    probs = node.get("probabilities") or node.get("probs") or {}
    best = node.get("choice") or (max(probs, key=probs.get) if probs else None)
    if not best or not probs:
        return None
    ordered = sorted(probs.items(), key=lambda kv: float(kv[1]), reverse=True)
    top_raw = float(ordered[0][1])
    second_raw = float(ordered[1][1]) if len(ordered) > 1 else 0.0
    if top_raw < 0.28 or (top_raw - second_raw) < min_margin:
        return None
    return str(best), {str(k): calibrate(v) for k, v in probs.items()}


def laya_choice_full(messages: list, instructions: str, criteria: dict[str, str],
                     min_margin: float = 0.05, max_chunks: int = MAX_CHUNKS,
                     ) -> tuple[str, dict[str, float]] | None:
    """Choice по ВСЕЙ истории: среднее распределение чанков + margin-отсев."""
    questions = {"q": {"type": "choice", "instructions": instructions, "criteria": criteria}}
    with stage("laya.choice_full"):
        answers = laya_predict_full(messages, questions, max_chunks=max_chunks)
    if not answers or "q" not in answers:
        return None
    try:
        return _parse_choice_node(answers["q"], min_margin)
    except Exception:
        logger.exception("Laya full choice parse failed")
        return None


def laya_noul_full(messages: list, instructions_map: dict[str, str],
                   max_chunks: int = MAX_CHUNKS) -> dict[str, float] | None:
    """Noul-батч по ВСЕЙ истории: максимум P(true) по чанкам + калибровка."""
    if not instructions_map:
        return None
    questions = {name: {"type": "noul", "instructions": instr}
                 for name, instr in instructions_map.items()}
    with stage("laya.noul_full"):
        answers = laya_predict_full(messages, questions, max_chunks=max_chunks)
    if not answers:
        return None
    try:
        out: dict[str, float] = {}
        for name in instructions_map:
            node = answers.get(name)
            if isinstance(node, dict) and node.get("noul") is not None:
                out[str(name)] = calibrate(node["noul"])
        return out or None
    except Exception:
        logger.exception("Laya full noul parse failed")
        return None
