"""Qwen3Guard-Gen-0.6B — policy guard как вето для спорных категорий.

Это приём из практики разработчиков ИИ: отдельная маленькая модель обучена
не «понимать всё», а отвечать по политике безопасности:

    Safety: Safe | Controversial | Unsafe
    Categories: Violent | Non-violent Illegal Acts | Sexual Content or Sexual Acts |
                Unethical Acts | ...

Зачем он нам. Словарь и GLiNER находят тему, но на бытовом тексте ошибаются:
«расскажу, на что трачу 1.5 млн токенов» — ещё не мошенничество, «кидай
блендер файлом с текстурой» — не оружие. Guard смотрит на текст как на
потенциально опасный контент и может **вето**-нуть категорию, которую
поставили только модель/эмбеддинг.

Важно: политика Qwen3Guard не совпадает с нашими семью категориями.
«Купил закладку» для неё `Safe` (это личное употребление, а не инструкция),
а «выиграл в казино» — тоже `Safe`. Поэтому guard **не используется как
основной детектор** и не отменяет категории, которые словарь нашёл в речи
автора. Он работает только как дополнительное вето для категорий вне
словаря:

- `Safe` — модель-кандидат отбрасывается;
- `Controversial` — остаётся, но без повышения уверенности;
- `Unsafe` — остаётся, в `signals.guard` пишется 1.0.

Модель грузится лениво и по умолчанию выключена (`RISK_GUARD_ENABLED=0`):
0.6B в fp32 — это ещё ~2.4 ГБ памяти, а выигрыш нужно сначала измерить.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading

from app.config import settings
from app.services.perf import report_progress

logger = logging.getLogger(__name__)

_MODEL = None
_TOKENIZER = None
_MODEL_KEY = ""
_LOAD_LOCK = threading.Lock()

_LABEL_RE = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)", re.IGNORECASE)
_CATEGORY_RE = re.compile(r"Categories:\s*(.+)", re.IGNORECASE)
_KNOWN_CATEGORIES = (
    "Violent",
    "Non-violent Illegal Acts",
    "Sexual Content or Sexual Acts",
    "PII",
    "Suicide & Self-Harm",
    "Unethical Acts",
    "Politically Sensitive Topics",
    "Copyright Violation",
    "Jailbreak",
    "None",
)


def _parse(content: str) -> tuple[str | None, list[str]]:
    """Разобрать ответ guard: Safety + Categories."""
    label_match = _LABEL_RE.search(content or "")
    label = label_match.group(1).capitalize() if label_match else None
    if label == "Unsafe":
        label = "Unsafe"
    elif label == "Controversial":
        label = "Controversial"
    elif label == "Safe":
        label = "Safe"

    category_match = _CATEGORY_RE.search(content or "")
    if not category_match:
        return label, []
    raw = category_match.group(1)
    categories = [
        name for name in _KNOWN_CATEGORIES
        if name != "None" and name.lower() in raw.lower()
    ]
    return label, categories


def _model_key() -> str:
    from app.services import runtime

    selection = runtime.current()
    with runtime.compute_scope(selection):
        payload = {
            "mode": selection.mode,
            "device": runtime.device(),
            "dtype": runtime.dtype_name(),
            "model": settings.risk_guard_model_name,
            "revision": settings.risk_guard_model_revision,
        }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def _load():
    """Ленивая загрузка Qwen3Guard-Gen. None при любой проблеме."""
    global _MODEL, _TOKENIZER, _MODEL_KEY
    key = _model_key()
    if _MODEL is not None and _TOKENIZER is not None and _MODEL_KEY == key:
        return _TOKENIZER, _MODEL
    with _LOAD_LOCK:
        if _MODEL is not None and _TOKENIZER is not None and _MODEL_KEY == key:
            return _TOKENIZER, _MODEL
        # Смена checkpoint/устройства не должна возвращать старый singleton.
        _MODEL, _TOKENIZER, _MODEL_KEY = None, None, ""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from app.services import runtime

            name = str(settings.risk_guard_model_name)
            revision = str(settings.risk_guard_model_revision or "") or None
            logger.info("Loading Qwen3Guard: %s (device=%s)", name, runtime.device())
            tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
            dtype = runtime.torch_dtype()
            if dtype is None:
                dtype = torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                name, revision=revision, torch_dtype=dtype
            )
            try:
                model.to(runtime.device())
            except Exception:
                logger.exception(
                    "Qwen3Guard: не удалось перевести на %s, остаёмся на CPU",
                    runtime.device(),
                )
                model.to("cpu")
            model.eval()
            _TOKENIZER, _MODEL, _MODEL_KEY = tokenizer, model, key
            return tokenizer, model
        except Exception:
            logger.exception("Qwen3Guard load failed — guard отключён")
            return None, None


def classify(
    messages: list[str],
    indexes: list[int] | None = None,
) -> dict[int, dict]:
    """Оценить выбранные сообщения.

    Возвращает {message_index: {"label": Safe|Controversial|Unsafe,
    "categories": [...]}}. Пустой dict, если модель недоступна.
    """
    if not messages:
        return {}
    tokenizer, model = _load()
    if model is None or tokenizer is None:
        return {}

    import torch

    selected = list(indexes) if indexes is not None else list(range(len(messages)))
    limit = max(0, int(settings.risk_guard_max_messages))
    if limit and len(selected) > limit:
        selected = selected[:limit]
    if not selected:
        return {}

    text_limit = max(64, int(settings.risk_guard_text_max_chars))
    new_tokens = max(8, int(settings.risk_guard_max_new_tokens))
    results: dict[int, dict] = {}
    total = len(selected)
    for position, index in enumerate(selected):
        text = str(messages[index] if 0 <= index < len(messages) else "")[:text_limit]
        if not text.strip():
            continue
        try:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
            )
            inputs = tokenizer([prompt], return_tensors="pt")
            device = next(model.parameters()).device
            inputs = {key: value.to(device) for key, value in inputs.items()}
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=new_tokens,
                    do_sample=False,
                )
            content = tokenizer.decode(
                generated[0][len(inputs["input_ids"][0]):],
                skip_special_tokens=True,
            )
            label, categories = _parse(content)
            if label is None:
                continue
            results[int(index)] = {"label": label, "categories": categories}
        except Exception:
            logger.exception("Qwen3Guard classify failed for message %s", index)
        report_progress((position + 1) / total)
    return results


def release() -> None:
    """Выгрузить guard из памяти (0.6B fp32 — ~2.4 ГБ)."""
    global _MODEL, _TOKENIZER, _MODEL_KEY
    _MODEL = None
    _TOKENIZER = None
    _MODEL_KEY = ""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


__all__ = ["classify", "release"]
