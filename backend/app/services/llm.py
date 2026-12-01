"""LLM-модуль: Qwen3-0.6B как пересказчик фактов профиля (grounded generation).

Разделение труда:
- правила и специализированные модели устанавливают факты профиля;
- Qwen3-0.6B — только связно пересказывает УЖЕ установленные факты в 2-3
  предложениях для отчёта. Сырые сообщения и тексты цитат в промпт не попадают,
  выдумывать запрещено инструкцией, факты с низкой уверенностью отфильтрованы заранее.

Ключевые решения (скорость + CPU-only):
- Модель НЕ грузится на старте сервера — только при первом запросе сводки
  (или в фоне при LLM_PRELOAD=1). Долгий старт бэкенда от неё не зависит.
- Динамическая int8-квантизация Linear-слоёв: ~0.7 ГБ RAM вместо ~2.4 ГБ
  и быстрее инференс на CPU. Без bitsandbytes, только torch.
- Гарды против «ерунды» 0.6B-модели: repetition_penalty + no_repeat_ngram,
  короткий лимит токенов, обрезка до первых законченных предложений.
- При любой ошибке (нет сети/модели/памяти) возвращается None —
  отчёт остаётся на эвристической сводке, запрос не падает.
"""

from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)

_LLM_LOCK = threading.Lock()
_LLM_MODEL = None
_LLM_TOKENIZER = None
_LLM_FAILED: set[str] = set()
_VARIANTS: dict[str, tuple[object, object]] = {}


def is_llm_available() -> bool:
    """True, если LLM включён и текущая конфигурация не помечена недоступной."""
    from app.config import settings
    from app.services import runtime

    return bool(settings.llm_enabled) and runtime.fingerprint() not in _LLM_FAILED


def is_loaded() -> bool:
    from app.services import runtime

    return runtime.fingerprint() in _VARIANTS


def reset_llm_cache() -> None:
    """Сброс синглтона (для тестов)."""
    global _LLM_MODEL, _LLM_TOKENIZER
    with _LLM_LOCK:
        _LLM_MODEL = None
        _LLM_TOKENIZER = None
        _LLM_FAILED.clear()
        _VARIANTS.clear()


def get_llm():
    """Ленивый экземпляр LLM для текущего compute fingerprint."""
    global _LLM_MODEL, _LLM_TOKENIZER
    from app.config import settings
    from app.services import runtime

    fp = runtime.fingerprint()
    if not settings.llm_enabled or fp in _LLM_FAILED:
        return None, None
    cached = _VARIANTS.get(fp)
    if cached is not None:
        _LLM_TOKENIZER, _LLM_MODEL = cached
        return cached

    with _LLM_LOCK:
        cached = _VARIANTS.get(fp)
        if cached is not None:
            _LLM_TOKENIZER, _LLM_MODEL = cached
            return cached
        if fp in _LLM_FAILED or not settings.llm_enabled:
            return None, None
        try:
            import time

            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            from app.services import runtime

            model_id = settings.llm_model_name
            revision = str(settings.llm_model_revision or "") or None
            logger.info(
                "Loading LLM: %s (device=%s, lazy)", model_id, runtime.device()
            )
            # Следуем COMPUTE_DTYPE. `torch_dtype()==None` означает выбранный
            # float32, а не разрешение молча перейти на fp16.
            load_dtype = torch.float32
            if runtime.is_gpu():
                load_dtype = runtime.torch_dtype() or torch.float32
            last_exc: Exception | None = None
            # XET/HTTP-скачивание весов рвётся (I/O error) — 3 попытки с паузой.
            for attempt in range(1, 4):
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_id, revision=revision, trust_remote_code=False
                    )
                    if tokenizer.pad_token is None:
                        tokenizer.pad_token = tokenizer.eos_token

                    model = AutoModelForCausalLM.from_pretrained(
                        model_id,
                        revision=revision,
                        dtype=load_dtype,
                        low_cpu_mem_usage=True,
                        trust_remote_code=False,
                    )
                    break
                except Exception as exc:
                    last_exc = exc
                    logger.warning("LLM download attempt %s/3 failed: %s", attempt, exc)
                    time.sleep(5 * attempt)
            else:
                raise last_exc or RuntimeError("LLM download failed 3 times")
            if settings.llm_dynamic_quantize and not runtime.is_gpu():
                try:
                    model = torch.quantization.quantize_dynamic(
                        model, {torch.nn.Linear}, dtype=torch.qint8
                    )
                    logger.info("LLM dynamic int8 quantization applied")
                except Exception:
                    logger.exception("LLM quantization failed, using fp32")
            model.eval()
            # int8-квантизация в torch есть только для CPU, поэтому на GPU
            # модель просто переезжает на устройство в выбранной точности.
            if runtime.is_gpu():
                try:
                    model = model.to(runtime.device())
                except Exception:
                    logger.exception("LLM .to(cuda) failed, остаётся на CPU")
            _LLM_TOKENIZER, _LLM_MODEL = tokenizer, model
            _VARIANTS[fp] = (tokenizer, model)
            logger.info("LLM loaded OK: %s", model_id)
            return _LLM_TOKENIZER, _LLM_MODEL
        except Exception:
            logger.exception("LLM load failed, falling back to heuristic report")
            _LLM_FAILED.add(fp)
            return None, None


def build_llm_prompt(facts: dict) -> str:
    """Промпт-пересказ ТОЛЬКО перечисленных фактов (grounded, без сырых текстов).

    Маленькой модели даём короткую numbered-структуру и жёсткие рамки:
    2 предложения, только факты из списка, старт с «Вероятно,».
    """
    lines = []
    if facts.get("age"):
        lines.append(f"1. Возраст: {facts['age']}.")
    if facts.get("gender"):
        lines.append(f"2. Пол: {facts['gender']}.")
    lines.append(f"3. Интересы: {facts.get('interests') or 'не выявлены'}.")
    if facts.get("occupation"):
        lines.append(f"4. Занятость: {facts['occupation']}.")
    tone = facts.get("tone") or "не определена"
    emo = f", ведущая эмоция — {facts['emotion']}" if facts.get("emotion") else ""
    lines.append(f"5. Тональность сообщений: {tone}{emo}.")
    if facts.get("style"):
        lines.append(f"6. Стиль общения: {facts['style']}.")
    if facts.get("chronotype"):
        lines.append(f"7. Активность: {facts['chronotype']}.")
    if facts.get("location"):
        lines.append(f"8. Местоположение: {facts['location']}.")
    lines.append(f"9. Проанализировано сообщений: {facts.get('total') or 0}.")
    return (
        "Ниже — проверенные факты о пользователе Telegram. "
        "Перескажи их связным текстом в 2 предложениях на русском языке. "
        "Используй ТОЛЬКО эти факты, ничего не додумывай. "
        "Начни со слов «Вероятно,». Факты:\n"
        + "\n".join(lines)
        + "\nХарактеристика:"
    )


def _confident(value: str, confidence: float, threshold: float = 0.4) -> str:
    """Факт попадает в промпт только при достаточной уверенности детектора."""
    try:
        ok = float(confidence or 0.0) >= threshold
    except (TypeError, ValueError):
        ok = False
    text = str(value or "").strip()
    if not ok or not text or text.lower().startswith(("не определ", "интересы не выражены", "мало данных")):
        return ""
    return text


def collect_facts(profile: dict) -> dict:
    """Только уверенные факты профиля, без сырых сообщений и цитат."""
    demo = profile.get("demographics") or {}
    topics = profile.get("topicsAndInterests") or []
    nlp = profile.get("nlpAnalysis") or {}
    tonality = nlp.get("tonality") or {}
    emotions = nlp.get("emotions") or []
    activity = profile.get("activity") or {}
    location = profile.get("location") or {}
    meta = profile.get("meta") or {}

    top = [t for t in topics if float(t.get("confidence", 0) or 0) >= 0.45][:3]
    try:
        tone = max(
            [("позитивная", int(tonality.get("positive", 0))),
             ("нейтральная", int(tonality.get("neutral", 0))),
             ("негативная", int(tonality.get("negative", 0)))],
            key=lambda x: x[1],
        )[0]
    except (ValueError, TypeError):
        tone = "не определена"
    return {
        "age": _confident(demo.get("age"), demo.get("ageConfidence")),
        "gender": _confident(demo.get("gender"), demo.get("genderConfidence")),
        "interests": ", ".join(f"«{t.get('name')}»" for t in top) or "не выявлены",
        "tone": tone,
        "emotion": str(emotions[0].get("label")) if emotions else "",
        "style": str(nlp.get("communicationStyle") or ""),
        "chronotype": str(activity.get("chronotype") or ""),
        "occupation": _confident(demo.get("occupation"), demo.get("occupationConfidence")),
        "location": _confident(location.get("value"), location.get("confidence"), 0.3),
        "total": int(meta.get("processedMessages") or 0),
    }


def _trim_to_sentences(text: str, max_sentences: int = 2) -> str | None:
    """Оставить первые законченные предложения (режет «хвост» и обрывы 0.6B)."""
    import re

    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    complete = [p for p in parts if re.search(r"[.!?…]\s*$", p)]
    kept = " ".join(complete[:max_sentences]).strip()
    if len(kept) < 20:
        return None
    return kept[:800]


def generate_profile_summary(profile: dict) -> str | None:
    """Сгенерировать LLM-сводку. None — если LLM выключен/недоступен/ошибка."""
    from app.config import settings

    if not is_llm_available():
        return None
    tokenizer, model = get_llm()
    if tokenizer is None or model is None:
        return None

    prompt = build_llm_prompt(collect_facts(profile))
    try:
        import torch

        inputs = tokenizer(prompt, return_tensors="pt")
        # Веса могут лежать на GPU: входные тензоры должны быть там же.
        model_device = getattr(model, "device", None)
        if model_device is not None and str(model_device) != "cpu":
            inputs = {key: value.to(model_device) for key, value in inputs.items()}
        input_len = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=max(50, int(settings.llm_max_new_tokens)),
                do_sample=False,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0][input_len:], skip_special_tokens=True).strip()
        return _trim_to_sentences(text)
    except Exception:
        logger.exception("LLM generation failed")
        return None
