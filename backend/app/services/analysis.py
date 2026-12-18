"""Оркестрация анализа профиля (P1: тонкий фасад над модулями).

Полная логика переехала в:
- cache.py — кэши
- text_utils.py — шумовые слова, clamp
- taxonomy.py — таксономии + embedding-ранжирование
- emotions.py — эмоции/тональность
- keywords.py — ключевые слова
- evidence.py — evidence-pipeline
- interests.py / occupation.py — интересы, занятость
- demographics.py — пол, возраст, entities
- style.py — стиль общения
- patterns.py — речевые паттерны
- semantic_search.py — семантический поиск
- model_registry.py — единый реестр моделей
- activity.py / location.py / report.py (P0)

Ниже — реэкспорт имён для обратной совместимости: существующие тесты
и код монки-патчат `analysis._analyze_emotions` и т.п., поэтому
`analyze_profile` вызывает функции через глобальные имена этого модуля.
"""

from __future__ import annotations

import json
import logging
import re

from time import perf_counter

from fastapi import HTTPException

from app.config import settings
from app.nlp.langid import detect_language
from app.nlp.preprocess import preprocess_text
from app.schemas import (
    ActivityProfile,
    AgeDebug,
    AnalysisMeta,
    Demographics,
    GenderConsistency,
    GenderDebug,
    IdentifiersBlock,
    InterestScore,
    LinkProfileBlock,
    LocationGuess,
    NlpAnalysis,
    ProfileAnalysisResponse,
    ProfileHistoryBlock,
    ReportBlock,
    ReportSource,
    RiskCategory,
    RiskDiscoveryBlock,
    RiskDiscoveryHit,
    SentimentProfile,
    Tonality,
)
from app.services.perf import report_progress, request_scope, stage
from app.services.identifiers import extract_identifiers as _extract_identifiers
from app.services.link_profile import analyze_links as _analyze_links
from app.services import runtime

# --- Кэш (реэкспорт; тесты чистят analysis._cache напрямую) ---
from app.services.cache import (
    _cache,
    _cache_get,
    _cache_info,
    _cache_set,
    _make_cache_key,
    _make_messages_key,
    _semantic_cache_get,
    _semantic_cache_set,
    _semantic_embeddings_cache,
)

# --- Текстовые хелперы ---
from app.services.text_utils import (
    CHAT_NOISE_WORDS,
    CUSTOM_NOISE_WORDS,
    DOMAIN_GENERIC_WORDS,
    _clamp_confidence,
    _is_noise_lemma,
)

# --- Таксономии ---
from app.services.taxonomy import (
    _build_profile_embedding_text,
    _load_interest_taxonomy,
    _load_occupation_taxonomy,
    _rank_taxonomy,
    _taxonomy_embeddings,
)

# --- Доменные модули ---
from app.services.emotions import _emotion_details, _normalize_emotion_label
from app.services.sentiment import build_sentiment
from app.services.keywords import _extract_frequent_keywords, _extract_keywords
from app.services.evidence import (
    _build_profile_signal_context,
    _find_evidence_messages,
    _select_qa_source_messages,
)
from app.services.interests import (
    _extract_interests_dynamic,
    _extract_interests_from_signal_context,
    _has_confident_interests,
    _is_placeholder_interest,
    _unknown_interest,
)
from app.services.occupation import (
    _extract_occupation_from_signal_context,
    _extract_occupation_smart,
    _is_unknown_occupation,
    occupation_evidence as _occupation_evidence,
)
from app.services.interest_channels import (
    extract_channel_interests as _extract_channel_interests,
    merge_interests as _merge_interests,
)
from app.services.demographics import (
    _detect_age_by_rubert,
    _detect_gender_smart,
    age_band_for_years,
    age_events_report,
    age_from_birthday,
    age_report,
    explicit_age_years,
    gender_consistency_report,
    gender_debug_report,
)
from app.services.analysis_signature import analysis_signature
from app.services.style import _analyze_communication_style_detailed
from app.services.patterns import _extract_patterns
from app.services.semantic_search import semantic_search_chat, semantic_search_messages

# --- P0 ---
from app.services.activity import analyze_activity as _analyze_activity
from app.services.location import detect_location as _detect_location
from app.services.location import estimate_timezone as _estimate_timezone
from app.services.location import is_plausible_location as _is_plausible_location
from app.services.profile_llm import analyze as _analyze_profile_llm
from app.services.profile_llm import release as _release_profile_llm
from app.services.report import build_report as _build_report
from app.services.risk import analyze_risk as _analyze_risk
from app.services.risk_discovery import discover_risk as _discover_risk
from app.services.sources import SOURCE_SCHEMA_VERSION, build_report_sources as _build_report_sources

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Совместимость реестра моделей: загрузчики живут в model_registry.
# ---------------------------------------------------------------------------
from app.services.model_registry import (
    _MODELS,
    get_embedding_model as _registry_get_embedding,
    get_emotion_pipeline as _registry_get_emotion,
    get_laya_agent,
    get_model,
    model_devices as _model_devices,
)

# Старые имена emotion/embedding pipeline'ов (импортировались из nlp.models):
# держим алиасы и здесь, и старый модуль app.nlp.models продолжает работать.
try:
    from app.nlp.models import get_embedding_model, get_emotion_pipeline  # noqa: F401
except Exception:  # pragma: no cover
    get_embedding_model = _registry_get_embedding  # noqa: F401
    get_emotion_pipeline = _registry_get_emotion  # noqa: F401

def _forwarded_flags(messages: list[str], message_meta: list[dict] | None) -> list[bool]:
    """Флаги форвардов, выровненные по messages (пусто — метаданных нет)."""
    flags = [bool((item or {}).get("forwarded")) for item in (message_meta or [])]
    return flags if len(flags) == len(messages) else []


def _effective_utc_offset(utc_offset: int | None = None) -> int | None:
    """Пояс из запроса, иначе из настроек установки.

    Одно место на кэш и анализ: иначе ключ и профиль считали бы разные пояса,
    и кэш отдавал бы окно активности для чужого часового пояса.
    """
    if utc_offset is not None:
        return int(utc_offset)
    return getattr(settings, "user_utc_offset", None)


def _profile_cache_key(
    username: str,
    messages: list[str],
    datetimes: list | None = None,
    dates: list | None = None,
    message_meta: list[dict] | None = None,
    subscriptions: list[str] | None = None,
    profile_history: dict | None = None,
    utc_offset: int | None = None,
    scope: str = "user",
    chat_id: str | None = None,
    activity_event_count: int | None = None,
    corpus_stats: dict | None = None,
    discovery_messages: list[str] | None = None,
    discovery_dates: list | None = None,
    discovery_message_meta: list[dict] | None = None,
) -> str:
    """Единый ключ кэша профиля для analyze_profile и проверки статуса.

    Подписки и история профиля входят в ключ: включение подписок меняет
    интересы, и старый профиль без них нельзя выдавать за новый.
    """
    extra = list(_forwarded_flags(messages, message_meta))
    extra.append(f"scope:{scope}")
    if chat_id is not None:
        extra.append(f"chat-id:{chat_id}")
    if activity_event_count is not None:
        extra.append(f"activity-events:{activity_event_count}")
    if corpus_stats:
        extra.append("corpus:" + json.dumps(corpus_stats, ensure_ascii=False, sort_keys=True))
    if subscriptions:
        # JSON сохраняет границы элементов: список ["a|b", "c"] не должен
        # collide с ["a", "b|c"] и получать чужой профиль из cache.
        extra.append(
            "subs:" + json.dumps(subscriptions, ensure_ascii=False, sort_keys=True)
        )
    if profile_history:
        extra.append(
            "history:"
            + json.dumps(profile_history, ensure_ascii=False, sort_keys=True)
        )
    offset = _effective_utc_offset(utc_offset)
    if offset is not None:
        # Пояс меняет окно активности в профиле: без него кэш вернул бы
        # «тихие часы» вместо абсолютного окна.
        extra.append(f"utc:{offset:+d}")
    # Одна сигнатура вместо набора случайных флагов: смена модели, ревизии,
    # порога, политики, промпта или quality-флага создаёт новый profile key.
    extra.append("analysis:" + analysis_signature("profile"))
    # Одинаковый текст в разных чатах/репликах не должен получать источники
    # первого попавшегося профиля. Идентичность входит в ключ вместе с версией
    # контракта происхождения фактов.
    extra.append("source-schema:" + SOURCE_SCHEMA_VERSION)
    source_identity = [
        {
            "chatIndex": item.get("chatIndex"),
            "messageId": item.get("messageId"),
            "messageIndex": item.get("messageIndex"),
            "authorId": item.get("authorId"),
            "author": item.get("author"),
            "rawDate": item.get("rawDate"),
        }
        for item in (message_meta or [])
    ]
    if source_identity:
        extra.append("source-identity:" + json.dumps(source_identity, ensure_ascii=False, sort_keys=True))
    if discovery_messages is not None:
        discovery_identity = [
            {
                "chatIndex": item.get("chatIndex"),
                "messageId": item.get("messageId"),
                "messageIndex": item.get("messageIndex"),
                "authorId": item.get("authorId"),
                "author": item.get("author"),
                "rawDate": item.get("rawDate"),
                "forwarded": bool(item.get("forwarded")),
            }
            for item in (discovery_message_meta or [])
        ]
        extra.append(
            "discovery:"
            + json.dumps(
                {
                    "messages": list(discovery_messages),
                    "dates": [str(value) for value in (discovery_dates or [])],
                    "meta": discovery_identity,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    return _make_cache_key(
        username,
        messages,
        [str(d) for d in (datetimes or [])],
        list(dates or []),
        extra=extra,
    )


def _same_occupation(left: str, right: str) -> bool:
    """Сравнить две формулировки занятости по первому значащему слову.

    «врач» и «врачом» — одно и то же, «врач» и «врач-кардиолог» — тоже
    (LLM часто добавляет специализацию). Сравнение по лемме головы не
    требует словаря профессий и не превращает ответ модели в таксономию.
    """
    from app.nlp.preprocess import lemma_of

    def _key(value: str) -> str:
        words = re.findall(r"[А-Яа-яЁёA-Za-z\-]+", str(value or ""))
        if not words:
            return ""
        return lemma_of(words[0]).lower()

    left_key, right_key = _key(left), _key(right)
    return bool(left_key and right_key and left_key == right_key)


def _apply_interest_review(interests, review: list[dict] | None):
    """Применить проверку тем LLM: убрать не-темы, принять уточнённое имя.

    LLM не добавляет новые интересы: она видит только кандидатов от
    кластеризации и отвечает `keep` по каждому. Поэтому здесь нельзя
    получить тему, которой не было в переписке, — можно только отбросить
    «ахахаха» или уточнить метку кластера.
    """
    if not review:
        return interests
    verdicts = {
        str(item.get("candidate") or "").strip().lower(): item
        for item in review
        if isinstance(item, dict)
    }
    kept = []
    for interest in interests or []:
        verdict = verdicts.get(str(interest.name or "").strip().lower())
        if verdict is None:
            kept.append(interest)
            continue
        if not verdict.get("keep"):
            continue
        name = str(verdict.get("name") or interest.name).strip() or interest.name
        if name != interest.name:
            interest = interest.model_copy(update={"name": name})
        kept.append(interest)
    return kept or [_unknown_interest()]


def _last_message_date(dates: list | None):
    """Дата последнего сообщения — опорная точка для возраста.

    Возраст из дня рождения считается на дату переписки, а не на «сегодня»:
    иначе повторный анализ того же чата через год менял бы профиль, хотя
    данные те же.
    """
    from app.importer.telegram_export import parse_message_date

    latest = None
    for value in dates or []:
        parsed = parse_message_date(value)
        if parsed is not None and (latest is None or parsed > latest):
            latest = parsed
    return latest.date() if latest is not None else None


def _discovery_block(
    result: dict | None,
    *,
    enabled: bool,
    status: str,
    note: str,
    message_meta: list[dict] | None,
    dates: list | None,
    source_chat_index: int | None,
) -> RiskDiscoveryBlock:
    """Обогатить message-level hits координатами экспорта и честным статусом."""
    if not enabled:
        return RiskDiscoveryBlock(
            available=False,
            status="disabled",
            mode="gated",
            note=note or "Поиск сообщений-кандидатов отключён настройками.",
        )
    if status == "error" or not isinstance(result, dict):
        return RiskDiscoveryBlock(
            available=False,
            status="error",
            mode="high-recall",
            note=note or "Поиск сообщений-кандидатов не завершился из-за ошибки.",
        )
    meta = result.get("meta") or {}
    channels = {
        str(key): str(value)
        for key, value in (meta.get("channels") or {}).items()
    }
    partial = bool(meta.get("truncated")) or any(
        value in {"error", "unavailable", "disabled"} for value in channels.values()
    )
    hits: list[RiskDiscoveryHit] = []
    metas = list(message_meta or [])
    for item in result.get("hits") or []:
        try:
            index = int(item.get("messageIndex"))
        except (TypeError, ValueError):
            continue
        raw_meta = metas[index] if index < len(metas) else {}
        chat_index = source_chat_index
        if chat_index is None:
            raw_chat = raw_meta.get("chatIndex")
            chat_index = int(raw_chat) if raw_chat is not None else None
        message_id = raw_meta.get("messageId")
        raw_index_value = raw_meta.get("messageIndex")
        try:
            raw_index = int(raw_index_value) if raw_index_value is not None else index
        except (TypeError, ValueError):
            raw_index = index
        if raw_index < 0:
            continue
        identity = message_id if message_id is not None else raw_index
        raw_context = []
        for context_index in item.get("contextIndexes") or []:
            try:
                context_index = int(context_index)
            except (TypeError, ValueError):
                continue
            context_meta = metas[context_index] if 0 <= context_index < len(metas) else {}
            context_raw = context_meta.get("messageIndex")
            try:
                raw_context.append(int(context_raw) if context_raw is not None else context_index)
            except (TypeError, ValueError):
                raw_context.append(context_index)
        hits.append(
            RiskDiscoveryHit(
                id=f"risk-discovery:{item.get('category')}:{chat_index}:{identity}",
                category=str(item.get("category") or ""),
                name=str(item.get("name") or item.get("category") or ""),
                severity=str(item.get("severity") or "medium"),
                messageIndex=raw_index,
                messageId=message_id,
                chatIndex=chat_index,
                date=str(raw_meta.get("rawDate") or (dates[index] if dates and index < len(dates) else "") or ""),
                author=str(raw_meta.get("author") or ""),
                authorId=str(raw_meta.get("authorId") or ""),
                text=str(item.get("quote") or ""),
                quote=str(item.get("quote") or ""),
                relevanceScore=float(item.get("relevanceScore") or 0.0),
                rrfScore=float(item.get("rrfScore") or 0.0),
                agreement=int(item.get("agreement") or 0),
                contextIndexes=raw_context,
                signals={str(key): float(value) for key, value in (item.get("signals") or {}).items()},
                methods=[str(value) for value in item.get("methods") or []],
                forwarded=bool(item.get("forwarded") or raw_meta.get("forwarded")),
            )
        )
    return RiskDiscoveryBlock(
        available=True,
        status="partial" if partial else "completed",
        mode="high-recall",
        scannedMessages=int(meta.get("scannedMessages") or 0),
        scannedCorpusIndexes=[int(value) for value in meta.get("scannedCorpusIndexes") or []],
        scannedSegments=int(meta.get("scannedSegments") or 0),
        glinerCandidates=int(meta.get("glinerCandidates") or 0),
        candidateMessages=int(meta.get("candidateMessages") or len({hit.messageIndex for hit in hits})),
        totalHits=int(meta.get("totalHits") or len(hits)),
        returned=len(hits),
        truncated=bool(meta.get("truncated") or int(meta.get("totalHits") or 0) > len(hits)),
        topKPerCategory=int(meta.get("topKPerCategory") or 0),
        channels=channels,
        elapsedMs=int(meta.get("elapsedMs") or 0),
        hits=hits,
        note=note,
    )


def profile_cache_status(
    username: str,
    messages: list[str],
    datetimes: list | None = None,
    dates: list | None = None,
    message_meta: list[dict] | None = None,
    subscriptions: list[str] | None = None,
    profile_history: dict | None = None,
    utc_offset: int | None = None,
    scope: str = "user",
    chat_id: str | None = None,
    activity_event_count: int | None = None,
    corpus_stats: dict | None = None,
    discovery_messages: list[str] | None = None,
    discovery_dates: list | None = None,
    discovery_message_meta: list[dict] | None = None,
) -> dict:
    """Есть ли уже посчитанный профиль для этих сообщений.

    Нужно UI: перед запуском анализа предложить открыть сохранённый
    результат или пересчитать заново. Кэш — в памяти процесса, поэтому
    после перезапуска бэкенда available=False, а не «устаревший профиль».
    """
    if not messages:
        return {
            "available": False,
            "createdAt": None,
            "ageSeconds": None,
            "computeRequested": runtime.current().requested,
            "computeMode": runtime.current().mode,
            "computeFingerprint": runtime.fingerprint(),
        }
    info = _cache_info(
        _profile_cache_key(
            username,
            messages,
            datetimes,
            dates,
            message_meta,
            subscriptions,
            profile_history,
            utc_offset,
            scope,
            chat_id,
            activity_event_count,
            corpus_stats,
            discovery_messages,
            discovery_dates,
            discovery_message_meta,
        )
    )
    compute = {
        "computeRequested": runtime.current().requested,
        "computeMode": runtime.current().mode,
        "computeFingerprint": runtime.fingerprint(),
    }
    if not info:
        return {"available": False, "createdAt": None, "ageSeconds": None, **compute}
    return {"available": True, **info, **compute}


def analyze_profile(
    username: str,
    messages: list[str],
    datetimes: list | None = None,
    dates: list | None = None,
    message_meta: list[dict] | None = None,
    use_cache: bool = True,
    subscriptions: list[str] | None = None,
    profile_history: dict | None = None,
    utc_offset: int | None = None,
    source_chat_index: int | None = None,
    scope: str = "user",
    chat_id: str | None = None,
    activity_event_count: int | None = None,
    corpus_stats: dict | None = None,
    discovery_messages: list[str] | None = None,
    discovery_dates: list | None = None,
    discovery_message_meta: list[dict] | None = None,
) -> ProfileAnalysisResponse:
    """dates — ISO-даты параллельно messages (для разметки чанков Laya).

    message_meta — необязательные метаданные сообщений из экспорта Telegram
    ({"forwarded": bool, ...}), параллельно messages. Нужны риск-модулю:
    форвард — не речь автора. Без них чужая речь определяется по тексту.

    subscriptions — названия каналов/групп из полного экспорта: второй
    источник интересов (п.1 ТЗ). profile_history — разобранный раздел
    «Информация об аккаунте» (п.2 ТЗ), уже в виде dict схемы.

    utc_offset — часовой пояс пользователя (п.3 ТЗ). None — взять из
    настроек установки; если и там пусто, показываются только «тихие часы».

    use_cache=False — принудительный пересчёт: кэш читается, но не
    используется, а свежий результат его перезаписывает.
    """
    started = perf_counter()
    logger.info("Analyze profile started: username='%s', messages=%s", username, len(messages))
    if not messages:
        raise HTTPException(status_code=400, detail="Список сообщений пуст: нет текста для анализа.")

    scope = "chat" if scope == "chat" else "user"
    risk_flags = _forwarded_flags(messages, message_meta)
    discovery_corpus = (
        list(discovery_messages)
        if discovery_messages is not None
        else list(messages)
    )
    discovery_corpus_dates = (
        list(discovery_dates)
        if discovery_dates is not None
        else list(dates or [])
    )
    discovery_corpus_meta = (
        list(discovery_message_meta)
        if discovery_message_meta is not None
        else list(message_meta or [])
    )
    discovery_flags = _forwarded_flags(discovery_corpus, discovery_corpus_meta)
    chat_scope = scope == "chat"
    corpus_stats = dict(corpus_stats or {})

    cache_key = _profile_cache_key(
        username,
        messages,
        datetimes,
        dates,
        message_meta,
        subscriptions,
        profile_history,
        utc_offset,
        scope,
        chat_id,
        activity_event_count,
        corpus_stats,
        discovery_messages,
        discovery_dates,
        discovery_message_meta,
    )
    if use_cache:
        cached = _cache_get(cache_key)
        expected_risk_status = "completed" if settings.risk_enabled else "disabled"
        expected_risk_mode = (
            "high-recall"
            if settings.risk_enabled and settings.risk_discovery_enabled
            else "gated"
        )
        # Ошибка риска не кэшируется, но проверка совместимости защищает и от
        # старой/чужой записи: completed нельзя выдать за disabled, и наоборот.
        # Старый профиль без discovery не считается высокоточным результатом.
        if (
            cached
            and cached.meta.riskStatus == expected_risk_status
            and cached.meta.riskMode == expected_risk_mode
            and (
                expected_risk_mode != "high-recall"
                or cached.riskDiscovery.status in {"completed", "partial"}
            )
        ):
            logger.info("Analyze profile cache hit: username='%s'", username)
            # Кэш хранит рассчитанные факты, но не должен замораживать форму
            # текста отчёта. Пересобираем report текущим сборщиком, чтобы
            # старые записи не возвращали цитаты или report-level дисклеймер.
            profile_data = cached.model_dump()
            try:
                fresh_report = ReportBlock(**_build_report(profile_data))
            except Exception:
                logger.exception("Cached report rebuilding failed")
                fresh_report = ReportBlock()
            return cached.model_copy(update={
                "report": fresh_report,
                "meta": cached.meta.model_copy(
                    update={"usedCache": True, "timingsMs": {}}
                ),
            })
    else:
        logger.info("Analyze profile cache bypassed: username='%s'", username)

    with request_scope() as request_scope_obj:
        full_text_raw = " ".join(messages)
        lang, lang_conf = detect_language(full_text_raw)

        limited_for_patterns = messages[: settings.max_messages_for_patterns]
        limited_for_clustering = messages[: settings.max_messages_for_clustering]

        with stage("preprocess"):
            processed_messages = [preprocess_text(msg) for msg in limited_for_patterns]
        all_lemmas = [word for msg in processed_messages for word in msg]

        if not all_lemmas:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Ошибка анализа текста: в сообщениях нет значимых слов "
                    "(пунктуация, эмодзи и стоп-слова не учитываются)."
                ),
            )

        # 1. Тональность: распределение pos/neu/neg по сообщениям + динамика
        # и грубость. Эмоции как категории в профиль не выносятся, но их
        # разметка остаётся источником тональности.
        date_list = list(dates or [])
        with stage("emotions"):
            tonality, emotions, emotion_details = _emotion_details(messages)
            sentiment = build_sentiment(messages, date_list, emotion_details)

        # 2. Ключевые слова (частота существительных по сообщениям)
        with stage("keywords"):
            keywords = _extract_keywords(processed_messages)

        # 3. Интересы: по умолчанию включены (INTERESTS_ENABLED=1).
        # Кластеризация — отдельный признак профиля, а не decision-слой Laya.
        rich_messages = []
        for i, message in enumerate(messages):
            meta = dict((message_meta or [])[i]) if i < len(message_meta or []) else {}
            rich_messages.append({
                **meta,
                "text": message,
                "author": str(meta.get("author") or username),
                "date": date_list[i] if i < len(date_list) else "",
            })
        interests = []
        if settings.interests_enabled:
            with stage("interests"):
                interests = _extract_interests_dynamic(rich_messages)
                # П.1 ТЗ: подписки — второй источник тем. Кластеры по
                # названиям каналов сливаются с темами переписки, источник
                # остаётся видимым (messages / subscriptions / both).
                if subscriptions:
                    channel_interests = _extract_channel_interests(subscriptions)
                    if channel_interests:
                        interests = _merge_interests(interests, channel_interests)
                # Слияние возвращает словари (в них есть source), а кластеры
                # переписки — InterestScore. Дальше нужен один тип: и LLM-
                # проверка, и ответ API работают с полями модели.
                interests = [
                    item if isinstance(item, InterestScore) else InterestScore(**item)
                    for item in interests
                ]

        # 4. Речевые паттерны
        with stage("patterns"):
            patterns = _extract_patterns(processed_messages, messages)

        # 5. Демография + стиль
        if chat_scope:
            gender = "Не применимо к профилю чата"
            age = "Не применимо к профилю чата"
            gender_conf = 0.0
            age_conf = 0.0
            gender_debug = {"source": "not-applicable", "note": "Персональный пол не определяется для группы"}
            age_debug = {"source": "not-applicable", "note": "Персональный возраст не определяется для группы"}
            birthday_age = {}
            events = {}
            gender_consistency_precheck = None
        else:
            with stage("demographics"):
                gender, gender_conf = _detect_gender_smart(rich_messages)
                # Пол и возраст — две независимые половины стадии, обе проходят
                # по всей переписке. Отметка показывает, что работа идёт, а не
                # встала на одном проценте.
                report_progress(0.45)
                age, age_conf = _detect_age_by_rubert(rich_messages)
                # Дата рождения из профиля — прямой факт, сильнее любых текстовых
                # маркеров. Маркеры остаются фолбэком и видны в ageDebug.
                birthday_age = age_from_birthday(
                    ((profile_history or {}).get("fields") or {}).get("birthday", ""),
                    reference=_last_message_date(date_list),
                )
                if birthday_age.get("age"):
                    age = birthday_age["age"]
                    age_conf = birthday_age["confidence"]
                flat_for_age = "\n".join(
                    str(message.get("text", "") or "") for message in rich_messages
                )
                # Раскладка пола: по ней видно, какие слова и в каких клаузах
                # дали вес каждой стороне. Нужно для разбора сомнительных вердиктов.
                gender_debug = gender_debug_report(
                    "\n".join(str(message.get("text", "") or "") for message in rich_messages)
                )
                # Раскладка возраста: вес каждой категории по маркерам этапа.
                age_debug = age_report(flat_for_age)
                # Оценка по событиям (год окончания школы, стаж, армия, дети).
                # Заполняется всегда, даже если вердикт вынесен по маркерам:
                # иначе не видно, что конкретные даты в тексте были и что они
                # дали. Источник «events» ставится, только если вердикт совпал
                # с медианой событий.
                reference_date = _last_message_date(date_list)
                events = age_events_report(
                    flat_for_age,
                    reference_year=reference_date.year if reference_date else None,
                )
                if events.get("signals"):
                    age_debug.update(
                        {
                            "eventsLow": events.get("low"),
                            "eventsHigh": events.get("high"),
                            "eventsMedian": events.get("years"),
                            "eventsConfidence": events.get("confidence", 0.0),
                            "eventsSignals": events.get("signals", []),
                            "eventsNote": events.get("note", ""),
                        }
                    )
                if (
                    not birthday_age.get("age")
                    and explicit_age_years(flat_for_age) is None
                    and events.get("years") is not None
                ):
                    band = age_band_for_years(int(events["years"]))
                    if band and age == band[0]:
                        age_debug["source"] = "events"
                        age_debug["ageYears"] = int(events["years"])
                        age_debug["note"] = (
                            f"Оценка по событиям: {events['low']}–{events['high']} лет, "
                            f"медиана {events['years']}."
                        )
                if birthday_age:
                    age_debug["source"] = (
                        "birthday" if birthday_age.get("age") else age_debug["source"]
                    )
                    age_debug["note"] = str(birthday_age.get("note") or "")
                    if birthday_age.get("ageYears") is not None:
                        age_debug["ageYears"] = int(birthday_age["ageYears"])
                # Проверка конфликта рода по формам автора — до LLM: модель
                # может промолчать, но «я сказала» при мужском вердикте обязано
                # быть видно.
                gender_consistency_precheck = gender_consistency_report(
                    gender, gender_debug
                )

        # 6. Занятость, активность и места считаются ДО риск-стадии: эти
        # правила не зависят от моделей риска, а LLM-проверка профиля должна
        # идти раньше LLM риска, чтобы одна и та же модель загрузилась один
        # раз, а не дважды.
        if chat_scope:
            occupation = "Не применимо к профилю чата"
            occ_conf = 0.0
            occupation_evidence: list[str] = []
        else:
            with stage("occupation"):
                occupation, occ_conf = _extract_occupation_smart(rich_messages)
            occupation_evidence = []
            if not _is_unknown_occupation(occupation, occ_conf):
                try:
                    occupation_evidence = _occupation_evidence(rich_messages, occupation)
                except Exception:
                    logger.exception("Occupation evidence extraction failed")
                    occupation_evidence = []

        age_conf = _clamp_confidence(age_conf)
        gender_conf = _clamp_confidence(gender_conf)
        occ_conf = _clamp_confidence(occ_conf)

        # 7. Временные паттерны активности (P0: по полю date экспорта)
        with stage("activity"):
            activity_dict = _analyze_activity(datetimes)
            # coverage = доля сообщений с валидными датами от всех сообщений
            try:
                denominator = activity_event_count if chat_scope else len(messages)
                activity_dict["coverage"] = round(
                    min(int(activity_dict.get("totalWithDates", 0)) / max(int(denominator or 0), 1), 1.0), 2
                )
            except (TypeError, ValueError, ZeroDivisionError):
                activity_dict["coverage"] = 0.0

        if chat_scope:
            activity_dict["chronotype"] = "Не применимо к профилю чата"
            activity_dict["timezoneNote"] = "График использует нормализованные даты экспорта; общий часовой пояс чата не определяется."
            location_dict = {
                "value": "Не применимо к профилю чата",
                "confidence": 0.0,
                "evidence": [],
                "method": "not-applicable",
                "locations": [],
                "timezoneNote": "Часовой пояс не определяется для агрегированного профиля чата.",
            }
        else:
            # 8. Предполагаемое местоположение (P0: само-упоминания + газетир + NER).
            # Часовой пояс считается позже, когда к местам добавятся найденные
            # LLM: пояс выводится именно по месту, поэтому порядок важен.
            with stage("location"):
                location_dict = _detect_location(messages, language=lang)

        # 9. LLM-проверка профиля (опция): возраст, места, занятость и
        # намеренная смена рода. Правила остаются базой; модель дополняет их
        # только там, где ответ подкреплён дословной цитатой. Слой стоит до
        # риск-стадии, потому что использует ту же LLM.
        profile_llm_result: dict = {}
        gender_consistency = gender_consistency_precheck or None
        occupation_source = "not-applicable" if chat_scope else "text"
        if not chat_scope and settings.profile_llm_enabled:
            try:
                if settings.profile_llm_free_models:
                    try:
                        from app.services import model_registry, risk_gliner

                        risk_gliner.release()
                        model_registry.release_embedding()
                    except Exception:
                        logger.exception("Profile LLM: освобождение памяти не удалось")
                with stage("profile.llm"):
                    profile_llm_result = _analyze_profile_llm(
                        messages,
                        gender_debug=gender_debug,
                        occupation=occupation,
                        age=age,
                        locations=[
                            str(item.get("name") or "")
                            for item in (location_dict.get("locations") or [])
                        ],
                        person_name=str(
                            ((profile_history or {}).get("fields") or {}).get(
                                "first_name", ""
                            )
                        ),
                        interests=[
                            item.model_dump()
                            for item in interests
                            if not _is_placeholder_interest(item)
                        ],
                        reference_year=(
                            reference_date.year if reference_date else None
                        ),
                    )
            except Exception:
                logger.exception("Profile LLM stage failed, продолжаем по правилам")
                profile_llm_result = {}

            llm_min_conf = float(settings.profile_llm_min_confidence)

            llm_age = (profile_llm_result or {}).get("age")
            if llm_age:
                age_debug["llmYears"] = int(llm_age["years"])
                age_debug["llmConfidence"] = round(float(llm_age["confidence"]), 2)
                age_debug["llmQuote"] = str(llm_age.get("quote") or "")[:220]
                age_debug["llmNote"] = (
                    f"LLM: {llm_age['years']} лет по цитате «{llm_age.get('quote')}»."
                )
                # Факт из даты рождения сильнее любой оценки по тексту.
                if (
                    not birthday_age.get("age")
                    and float(llm_age["confidence"]) >= llm_min_conf
                ):
                    band = age_band_for_years(int(llm_age["years"]))
                    if band:
                        age = band[0]
                        age_conf = min(0.95, 0.55 + 0.4 * float(llm_age["confidence"]))
                        age_debug["source"] = "llm"
                        age_debug["ageYears"] = int(llm_age["years"])
                        age_debug["note"] = (
                            f"{llm_age['years']} лет по цитате "
                            f"«{llm_age.get('quote')}» — ответ LLM, не дата рождения."
                        )

            llm_occupation = (profile_llm_result or {}).get("occupation")
            if llm_occupation and float(llm_occupation["confidence"]) >= llm_min_conf:
                title = str(llm_occupation["title"]).strip()
                quote = str(llm_occupation.get("quote") or "")
                if _same_occupation(occupation, title):
                    occ_conf = max(occ_conf, float(llm_occupation["confidence"]))
                    occupation_source = "both"
                    if quote and quote not in occupation_evidence:
                        occupation_evidence = (occupation_evidence + [quote])[:3]
                else:
                    # Правило могло взять служебную фразу с высокой
                    # уверенностью («срок обучения 5 лет»), поэтому при
                    # валидном ответе LLM его слово решающее: модель видит
                    # клаузу целиком, а не первые четыре слова после зачина.
                    occupation = title
                    occ_conf = max(0.55, float(llm_occupation["confidence"]))
                    occupation_source = "llm"
                    occupation_evidence = [quote]

            llm_locations = (profile_llm_result or {}).get("locations") or []
            if llm_locations:
                merged: dict[str, dict] = {
                    str(item.get("name") or "").lower(): dict(item)
                    for item in (location_dict.get("locations") or [])
                    if item.get("name")
                }
                for item in llm_locations:
                    name = str(item.get("name") or "").strip()
                    quote = str(item.get("quote") or "").strip()
                    if not name or not _is_plausible_location(name, quote):
                        continue
                    key = name.lower()
                    confidence = float(item.get("confidence") or 0.0)
                    current = merged.get(key)
                    if current is None:
                        merged[key] = {
                            "name": name[:60],
                            "confidence": round(min(0.95, confidence), 2),
                            "evidence": [quote] if quote else [],
                            "method": "llm",
                        }
                        continue
                    current["confidence"] = round(
                        min(
                            0.95,
                            max(float(current.get("confidence") or 0.0), confidence) + 0.03,
                        ),
                        2,
                    )
                    evidence = list(current.get("evidence") or [])
                    if quote and quote not in evidence and len(evidence) < 2:
                        evidence.append(quote)
                    current["evidence"] = evidence
                    if "+llm" not in str(current.get("method") or ""):
                        current["method"] = f"{current.get('method') or 'rules'}+llm"
                ordered = sorted(
                    merged.values(),
                    key=lambda item: -float(item.get("confidence") or 0.0),
                )[:5]
                if ordered:
                    primary = ordered[0]
                    location_dict["locations"] = ordered
                    location_dict["value"] = str(primary.get("name") or "")[:60]
                    location_dict["confidence"] = round(
                        float(primary.get("confidence") or 0.0), 2
                    )
                    location_dict["evidence"] = list(primary.get("evidence") or [])
                    location_dict["method"] = str(primary.get("method") or "llm")

            llm_consistency = (profile_llm_result or {}).get("genderConsistency")
            if llm_consistency and float(llm_consistency["confidence"]) >= llm_min_conf:
                gender_consistency = {
                    **llm_consistency,
                    "source": "llm",
                }
            elif profile_llm_result.get("genderChecked"):
                if gender_consistency:
                    # Формы обоих родов есть, но LLM не считает смену
                    # намеренной. Конфликт не скрываем — добавляем её вывод
                    # к разбору, чтобы было видно, кто что сказал.
                    gender_consistency["note"] = (
                        str(gender_consistency.get("note") or "").strip()
                        + " LLM не подтвердила намеренность: возможно, "
                        "шутка, цитата или опечатка."
                    ).strip()
                else:
                    # Слой проверял род и не нашёл конфликта. Это не
                    # молчание модели, а ответ «расхождений нет».
                    gender_consistency = {
                        "mismatch": False,
                        "direction": "",
                        "confidence": 0.0,
                        "quote": "",
                        "note": "LLM проверила род: намеренной смены не найдено.",
                        "source": "llm",
                    }
            if gender_consistency and gender_consistency.get("mismatch"):
                # Вердикт по морфологии не переписываем: снижаем уверенность
                # и показываем причину. Подмена пола была бы вторым вердиктом
                # без разметки.
                conflict_conf = float(gender_consistency.get("confidence") or 0.0)
                gender_conf = _clamp_confidence(
                    gender_conf * (1.0 - 0.4 * conflict_conf)
                )

            # Темы интересов модель видела как кандидатов кластеризации.
            # Она может убрать «ахахаха», но не добавить тему, которой не
            # было: нового списка она не возвращает, только keep по id.
            if profile_llm_result.get("interestsChecked"):
                interests = _apply_interest_review(
                    interests, profile_llm_result.get("interests") or []
                )

            if profile_llm_result and settings.profile_llm_release_after_use:
                # Всегда выгружаем после проверки профиля: дальше идёт
                # GLiNER (quality-режим сканирует все сообщения), и 2B вместе
                # с ним не влезает в 5.6 ГБ VRAM. Риск-слой загрузит модель
                # заново только когда дойдёт до своих кандидатов.
                _release_profile_llm()

        # 9b. Часовой пояс (п.3 ТЗ) — по найденным местам, включая места от
        # LLM. Ручной выбор пояса убран: пояс города — факт из IANA, а не
        # настройка. Явное смещение в датах остаётся сильнее. `reference` —
        # дата последнего сообщения: летнее время зависит от даты, и
        # пересчитывать профиль через полгода с другим смещением нельзя.
        if not chat_scope:
            with stage("timezone"):
                location_dict.update(
                    _estimate_timezone(
                        datetimes,
                        activity_dict.get("hourlyCounts"),
                        user_offset=_effective_utc_offset(utc_offset),
                        locations=location_dict.get("locations"),
                        reference=_last_message_date(date_list),
                    )
                )

        # 10. Риск: основной high-recall поиск сообщений + отдельный legacy
        # participation-вердикт. Поиск не фильтрует новости/третьих лиц и
        # возвращает кандидатов человеку; категории остаются подтверждённым
        # legacy-слоем. Стадия идёт до стиля, чтобы GLiNER не конкурировал с Laya.
        risk_items: list[dict] = []
        discovery_result: dict | None = None
        discovery_status = "disabled"
        discovery_note = ""
        verdict_error = False
        risk_status = "completed"
        risk_note = ""
        if not settings.risk_enabled:
            risk_status = "disabled"
            risk_note = "Проверка категорий риска отключена настройками."
            discovery_note = risk_note
        elif not settings.risk_discovery_enabled and not settings.risk_verdict_enabled:
            risk_status = "disabled"
            risk_note = "Поиск сообщений и дополнительный каскад категорий риска отключены."
            discovery_note = "Поиск сообщений-кандидатов отключён настройками."
        else:
            with stage("risk"):
                try:
                    if settings.risk_discovery_enabled:
                        try:
                            discovery_result = _discover_risk(
                                discovery_corpus,
                                forwarded=discovery_flags or None,
                                dates=discovery_corpus_dates,
                            )
                            discovery_status = "completed"
                        except Exception:
                            logger.exception("Risk discovery failed")
                            discovery_status = "error"
                            discovery_note = "Поиск сообщений-кандидатов не завершился из-за ошибки."
                    if settings.risk_verdict_enabled:
                        try:
                            risk_items = _analyze_risk(
                                messages, forwarded=risk_flags or None, dates=date_list
                            )
                        except Exception:
                            logger.exception("Risk verdict analysis failed")
                            verdict_error = True
                            risk_note = "Проверка категорий риска не завершилась из-за ошибки."
                    if discovery_status == "error" or verdict_error:
                        risk_status = "error"
                        if not risk_note:
                            risk_note = discovery_note
                    else:
                        risk_status = "completed"
                finally:
                    # Discovery работает перед legacy-каскадом и может грузить
                    # те же модели. Если legacy выключен, risk.py их не отпустит.
                    if settings.risk_discovery_enabled:
                        from app.services import risk_discovery as _risk_discovery
                        from app.services import risk_embed, risk_gliner

                        if settings.risk_gliner_release_after_use:
                            risk_gliner.release()
                        if settings.risk_embed_release_after_use:
                            risk_embed.release()
                            _risk_discovery.reset_anchor_cache()
        risk_discovery_block = _discovery_block(
            discovery_result,
            enabled=bool(settings.risk_enabled and settings.risk_discovery_enabled),
            status=discovery_status,
            note=discovery_note,
            message_meta=discovery_corpus_meta,
            dates=discovery_corpus_dates,
            source_chat_index=source_chat_index,
        )

        # 11. Контакты и ссылки автора: телефоны, email, адреса, соцсети,
        # мессенджеры, прочие ссылки. Только извлечение по тексту — моделей
        # нет, поэтому стадия стоит после риска и не мешает выгрузке guard.
        if chat_scope:
            identifiers_dict = {"note": "Контакты участников не собираются в профиле чата"}
        else:
            with stage("identifiers"):
                try:
                    identifiers_dict = _extract_identifiers(messages, date_list, risk_flags or None)
                except Exception:
                    logger.exception("Identifier extraction failed, continuing without block")
                    identifiers_dict = {}

        # 11b. Ссылки как признак: куда ведут, что за ресурс, о чём тема и
        # нет ли совпадения с Республиканским списком. Только правила и
        # морфология — моделей нет, поэтому стадия стоит рядом с контактами.
        if chat_scope:
            links_dict = {"note": "Ссылки участников не собираются в профиле чата"}
        else:
            with stage("links"):
                try:
                    links_dict = _analyze_links(messages, date_list, risk_flags or None)
                except Exception:
                    logger.exception("Link profile failed, continuing without block")
                    links_dict = {}

        # 12. Стиль: Laya загружается последней, чтобы не встречаться в
        # памяти с GLiNER/LLM-адъюдикатором.
        if chat_scope:
            comm_style = "Не применимо к профилю чата"
            comm_style_conf = 0.0
        else:
            with stage("style"):
                comm_style, comm_style_conf = _analyze_communication_style_detailed(rich_messages, tonality)
        comm_style_conf = _clamp_confidence(comm_style_conf)

        occupation_evidence = [
            str(quote)[:220]
            for quote in occupation_evidence
            if str(quote or "").strip()
        ][:3]

        response = ProfileAnalysisResponse(
            username=username,
            demographics=Demographics(
                age=age,
                ageConfidence=age_conf,
                gender=gender,
                genderConfidence=gender_conf,
                occupation=occupation,
                occupationConfidence=occ_conf,
                occupationSource=occupation_source,
                occupationEvidence=occupation_evidence,
                genderDebug=GenderDebug(**gender_debug),
                ageDebug=AgeDebug(**age_debug),
                genderConsistency=(
                    GenderConsistency(**gender_consistency)
                    if gender_consistency
                    else None
                ),
            ),
            topicsAndInterests=interests if interests else [_unknown_interest()],
            nlpAnalysis=NlpAnalysis(
                tonality=Tonality(**tonality),
                emotions=emotions if settings.emotions_block_enabled else [],
                sentiment=SentimentProfile(**sentiment),
                communicationStyle=comm_style,
                communicationStyleConfidence=comm_style_conf,
                speechPatterns=patterns if patterns else [],
                keywords=keywords,
            ),
            activity=ActivityProfile(**activity_dict),
            location=LocationGuess(**location_dict),
            riskCategories=[RiskCategory(**item) for item in risk_items],
            riskDiscovery=risk_discovery_block,
            identifiers=IdentifiersBlock(**identifiers_dict),
            links=LinkProfileBlock(**links_dict),
            profileHistory=ProfileHistoryBlock(**(profile_history or {})),
            report=ReportBlock(),
            meta=AnalysisMeta(
                usedCache=False,
                processedMessages=len(messages),
                messagesUsedForPatterns=min(len(processed_messages), settings.max_messages_for_patterns),
                messagesUsedForInterests=min(len(limited_for_clustering), settings.max_messages_for_clustering) if interests else 0,
                sentimentSampleSize=min(len(messages), settings.emotion_sample_size),
                language=lang,
                languageConfidence=lang_conf,
                computeMode=runtime.current().mode,
                computeRequested=runtime.current().requested,
                computeDtype=runtime.dtype_name(),
                computeFallbackReason=runtime.current().fallback_reason,
                computeFingerprint=runtime.fingerprint(),
                analysisSignature=analysis_signature("profile"),
                modelDevices=_model_devices(),
                riskStatus=risk_status,
                riskNote=risk_note,
                riskMode=(
                    "high-recall"
                    if settings.risk_enabled and settings.risk_discovery_enabled
                    else "gated"
                ),
                scope=scope,
                chatId=chat_id or corpus_stats.get("chatId", ""),
                authorCount=int(corpus_stats.get("authorCount", 0)),
                unknownAuthorCount=int(corpus_stats.get("unknownAuthorCount", 0)),
                sourceMessageCount=int(corpus_stats.get("sourceMessageCount", len(messages))),
                activityEventCount=int(corpus_stats.get("activityEventCount", activity_event_count if activity_event_count is not None else len(messages))),
                skippedService=int(corpus_stats.get("skippedService", 0)),
                skippedForwarded=int(corpus_stats.get("skippedForwarded", 0)),
                mediaOnlyCount=int(corpus_stats.get("mediaOnlyCount", 0)),
                disabledPersonalStages=list(corpus_stats.get("disabledPersonalStages", [])),
                sourceSchemaVersion=SOURCE_SCHEMA_VERSION,
            ),
        )
        # 7b. Проверяемые источники: точные реплики для цитат и область
        # расчёта для агрегатов. Не меняют вердикты и confidence.
        with stage("sources"):
            source_map = _build_report_sources(
                response.model_dump(),
                messages,
                message_meta,
                date_list,
                subscriptions,
                profile_history,
                source_chat_index,
                datetimes,
                activity_event_count,
                discovery_corpus,
                discovery_corpus_meta,
                discovery_corpus_dates,
            )
            response.reportSources = {
                key: [ReportSource(**source) for source in sources]
                for key, sources in source_map.items()
            }
        # 8. Текстовый отчёт (P0: сводка + детали, без цитат и дисклеймера)
        with stage("report"):
            try:
                response.report = ReportBlock(**_build_report(response.model_dump()))
            except Exception:
                logger.exception("Report building failed")
                response.report = ReportBlock()
        response.meta = response.meta.model_copy(update={"timingsMs": dict(request_scope_obj.timings)})
    # Ошибка риска — временный сбой, а не профиль «без сигналов». Такой
    # результат возвращается владельцу, но не переиспользуется следующим
    # запросом: следующая попытка должна завершить проверку.
    if risk_status != "error":
        _cache_set(cache_key, response)
    elapsed_ms = round((perf_counter() - started) * 1000)
    logger.info(
        "Analyze profile finished: username='%s', keywords=%s, interests=%s, patterns=%s, elapsed_ms=%s",
        username,
        len(response.nlpAnalysis.keywords),
        len(response.topicsAndInterests),
        len(response.nlpAnalysis.speechPatterns),
        elapsed_ms,
    )
    return response


__all__ = [
    "analyze_profile",
    "semantic_search_messages",
    "semantic_search_chat",
    "get_model",
    "get_laya_agent",
    "get_embedding_model",
    "get_emotion_pipeline",
]
