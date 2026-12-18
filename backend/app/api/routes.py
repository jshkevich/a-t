from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response

import asyncio
import base64
import json
import logging
import shutil
import weakref
from pathlib import Path

logger = logging.getLogger(__name__)

from app.importer.telegram_export import (
    get_chat_list,
    get_chat_message_items,
    get_participants,
    get_subscriptions,
    get_user_messages_with_dates,
    get_user_messages_with_meta,
    get_username,
    resolve_chat,
)
from app.schemas import (
    CustomQueryRequest,
    CustomQueryResponse,
    CustomQueryResult,
    LinkPreviewRequest,
    LinkPreviewResponse,
    MediaCapabilitiesResponse,
    MediaIndexManifestItem,
    MediaIndexResponse,
    ProfileAnalysisResponse,
    SemanticSearchRequest,
    SemanticSearchResponse,
    SuggestedTag,
    TelegramAnalyzeRequest,
    TelegramCacheStatusResponse,
    TelegramChatsResponse,
    TelegramExport,
    TelegramParticipant,
    TelegramParticipantsResponse,
    TelegramReportRequest,
    TelegramSemanticSearchRequest,
    TelegramSemanticSearchResponse,
    TelegramSubscription,
    TelegramSubscriptionsResponse,
    UnifiedQueryRequest,
    UnifiedQueryResponse,
    UnifiedSearchRequest,
    UnifiedSearchResponse,
    UserMessages,
)
from app.services.analysis import (
    analyze_profile,
    profile_cache_status,
    semantic_search_chat,
    semantic_search_messages,
)
from app.services import runtime
from app.services.report_export import (
    render_report_docx,
    render_report_pdf,
    safe_filename,
)

router = APIRouter()

# Анализ профиля — тяжёлая CPU-задача (десятки секунд, ~1.5-2 ГБ моделей в
# пике). Два параллельных расчёта в 7.4 ГБ VM заканчивались OOM (exit 137),
# поэтому профили считаются по одному. Очередь видна клиенту: задача в
# состоянии «queued» с текстом «ждём…», а не молчаливое зависание.
#
# Lock — свой на каждый event loop. `asyncio.Lock` запоминает цикл при первом
# захвате и падает при переиспользовании в другом цикле (так бывает в тестах:
# каждый TestClient — новый цикл). В приложении цикл один, поэтому профили
# по-прежнему считаются строго по очереди.
_PROFILE_LOCKS: "weakref.WeakKeyDictionary[object, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _profile_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _PROFILE_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _PROFILE_LOCKS[loop] = lock
    return lock


# Ссылки на фоновые задачи: без них сборщик мусора может убрать задачу
# вместе с её исключением (asyncio держит только weakref).
_BACKGROUND_TASKS: set[asyncio.Task] = set()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.get("/models/status")
async def models_status():
    """Какие модели уже загружены в память (диагностика долгого старта)."""
    from app.config import settings
    from app.services import llm as _llm
    from app.services import risk_llm as _risk_llm
    from app.services import runtime
    from app.services.analysis_signature import analysis_signature
    from app.services.model_registry import loaded_roles, loaded_variants

    heavy = loaded_roles()
    # По умолчанию слой риска идёт через общий embedding-инстанс, поэтому
    # отдельной записи в реестре у него нет — иначе статус врал бы «не загружен».
    shared = {}
    if (
        settings.risk_embed_model_name == settings.embedding_model_name
        and settings.risk_embed_model_revision == settings.embedding_model_revision
    ):
        shared["risk_embed"] = "embedding"
        heavy["risk_embed"] = bool(heavy.get("embedding"))
    return {
        "models": heavy,
        "sharedModels": shared,
        "compute": runtime.describe(),
        "computeVariants": loaded_variants(),
        "analysisSignature": analysis_signature("profile"),
        "modelManifest": {
            "embedding": {
                "model": settings.embedding_model_name,
                "revision": settings.embedding_model_revision,
            },
            "emotion": {
                "backend": settings.sentiment_backend,
                "model": settings.active_sentiment_model_name,
                "revision": settings.active_sentiment_model_revision,
            },
            "laya": {
                "model": settings.laya_model_name,
                "revision": settings.laya_model_revision,
            },
            "spacy": {
                "model": settings.spacy_model_name,
                "installedVersion": runtime.installed_model_version(
                    settings.spacy_model_name
                ),
            },
            "riskGliner": {
                "model": settings.risk_gliner_model_name,
                "revision": settings.risk_gliner_model_revision,
            },
            "riskEmbed": {
                "model": settings.risk_embed_model_name,
                "revision": settings.risk_embed_model_revision,
            },
            "riskGuard": {
                "model": settings.risk_guard_model_name,
                "revision": settings.risk_guard_model_revision,
            },
            "riskLlm": {
                "model": settings.risk_llm_model_name,
                "revision": settings.risk_llm_model_revision,
            },
            "searchText": {
                "enabled": settings.search_text_enabled,
                "model": settings.search_text_model_name,
                "revision": settings.search_text_model_revision,
            },
            "searchReranker": {
                "enabled": settings.search_reranker_enabled,
                "model": settings.search_reranker_model_name,
                "revision": settings.search_reranker_model_revision,
            },
        },
        "llm": {
            "enabled": settings.llm_enabled,
            "model": settings.llm_model_name,
            "revision": settings.llm_model_revision,
            "loaded": _llm.is_loaded(),
        },
        # Quality-режим: отдельный adjudicator не виден в `_MODELS`, потому
        # что грузится своим загрузчиком, а не через общий реестр. Без этого
        # блока нельзя проверить, включён ли LLM-слой, — а именно это
        # спрашивают после старта quality-сборки.
        "riskDiscovery": {
            "enabled": bool(settings.risk_enabled and settings.risk_discovery_enabled),
            "mode": (
                "high-recall"
                if settings.risk_enabled and settings.risk_discovery_enabled
                else "gated"
            ),
            "topKPerCategory": settings.risk_discovery_top_k,
            "channelLimit": settings.risk_discovery_channel_limit,
            "glinerPerCategory": settings.risk_discovery_gliner_per_category,
            "maxSegments": settings.risk_discovery_max_segments,
            "semanticMarginMin": settings.risk_discovery_semantic_margin_min,
            "glinerMinScore": settings.risk_discovery_gliner_min_score,
            "rrfK": settings.risk_discovery_rrf_k,
            "verdictEnabled": settings.risk_verdict_enabled,
        },
        "riskLlm": {
            "enabled": settings.risk_llm_enabled,
            "model": settings.risk_llm_model_name,
            "revision": settings.risk_llm_model_revision,
            "loaded": _risk_llm.is_loaded(),
            "votes": settings.risk_llm_votes,
            "promptVersion": settings.risk_llm_prompt_version,
            "quant": settings.risk_llm_quant,
        },
        # Проверка профиля использует ту же модель: отдельного `loaded` нет,
        # чтобы не показывать два разных состояния одной и той же LLM.
        "profileLlm": {
            "enabled": settings.profile_llm_enabled,
            "model": settings.risk_llm_model_name,
            "revision": settings.risk_llm_model_revision,
            "promptVersion": settings.profile_llm_prompt_version,
            "minConfidence": settings.profile_llm_min_confidence,
        },
    }


@router.post("/analyze", response_model=ProfileAnalysisResponse)
async def analyze(data: UserMessages):
    # to_thread: расчёт занимает секунды-минуты и не должен держать event
    # loop — иначе всё приложение (health, участники, поиск) замирает вместе
    # с ним.
    selection = runtime.resolve_request(data.computeMode)
    async with _profile_lock():
        with runtime.compute_scope(selection):
            profile = await asyncio.to_thread(
                analyze_profile, data.username, data.messages, data.datetimes
            )
    with runtime.compute_scope(selection):
        return await _with_llm_summary(profile)


@router.post("/semantic-search", response_model=SemanticSearchResponse)
async def semantic_search(data: SemanticSearchRequest):
    selection = runtime.resolve_request(data.computeMode)
    with runtime.compute_scope(selection):
        results = await asyncio.to_thread(
            semantic_search_messages,
            query=data.query,
            messages=data.messages,
            top_k=data.topK,
            min_score=data.minScore,
        )
    return SemanticSearchResponse(results=results)


def _active_chat(chat_dict: dict, chat_index: int | None) -> dict:
    """Единая нормализация входа: single-chat или full result.json (P1)."""
    try:
        idx = int(chat_index) if chat_index is not None else None
    except (TypeError, ValueError):
        idx = None
    return resolve_chat(chat_dict, idx)


def _resolved_chat_index(chat_dict: dict, chat_index: int | None) -> int:
    """Исходный индекс выбранного чата, включая авто-выбор крупнейшего."""
    try:
        if chat_index is not None and 0 <= int(chat_index) < len(get_chat_list(chat_dict)):
            return int(chat_index)
    except (TypeError, ValueError):
        pass
    active = _active_chat(chat_dict, chat_index)
    for item in get_chat_list(chat_dict):
        if str(item.get("id")) == str(active.get("id")) and int(item.get("messageCount") or 0) == len(active.get("messages") or []):
            return int(item["index"])
    return 0


@router.post("/telegram/chats", response_model=TelegramChatsResponse)
async def telegram_chats(chat: TelegramExport):
    """Список чатов + подписки для селектора (P1: multi-chat result.json)."""
    from app.schemas import TelegramChatInfo

    chats, subs = await asyncio.to_thread(_chats_and_subscriptions, chat.model_dump())
    return TelegramChatsResponse(
        chats=[TelegramChatInfo(**c) for c in chats],
        subscriptions=[TelegramSubscription(**s) for s in subs],
    )


def _chats_and_subscriptions(raw: dict) -> tuple[list[dict], list[dict]]:
    """Разбор списка чатов и подписок — в рабочем потоке, не в event loop."""
    return get_chat_list(raw), get_subscriptions(raw)


def _subscriptions_only(raw: dict) -> list[dict]:
    return get_subscriptions(raw)


@router.post("/telegram/subscriptions", response_model=TelegramSubscriptionsResponse)
async def telegram_subscriptions(chat: TelegramExport):
    """Только подписки (каналы/группы) — требование ТЗ (P1)."""
    subs = await asyncio.to_thread(_subscriptions_only, chat.model_dump())
    return TelegramSubscriptionsResponse(
        subscriptions=[TelegramSubscription(**s) for s in subs]
    )


@router.post("/telegram/participants", response_model=TelegramParticipantsResponse)
async def telegram_participants(chat: TelegramExport):
    # Back-compat: старый клиент шлёт single-chat; новый — result.json.
    # Без chatIndex выбираем крупнейший чат; с chatIndex — конкретный.
    participants = await asyncio.to_thread(_participants_of, chat.model_dump())
    return TelegramParticipantsResponse(
        participants=[TelegramParticipant(**p) for p in participants]
    )


@router.post("/telegram/link-preview", response_model=LinkPreviewResponse)
async def telegram_link_preview(data: LinkPreviewRequest):
    """Явный предпросмотр HTML-метаданных и OG-изображения, вне профиля/риска."""
    from app.services.link_preview import fetch_link_preview

    result = await asyncio.to_thread(fetch_link_preview, data.url)
    return LinkPreviewResponse(**result)


def _participants_of(raw: dict) -> list[dict]:
    active = _active_chat(raw, raw.get("chatIndex"))
    return get_participants(active)


def _telegram_items(
    chat_dict: dict,
    user_id: str | None,
    username: str | None,
    chat_index: int | None,
    scope: str = "user",
) -> tuple[str, list[dict], list[str], list[str], list[str], list[dict], dict]:
    """Нормализация выбранной области: автор или весь чат.

    Один разбор чата на запрос нужен и анализу, и проверке кэша, и экспорту:
    три копии этой логики разъехались бы по флагам форвардов. Для чата
    текстовый корпус и события активности разделены: пересылка не считается
    речью участника, но остаётся событием на графике активности.
    """
    from fastapi import HTTPException

    chat_scope = scope == "chat"
    if chat_scope:
        chats = get_chat_list(chat_dict)
        if chat_index is None and len(chats) != 1:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Ошибка выбора чата: в файле несколько чатов "
                    f"({len(chats)}). Укажите chatIndex от 0 до {max(0, len(chats) - 1)}."
                ),
            )
        try:
            index = int(chat_index) if chat_index is not None else 0
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=400,
                detail=f"Ошибка выбора чата: chatIndex должен быть целым числом, получено {chat_index!r}.",
            ) from None
        if index < 0 or index >= len(chats):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Ошибка выбора чата: chatIndex={index} вне диапазона "
                    f"(доступно чатов: {len(chats)}, допустимо 0…{max(0, len(chats) - 1)})."
                ),
            )
        active = _active_chat(chat_dict, index)
        items = get_chat_message_items(active, text_only=True, exclude_forwarded=True)
        activity_items = get_chat_message_items(active)
        name = str(active.get("name") or "Чат")
    else:
        active = _active_chat(chat_dict, chat_index)
        items = get_user_messages_with_meta(active, str(user_id))
        activity_items = items
        name = username or get_username(active, str(user_id)) or f"user:{user_id}"

    msgs = [item["text"] for item in items]
    if not msgs:
        if chat_scope:
            detail = (
                f"Ошибка анализа чата «{name}»: нет текстовых сообщений для анализа — "
                "служебные сообщения и вложения без подписей не учитываются."
            )
        else:
            detail = (
                f"Ошибка анализа участника «{username or name}»: "
                "нет текстовых сообщений для анализа."
            )
        raise HTTPException(status_code=400, detail=detail)
    # dates параллельны msgs (включая "" без даты) — для разметки чанков Laya.
    dates = [item["date"].isoformat() if item["date"] is not None else "" for item in items]
    # Для чата активность считается по всем обычным сообщениям, включая
    # медиа без подписи и форварды. Service-сообщения не являются активностью.
    datetimes = [item["date"].isoformat() for item in activity_items if item["date"] is not None]
    message_meta = [
        {key: value for key, value in item.items() if key not in {"text", "date"}}
        for item in items
    ]
    source_chat_index = _resolved_chat_index(chat_dict, chat_index)
    for item in message_meta:
        item["chatIndex"] = source_chat_index
    raw_messages = active.get("messages") or []
    all_text_items = get_chat_message_items(active, text_only=True) if chat_scope else items
    corpus_stats = {
        "chatId": str(active.get("id") or ""),
        "authorCount": len({item["authorId"] for item in activity_items if item.get("authorId")}) if chat_scope else 1,
        "unknownAuthorCount": sum(1 for item in activity_items if not item.get("authorId")),
        "sourceMessageCount": len(activity_items),
        "activityEventCount": len(activity_items),
        "skippedService": max(0, len(raw_messages) - len(activity_items)),
        "skippedForwarded": sum(1 for item in all_text_items if item.get("forwarded")) if chat_scope else 0,
        "mediaOnlyCount": sum(1 for item in activity_items if item.get("hasMedia") and not item.get("hasText")),
        "disabledPersonalStages": [
            "demographics", "occupation", "location", "timezone", "profile.llm",
            "identifiers", "links", "style",
        ] if chat_scope else [],
    }
    return name, items, msgs, datetimes, dates, message_meta, corpus_stats


def _discovery_corpus(
    chat_dict: dict,
    chat_index: int | None,
    scope: str,
) -> tuple[list[str] | None, list[str] | None, list[dict] | None]:
    """Полный текстовый корпус discovery, включая форварды профиля чата.

    Остальные стадии chat-профиля сохраняют прежний корпус без форвардов.
    Discovery не подавляет forwarded-сообщения: они кандидаты для просмотра.
    """
    if scope != "chat":
        return None, None, None
    active = _active_chat(chat_dict, chat_index)
    items = get_chat_message_items(active, text_only=True)
    source_chat_index = _resolved_chat_index(chat_dict, chat_index)
    dates = [item["date"].isoformat() if item["date"] is not None else "" for item in items]
    message_meta = [
        {key: value for key, value in item.items() if key not in {"text", "date"}}
        for item in items
    ]
    for item in message_meta:
        item["chatIndex"] = source_chat_index
    return [item["text"] for item in items], dates, message_meta


def _profile_extras(chat_dict: dict, chat_index: int | None, scope: str = "user") -> tuple[list[str], dict]:
    """Подписки и история профиля — вход в анализ, а не украшение отчёта.

    Подписки (п.1 ТЗ) — названия каналов/групп из полного экспорта, кроме
    активного чата. История профиля (п.2 ТЗ) — разобранный раздел
    «Информация об аккаунте». Недоступность любого куска не ломает анализ:
    возвращается пустой список / честный `available=False`.
    """
    from app.importer.telegram_export import get_subscriptions
    from app.services.profile_history import extract_profile_history

    if scope == "chat":
        return [], {"available": False, "note": "Не применимо к профилю чата"}

    subscriptions: list[str] = []
    try:
        active = _active_chat(chat_dict, chat_index)
        active_id = str(active.get("id") or "")
        subscriptions = [
            str(item.get("name") or "")
            for item in get_subscriptions(chat_dict, limit=120)
            if str(item.get("id") or "") != active_id
            and str(item.get("name") or "").strip()
        ]
    except Exception:
        subscriptions = []
    return subscriptions, extract_profile_history(chat_dict)


def _telegram_profile(
    chat_dict: dict,
    user_id: str | None,
    username: str | None,
    chat_index: int | None = None,
    use_cache: bool = True,
    on_stage=None,
    utc_offset: int | None = None,
    scope: str = "user",
) -> ProfileAnalysisResponse:
    """Посчитать профиль участника. Синхронная функция: вызывается из потока.

    on_stage — необязательный слушатель стадий `(имя, фаза)` для фоновой
    задачи (`services/jobs.py`): по нему UI показывает, что считается сейчас.
    """
    from app.services.perf import stage_listener

    name, _items, msgs, datetimes, dates, message_meta, corpus_stats = _telegram_items(
        chat_dict, user_id, username, chat_index, scope
    )
    discovery_messages, discovery_dates, discovery_message_meta = _discovery_corpus(
        chat_dict, chat_index, scope
    )
    subscriptions, profile_history = _profile_extras(chat_dict, chat_index, scope)
    if on_stage is None:
        return analyze_profile(
            name,
            msgs,
            datetimes,
            dates,
            message_meta=message_meta,
            use_cache=use_cache,
            subscriptions=subscriptions,
            profile_history=profile_history,
            utc_offset=utc_offset,
            source_chat_index=_resolved_chat_index(chat_dict, chat_index),
            scope=scope,
            chat_id=corpus_stats["chatId"],
            activity_event_count=corpus_stats["activityEventCount"],
            corpus_stats=corpus_stats,
            discovery_messages=discovery_messages,
            discovery_dates=discovery_dates,
            discovery_message_meta=discovery_message_meta,
        )
    with stage_listener(on_stage):
        return analyze_profile(
            name,
            msgs,
            datetimes,
            dates,
            message_meta=message_meta,
            use_cache=use_cache,
            subscriptions=subscriptions,
            profile_history=profile_history,
            utc_offset=utc_offset,
            source_chat_index=_resolved_chat_index(chat_dict, chat_index),
            scope=scope,
            chat_id=corpus_stats["chatId"],
            activity_event_count=corpus_stats["activityEventCount"],
            corpus_stats=corpus_stats,
            discovery_messages=discovery_messages,
            discovery_dates=discovery_dates,
            discovery_message_meta=discovery_message_meta,
        )


def _profile_for_request(data: TelegramAnalyzeRequest, on_stage=None) -> ProfileAnalysisResponse:
    """`_telegram_profile` по телу запроса — включая `model_dump` большого чата.

    Дамп экспорта на 30k сообщений — тоже работа (сотни миллисекунд), поэтому
    он делается в том же рабочем потоке, а не в event loop.
    """
    return _telegram_profile(
        data.chat.model_dump(),
        data.userId,
        data.username,
        data.chatIndex,
        use_cache=data.useCache,
        on_stage=on_stage,
        utc_offset=data.utcOffset,
        scope=data.scope,
    )


def _telegram_cache_status(
    chat_dict: dict,
    user_id: str | None,
    username: str | None,
    chat_index: int | None,
    utc_offset: int | None = None,
    scope: str = "user",
) -> dict:
    """Есть ли сохранённый профиль этого участника (для выбора в UI)."""
    name, _items, msgs, datetimes, dates, message_meta, corpus_stats = _telegram_items(
        chat_dict, user_id, username, chat_index, scope
    )
    discovery_messages, discovery_dates, discovery_message_meta = _discovery_corpus(
        chat_dict, chat_index, scope
    )
    subscriptions, profile_history = _profile_extras(chat_dict, chat_index, scope)
    info = profile_cache_status(
        name,
        msgs,
        datetimes,
        dates,
        message_meta=message_meta,
        subscriptions=subscriptions,
        profile_history=profile_history,
        utc_offset=utc_offset,
        scope=scope,
        chat_id=corpus_stats["chatId"],
        activity_event_count=corpus_stats["activityEventCount"],
        corpus_stats=corpus_stats,
        discovery_messages=discovery_messages,
        discovery_dates=discovery_dates,
        discovery_message_meta=discovery_message_meta,
    )
    return {
        **info,
        "username": name,
        "messageCount": len(msgs),
        "scope": scope,
    }


def _cache_status_for_request(data: TelegramAnalyzeRequest) -> dict:
    selection = runtime.resolve_request(data.computeMode)
    with runtime.compute_scope(selection):
        result = _telegram_cache_status(
            data.chat.model_dump(),
            data.userId,
            data.username,
            data.chatIndex,
            utc_offset=data.utcOffset,
            scope=data.scope,
        )
    from app.config import settings
    from app.services.analysis_signature import analysis_signature

    return {
        **result,
        "computeRequested": selection.requested,
        "computeMode": selection.mode,
        "computeFingerprint": runtime.fingerprint(selection),
        "analysisSignature": analysis_signature("profile", selection=selection),
        "riskMode": (
            "high-recall"
            if settings.risk_enabled and settings.risk_discovery_enabled
            else "gated"
        ),
        "scope": data.scope,
    }


async def _with_llm_summary(profile: ProfileAnalysisResponse) -> ProfileAnalysisResponse:
    """Обогатить профиль LLM-сводкой в пуле потоков (не блокирует event loop).

    При выключенном/недоступном LLM возвращает профиль без изменений.
    """
    from app.config import settings

    if not settings.llm_enabled or profile.meta.scope == "chat":
        return profile
    try:
        from app.services.report import attach_llm_summary

        data = await asyncio.to_thread(attach_llm_summary, profile.model_dump())
        return ProfileAnalysisResponse(**data)
    except Exception:
        logger.exception("LLM enrichment failed, returning heuristic profile")
        return profile


@router.post("/telegram/cache-status", response_model=TelegramCacheStatusResponse)
async def telegram_cache_status(data: TelegramAnalyzeRequest):
    """Сохранён ли уже профиль участника: UI предлагает кэш или пересчёт."""
    status = await asyncio.to_thread(_cache_status_for_request, data)
    return TelegramCacheStatusResponse(**status)


@router.post("/telegram/analyze", response_model=ProfileAnalysisResponse)
async def telegram_analyze(data: TelegramAnalyzeRequest):
    selection = runtime.resolve_request(data.computeMode)
    async with _profile_lock():
        with runtime.compute_scope(selection):
            profile = await asyncio.to_thread(_profile_for_request, data)
    with runtime.compute_scope(selection):
        return await _with_llm_summary(profile)


@router.post("/telegram/analyze-job")
async def telegram_analyze_job_start(data: TelegramAnalyzeRequest):
    """Запустить анализ фоном и сразу вернуть идентификатор задачи.

    Зачем отдельный эндпоинт: пока расчёт шёл одним запросом, клиент видел
    только «крутилку» без стадии и не мог отличить медленный шаг от
    зависания. Здесь расчёт живёт в задаче, а прогресс читается отдельно
    (`GET /telegram/analyze-job/{jobId}`) и не держит соединение.
    """
    from app.services import jobs

    selection = runtime.resolve_request(data.computeMode)
    job = jobs.create_job(selection, scope=data.scope)
    task = asyncio.create_task(_run_analysis_job(job, data))
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return {
        "jobId": job.id,
        "status": job.status,
        "computeRequested": selection.requested,
        "computeMode": selection.mode,
        "computeFallbackReason": selection.fallback_reason,
        "scope": data.scope,
    }


async def _run_analysis_job(job, data: TelegramAnalyzeRequest) -> None:
    """Тело фоновой задачи: очередь → расчёт в потоке → результат/ошибка."""
    job.waiting()
    selection = job.compute_selection or runtime.resolve_request(data.computeMode)
    try:
        async with _profile_lock():
            job.start()
            with runtime.compute_scope(selection):
                profile = await asyncio.to_thread(_profile_for_request, data, job.on_stage)
        with runtime.compute_scope(selection):
            profile = await _with_llm_summary(profile)

        # Документ — часть результата анализа, а не отдельный экспорт, который
        # заново считает профиль. Поэтому UI показывает именно этот DOCX и
        # сохраняет его вместе с отчётом; PDF позже собирается из того же
        # profile payload без моделей и Telegram JSON.
        document = None
        document_error = None
        job.on_stage("document", "start")
        try:
            payload = await asyncio.to_thread(render_report_docx, profile.model_dump())
            document = {
                "format": "docx",
                "filename": safe_filename(profile.username, "docx"),
                "mimeType": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "bytes": len(payload),
                "base64": base64.b64encode(payload).decode("ascii"),
            }
        except Exception as exc:  # noqa: BLE001 - профиль остаётся доступен
            document_error = str(exc) or exc.__class__.__name__
            logger.warning("Analysis job %s document failed: %s", job.id, document_error, exc_info=True)
        finally:
            job.on_stage("document", "end")
        job.finish(profile.model_dump(), document=document, document_error=document_error)
    except asyncio.CancelledError:
        # Остановка сервера: задача не должна остаться «выполняющейся» навсегда.
        job.fail("Расчёт прерван остановкой сервера")
        raise
    except Exception as exc:  # noqa: BLE001 - статус важнее типа исключения
        detail = getattr(exc, "detail", None)
        message = str(detail) if detail else str(exc) or exc.__class__.__name__
        logger.warning("Analysis job %s failed: %s", job.id, message, exc_info=True)
        job.fail(message)


@router.get("/telegram/analyze-job/{job_id}")
async def telegram_analyze_job_status(job_id: str):
    """Состояние задачи: стадия, процент, время и (когда готово) профиль."""
    from fastapi import HTTPException

    from app.services import jobs

    job = jobs.get_job(job_id)
    if job is None:
        raise HTTPException(
            status_code=404,
            detail="Задача не найдена: возможно, бэкенд перезапускался. Запустите анализ снова.",
        )
    return JSONResponse(job.snapshot())


@router.post("/telegram/report", response_model=ProfileAnalysisResponse)
async def telegram_report(data: TelegramAnalyzeRequest):
    """Тот же профиль, акцент на поле `report` (сводка, детали, статус проверки)."""
    selection = runtime.resolve_request(data.computeMode)
    async with _profile_lock():
        with runtime.compute_scope(selection):
            profile = await asyncio.to_thread(_profile_for_request, data)
    with runtime.compute_scope(selection):
        return await _with_llm_summary(profile)


async def _profile_for_export(data: TelegramReportRequest | TelegramAnalyzeRequest) -> ProfileAnalysisResponse:
    """Профиль для файла: payload задачи-analysis или legacy-запрос с чатом."""
    if isinstance(data, TelegramReportRequest):
        return data.profile
    selection = runtime.resolve_request(data.computeMode)
    async with _profile_lock():
        with runtime.compute_scope(selection):
            profile = await asyncio.to_thread(_profile_for_request, data)
    with runtime.compute_scope(selection):
        return await _with_llm_summary(profile)


@router.post("/telegram/report.docx")
async def telegram_report_docx(data: TelegramReportRequest | TelegramAnalyzeRequest):
    """Итоговый DOCX из уже рассчитанного профиля (legacy chat тоже поддержан)."""
    profile = await _profile_for_export(data)
    payload = await asyncio.to_thread(render_report_docx, profile.model_dump())
    return _file_response(
        payload,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        safe_filename(profile.username, "docx"),
    )


@router.post("/telegram/report.pdf")
async def telegram_report_pdf(data: TelegramReportRequest | TelegramAnalyzeRequest):
    """PDF из того же документа-модели; повторный анализ не запускается."""
    profile = await _profile_for_export(data)
    payload = await asyncio.to_thread(render_report_pdf, profile.model_dump())
    return _file_response(payload, "application/pdf", safe_filename(profile.username, "pdf"))


def _file_response(payload: bytes, media_type: str, filename: str):
    """Скачивание файла: имя в ASCII, чтобы не ломать заголовок кириллицей."""
    return Response(
        content=payload,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.post("/telegram/semantic-search", response_model=TelegramSemanticSearchResponse)
async def telegram_semantic_search(data: TelegramSemanticSearchRequest):
    selection = runtime.resolve_request(data.computeMode)
    with runtime.compute_scope(selection):
        results = await asyncio.to_thread(_semantic_search_for_request, data)
    return TelegramSemanticSearchResponse(results=results)


def _semantic_search_for_request(data: TelegramSemanticSearchRequest) -> list[dict]:
    chat = data.chat.model_dump()
    return semantic_search_chat(
        chat=_active_chat(chat, chat.get("chatIndex")),
        query=data.query,
        top_users=data.topUsers,
        per_user_k=data.perUserK,
        min_score=data.minScore,
    )


@router.get("/telegram/media-capabilities", response_model=MediaCapabilitiesResponse)
async def telegram_media_capabilities():
    """Что можно индексировать; ни один файл и модель здесь не загружаются."""
    from app.config import settings
    from app.services import runtime

    return MediaCapabilitiesResponse(
        enabled=bool(settings.media_search_enabled and runtime.embedding_modalities() != "text"),
        model=settings.embedding_model_name,
        modalities=runtime.embedding_modalities(),
        ffmpeg=shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None,
        maxItems=max(1, int(settings.media_max_items)),
        maxFileMb=max(1, int(settings.media_max_file_mb)),
        maxTotalMb=max(1, int(settings.media_max_total_mb)),
    )


@router.post("/telegram/media-index", response_model=MediaIndexResponse)
async def telegram_media_index(
    manifest: str = Form(...),
    files: list[UploadFile] = File(...),
):
    """Явно загрузить выбранные медиа во временную сессию поиска.

    Это не анализ профиля: файлы не попадают в отчёт, риск или постоянный
    кэш. Клиентские пути используются только как ключи сопоставления.
    """
    from app.config import settings
    from app.services import media_index

    if len(manifest) > 1024 * 1024:
        raise HTTPException(status_code=413, detail="Манифест медиа слишком большой")
    try:
        raw_items = json.loads(manifest)
        if not isinstance(raw_items, list):
            raise ValueError("manifest должен быть списком")
        items = [MediaIndexManifestItem.model_validate(item) for item in raw_items]
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail="Некорректный манифест медиа") from exc
    if len(items) != len(files):
        raise HTTPException(status_code=400, detail="Число файлов не совпадает с манифестом")
    if len(items) > max(1, int(settings.media_max_items)):
        raise HTTPException(status_code=413, detail="Превышен лимит числа медиафайлов")
    keys = [media_index.media_key(item.sourcePath, item.path) for item in items]
    if len(set(keys)) != len(keys):
        raise HTTPException(status_code=400, detail="В манифесте есть дубликаты медиа")

    session = media_index.create_session()
    try:
        for item, upload in zip(items, files):
            await media_index.add_upload(
                session,
                upload,
                source_path=item.sourcePath,
                relative_path=item.path,
            )
        return MediaIndexResponse(**media_index.finalize_session(session))
    except media_index.MediaIndexError as exc:
        media_index.abort_session(session.id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        media_index.abort_session(session.id)
        logger.exception("Media index upload failed")
        raise HTTPException(status_code=500, detail="Не удалось принять медиафайлы") from exc


@router.delete("/telegram/media-index/{sessionId}")
async def telegram_media_index_delete(sessionId: str):
    from app.services import media_index

    return {"deleted": media_index.delete_session(sessionId)}


@router.post("/telegram/search", response_model=UnifiedSearchResponse)
async def telegram_search(data: UnifiedSearchRequest):
    """Единый поиск: ключевые слова + эмбеддинги + медиа + цвет, один список."""
    from app.config import settings
    from app.services.unified_search import search_chat

    selection = runtime.resolve_request(data.computeMode)
    chat = data.chat.model_dump()
    active = _active_chat(chat, data.chatIndex)
    top_k = min(int(data.topK), max(1, int(settings.search_max_results)))
    media_resolver = None
    media_root = data.mediaDir or settings.media_root or None
    if data.mediaSessionId:
        from app.services import media_index

        if media_index.get_session(data.mediaSessionId) is None:
            raise HTTPException(status_code=410, detail="Медиа-сессия истекла или не найдена")
        media_root = None
        media_resolver = lambda source, path: media_index.resolve_path(
            data.mediaSessionId, source, path
        )
    elif data.mediaDir:
        # Клиент не может заставить сервер читать произвольную папку.
        configured = Path(settings.media_root).expanduser().resolve() if settings.media_root else None
        requested = Path(data.mediaDir).expanduser().resolve()
        if configured is None or not requested.is_relative_to(configured):
            raise HTTPException(status_code=400, detail="mediaDir вне EXPORT_MEDIA_DIR")
        media_root = str(requested)
    with runtime.compute_scope(selection):
        result = await asyncio.to_thread(
            search_chat,
            active,
            data.query,
            data.mode,
            top_k,
            data.minScore,
            None,
            media_root,
            None,
            media_resolver,
        )
    source_chat_index = _resolved_chat_index(chat, data.chatIndex)
    for hit in result.get("hits") or []:
        hit["chatIndex"] = source_chat_index
    return UnifiedSearchResponse(**result)


def _telegram_user_items(chat_dict: dict, user_id: str, chat_index: int | None) -> tuple[str, list[dict]]:
    """Имя + сообщения пользователя как rich items {text, author, date} для разметки чанков."""
    from fastapi import HTTPException

    active = _active_chat(chat_dict, chat_index)
    pairs = get_user_messages_with_dates(active, user_id)
    name = get_username(active, user_id) or f"user:{user_id}"
    items = [
        {"text": text, "author": name,
         "date": dt.isoformat() if dt is not None else ""}
        for text, dt in pairs if str(text or "").strip()
    ]
    if not items:
        raise HTTPException(status_code=400, detail="У пользователя нет текстовых сообщений")
    return name, items


def _telegram_user_texts(chat_dict: dict, user_id: str, chat_index: int | None) -> tuple[str, list[str]]:
    """Имя + плоские тексты (для модулей без разметки чанков)."""
    name, items = _telegram_user_items(chat_dict, user_id, chat_index)
    return name, [str(i.get("text", "")) for i in items]


def _custom_query_result(
    chat_dict: dict,
    user_id: str,
    question: str | None = None,
    tag: str | None = None,
    criteria: dict | None = None,
    score_levels: list | None = None,
    chat_index: int | None = None,
) -> CustomQueryResponse:
    """Синхронный ответ профайла: используется и /custom-query, и /query."""
    from app.services import custom_query as cq

    name, items = _telegram_user_items(chat_dict, user_id, chat_index)
    if (tag or "").strip() and not (question or "").strip() \
            and not criteria and not score_levels:
        result = cq.ask_tag(items, tag)
    else:
        q = (question or "").strip() or "Выбери наиболее подходящий вариант для автора."
        result = cq.ask_custom(items, q, criteria, score_levels)
    return CustomQueryResponse(username=name, result=CustomQueryResult(**result))


@router.post("/telegram/custom-query", response_model=CustomQueryResponse)
async def telegram_custom_query(data: CustomQueryRequest):
    """Произвольный вопрос к профилю («Спросить у профайла», Laya-only).

    Достаточно чего-то одного: question (свободный вопрос), tag
    (разворачивается в вопрос по шаблону) или criteria/score_levels.
    Основной автопрофиль (/telegram/analyze) не затрагивается.
    """
    from fastapi import HTTPException

    if not (data.question or "").strip() and not (data.tag or "").strip() \
            and not data.criteria and not data.score_levels:
        raise HTTPException(
            status_code=400,
            detail="Нужен question, tag, criteria или score_levels",
        )
    result = await asyncio.to_thread(
        _custom_query_result,
        data.chat.model_dump(),
        data.userId,
        data.question,
        data.tag,
        data.criteria,
        data.score_levels,
        data.chatIndex,
    )
    return result


@router.post("/telegram/query", response_model=UnifiedQueryResponse)
async def telegram_query(data: UnifiedQueryRequest):
    """Один запрос: сервер решает — поиск по переписке или вопрос профайлу.

    Намерение определяется эвристикой `services/query_intent.detect_intent`
    и возвращается в `intent`/`reason`, чтобы интерфейс показал, как запрос
    понят. `force` переключает режим вручную. Возвращается ровно один
    результат: `search` (список совпадений) или `answer` (вердикт + цитаты).
    """
    from fastapi import HTTPException

    from app.config import settings
    from app.services.query_intent import detect_intent
    from app.services.unified_search import search_chat

    query = (data.query or "").strip()
    force = data.force if data.force in ("auto", "search", "question") else "auto"
    if force == "auto":
        intent, reason = detect_intent(query)
    else:
        intent, reason = force, "режим выбран вручную"

    if not query:
        return UnifiedQueryResponse(
            intent="search",
            reason=reason,
            forced=force != "auto",
            search=UnifiedSearchResponse(hits=[], error="Пустой запрос"),
        )

    if intent == "question":
        if data.scope == "chat":
            raise HTTPException(
                status_code=400,
                detail="Вопросы к персональному профилю доступны только для участника; для чата используйте поиск",
            )
        if not (data.userId or "").strip():
            raise HTTPException(
                status_code=400,
                detail="Для вопроса нужен userId автора",
            )
        answer = await asyncio.to_thread(
            _custom_query_result,
            data.chat.model_dump(),
            data.userId,
            query,
            None,
            None,
            None,
            data.chatIndex,
        )
        return UnifiedQueryResponse(
            intent="question",
            reason=reason,
            forced=force != "auto",
            answer=answer,
        )

    chat = data.chat.model_dump()
    active = _active_chat(chat, data.chatIndex)
    top_k = min(int(data.topK), max(1, int(settings.search_max_results)))
    selection = runtime.resolve_request(data.computeMode)
    with runtime.compute_scope(selection):
        result = await asyncio.to_thread(
            search_chat,
            active,
            query,
            data.mode,
            top_k,
            data.minScore,
            None,
            data.mediaDir or settings.media_root or None,
        )
    source_chat_index = _resolved_chat_index(chat, data.chatIndex)
    for hit in result.get("hits") or []:
        hit["chatIndex"] = source_chat_index
    return UnifiedQueryResponse(
        intent="search",
        reason=reason,
        forced=force != "auto",
        search=UnifiedSearchResponse(**result),
    )


@router.post("/telegram/suggest-tags", response_model=list[SuggestedTag])
async def telegram_suggest_tags(data: CustomQueryRequest):
    """Авто-гипотезы тем («похоже, тут есть X — спросить?»), без утверждений."""
    from app.services import custom_query as cq

    _name, msgs = await asyncio.to_thread(
        _telegram_user_texts,
        data.chat.model_dump(),
        data.userId,
        data.chatIndex,
    )
    tags = await asyncio.to_thread(cq.suggest_tags, msgs)
    return [SuggestedTag(**t) for t in tags]

