from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ComputeMode = Literal["auto", "cpu", "cuda"]
AnalysisScope = Literal["user", "chat"]


class UserMessages(BaseModel):
    username: str
    messages: list[str]
    # Опциональные ISO-даты параллельно messages (для /analyze без chat-JSON)
    datetimes: list[str] | None = None
    # None — наследовать COMPUTE_MODE процесса; явный выбор действует на запрос.
    computeMode: ComputeMode | None = None


class TelegramExport(BaseModel):
    """Telegram Desktop export JSON (мы не жёстко валидируем структуру целиком)."""

    model_config = ConfigDict(extra="allow")

    messages: list[dict] = Field(default_factory=list)


class TelegramChatInfo(BaseModel):
    index: int = 0
    id: str = "0"
    name: str = "Чат"
    type: str = "unknown"
    messageCount: int = Field(ge=0, default=0)
    textMessageCount: int = Field(ge=0, default=0)


class TelegramSubscription(BaseModel):
    index: int = 0
    id: str = "0"
    name: str = ""
    type: str = "unknown"
    messageCount: int = Field(ge=0, default=0)


class TelegramSubscriptionsResponse(BaseModel):
    subscriptions: list[TelegramSubscription]


class TelegramChatsResponse(BaseModel):
    chats: list[TelegramChatInfo]
    subscriptions: list[TelegramSubscription] = Field(default_factory=list)


class TelegramParticipant(BaseModel):
    id: str
    name: str
    messageCount: int = Field(ge=0, default=0)
    mediaCount: int = Field(ge=0, default=0)
    firstSeen: str = ""
    lastSeen: str = ""


class TelegramParticipantsResponse(BaseModel):
    participants: list[TelegramParticipant]


class LinkPreviewRequest(BaseModel):
    # Явный запрос карточки ресурса; автоматический анализ эти URL не вызывает.
    url: str = Field(min_length=1, max_length=8192)


class LinkPreviewResponse(BaseModel):
    """Безопасные HTML-метаданные и уменьшенное OG/Twitter-изображение."""

    status: Literal["ok", "unsupported", "blocked", "error"]
    url: str = ""
    title: str = ""
    description: str = ""
    siteName: str = ""
    imageDataUrl: str = ""
    note: str = ""


class TelegramAnalyzeRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    chat: TelegramExport
    userId: str | None = None
    username: str | None = None
    # user — один автор (совместимый default), chat — агрегат переписки.
    scope: AnalysisScope = "user"
    # Индекс чата внутри полного result.json (chats.list); None = авто-выбор
    chatIndex: int | None = None
    # False — принудительный пересчёт, даже если профиль уже лежит в кэше.
    # Выбор делает пользователь в UI: «из кэша» или «заново».
    useCache: bool = True
    # auto | cpu | cuda. None — режим процесса; выбор пользователя действует
    # на этот расчёт и его кэш, не меняя глобальные настройки backend.
    computeMode: ComputeMode | None = None
    # Устарело: пояс теперь выводится по найденному месту (`location.py`),
    # ручного выбора в UI нет. Поле оставлено для совместимости API и работает
    # только как запасной вариант, когда место не дало однозначной зоны.
    utcOffset: int | None = Field(default=None, ge=-12, le=14)

    @model_validator(mode="after")
    def validate_scope(self):
        if self.scope == "user" and not str(self.userId or "").strip():
            raise ValueError("Для scope=user нужен userId")
        if self.scope == "chat" and str(self.userId or "").strip():
            raise ValueError("Для scope=chat userId должен быть пустым")
        if self.scope == "chat" and self.utcOffset is not None:
            raise ValueError("Для scope=chat ручной utcOffset не применяется")
        return self


class TelegramCacheStatusResponse(BaseModel):
    """Есть ли уже посчитанный профиль для выбранного участника."""

    available: bool = False
    createdAt: str | None = None
    ageSeconds: int | None = None
    username: str = ""
    messageCount: int = 0
    computeRequested: str = "auto"
    computeMode: str = "cpu"
    computeFingerprint: str = ""
    analysisSignature: str = ""
    riskMode: Literal["gated", "high-recall"] = "gated"
    scope: AnalysisScope = "user"


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    messages: list[str]
    computeMode: ComputeMode | None = None
    topK: int = Field(default=5, ge=1, le=20)
    # Порог — фильтр выдачи, а не уверенность. Шкала EmbeddingGemma ниже,
    # чем была у granite: на своих запросах релевантная цитата даёт 0.21-0.52,
    # посторонняя 0.08-0.20 (замер 2026-11-04), поэтому 0.15.
    minScore: float = Field(default=0.15, ge=0.0, le=1.0)


class SemanticSearchItem(BaseModel):
    message: str
    score: float = Field(ge=0.0, le=1.0)
    index: int = Field(ge=0)


class SemanticSearchResponse(BaseModel):
    results: list[SemanticSearchItem]


class TelegramSemanticSearchRequest(BaseModel):
    chat: TelegramExport
    query: str
    computeMode: ComputeMode | None = None
    topUsers: int = Field(default=5, ge=1, le=20)
    perUserK: int = Field(default=2, ge=1, le=5)
    minScore: float = Field(default=0.15, ge=0.0, le=1.0)


class TelegramSemanticMatch(BaseModel):
    message: str
    score: float = Field(ge=0.0, le=1.0)
    messageIndex: int = Field(ge=0)


class TelegramSemanticUserHit(BaseModel):
    userId: str
    name: str
    score: float = Field(ge=0.0, le=1.0)
    matches: list[TelegramSemanticMatch]


class TelegramSemanticSearchResponse(BaseModel):
    results: list[TelegramSemanticUserHit]


class UnifiedSearchRequest(BaseModel):
    """Единый поиск: ключевые слова + эмбеддинги + медиа одним запросом.

    mode: auto (слияние), keywords (только лексика), semantic (только
    эмбеддинги), media (только вложения). Фильтры можно писать в query:
    `from:Иван`, `type:photo`, `after:2026-01-01`, `"точная фраза"`.
    """

    chat: TelegramExport
    query: str = ""
    mode: str = "auto"
    computeMode: ComputeMode | None = None
    topK: int = Field(default=20, ge=1, le=50)
    minScore: float = Field(default=0.15, ge=0.0, le=1.0)
    chatIndex: int | None = None
    # Папка экспорта на сервере для смыслового поиска по медиа. Если не задана,
    # берётся EXPORT_MEDIA_DIR; без файлов медиа ищется по подписи и типу.
    mediaDir: str | None = None
    # Opaque ID временной медиа-сессии из POST /telegram/media-index.
    # Приоритетнее mediaDir; пути клиента сервер не читает.
    mediaSessionId: str | None = Field(default=None, max_length=128)


class MediaIndexManifestItem(BaseModel):
    sourcePath: str = Field(default="", max_length=2048)
    path: str = Field(min_length=1, max_length=2048)
    kind: Literal["photo", "video", "voice", "audio", "sticker"]


class MediaIndexResponse(BaseModel):
    mediaSessionId: str
    files: int = 0
    bytes: int = 0
    expiresInSeconds: int = 0


class MediaCapabilitiesResponse(BaseModel):
    enabled: bool
    model: str = ""
    modalities: str = "text"
    ffmpeg: bool = False
    maxItems: int = 0
    maxFileMb: int = 0
    maxTotalMb: int = 0


class UnifiedSearchHit(BaseModel):
    kind: str = "text"  # text | photo | video | voice | audio | file | sticker
    message: str = ""
    messageIndex: int = 0
    messageId: int | str | None = None
    chatIndex: int | None = None
    date: str = ""
    author: str = ""
    # В auto это нормированный RRF (относительная сила совпадения), в
    # keywords — BM25, в semantic — косинус. Это не «вероятность».
    score: float = 0.0
    # Raw cross-encoder logit при включённом rerank; не вероятность.
    rerankScore: float | None = None
    sources: list[str] = Field(default_factory=list)  # keywords | semantic | semantic_text | media | color
    mediaPath: str | None = None


class UnifiedSearchMediaInfo(BaseModel):
    total: int = 0
    withCaption: int = 0
    kinds: list[str] = Field(default_factory=list)
    # Доступны ли эмбеддинги медиа (нужны энкодеры модальностей и файлы).
    embeddings: bool = False
    # Цветовой слой работает без embedding-модели, но только для фото/видео.
    colors: bool = False
    available: bool = False
    status: str = "unavailable"  # ready | partial | error | disabled | unavailable
    indexed: int = 0
    cached: int = 0
    failed: int = 0
    missing: int = 0
    colorIndexed: int = 0
    colorFailed: int = 0
    colorMissing: int = 0


class UnifiedSearchTextInfo(BaseModel):
    enabled: bool = False
    model: str = ""
    status: str = "disabled"  # disabled | ready | unavailable | error | skipped
    elapsedMs: int = 0
    error: str = ""


class UnifiedSearchRerankInfo(BaseModel):
    enabled: bool = False
    model: str = ""
    status: str = "disabled"  # disabled | ready | unavailable | error | skipped
    candidates: int = 0
    scored: int = 0
    elapsedMs: int = 0
    error: str = ""


class UnifiedSearchResponse(BaseModel):
    hits: list[UnifiedSearchHit]
    total: int = 0
    returned: int = 0
    mode: str = "auto"
    used: dict[str, bool] = Field(default_factory=dict)
    semanticText: UnifiedSearchTextInfo = Field(default_factory=UnifiedSearchTextInfo)
    rerank: UnifiedSearchRerankInfo = Field(default_factory=UnifiedSearchRerankInfo)
    media: UnifiedSearchMediaInfo = Field(default_factory=UnifiedSearchMediaInfo)
    elapsedMs: int = 0
    error: str = ""


class UnifiedQueryRequest(BaseModel):
    """Один запрос вместо двух: поиск по переписке или вопрос профайлу.

    `force`: auto — намерение определяет сервер, search — принудительно
    искать по сообщениям, question — принудительно спросить профайл.
    Фильтры `from:/type:/after:/before:/"точная фраза"` работают как в
    `/telegram/search`.
    """

    chat: TelegramExport
    userId: str | None = None
    query: str = ""
    mode: str = "auto"
    force: str = "auto"  # auto | search | question
    computeMode: ComputeMode | None = None
    topK: int = Field(default=20, ge=1, le=50)
    minScore: float = Field(default=0.15, ge=0.0, le=1.0)
    chatIndex: int | None = None
    mediaDir: str | None = None
    scope: AnalysisScope = "user"


class CustomQueryRequest(BaseModel):
    """Произвольный вопрос к профилю («Спросить у профайла»).

    Достаточно чего-то одного: свободный question, короткий tag
    (разворачивается в вопрос по шаблону) или choice с criteria.
    score_levels — порядковая шкала для kind=score.
    """

    model_config = ConfigDict(extra="allow")

    chat: TelegramExport
    userId: str
    question: str | None = None
    tag: str | None = None
    criteria: dict[str, str] | None = None
    score_levels: list[str] | None = None
    chatIndex: int | None = None


class CustomQueryResult(BaseModel):
    kind: str = "noul"
    question: str = ""
    tag: str | None = None
    verdict: bool | str | float | None = None
    probability: float | None = None
    probabilities: dict[str, float] = Field(default_factory=dict)
    distribution: dict[str, float] = Field(default_factory=dict)
    levels: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    evidence: list[str] = Field(default_factory=list)
    note: str = "ok"


class CustomQueryResponse(BaseModel):
    username: str
    result: CustomQueryResult


class UnifiedQueryResponse(BaseModel):
    """Ответ единого запроса: размеченное намерение и ровно один результат."""

    intent: str = "search"  # search | question
    reason: str = ""
    forced: bool = False
    answer: CustomQueryResponse | None = None
    search: UnifiedSearchResponse | None = None


class SuggestedTag(BaseModel):
    tag: str
    mentions: int = Field(ge=0, default=0)


class AgeDebug(BaseModel):
    """Диагностика вердикта возраста: вес каждой категории по маркерам.

    Нужна, когда категория выглядит сомнительной: видно, какие признаки
    её набрали и с каким весом.
    """

    # Откуда вердикт: birthday — дата рождения из профиля (факт),
    # llm — оценка языковой модели по цитатам, events — год окончания,
    # стаж, армия, дети (числовой интервал), markers — веса признаков
    # этапа по тексту (оценка). Без этого поля одинаковые категории
    # выглядели одинаково надёжными.
    source: str = "markers"
    ageYears: int | None = None
    note: str = ""
    # Разбор оценки по событиям: интервал 25–75 %, медиана и вклад каждого
    # события. Нужен, чтобы «35–44» можно было оспорить по цифрам, а не
    # принимать на веру.
    eventsLow: int | None = None
    eventsHigh: int | None = None
    eventsMedian: int | None = None
    eventsConfidence: float = Field(ge=0.0, le=1.0, default=0.0)
    eventsSignals: list[dict] = Field(default_factory=list)
    eventsNote: str = ""
    # Вклад LLM-проверки остаётся в разборе даже когда вердикт вынесен по
    # маркерам: иначе не видно, что модель видела те же цитаты и молчала.
    llmYears: int | None = None
    llmConfidence: float = 0.0
    llmQuote: str = ""
    llmNote: str = ""
    scores: dict[str, float] = Field(default_factory=dict)
    total: float = 0.0
    best: str = ""
    share: float = 0.0
    hits: list[dict] = Field(default_factory=list)


class GenderDebug(BaseModel):
    """Диагностика вердикта пола: почему получился именно такой пол.

    Нужна, когда вердикт выглядит неправдоподобно: без раскладки видно
    только итог, и ошибку в одном слове невозможно отличить от «модель
    неправильная». Заполняется всегда, стоимости не добавляет.
    """

    source: str = "none"  # morphology | morphology+explicit | none
    mascScore: float = 0.0
    femaleScore: float = 0.0
    totalScore: float = 0.0
    authorForms: int = 0
    thirdPartyForms: int = 0
    forms: list[dict] = Field(default_factory=list)
    skipped: list[dict] = Field(default_factory=list)
    # Что именно сматчилось в слое самоопределения. Показывается обязательно:
    # раньше именно этот слой молча перебивал морфологию, а разбор об этом
    # не сообщал, из-за чего вердикт выглядел противоречивым.
    explicitMatches: list[dict] = Field(default_factory=list)


class GenderConsistency(BaseModel):
    """Проверка согласованности рода: не выдаёт ли автор себя за другой пол.

    Морфология решает по формам «я сказал/сказала», и на шутке или цитате
    может ошибиться. LLM смотрит цитаты и разбор морфологии и отвечает,
    выглядит ли это намеренной сменой рода. Это **не второй вердикт пола**:
    основной ответ по-прежнему даёт морфология, а здесь видно сомнение и
    причину. Без `mismatch` и цитаты блок пустой.
    """

    mismatch: bool = False
    # male_verdict_female_forms | female_verdict_male_forms | ""
    direction: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    quote: str = ""
    note: str = ""
    source: str = "none"  # llm | none


class Demographics(BaseModel):
    age: str
    ageConfidence: float = Field(ge=0.0, le=1.0, default=0.0)
    gender: str
    genderConfidence: float = Field(ge=0.0, le=1.0, default=0.0)
    occupation: str
    occupationConfidence: float = Field(ge=0.0, le=1.0, default=0.0)
    # text — извлечение конструкций самоуказания, llm — ответ модели по
    # цитатам, both — оба источника дали одну и ту же формулировку.
    occupationSource: str = "text"
    # Цитаты, на которых основана занятость: без них «Срок обучения 5 лет»
    # невозможно отличить от настоящей профессии.
    occupationEvidence: list[str] = Field(default_factory=list)
    genderDebug: GenderDebug | None = None
    ageDebug: AgeDebug | None = None
    genderConsistency: GenderConsistency | None = None


class Tonality(BaseModel):
    positive: int = Field(ge=0, le=100)
    neutral: int = Field(ge=0, le=100)
    negative: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)


class EmotionScore(BaseModel):
    label: str
    percentage: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)


class InterestScore(BaseModel):
    name: str
    confidence: float = Field(ge=0.0, le=1.0)
    # Цитаты-доказательства (инвариант AGENTS.md: вердикт = confidence + evidence).
    # Пустой список — цитат найти не удалось; confidence тогда снижен порогом.
    evidence: list[str] = Field(default_factory=list)
    # Откуда тема: messages (кластеры переписки), subscriptions (каналы и
    # группы из полного экспорта) или both. П.1 ТЗ: подписки должны влиять
    # на интересы, и источник виден, а не смешан в одном числе.
    source: str = "messages"


class KeywordScore(BaseModel):
    keyword: str
    confidence: float = Field(ge=0.0, le=1.0)


class SpeechPatternScore(BaseModel):
    pattern: str
    confidence: float = Field(ge=0.0, le=1.0)


class SentimentExample(BaseModel):
    text: str
    date: str = ""
    label: str = ""


class SentimentDay(BaseModel):
    date: str
    positive: int = 0
    neutral: int = 0
    negative: int = 0
    score: float = 0.0


class RudenessStats(BaseModel):
    """Мат и угрозы: сколько сообщений, доля и примеры."""

    messages: int = 0
    share: float = Field(ge=0.0, le=1.0, default=0.0)
    examples: list[str] = Field(default_factory=list)


class SentimentProfile(BaseModel):
    """Тональность как распределение сообщений + динамика + грубость."""

    positive: int = 0
    neutral: int = 0
    negative: int = 0
    # (positive − negative) / всего сообщений, диапазон −1..1.
    score: float = Field(ge=-1.0, le=1.0, default=0.0)
    label: str = "Не определена"
    timeline: list[SentimentDay] = Field(default_factory=list)
    negativeExamples: list[SentimentExample] = Field(default_factory=list)
    profanity: RudenessStats = Field(default_factory=RudenessStats)
    aggression: RudenessStats = Field(default_factory=RudenessStats)


class NlpAnalysis(BaseModel):
    tonality: Tonality
    emotions: list[EmotionScore]
    # Профиль тональности: распределение, динамика, мат и угрозы. None — слой
    # не считался (старые профили из кэша).
    sentiment: SentimentProfile | None = None
    communicationStyle: str
    communicationStyleConfidence: float = Field(ge=0.0, le=1.0, default=0.0)
    speechPatterns: list[SpeechPatternScore]
    keywords: list[KeywordScore]


class AnalysisMeta(BaseModel):
    usedCache: bool
    processedMessages: int
    messagesUsedForPatterns: int
    messagesUsedForInterests: int
    sentimentSampleSize: int
    language: str = "unknown"
    languageConfidence: float = Field(ge=0.0, le=1.0, default=0.0)
    # Замеры стадий анализа (мс). Пустой dict — timings выключены или попали
    # в кэш анализа. Используется для сравнения трубопроводов, не для логики.
    timingsMs: dict[str, int] = Field(default_factory=dict)
    # Режим вычислений, которым посчитан профиль: "cpu" | "cuda".
    # Кэш хранит профиль целиком, поэтому профиль из кэша честно показывает
    # тот режим, в котором его считали, а не текущий.
    computeMode: str = "cpu"
    computeRequested: str = "auto"
    computeDtype: str = "float32"
    computeFallbackReason: str = ""
    computeFingerprint: str = ""
    # Фактические устройства загруженных моделей: выбор GPU не гарантирует,
    # что каждая модель не откатилась на CPU при OOM/несовместимости.
    modelDevices: dict[str, str] = Field(default_factory=dict)
    # Общий статус риск-блока. Пустой riskCategories означает только отсутствие
    # подтверждённых дополнительным каскадом категорий; discovery отдельно.
    # disabled/error означают, что проверка не выполнялась/не завершилась.
    riskStatus: Literal["completed", "disabled", "error"] = "completed"
    # Основной режим: high-recall поиск сообщений или legacy gated-вердикт.
    riskMode: Literal["gated", "high-recall"] = "gated"
    # Короткая неконфиденциальная причина для disabled/error.
    riskNote: str = ""
    # user — профиль одного автора; chat — агрегированный профиль переписки.
    scope: Literal["user", "chat"] = "user"
    chatId: str = ""
    authorCount: int = Field(ge=0, default=0)
    unknownAuthorCount: int = Field(ge=0, default=0)
    sourceMessageCount: int = Field(ge=0, default=0)
    activityEventCount: int = Field(ge=0, default=0)
    skippedService: int = Field(ge=0, default=0)
    skippedForwarded: int = Field(ge=0, default=0)
    mediaOnlyCount: int = Field(ge=0, default=0)
    disabledPersonalStages: list[str] = Field(default_factory=list)
    # Версия конфигурации анализа: позволяет проверить, почему профиль не
    # попал в кэш после смена флага/политики/промпта.
    analysisSignature: str = ""
    # Версия контракта происхождения фактов. Меняется при несовместимом
    # изменении sourceRef/aggregate source и входит в ключ кэша.
    sourceSchemaVersion: str = ""


class ActivityProfile(BaseModel):
    hourlyCounts: list[int] = Field(default_factory=lambda: [0] * 24)
    weekdayCounts: list[int] = Field(default_factory=lambda: [0] * 7)
    totalWithDates: int = Field(ge=0, default=0)
    coverage: float = Field(ge=0.0, le=1.0, default=0.0)
    peakHours: list[int] = Field(default_factory=list)
    peakWeekdays: list[str] = Field(default_factory=list)
    chronotype: str = "Не определён"
    chronotypeConfidence: float = Field(ge=0.0, le=1.0, default=0.0)
    activeWindow: str = "—"
    timezoneNote: str = ""


class LocationCandidate(BaseModel):
    """Одно место, найденное в тексте, с цитатой и способом получения.

    Показываем до пяти мест, а не одно: «живу в Минске, родом из Гомеля»
    — это два разных факта, и выбирать из них «главный» значит терять
    второй. `value` ниже остаётся основным ответом для совместимости.
    """

    name: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    evidence: list[str] = Field(default_factory=list)
    # self-mention | gazetteer | ner | llm | rules+llm
    method: str = "text"


class LocationGuess(BaseModel):
    value: str = "Не определено"
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    evidence: list[str] = Field(default_factory=list)
    method: str = "none"
    # Все упоминания (до 5), включая основное. Пусто — мест не найдено.
    locations: list[LocationCandidate] = Field(default_factory=list)
    # Часовой пояс (п.3 ТЗ) выводится по найденному месту: зона города — факт
    # из базы IANA, смещение считается на дату переписки с учётом летнего
    # времени. Явное смещение в датах сильнее. None — места нет (или у страны
    # несколько зон) и пояс не подставляется догадкой.
    timezoneOffsetHours: int | None = None
    # IANA-зона найденного места: «Europe/Minsk». Пусто — пояс не выведен.
    timezoneZone: str = ""
    timezoneConfidence: float = Field(ge=0.0, le=1.0, default=0.0)
    timezoneNote: str = ""


class ProfileHistoryBlock(BaseModel):
    """История изменений профиля из экспорта Telegram (п.2 ТЗ).

    Парсер читает `personal_information`, `profile_pictures` и историю
    username, если они есть в файле. Отсутствие данных — честное
    `available=False`, а не «изменений не было»: экспорт мог быть сделан
    без раздела «Информация об аккаунте».
    """

    available: bool = False
    fields: dict[str, str] = Field(default_factory=dict)
    avatarCount: int = Field(ge=0, default=0)
    avatarFirstDate: str = ""
    avatarLastDate: str = ""
    usernames: list[str] = Field(default_factory=list)
    note: str = ""


class RiskCategory(BaseModel):
    """Вердикт по одной категории риска.

    Это дополнительный participation-каскад, а не основной high-recall поиск.
    Пустой список означает только отсутствие подтверждённых им категорий;
    сообщения-кандидаты находятся в riskDiscovery. При disabled/error проверка
    не выполнялась/не завершилась. Категория без цитат не показывается.
    """

    category: str
    name: str
    severity: str = "medium"  # low | medium | high
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    mentions: int = Field(ge=0, default=0)
    evidence: list[str] = Field(default_factory=list)
    # Разбор вердикта: вклад каждого слоя каскада (rules / gliner).
    signals: dict[str, float] = Field(default_factory=dict)
    # Версия промпта LLM, если слой участвовал в вердикте. По ней видно,
    # каким промптом получен вклад, и можно ли сравнивать запуски между собой.
    llmPrompt: str = ""
    legalBasis: str = ""


class RiskDiscoveryHit(BaseModel):
    """Сообщение-кандидат из high-recall поиска, а не вердикт об авторе."""

    id: str
    category: str
    name: str
    severity: str = "medium"
    messageIndex: int = Field(ge=0)
    messageId: int | str | None = None
    chatIndex: int | None = None
    date: str = ""
    author: str = ""
    authorId: str = ""
    text: str = ""
    quote: str = ""
    relevanceScore: float = Field(ge=0.0, le=1.0, default=0.0)
    rrfScore: float = Field(ge=0.0, default=0.0)
    agreement: int = Field(ge=0, le=3, default=0)
    contextIndexes: list[int] = Field(default_factory=list)
    signals: dict[str, float] = Field(default_factory=dict)
    methods: list[str] = Field(default_factory=list)
    forwarded: bool = False
    participation: str = "unknown"
    disposition: Literal["candidate", "confirmed", "suppressed"] = "candidate"
    reason: str = ""


class RiskDiscoveryBlock(BaseModel):
    """Результат zero-shot поиска релевантных сообщений."""

    available: bool = False
    status: Literal["completed", "partial", "disabled", "error", "unavailable"] = "unavailable"
    mode: Literal["gated", "high-recall"] = "gated"
    schemaVersion: str = "a-t/risk-discovery/v1"
    scannedMessages: int = Field(ge=0, default=0)
    scannedCorpusIndexes: list[int] = Field(default_factory=list)
    scannedSegments: int = Field(ge=0, default=0)
    glinerCandidates: int = Field(ge=0, default=0)
    candidateMessages: int = Field(ge=0, default=0)
    totalHits: int = Field(ge=0, default=0)
    returned: int = Field(ge=0, default=0)
    truncated: bool = False
    topKPerCategory: int = Field(ge=0, default=0)
    channels: dict[str, str] = Field(default_factory=dict)
    elapsedMs: int = Field(ge=0, default=0)
    hits: list[RiskDiscoveryHit] = Field(default_factory=list)
    note: str = ""


class ReportBlock(BaseModel):
    summary: str = ""
    details: list[str] = Field(default_factory=list)
    disclaimer: str = ""
    lowDataWarning: bool = False
    # LLM-сводка (Qwen3): None, если LLM выключен/недоступен
    llmSummary: str | None = None
    llmUsed: bool = False


class IdentifierItem(BaseModel):
    """Контакт или ссылка, найденные в речи автора."""

    kind: str = ""
    value: str = ""
    count: int = 0
    firstSeen: str = ""
    lastSeen: str = ""
    examples: list[str] = Field(default_factory=list)


class IdentifiersBlock(BaseModel):
    """Контакты и ссылки автора (services/identifiers.py).

    Пустые списки — честный ответ «в этом чате контактов не оставлял»:
    это извлечение, а не вердикт, и «вероятности» здесь нет.
    """

    phones: list[IdentifierItem] = Field(default_factory=list)
    emails: list[IdentifierItem] = Field(default_factory=list)
    addresses: list[IdentifierItem] = Field(default_factory=list)
    socials: list[IdentifierItem] = Field(default_factory=list)
    messengers: list[IdentifierItem] = Field(default_factory=list)
    links: list[IdentifierItem] = Field(default_factory=list)
    total: int = 0
    scannedMessages: int = 0
    skippedForwarded: int = 0


class LinkResource(BaseModel):
    """Ресурс, на который ведут ссылки автора (services/link_profile.py).

    Это не оценка опасности: `kind` — тип площадки по домену, `topic` — тема
    из адреса или сообщений, `restricted` — факт совпадения с локальной
    копией Республиканского списка экстремистских материалов.
    """

    host: str = ""
    path: str = ""
    name: str = ""
    kind: str = "other"
    kindLabel: str = "другое"
    topic: str = ""
    count: int = 0
    firstSeen: str = ""
    lastSeen: str = ""
    examples: list[str] = Field(default_factory=list)
    quotes: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    signals: list[str] = Field(default_factory=list)
    restricted: bool = False
    restrictedLabel: str = ""
    restrictedListedAt: str = ""
    restrictedRecord: str = ""


class LinkProfileBlock(BaseModel):
    """Ссылки как признак профиля: типы, темы, сверка со списком РБ.

    Пустой блок — «ссылок в речи автора не было», а не ошибка. Если
    `checked=false`, список запрещённых источников не загружен, и это надо
    читать как «сверка не выполнялась», а не «ссылки чистые».
    """

    total: int = 0
    resourcesTotal: int = 0
    resources: list[LinkResource] = Field(default_factory=list)
    kinds: list[dict] = Field(default_factory=list)
    topics: list[dict] = Field(default_factory=list)
    restrictedCount: int = 0
    restrictedResources: list[str] = Field(default_factory=list)
    checked: bool = False
    listSource: str = ""
    listRetrievedAt: str = ""
    listEntries: int = 0
    scannedMessages: int = 0
    skippedForwarded: int = 0
    note: str = ""


class ReportSource(BaseModel):
    """Проверяемый источник факта отчёта.

    `message` ведёт к конкретной реплике, `conversation` — к области
    агрегированного расчёта. Остальные виды нужны для даты рождения,
    подписок, политики и локального списка источников. Цитата остаётся
    строкой для совместимости, но не используется как внешний URL.
    """

    kind: Literal["message", "conversation", "subscription", "profile", "policy", "restricted-list"] = "conversation"
    chatIndex: int | None = None
    messageId: int | str | None = None
    messageIndex: int | None = Field(default=None, ge=0)
    date: str = ""
    author: str = ""
    authorId: str = ""
    quote: str = ""
    label: str = ""
    field: str = ""
    count: int = Field(default=0, ge=0)
    dateFrom: str = ""
    dateTo: str = ""
    messageIndexFrom: int | None = Field(default=None, ge=0)
    messageIndexTo: int | None = Field(default=None, ge=0)
    filter: dict[str, Any] = Field(default_factory=dict)


class ProfileAnalysisResponse(BaseModel):
    username: str
    demographics: Demographics
    topicsAndInterests: list[InterestScore]
    nlpAnalysis: NlpAnalysis
    activity: ActivityProfile = Field(default_factory=ActivityProfile)
    location: LocationGuess = Field(default_factory=LocationGuess)
    # Дополнительный каскад подтверждённых категорий (services/risk.py).
    # Пустой список не отменяет сообщения-кандидаты из riskDiscovery.
    riskCategories: list[RiskCategory] = Field(default_factory=list)
    # High-recall сообщения-кандидаты. Это основной результат поиска риска;
    # riskCategories остаётся отдельным legacy-вердиктом по участию.
    riskDiscovery: RiskDiscoveryBlock = Field(default_factory=RiskDiscoveryBlock)
    # Контакты и ссылки, оставленные автором в этом чате.
    identifiers: IdentifiersBlock = Field(default_factory=IdentifiersBlock)
    # Ссылки как признак: тип ресурса, тема, сверка со списком РБ.
    links: LinkProfileBlock = Field(default_factory=LinkProfileBlock)
    # История профиля из экспорта (п.2 ТЗ): поля, аватарки, смена username.
    profileHistory: ProfileHistoryBlock = Field(default_factory=ProfileHistoryBlock)
    report: ReportBlock = Field(default_factory=ReportBlock)
    # Ключ факта → источники. Старые evidence-строки сохраняются, а отчёт
    # получает отдельную проверяемую навигацию к сообщениям/переписке.
    reportSources: dict[str, list[ReportSource]] = Field(default_factory=dict)
    meta: AnalysisMeta


class TelegramReportRequest(BaseModel):
    """Экспорт уже рассчитанного профиля без повторного анализа чата.

    DOCX и PDF собираются из этого же объекта, который вернула задача
    анализа. Старый запрос с `chat` по-прежнему поддерживается маршрутом для
    совместимости, но основной интерфейс использует профиль и не отправляет
    Telegram-экспорт повторно.
    """

    profile: ProfileAnalysisResponse
