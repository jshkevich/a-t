from pydantic import BaseModel

import os


# Ревизии зафиксированы по HF cache/API 2026-11-27. Для пользовательского
# EMBEDDING_MODEL_NAME/... без явной ревизии используется main: commit одного
# чекпоинта нельзя передать в другой репозиторий.
_DEFAULT_MODEL_REVISIONS = {
    "google/embeddinggemma-2": "f9972ac22e696a105c482202646979e33e4b5a1e",
    "cointegrated/rubert-tiny2-cedr-emotion-detection": "453ae93ca895c98cda29522c72b6fbc5a08067b9",
    "convaiinnovations/laya-multilingual": "814e3248ffd0f3498e61968341eb7ecf45c32446",
    "fastino/gliner2.5-multi-v1": "7b005274e82da37dcf1f5fd9d6a2ef413c6a004c",
    "hivetrace/gliner-guard-omni": "763f8aa9a7714dd2c3264f3751acdd5d854c5ac4",
    "Qwen/Qwen3Guard-Gen-0.6B": "fada3b2f655b89601929198343c94cd2f64d93cc",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
    "DavidAU/Qwen3-0.6B-heretic-abliterated-uncensored": "cbde465c2d4f202a142b9247c9995127094d4ed4",
    "seara/rubert-tiny2-russian-sentiment": "ad9be38671d4444945734cce7cdaadacc5002cc4",
    "Horizon-Labs/multilingual-reranker-base": "7330f6d0b3f560af0c2b9a63820ea299a45fd91b",
    "Quakeer444/Kasya-embed-150M": "5c24c9a2f9055e4696950ea118143b572e5e1bb5",
    "ai-sage/Giga-Embeddings-instruct-480M-0826": "1763d603adac8057bd6482a708001b0ed2e0a903",
}


def _revision(env_name: str, model_name: str) -> str:
    """Явная ревизия, pinned default commit или честный mutable `main`.

    Для custom checkpoint без ревизии нельзя взять commit другого репозитория.
    `main` явно отражает фактическую загрузку и входит в cache identity.
    """
    return (
        os.getenv(env_name, "").strip()
        or _DEFAULT_MODEL_REVISIONS.get(model_name)
        or "main"
    )


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_opt_int(name: str, low: int, high: int) -> int | None:
    """Целое из окружения в диапазоне; пусто или мусор — None, а не 0.

    Нужно для необязательных числовых настроек (часовой пояс): «не задано»
    и «задано 0» — разные вещи, и подставлять 0 вместо «не задано» значило
    бы молча объявить пользователя живущим в UTC.
    """
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    if not low <= value <= high:
        return None
    return value


class Settings(BaseModel):
    cors_origins: list[str] = ["*"]
    log_level: str = "INFO"

    # --- Режим вычислений: cpu | cuda | auto ---
    # auto — GPU, если torch видит видеокарту, иначе CPU. Режим меняет скорость
    # и охват (см. services/runtime.py), но не правила: модели, пороги и гейты
    # одни и те же. Подробности и бюджеты — в README, «Два режима».
    compute_mode: str = os.getenv("COMPUTE_MODE", "auto").strip().lower()
    # Точность на GPU. По умолчанию fp32: тогда векторы и оценки совпадают с
    # CPU-режимом, а пороги (поиск 0.15, якоря риска, GLiNER) переносятся без
    # перекалибровки.
    # ВАЖНО: EmbeddingGemma 2 нельзя гонять в float16 — её активации выходят за
    # диапазон fp16, и модель молча возвращает NaN или деградировавшие векторы
    # вместо ошибки. Разрешены float32 и bfloat16; bf16 даёт половинную память
    # при том же 8-битном экспоненте. float16 для других моделей остаётся.
    compute_dtype: str = os.getenv("COMPUTE_DTYPE", "float32").strip().lower()

    # --- NLP модели (единый реестр: все имена — здесь, замена без правок кода) ---
    spacy_model_name: str = os.getenv("SPACY_MODEL_NAME", "ru_core_news_md")  # опция для location.py (может отсутствовать)
    emotion_model_name: str = os.getenv(
        "EMOTION_MODEL_NAME", "cointegrated/rubert-tiny2-cedr-emotion-detection"
    )
    emotion_model_revision: str = _revision(
        "EMOTION_MODEL_REVISION", emotion_model_name
    )
    # Native 3-class sentiment — экспериментальный backend. Default остаётся
    # CEDR + mapping/rules; включение SENTIMENT_BACKEND=native не меняет API.
    sentiment_backend: str = os.getenv("SENTIMENT_BACKEND", "cedr").strip().lower()
    sentiment_model_name: str = os.getenv(
        "SENTIMENT_MODEL_NAME", "seara/rubert-tiny2-russian-sentiment"
    )
    sentiment_model_revision: str = _revision(
        "SENTIMENT_MODEL_REVISION", sentiment_model_name
    )

    @property
    def active_sentiment_model_name(self) -> str:
        if self.sentiment_backend == "native":
            return self.sentiment_model_name
        return self.emotion_model_name

    @property
    def active_sentiment_model_revision(self) -> str:
        if self.sentiment_backend == "native":
            return self.sentiment_model_revision
        return self.emotion_model_revision

    # --- Единственная embedding-модель проекта ---
    # google/embeddinggemma-2 — открытая мультимодальная модель (Apache 2.0):
    # текст, изображения, видео и аудио в одном 768-мерном пространстве.
    # 740M всего: текстовый бэкбон 270M + зрение 170M + аудио 300M; энкодеры
    # модальностей можно не грузить. Обслуживает поиск (включая медиа),
    # кластеризацию интересов и эмбеддинг-слой риска — одно пространство
    # векторов на всё. Предыдущая EmbeddingGemma-300m (зеркало) заменена:
    # у неё не было медиа.
    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "google/embeddinggemma-2"
    )
    embedding_model_revision: str = _revision(
        "EMBEDDING_MODEL_REVISION", embedding_model_name
    )
    # Какие энкодеры грузить: auto — полный набор лениво при медиа-поиске;
    # text / image / audio / full — жёстко. Текстовый бэкбон грузится сразу,
    # а зрение/аудио добавляются к нему только по первому медиа-запросу.
    embedding_modalities: str = os.getenv("EMBEDDING_MODALITIES", "auto").strip().lower()
    # Где считать медиа-энкодеры. auto предпочитает GPU при свободной VRAM,
    # иначе CPU; текстовый бэкбон при этом остаётся на своём устройстве.
    media_encoder_device: str = os.getenv("MEDIA_ENCODER_DEVICE", "auto").strip().lower()
    # EmbeddingGemma обучена с префиксом задачи: без него качество падает.
    # Формат из model card — query: `task: ... | query: `, document:
    # `title: none | text: `. Для якорей риска отдельный промпт
    # (risk_embed_prompt, задача sentence similarity).
    embedding_query_prompt: str = os.getenv(
        "EMBEDDING_QUERY_PROMPT", "task: search result | query: "
    )
    embedding_document_prompt: str = os.getenv(
        "EMBEDDING_DOCUMENT_PROMPT", "title: none | text: "
    )
    embedding_cluster_prompt: str = os.getenv(
        "EMBEDDING_CLUSTER_PROMPT", "task: clustering | query: "
    )
    # Потолок токенов. Сообщения Telegram короткие, а длинный потолок на CPU
    # оплачивается паддингом в каждом батче. 256 токенов ≈ 1000 символов:
    # слой риска и так режет текст до 400 символов (risk_embed_max_seq_length
    # действует только когда риск-модель грузится отдельным чекпоинтом).
    embedding_max_seq_length: int = int(os.getenv("EMBEDDING_MAX_SEQ", "512"))
    # Размер батча для текстового энкодера (TextEmbedder.encode).
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    # --- Laya: ЕДИНСТВЕННЫЙ decision-слой (возраст/пол/интересы/занятость/стиль).
    # Отключение (LAYA_ENABLED=0) — только для диагностики: без Laya модули
    # честно возвращают «не определено», вторых моделей больше нет.
    # Смена чекпоинта: LAYA_MODEL_NAME=<hf-id> (для RU нужен multilingual).
    laya_enabled: bool = _env_bool("LAYA_ENABLED", True)
    laya_model_name: str = os.getenv(
        "LAYA_MODEL_NAME", "convaiinnovations/laya-multilingual"
    )
    laya_model_revision: str = _revision("LAYA_MODEL_REVISION", laya_model_name)
    # Прогрев моделей в фоне после старта (не блокирует приём запросов).
    # Отключение: WARMUP_MODELS=0
    warmup_models_on_startup: bool = _env_bool("WARMUP_MODELS", True)

    # --- LLM (Qwen3-0.6B) как пересказчик фактов Laya для отчёта.
    # Промпт grounded: только уверенные факты + цитаты, сырых текстов нет.
    # Отключение: LLM_ENABLED=0. Смена модели: LLM_MODEL_NAME=<hf-id>.
    llm_enabled: bool = _env_bool("LLM_ENABLED", True)
    llm_model_name: str = os.getenv(
        "LLM_MODEL_NAME", "DavidAU/Qwen3-0.6B-heretic-abliterated-uncensored"
    )
    llm_model_revision: str = _revision("LLM_MODEL_REVISION", llm_model_name)
    llm_max_new_tokens: int = int(os.getenv("LLM_MAX_NEW_TOKENS", "120"))
    # Предзагрузка LLM в фоне после старта (по умолчанию выкл — качается ~1.2 ГБ).
    llm_preload_on_startup: bool = _env_bool("LLM_PRELOAD", False)
    # Динамическая int8-квантизация Linear-слоёв на CPU: ~3.5x меньше RAM и быстрее.
    llm_dynamic_quantize: bool = _env_bool("LLM_QUANTIZE", True)

    # --- Эмоции / тональность ---
    emotion_sample_size: int = 150

    # --- Речевые паттерны ---
    max_messages_for_patterns: int = 1000
    min_pattern_messages: int = 5
    # Минимальная доля сообщений для статистической связки (не менее 2 штук).
    pattern_min_support: float = 0.03
    # Минимальная доля сообщений, чтобы показать связку/привычку: 10 %.
    # Confidence в ответе — эта же доля, а не «вероятность характера».
    pattern_min_confidence: float = 0.1

    # --- Кластеризация интересов ---
    interest_n_clusters: int = 10
    min_cluster_size: int = 5
    max_messages_for_clustering: int = 1500
    cluster_top_keywords: int = 3  # сколько ключевых слов в метке кластера

    # --- Декодер интересов ---
    # free (по умолчанию) — кластеризация эмбеддингов по переписке, имя темы
    #   берётся из её же слов. Закрытый перечень рубрик (interests_list.json)
    #   для интересов больше не используется.
    # off — интересы не выводятся.
    interests_decider: str = os.getenv("INTERESTS_DECIDER", "free").lower()
    # Кластеризация интересов (services/interests_free.py). Кластеры без
    # минимальной массы или связности в профиль не попадают.
    interests_cluster_count: int = int(os.getenv("INTERESTS_CLUSTER_COUNT", "10"))
    interests_cluster_sample: int = int(os.getenv("INTERESTS_CLUSTER_SAMPLE", "600"))
    # Порог показа интереса (см. services/interests.py).
    interest_confidence_threshold: float = float(os.getenv("INTEREST_CONFIDENCE_THRESHOLD", "0.45"))
    interest_max_results: int = 8
    # Логистика cosine -> вероятность. Подобрана на синтетике, НЕ откалибрована
    # на разметке: переобучить на backend/eval, когда появятся реальные кейсы.
    # mid/scale подобраны так, чтобы разброс вердиктов был различимым: при
    # scale=0.08 и mid=0.45 confidences слипались в 0.81-0.94 (та же
    # over-confident болезнь, что у Laya из коробки).
    interest_cosine_mid: float = float(os.getenv("INTEREST_COSINE_MID", "0.55"))
    interest_cosine_scale: float = float(os.getenv("INTEREST_COSINE_SCALE", "0.10"))
    # Потолки, когда сработал только один из двух сигналов.
    interest_semantic_floor: float = 0.35
    interest_semantic_ceiling: float = 0.72
    interest_lexical_ceiling: float = 0.68

    # --- Категории риска ---
    # Основной high-recall discovery (services/risk_discovery.py): все сегменты,
    # lexical + EmbeddingGemma + GLiNER → RRF. Словарь не шлюз.
    # Дополнительный participation-каскад (services/risk.py): словарь отбирает
    # кандидатов, вердикт ставят эмбеддинги/GLiNER/LLM. Веса и пороги — здесь.
    risk_enabled: bool = _env_bool("RISK_ENABLED", True)
    # Порог показа категории. НЕ откалиброван на разметке (её нет) —
    # подобран на синтетических примерах, переобучить в backend/eval.
    risk_confidence_threshold: float = float(os.getenv("RISK_CONFIDENCE_THRESHOLD", "0.45"))
    # Словарь не входит в формулу: он только отбирает сообщения для модели
    # (risk_rules.candidate_messages). Вердикт = эмбеддинги + GLiNER.
    risk_gliner_weight: float = float(os.getenv("RISK_GLINER_WEIGHT", "0.55"))
    risk_embed_weight: float = float(os.getenv("RISK_EMBED_WEIGHT", "0.35"))
    risk_evidence_limit: int = 3
    risk_max_categories: int = 7

    # --- Чужая речь: форварды, новости, цитаты ---
    # Термин сам по себе — не сигнал: категория ставится, только если автор
    # говорит о своём действии/владении. Пересланное сообщение (метаданные
    # экспорта) не считается речью автора вовсе.
    risk_external_filter: bool = _env_bool("RISK_EXTERNAL_FILTER", True)
    # Вес термина, который только упомянут как тема («новость про наркотики»).
    risk_mention_only_factor: float = float(
        os.getenv("RISK_MENTION_ONLY_FACTOR", "0.15")
    )
    # Вес термина при чужом подлежащем («брат продаёт», «полиция нашла»).
    risk_third_party_factor: float = float(
        os.getenv("RISK_THIRD_PARTY_FACTOR", "0.1")
    )
    # Вес термина после «про/о/об» — предмет обсуждения, а не объект действия.
    risk_topic_mention_factor: float = float(
        os.getenv("RISK_TOPIC_MENTION_FACTOR", "0.1")
    )
    # Предупреждение/памятка («осторожно, мошенники», «не переводите»,
    # «как не стать жертвой») — речь о теме, а не участие в ней. Вес ниже
    # порога candidate_messages (0.5), поэтому такое сообщение не попадает
    # к модели; остальные слои тоже отбрасывают его (risk.py).
    risk_warning_filter: bool = _env_bool("RISK_WARNING_FILTER", True)
    risk_warning_factor: float = float(
        os.getenv("RISK_WARNING_FACTOR", "0.2")
    )

    # Уровень 1: EmbeddingGemma 2 (Google, Apache 2.0, 100+ языков).
    # Текст грузится через services/text_embedder.py (AutoModel,
    # transformers>=5.22) без torchvision; медиа-энкодеры не загружаются.
    # Смена модели: RISK_EMBED_MODEL=<hf-id>.
    # Слой эмбеддингов для ВЕРДИКТА риска по умолчанию выключен (2026-11-08):
    # модель меряет тему, а не участие автора, и даёт ложные категории на
    # бытовом тексте («1.5 млн токенов» → мошенничество). Эмбеддинги
    # остаются включены для поиска и интересов (общая модель), а риск идёт
    # по словарю и GLiNER. Включать для замеров: RISK_EMBED_ENABLED=1;
    # тогда для категорий вне словаря требуется согласие эмбеддинга и GLiNER.
    risk_embed_enabled: bool = _env_bool("RISK_EMBED_ENABLED", False)
    # Эмбеддинги как ГЕНЕРАТОР КАНДИДАТОВ, а не голос в вердикте.
    #
    # Зачем отдельный флаг: словарь видит только известные термины, поэтому
    # часть сообщений о своём участии до моделей не доходит. Замер на наборе
    # участия: recall 0.57 при RISK_LLM_SCAN_ALL=0 — 6 из 14 вердиктов не
    # были кандидатами словаря. Семантический шортлист расширяет вход
    # моделей, но сам вердикта не ставит (меряет тему): категорию
    # по-прежнему подтверждают GLiNER и LLM.
    risk_embed_candidates: bool = _env_bool("RISK_EMBED_CANDIDATES", False)
    # По умолчанию — тот же чекпоинт, что и общий поиск: один инстанс на всё.
    # Отдельная модель возможна через RISK_EMBED_MODEL, но тогда это второе
    # пространство векторов и двойная память.
    risk_embed_model_name: str = os.getenv("RISK_EMBED_MODEL", embedding_model_name)
    risk_embed_model_revision: str = os.getenv("RISK_EMBED_MODEL_REVISION", "").strip() or (
        embedding_model_revision
        if risk_embed_model_name == embedding_model_name
        else _DEFAULT_MODEL_REVISIONS.get(risk_embed_model_name, "")
    )
    # ПромптEmbeddingGemma: модель обучена с префиксом задачи, без него
    # качество падает. sentence similarity дал лучшее разделение, чем
    # classification (замер: tools/risk_embed_probe.py).
    risk_embed_prompt: str = os.getenv(
        "RISK_EMBED_PROMPT", "task: sentence similarity | query: "
    )
    # Score = clip((top-k cosine − floor) / span) при условии, что категория
    # выигрывает у нейтральных якорей на margin_min. Подбор — по числам:
    # tools/risk_embed_probe.py --calibrate (12 риск + 34 бытовых).
    # Пороги пересчитаны 2026-11-07 под текстовый EmbeddingGemma 2:
    # у него высокий базовый cosine (0.80–0.92) и решение даёт margin,
    # а не абсолютная близость. Старые 0.62/0.12/0.02/0.35 насыщали score
    # в 1.0 почти на любом тексте.
    risk_embed_cos_floor: float = float(os.getenv("RISK_EMBED_COS_FLOOR", "0.74"))
    risk_embed_cos_span: float = float(os.getenv("RISK_EMBED_COS_SPAN", "0.14"))
    risk_embed_margin_min: float = float(os.getenv("RISK_EMBED_MARGIN_MIN", "0.01"))
    risk_embed_topk: int = int(os.getenv("RISK_EMBED_TOPK", "3"))
    # Ниже этого score сообщение не попадает в сигнал слоя.
    risk_embed_min_score: float = float(os.getenv("RISK_EMBED_MIN_SCORE", "0.75"))
    # Потолок сообщений: ~55 мс/сообщение в этом контейнере под нагрузкой.
    # При превышении берётся равномерная выборка по переписке (не первые N —
    # риск размазан по всему чату).
    risk_embed_max_messages: int = int(os.getenv("RISK_EMBED_MAX_MESSAGES", "200"))
    risk_embed_batch_size: int = int(os.getenv("RISK_EMBED_BATCH_SIZE", "32"))
    risk_embed_max_seq_length: int = int(os.getenv("RISK_EMBED_MAX_SEQ", "96"))
    # Модель нужна на каждом запросе (работает по всем сообщениям), а
    # загрузка из кэша стоит ~5–10 с — поэтому по умолчанию она остаётся
    # в памяти (~1.1 ГБ fp32, только текстовый бэкбон). Выгрузка — если
    # память в обрез.
    risk_embed_release_after_use: bool = _env_bool("RISK_EMBED_RELEASE_AFTER_USE", False)
    # Прогрев на старте: снимает 22 с с первого запроса.
    risk_embed_preload_on_startup: bool = _env_bool("RISK_EMBED_PRELOAD", True)

    # Уровень 2: zero-shot классификатор по произвольным политикам.
    # По умолчанию — GLiNER2.5 (boundary, 287M, мультиязычная, Apache-2.0):
    # на своём пробнике подтверждает 8/12 риск-сообщений против 3/12 у
    # Guard Omni и стоит 89–141 мс против 177, в том числе закрывает
    # gambling и financial_scheme, где Omni даёт 0.00. Откат без правок кода:
    # RISK_GLINER_MODEL=hivetrace/gliner-guard-omni.
    risk_gliner_enabled: bool = _env_bool("RISK_GLINER_ENABLED", True)
    risk_gliner_model_name: str = os.getenv(
        "RISK_GLINER_MODEL", "fastino/gliner2.5-multi-v1"
    )
    risk_gliner_model_revision: str = _revision(
        "RISK_GLINER_MODEL_REVISION", risk_gliner_model_name
    )
    # Потолок сообщений для модели: 90–180 мс/сообщение на CPU, полная переписка
    # не укладывается в бюджет. Кандидаты — правила + сообщения, отмеченные
    # эмбеддинг-слоем.
    risk_gliner_max_messages: int = int(os.getenv("RISK_GLINER_MAX_MESSAGES", "150"))
    # На GPU модель дешевле на порядок, поэтому потолок выше: в режиме
    # scan_all она смотрит всю речь автора, а не только кандидатов словаря.
    risk_gliner_max_messages_gpu: int = int(
        os.getenv("RISK_GLINER_MAX_MESSAGES_GPU", "600")
    )
    # 0 — модель идёт только по кандидатам словаря и эмбеддингов. Это
    # поведение по умолчанию и на CPU, и на GPU: замер на 1370 публичных
    # сообщениях показал, что полный проход по речи автора даёт 20–33 %
    # ложных категорий на бытовом и антифрод-тексте, потому что модель
    # оценивает ТЕМУ, а не участие автора. auto оставлен для замеров:
    # на GPU он включает полный проход.
    risk_gliner_scan_all: str = os.getenv("RISK_GLINER_SCAN_ALL", "0").strip().lower()
    # Сколько сообщений добавляет эмбеддинг-слой (лучшие по score). Дороже
    # десятка модель не окупается: ~254 мс на сообщение (замер без нагрузки).
    risk_gliner_max_from_embed: int = int(
        os.getenv("RISK_GLINER_MAX_FROM_EMBED", "10")
    )
    risk_gliner_batch_size: int = int(os.getenv("RISK_GLINER_BATCH_SIZE", "16"))
    risk_gliner_threads: int = int(os.getenv("RISK_GLINER_THREADS", "8"))
    # auto — на устройстве runtime; cpu — принудительно на CPU. Нужно для
    # качества: 2B-адъюдикатор на GPU не влезает вместе с GLiNER, поэтому
    # GLiNER можно оставить на CPU, а LLM — на GPU.
    risk_gliner_device: str = os.getenv("RISK_GLINER_DEVICE", "auto").strip().lower()
    # Потолок текста, который уходит модели. Одиночное сообщение режется
    # коротко (600), сегмент — длиннее: контекст эпизода и есть смысл
    # сегментации.
    risk_gliner_text_max_chars: int = int(
        os.getenv("RISK_GLINER_TEXT_MAX_CHARS", "600")
    )
    risk_segment_text_max_chars: int = int(
        os.getenv("RISK_SEGMENT_TEXT_MAX_CHARS", "1200")
    )

    # --- Тематические сегменты переписки -------------------------------
    # Модель проверяет не одиночную строку, а эпизод: подряд идущие реплики
    # автора, пока не сменилась тема или не истекла пауза. Границы считаются
    # по TF-IDF (см. services/segments.py), без эмбеддингов: 40 мс/сообщение
    # на 300 сообщениях — это +12 с к и без того дорогой стадии.
    risk_segments_enabled: bool = _env_bool("RISK_SEGMENTS", True)
    risk_segment_turn_gap_seconds: int = int(
        os.getenv("RISK_SEGMENT_TURN_GAP", "180")
    )
    risk_segment_max_gap_seconds: int = int(
        os.getenv("RISK_SEGMENT_MAX_GAP", "14400")
    )
    risk_segment_max_messages: int = int(os.getenv("RISK_SEGMENT_MAX_MESSAGES", "12"))
    risk_segment_max_chars: int = int(os.getenv("RISK_SEGMENT_MAX_CHARS", "1200"))
    risk_segment_topic_threshold: float = float(
        os.getenv("RISK_SEGMENT_TOPIC_THRESHOLD", "0.12")
    )

    # Тональность: сколько примеров мата/угроз выносить в отчёт.
    sentiment_examples_limit: int = int(os.getenv("SENTIMENT_EXAMPLES_LIMIT", "3"))

    # --- Состав профиля -------------------------------------------------
    # Интересы снова в профиле (2026-11-16): они выводятся в «Обзоре и
    # демографии» как темы, извлечённые из переписки. Кластеризация стоит
    # ~1.3 с, поэтому включена по умолчанию; `INTERESTS_ENABLED=0` её
    # выключает. Эмоции как список категорий по-прежнему не выводятся.
    interests_enabled: bool = _env_bool("INTERESTS_ENABLED", True)
    # Подписки (каналы/группы из полного экспорта) участвуют в интересах:
    # названия кластеризуются эмбеддингами, тема кластера — tf-idf по
    # названиям. Это закрывает п.1 ТЗ («подписки влияют на интересы»).
    # Работает только вместе с INTERESTS_ENABLED=1.
    subscriptions_interests_enabled: bool = _env_bool(
        "SUBSCRIPTIONS_INTERESTS", True
    )
    # Эмоции как список категорий (радость/гнев/…) не выносятся; тональность
    # pos/neu/neg считается всегда — она нужна в отчёте.
    emotions_block_enabled: bool = _env_bool("EMOTIONS_ENABLED", False)
    # Порог скора GLiNER, ниже которого метка считается отсутствующей.
    risk_gliner_threshold: float = float(os.getenv("RISK_GLINER_THRESHOLD", "0.01"))
    # Порог отбора внутри задачи классификации — нужен только boundary-модели
    # (GLiNER2.5): у неё `cls_threshold` задаётся в описании задачи, а не
    # аргументом вызова. Держим отдельным ключом: он же точка калибровки.
    risk_gliner_cls_threshold: float = float(
        os.getenv("RISK_GLINER_CLS_THRESHOLD", "0.01")
    )
    risk_gliner_min_score: float = float(os.getenv("RISK_GLINER_MIN_SCORE", "0.3"))
    # Память: GLiNER в fp32 занимает ~1.2 ГБ. Вместе с Laya (~1 ГБ) и
    # Qwen3-сводкой он не влезает в 7.4 ГБ VM Docker Desktop — контейнер
    # падает по OOM (exit 137). Поэтому модель выгружается сразу после
    # risk-стадии, а стадия идёт ДО стадии стиля (Laya).
    risk_gliner_release_after_use: bool = _env_bool("RISK_GLINER_RELEASE_AFTER_USE", True)
    # Прогревать модель на старте нельзя по той же причине: до первого
    # запроса она занимала бы 1.2 ГБ рядом с остальными моделями.
    risk_gliner_preload_on_startup: bool = _env_bool("RISK_GLINER_PRELOAD", False)

    # --- Message-level category discovery (zero-shot, без participation-фильтров) ---
    # Словарь, EmbeddingGemma и GLiNER ранжируют сегменты независимо; итог
    # объединяется RRF. Это основной поиск релевантных сообщений, а не вердикт
    # об авторе. Legacy participation-каскад остаётся отдельной опцией.
    risk_discovery_enabled: bool = _env_bool("RISK_DISCOVERY_ENABLED", True)
    risk_verdict_enabled: bool = _env_bool("RISK_VERDICT_ENABLED", True)
    risk_discovery_top_k: int = max(1, int(os.getenv("RISK_DISCOVERY_TOP_K", "100")))
    risk_discovery_channel_limit: int = max(
        1, int(os.getenv("RISK_DISCOVERY_CHANNEL_LIMIT", "100"))
    )
    # GLiNER дорог на CPU, но полный проход сохраняет высокую полноту и
    # является основным режимом. Опциональный shortlist по дешёвым каналам
    # нужен только для явных CPU/benchmark-прогонов; 0 = все сегменты.
    risk_discovery_gliner_per_category: int = max(
        0, int(os.getenv("RISK_DISCOVERY_GLINER_PER_CATEGORY", "0"))
    )
    risk_discovery_max_segments: int = max(
        0, int(os.getenv("RISK_DISCOVERY_MAX_SEGMENTS", "0"))
    )
    risk_discovery_semantic_margin_min: float = float(
        os.getenv("RISK_DISCOVERY_SEMANTIC_MARGIN_MIN", "0.0")
    )
    risk_discovery_gliner_min_score: float = float(
        os.getenv("RISK_DISCOVERY_GLINER_MIN_SCORE", "0.01")
    )
    risk_discovery_rrf_k: int = max(1, int(os.getenv("RISK_DISCOVERY_RRF_K", "60")))

    # --- Policy guard (Qwen3Guard) ---
    # Отдельная guard-модель из практики safety-фильтров: отвечает
    # Safe/Controversial/Unsafe по своей политике. Используется только как
    # вето для категорий ВНЕ словаря: «блендер с текстурой» → Safe → оружие
    # убирается; «купил закладку» → Safe, но словарь уже доказал участие,
    # поэтому вердикт не отменяется. По умолчанию выключен: 0.6B — ещё
    # ~2.4 ГБ fp32, выигрыш надо измерить.
    risk_guard_enabled: bool = _env_bool("RISK_GUARD_ENABLED", False)
    risk_guard_model_name: str = os.getenv(
        "RISK_GUARD_MODEL", "Qwen/Qwen3Guard-Gen-0.6B"
    )
    risk_guard_model_revision: str = _revision(
        "RISK_GUARD_MODEL_REVISION", risk_guard_model_name
    )
    # Сколько сообщений максимум отдавать guard (только кандидаты/спорные).
    risk_guard_max_messages: int = int(os.getenv("RISK_GUARD_MAX_MESSAGES", "40"))
    risk_guard_text_max_chars: int = int(
        os.getenv("RISK_GUARD_TEXT_MAX_CHARS", "800")
    )
    risk_guard_max_new_tokens: int = int(
        os.getenv("RISK_GUARD_MAX_NEW_TOKENS", "48")
    )
    risk_guard_release_after_use: bool = _env_bool(
        "RISK_GUARD_RELEASE_AFTER_USE", True
    )

    # --- LLM-адъюдикатор риска (Qwen3.5-2B) ---
    # Качество важнее скорости: модель возвращает category + participation +
    # quote. Без точной цитаты вердикт не принимается. По умолчанию выключен:
    # 2B в bf16 ~4 ГБ, на GPU 3–9 с/сообщение, на CPU ~70–90 с.
    risk_llm_enabled: bool = _env_bool("RISK_LLM_ENABLED", False)
    risk_llm_model_name: str = os.getenv(
        "RISK_LLM_MODEL", "Qwen/Qwen3.5-2B"
    )
    risk_llm_model_revision: str = _revision(
        "RISK_LLM_MODEL_REVISION", risk_llm_model_name
    )
    risk_llm_max_messages: int = int(os.getenv("RISK_LLM_MAX_MESSAGES", "40"))
    # LLM проверяет не одиночную реплику, а сегмент вокруг неё (та же
    # нарезка, что у GLiNER: services/segments.py). Одна строка теряет
    # эпизод: «хватило на неделю» без соседнего «купил закладку» выглядит
    # бытовой фразой, а «продаю кокаин» без «это цитата из сериала» —
    # участием. Выключение (RISK_LLM_SEGMENTS=0) возвращает прежнее
    # поведение и нужно для сравнения.
    risk_llm_segments_enabled: bool = _env_bool("RISK_LLM_SEGMENTS", True)
    risk_llm_text_max_chars: int = int(
        os.getenv("RISK_LLM_TEXT_MAX_CHARS", "1200")
    )
    risk_llm_max_new_tokens: int = int(
        os.getenv("RISK_LLM_MAX_NEW_TOKENS", "80")
    )
    risk_llm_release_after_use: bool = _env_bool(
        "RISK_LLM_RELEASE_AFTER_USE", True
    )
    # Перед загрузкой 2B освободить GPU: выгрузить GLiNER и общую
    # embedding-модель. Иначе 2B (~4 ГБ) не влезает вместе с ними в 5.7 ГБ.
    # Поиск/интересы загрузят embedding лениво при следующем запросе.
    risk_llm_free_gpu: bool = _env_bool("RISK_LLM_FREE_GPU", True)
    # Качество важнее скорости: можно гонять LLM по всем авторским
    # сообщениям, а не только по кандидатам словаря/GLiNER.
    risk_llm_scan_all: bool = _env_bool("RISK_LLM_SCAN_ALL", False)
    # Порог, чтобы LLM мог добавить категорию, которой нет в словаре/GLiNER.
    risk_llm_add_min_confidence: float = float(
        os.getenv("RISK_LLM_ADD_MIN_CONFIDENCE", "0.8")
    )
    # Вес LLM в confidence, если он подтвердил категорию.
    risk_llm_weight: float = float(os.getenv("RISK_LLM_WEIGHT", "0.5"))
    # Версия промпта: входит в ключ кэша вердиктов. Меняется вместе с
    # SYSTEM_PROMPT, иначе старые ответы будут выданы за ответы нового.
    risk_llm_prompt_version: str = os.getenv("RISK_LLM_PROMPT_VERSION", "v3")
    # Self-consistency: сколько раз спросить модель. 1 — один детерминированный
    # ответ; 3 — три сэмпла и мажоритарное участие (медленнее втрое, качество
    # выше на спорных сообщениях — это подтверждено на наборе участия).
    risk_llm_votes: int = int(os.getenv("RISK_LLM_VOTES", "1"))
    risk_llm_temperature: float = float(
        os.getenv("RISK_LLM_TEMPERATURE", "0.7")
    )
    # Батчинг инференса: несколько сообщений за один generate. Не меняет
    # результат при temperature=0, но экономит секунды на длинных чатах.
    risk_llm_batch_size: int = int(os.getenv("RISK_LLM_BATCH_SIZE", "4"))
    # Кэш вердиктов по хэшу текста: повторный анализ не платит заново.
    risk_llm_cache: bool = _env_bool("RISK_LLM_CACHE", True)
    # Диск кладём отдельно: по умолчанию кэш в памяти, как и остальные кэши
    # проекта. Каталог задаётся, когда вердикты должны пережить перезапуск.
    risk_llm_cache_dir: str = os.getenv("RISK_LLM_CACHE_DIR", "")
    risk_llm_cache_size: int = int(os.getenv("RISK_LLM_CACHE_SIZE", "5000"))
    # Few-shot retrieval: сколько ближайших размеченных примеров положить в
    # промпт. 0 — выключить. Примеры берутся из eval/risk_participation.
    risk_llm_fewshot: int = int(os.getenv("RISK_LLM_FEWSHOT", "6"))
    # Повтор при невалидном JSON: один дополнительный вызов дешевле, чем
    # потерянное сообщение.
    risk_llm_retries: int = int(os.getenv("RISK_LLM_RETRIES", "1"))
    # Квантование весов LLM: bf16 (по умолчанию), nf4 или int8.
    #
    # Зачем: 2B в bf16 — ~4 ГБ VRAM, поэтому quality-режим выгружает GLiNER и
    # embedding перед LLM, а потом они грузятся заново (30–50 с на профиль).
    # NF4 — ~1.3 ГБ, и все модели помещаются в 5.6 ГБ одновременно.
    #
    # Почему по умолчанию bf16: наша задача — дословная цитата в JSON, а
    # квантование ломает формат и точные подстроки сильнее, чем понимание
    # текста. Пока нет замера grounded-доли на NF4, тихая подмена точности
    # недопустима: «91.9 % качества» из чужого поста — не наша метрика.
    risk_llm_quant: str = os.getenv("RISK_LLM_QUANT", "bf16").lower()

    # --- LLM-проверка профиля (возраст, места, занятость, род) ---
    # Один вызов на профиль по отобранным цитатам, а не по каждому
    # сообщению: задача — не тема, а извлечение факта с дословной цитатой.
    # По умолчанию выключено: на CPU один вызов 2B — десятки секунд, а на
    # 7.4 ГБ VM модель живёт в памяти вместе с остальными только в
    # quality-режиме. Модель та же, что у риск-адъюдикатора
    # (`RISK_LLM_MODEL`), поэтому второй экземпляр не грузится.
    profile_llm_enabled: bool = _env_bool("PROFILE_LLM_ENABLED", False)
    profile_llm_max_messages: int = int(
        os.getenv("PROFILE_LLM_MAX_MESSAGES", "60")
    )
    profile_llm_text_max_chars: int = int(
        os.getenv("PROFILE_LLM_TEXT_MAX_CHARS", "12000")
    )
    profile_llm_max_new_tokens: int = int(
        os.getenv("PROFILE_LLM_MAX_NEW_TOKENS", "384")
    )
    # Порог, ниже которого ответ модели не меняет правило/морфологию.
    profile_llm_min_confidence: float = float(
        os.getenv("PROFILE_LLM_MIN_CONFIDENCE", "0.6")
    )
    # Кэш ответов по хэшу набора цитат + версии промпта + модели.
    profile_llm_cache: bool = _env_bool("PROFILE_LLM_CACHE", True)
    # v2 — добавлена проверка тем интересов (смех и междометия отбрасываются).
    profile_llm_prompt_version: str = os.getenv("PROFILE_LLM_PROMPT_VERSION", "v4")
    # Перед загрузкой модели освободить embedding/GLiNER: 2B не влезает в
    # 5.6 ГБ VRAM одновременно с ними. Поиск загрузит embedding лениво.
    profile_llm_free_models: bool = _env_bool("PROFILE_LLM_FREE_MODELS", True)
    # Если модель загружалась для проверки профиля, она выгружается сразу
    # после стадии: дальше идёт GLiNER (в quality-режиме — по всем
    # сообщениям), и 2B вместе с ним не влезает в 5.6 ГБ VRAM. Риск-слой
    # загрузит её заново, когда дойдёт до своих кандидатов.
    profile_llm_release_after_use: bool = _env_bool(
        "PROFILE_LLM_RELEASE_AFTER_USE", True
    )

    # Запасной часовой пояс (п.3 ТЗ). Основной источник — найденное место:
    # зона города берётся из IANA, смещение считается на дату переписки.
    # Эта переменная нужна, только когда место не дало однозначной зоны
    # (например, «Россия»). Ручного выбора в UI нет; пусто — не выдумываем.
    user_utc_offset: int | None = _env_opt_int("USER_UTC_OFFSET", -12, 14)

    # --- Кэш ---
    analysis_cache_size: int = 64
    semantic_cache_size: int = 32
    semantic_max_messages: int = 1200

    # --- Единый поиск ---
    # Порог смыслового слоя — фильтр выдачи, а не уверенность (шкала
    # EmbeddingGemma: релевантная цитата 0.21–0.52, посторонняя 0.08–0.20).
    search_semantic_floor: float = float(os.getenv("SEARCH_SEMANTIC_FLOOR", "0.15"))
    # Потолок выдачи: больше 50 строк пользователь всё равно не читает.
    search_max_results: int = int(os.getenv("SEARCH_MAX_RESULTS", "50"))

    # Экспериментальный отдельный text-only канал (Kasya/Giga). Он добавляет
    # ещё одно ранжирование ДО RRF, но не заменяет EmbeddingGemma для медиа,
    # интересов и риска. По умолчанию выключен; держим не более одного такого
    # инстанса рядом с основной embedding-моделью.
    search_text_enabled: bool = _env_bool("SEARCH_TEXT_ENABLED", False)
    search_text_model_name: str = os.getenv(
        "SEARCH_TEXT_MODEL", "Quakeer444/Kasya-embed-150M"
    )
    search_text_model_revision: str = _revision(
        "SEARCH_TEXT_MODEL_REVISION", search_text_model_name
    )
    search_text_query_prompt: str = os.getenv(
        "SEARCH_TEXT_QUERY_PROMPT",
        "Instruct: Given a query, retrieve relevant passages\nQuery: ",
    )
    search_text_document_prompt: str = os.getenv("SEARCH_TEXT_DOCUMENT_PROMPT", "")
    search_text_max_seq_length: int = int(os.getenv("SEARCH_TEXT_MAX_SEQ", "512"))
    search_text_batch_size: int = int(os.getenv("SEARCH_TEXT_BATCH_SIZE", "32"))
    search_text_floor: float = float(os.getenv("SEARCH_TEXT_FLOOR", "0.15"))
    # Giga использует custom Qwen3 bidirectional code. Remote code включается
    # только явно; для Kasya флаг не нужен.
    search_text_trust_remote_code: bool = _env_bool(
        "SEARCH_TEXT_TRUST_REMOTE_CODE", False
    )

    # Cross-encoder Horizon: переранжирование shortlist ПОСЛЕ RRF и цветового
    # фильтра. Тоже experimental/default-off. Score — raw logit, не вероятность.
    search_reranker_enabled: bool = _env_bool("SEARCH_RERANKER_ENABLED", False)
    search_reranker_model_name: str = os.getenv(
        "SEARCH_RERANKER_MODEL", "Horizon-Labs/multilingual-reranker-base"
    )
    search_reranker_model_revision: str = _revision(
        "SEARCH_RERANKER_MODEL_REVISION", search_reranker_model_name
    )
    search_reranker_candidates: int = int(os.getenv("SEARCH_RERANKER_CANDIDATES", "30"))
    search_reranker_max_seq_length: int = int(
        os.getenv("SEARCH_RERANKER_MAX_SEQ", "384")
    )
    search_reranker_batch_size: int = int(os.getenv("SEARCH_RERANKER_BATCH_SIZE", "8"))
    search_reranker_release_after_use: bool = _env_bool(
        "SEARCH_RERANKER_RELEASE_AFTER_USE", False
    )

    # --- Медиа в поиске ---
    # Фото, видео и аудио кодируются той же EmbeddingGemma 2. Файлы из
    # браузера загружаются во временную сессию только для поиска; профиль и
    # риск их не видят. Без файлов остаётся поиск по подписи/типу/дате.
    media_search_enabled: bool = _env_bool("MEDIA_SEARCH", True)
    # Папка экспорта Telegram на сервере (photos/, video_files/, ...),
    # необязательная альтернатива временной загрузке из браузера.
    media_root: str = os.getenv("EXPORT_MEDIA_DIR", "").strip()
    media_max_items: int = int(os.getenv("MEDIA_MAX_ITEMS", "200"))
    media_max_file_mb: int = int(os.getenv("MEDIA_MAX_FILE_MB", "100"))
    media_max_total_mb: int = int(os.getenv("MEDIA_MAX_TOTAL_MB", "512"))
    media_index_ttl: int = int(os.getenv("MEDIA_INDEX_TTL", "3600"))
    media_index_max_sessions: int = int(os.getenv("MEDIA_INDEX_MAX_SESSIONS", "4"))
    media_decode_timeout: float = float(os.getenv("MEDIA_DECODE_TIMEOUT", "60"))
    # Общий дедлайн индексации медиа в одном поиске. Он не обещает ETA, а
    # запрещает бесконечный проход: после лимита возвращается частичная выдача
    # и явная ошибка. Один тяжёлый файл дополнительно ограничен decode timeout.
    media_search_timeout: float = float(os.getenv("MEDIA_SEARCH_TIMEOUT", "120"))
    # Видео: 1 кадр/с, потолок 32 (defaults чекпоинта). Аудио: моно 16 кГц,
    # окна по 10 с, до 12 равномерно выбранных окон (до 120 с файла).
    media_video_max_frames: int = int(os.getenv("MEDIA_VIDEO_MAX_FRAMES", "32"))
    media_audio_window_seconds: float = float(os.getenv("MEDIA_AUDIO_WINDOW_SECONDS", "10"))
    media_audio_max_windows: int = int(os.getenv("MEDIA_AUDIO_MAX_WINDOWS", "12"))
    media_cache_size: int = int(os.getenv("MEDIA_CACHE_SIZE", "2048"))
    # Цветовой слой не требует embedding-модели: доминирующие цвета фото и
    # кадров видео сопоставляются с названиями цветов из запроса.
    media_color_search_enabled: bool = _env_bool("MEDIA_COLOR_SEARCH", True)
    media_color_video_frames: int = int(os.getenv("MEDIA_COLOR_VIDEO_FRAMES", "8"))
    media_color_min_share: float = float(os.getenv("MEDIA_COLOR_MIN_SHARE", "0.04"))

    # --- Явный предпросмотр ссылки (отдельно от профиля и риска) ---
    # Только POST /telegram/link-preview по действию пользователя. Автоматический
    # анализ содержимое страниц не загружает. Отключение полностью запрещает
    # сеть для этой функции: LINK_PREVIEW_ENABLED=0.
    link_preview_enabled: bool = _env_bool("LINK_PREVIEW_ENABLED", True)
    link_preview_timeout: float = float(os.getenv("LINK_PREVIEW_TIMEOUT", "5"))
    link_preview_max_bytes: int = int(os.getenv("LINK_PREVIEW_MAX_BYTES", "524288"))
    link_preview_max_redirects: int = int(os.getenv("LINK_PREVIEW_MAX_REDIRECTS", "3"))
    link_preview_cache_size: int = int(os.getenv("LINK_PREVIEW_CACHE_SIZE", "100"))
    link_preview_cache_ttl: int = int(os.getenv("LINK_PREVIEW_CACHE_TTL", "3600"))
    # OG/Twitter-изображение загружается только для явного предпросмотра,
    # проверяется тем же SSRF-контуром, уменьшается и возвращается как data URL.
    link_preview_image_max_bytes: int = int(os.getenv("LINK_PREVIEW_IMAGE_MAX_BYTES", "1048576"))
    link_preview_image_max_dimension: int = int(os.getenv("LINK_PREVIEW_IMAGE_MAX_DIMENSION", "1200"))


settings = Settings()
