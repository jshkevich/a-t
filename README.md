# Профайлер Telegram‑чатов

**Курсовая работа.** Применение специализированных классификаторов и больших языковых моделей для формирования вероятностного профиля пользователя по текстовым сообщениям.

**Автор:** Юшкевич Александр Сергеевич, 4 курс, группа ИИ-231  
**Специальность:** 6-05-0611-03 «Искусственный интеллект»  
**Учреждение:** Гродненский государственный университет имени Янки Купалы, факультет математики и информатики

Веб‑приложение (frontend + backend), которое анализирует экспортированные данные Telegram‑чатов и строит “профиль” пользователя:
- тональность и грубость (распределение pos/neu/neg, динамика, мат и угрозы)
- **категории риска** (7 категорий: high-recall поиск сообщений-кандидатов + отдельный дополнительный каскад подтверждённых категорий)
- ключевые слова
- паттерны речи
- базовые эвристики (демография, занятость)
- **P0: временные паттерны активности (24ч / 7 дней, хронотип, окно)**
- **P0: предполагаемое местоположение (само-упоминания + газетир + NER)**
- **P0: текстовый отчёт (сводка + детали) и экспорт DOCX / PDF**

Персональные выводы сопровождаются **оценкой уверенности (confidence score)**. Рейтинг сообщения-кандидата в high-recall поиске — не вероятность и не вердикт об авторе; это позиция для ручной проверки.

> ⚠️ Учебно-исследовательский прототип. Все выводы — вероятностные эвристики
> по текстам и датам из загруженного экспорта, а не факты о человеке.
> Не используйте для решений о найме, кредитовании, медицине или слежке.


## 🚀 Как запустить: быстрый старт через Docker

Это рекомендуемый способ запуска. Вам не нужно устанавливать Python или Node.js, потребуется только Docker.

### Требования
Убедитесь, что у вас установлены:
- [Docker](https://docs.docker.com/get-docker/)
- [Docker Compose](https://docs.docker.com/compose/install/)

Для запуска без Docker дополнительно нужны Python 3.11+ и Node.js 24+ (см. раздел «Как запустить без Docker»).

### Шаги для запуска:

1. Склонируйте репозиторий и перейдите в папку с проектом:

```bash
git clone https://github.com/jshkevich/a-t.git
cd a-t
```

Запустите сборку и старт контейнеров:

```bash
docker compose up --build
```
(Флаг -d можно добавить в конце, чтобы запустить в фоновом режиме: docker compose up --build -d)

Проект доступен по адресам:

Frontend (Web UI): http://localhost:3000

Backend API: http://localhost:8000

### Базовые образы и безопасность

Образы собираются на свежих базах: security-патчи нужны не только коду
приложения, но и рантайму.

| Слой | База | Что закрыто |
|---|---|---|
| `backend` | `python:3.11-slim` (Debian 13) | `ca-certificates 20250419+deb13u1` — из trust store убраны скомпрометированные корни eMudhra (`emSign ECC Root CA - G3`, `Comodo AAA Services`); `pip 26.2.2`; `certifi 2026.10.19` |
| `frontend` (сборка) | `node:24.22.1-alpine` | security-релиз Node.js от 2026-10-21: CVE-2026-106069/106072 (TLS: подмена IP-эндпоинта), CVE-2026-111497 (Brotli: выход за границы буфера), CVE-2026-105482 (dns.resolve) + корневые сертификаты NSS 3.131.1 |
| `frontend` (nginx) | `nginx:alpine` | `ca-certificates 20261020-r0` — тот же фикс trust store |

`node:20-alpine` больше не используется: ветка 20 — EOL, security-патчей
в неё не выпускают, все перечисленные CVE в ней остаются.

Сборка из чистого состояния (новые базы + новые слои):

```bash
docker compose build --no-cache --pull
docker compose up -d
```

Проверить, что в контейнерах действительно свежий trust store:

```bash
docker exec my_backend grep -c 'emSign_ECC_Root_CA_-_G3\|Comodo_AAA_Services_root' /etc/ca-certificates.conf
docker exec my_frontend grep -c 'emSign_ECC_Root_CA_-_G3\|Comodo_AAA_Services_root' /etc/ca-certificates.conf
```

Оба должны вернуть `0`.

### Два режима: CPU и GPU

Один и тот же образ кода работает в двух режимах. `COMPUTE_MODE` (`auto` по
умолчанию) задаёт режим процесса: `auto` берёт GPU, если
`torch.cuda.is_available()`, иначе CPU. В `/settings` можно выбрать
`Автоматически / CPU / GPU` для новых расчётов и поиска. Выбор передаётся в
запросе, действует через `ContextVar` на всю задачу и не меняет глобальные
настройки backend. `cuda` без видеокарты откатывается на CPU с причиной в
`meta.computeFallbackReason`.

| | `cpu` | `cuda` |
|---|---|---|
| Эмбеддинги (EmbeddingGemma 2) | текст сразу (270M), зрение/аудио лениво, fp32 | текст сразу (270M), зрение/аудио лениво, fp32/bf16 |
| Поиск по медиа | смысловые векторы картинок/видео/аудио и поиск по доминирующему цвету; выбранные файлы подключаются автоматически | то же; медиа-энкодеры можно считать на GPU |
| GLiNER2.5 | все сегменты high-recall discovery; дополнительный каскад — только свои кандидаты | то же; `RISK_GLINER_SCAN_ALL=0` относится только к дополнительному participation-каскаду |
| Словарь категорий | один из трёх равноправных каналов discovery, не шлюз | то же |
| Рейтинг discovery | RRF lexical + semantic + GLiNER, не вероятность | те же формулы; точность по умолчанию fp32 |
| Laya (стиль, вопросы) | CPU | CPU (у пакета нет параметра устройства) |

Сборка и запуск:

```bash
# CPU (по умолчанию)
docker compose build backend && docker compose up -d

# GPU: torch с CUDA + COMPUTE_MODE=cuda + проброс устройств
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build backend
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

**Quality-режим** (максимум качества, последовательная выгрузка моделей):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml \
               -f docker-compose.quality.yml up -d --build
```

Он включает GLiNER и LLM, но разносит их по
времени: GLiNER → выгрузка → LLM → выгрузка. Подробности — `RUN_QUALITY.md`.

**Quality-режим для GPU с 12+ ГБ VRAM** (например, RTX 3060 12 ГБ): тот же
последовательный режим, но LLM-адъюдикатор — `Qwen/Qwen3.5-4B` в NF4
(пик ~4,1 ГБ VRAM, точнее 2B на проверке участия, вдвое медленнее):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml \
               -f docker-compose.quality.yml \
               -f docker-compose.quality-12gb.yml up -d --build
```

Если карта занята или не хватает VRAM, уберите последний файл — останется
проверенный quality-профиль с `Qwen3.5-2B`.

Нужны NVIDIA-драйвер и NVIDIA Container Toolkit; для другого драйвера
переопределите индекс torch, например
`TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128`.

Переключатели (все — переменные окружения):

- `COMPUTE_MODE=auto|cpu|cuda` — режим процесса по умолчанию. Выбор пользователя
  в `/settings` передаётся полем `computeMode` в запросе профиля/поиска и
  переопределяет default только для этой задачи.
- `RISK_DISCOVERY_ENABLED=1|0` — основной high-recall поиск сообщений.
  По умолчанию **`1`**. `RISK_DISCOVERY_TOP_K=100` — до 100 кандидатов на
  категорию; `RISK_DISCOVERY_GLINER_PER_CATEGORY=0` — GLiNER проверяет все
  сегменты. Ненулевое значение включает явный shortlist по дешёвым каналам.
  `RISK_DISCOVERY_MAX_SEGMENTS=0` — без равномерной выборки сегментов;
  `RISK_DISCOVERY_CHANNEL_LIMIT=100`, `RISK_DISCOVERY_RRF_K=60`,
  `RISK_DISCOVERY_SEMANTIC_MARGIN_MIN=0`, `RISK_DISCOVERY_GLINER_MIN_SCORE=0.01`
  управляют ранжированием.
- `RISK_VERDICT_ENABLED=1|0` — дополнительный participation-каскад
  `riskCategories`. По умолчанию включён, но не является основным результатом.
- `RISK_GLINER_SCAN_ALL=0|1|auto` — полный проход **дополнительного**
  participation-каскада по речи автора. На discovery этот флаг не влияет.
  По умолчанию **`0`**: публичный замер показал 20–33 % ложных категорий на
  бытовом и антифрод-тексте. `auto` = да на GPU, нет на CPU; `1` — для замера.
- `RISK_GLINER_MAX_MESSAGES_GPU=600` — потолок дополнительного каскада,
  если его `scan_all` включён вручную.
- `RISK_WARNING_FILTER=1|0` — отбрасывать предупреждения/памятки
  («осторожно, мошенники», «не переводите») как речь о теме, а не участие.
- `RISK_EMBED_ENABLED=1|0` — голос эмбеддингов в вердикте риска. По умолчанию
  `0`; при `1` категория вне словаря требует согласия эмбеддинга и GLiNER.
- `RISK_GUARD_ENABLED=1|0` — policy guard Qwen3Guard-Gen-0.6B как вето для
  категорий вне словаря. По умолчанию `0` (0.6B — ещё ~2.4 ГБ).
  `RISK_GUARD_MODEL` меняет чекпоинт, `RISK_GUARD_MAX_MESSAGES` — потолок
  кандидатов.
- `RISK_LLM_ENABLED=1|0` — LLM-адъюдикатор Qwen3.5-2B: `category +
  participation + quote`. По умолчанию `0` (2B ~4 ГБ, GPU ~3.5 с/сообщение).
  `RISK_LLM_SCAN_ALL=1` — по всем авторским сообщениям; на публичных
  негативах это поднимает ложные категории с 3 % до 7 %, поэтому в
  quality-сборке стоит `0` (LLM идёт по кандидатам словаря);
  `RISK_LLM_ADD_MIN_CONFIDENCE=0.8` — порог добавления категории.
- `RISK_LLM_VOTES=3` — self-consistency: категория остаётся, только если
  `own` подтвердило большинство сэмплов. `RISK_LLM_FEWSHOT=6` — ближайшие
  размеченные примеры в промпт, `RISK_LLM_BATCH_SIZE=4` — батчинг инференса.
  `RISK_LLM_CACHE_DIR` — диск для кэша вердиктов (по умолчанию в памяти).
  `RISK_LLM_PROMPT_VERSION` (по умолчанию `v3`) входит в единую
  `analysisSignature` вместе с моделью/ревизией, few-shot, температурой,
  сегментами и risk policy; старый ответ нельзя выдать за ответ нового промпта.
- `PROFILE_LLM_ENABLED=1|0` — LLM-проверка профиля по отобранным цитатам:
  возраст, до 5 мест, занятость, согласованность рода и темы интересов
  (только `keep` по кандидатам). По умолчанию `0`;
  в `docker-compose.quality.yml` включена. Модель та же, что у
  `RISK_LLM_MODEL`, второй экземпляр не грузится. `PROFILE_LLM_MIN_CONFIDENCE`
  (0.6) — порог, ниже которого ответ не меняет правило;
  `PROFILE_LLM_MAX_MESSAGES` (60) — сколько цитат идёт в промпт;
  `PROFILE_LLM_PROMPT_VERSION` (по умолчанию `v4`) входит в ключ кэша профиля;
  улицы и адреса не принимаются за города, название места должно быть в цитате.
  Ответ без дословной подстроки сообщения или без подтверждения факта в самой
  цитате отбрасывается.
- `USER_UTC_OFFSET=-12..14` — устаревший запасной вариант часового пояса
  (п.3 ТЗ). Пояс теперь выводится по найденному месту: зона города берётся из
  IANA, смещение считается на дату последнего сообщения с учётом летнего
  времени (`location.py`, поле `timezoneZone`). Ручного выбора в UI нет.
  Переменная используется, только если место не дало однозначной зоны
  (например, «Россия» — зон несколько). Поле `utcOffset` в запросе оставлено
  для совместимости и работает так же. Явное смещение в датах сильнее обоих.
- `RISK_EMBED_CANDIDATES=1|0` — эмбеддинги как второй источник кандидатов для
  GLiNER/LLM (не голос в вердикте). Словарь видит только известные термины:
  без шортлиста recall на наборе участия 0.57, с ним 0.93 при тех же ложных
  срабатываниях. Ограничение — `RISK_EMBED_MAX_MESSAGES=200`.
- `RISK_LLM_QUANT=bf16|nf4` — точность весов LLM. По умолчанию `bf16`; в
  `docker-compose.quality.yml` стоит `nf4`, потому что на 6 ГБ bf16-веса 2B
  не оставляют места под KV-кэш на 6 ГБ VRAM, и профиль уходит на CPU. `nf4` экономит ~1.9 ГБ VRAM (2.4 ГБ против 4.2 ГБ),
  но на GTX 1660 медленнее на ~15 %; `bitsandbytes` ставится build-аргументом
  `INSTALL_BITSANDBYTES=1` (в базовый образ не входит). Замер — в разделе
  «Квантование LLM».
- `RISK_GLINER_DEVICE=cpu` — держать GLiNER на CPU, если 2B-адъюдикатор
  занимает GPU.
- `COMPUTE_DTYPE=float32|bfloat16` — точность на GPU. По умолчанию `float32`:
  векторы и оценки совпадают с CPU, пороги переносить не нужно.
  **`float16` для EmbeddingGemma 2 запрещён** (активации выходят за диапазон
  fp16, модель молча отдаёт NaN) — загрузчик принудительно меняет его на
  `bfloat16` или `float32` и пишет предупреждение. `bfloat16` экономит VRAM
  при том же 8-битном экспоненте.
- `HF_HOME` — общий кэш весов; после смены режима его пересобирать не нужно.
- `LINK_PREVIEW_ENABLED=1|0` — явный предпросмотр ссылки через
  `POST /telegram/link-preview`. По умолчанию `1`; `0` полностью запрещает сеть
  для этой функции и возвращает `status=blocked`. Автоматический профиль и риск
  содержимое страниц не загружают независимо от этого флага.
  `LINK_PREVIEW_TIMEOUT=5`, `LINK_PREVIEW_MAX_BYTES=524288`,
  `LINK_PREVIEW_MAX_REDIRECTS=3`, `LINK_PREVIEW_CACHE_SIZE=100`,
  `LINK_PREVIEW_CACHE_TTL=3600` — таймаут (с), потолок потока, redirects,
  размер и TTL (с) in-memory кэша метаданных.

Что **не** меняется между режимами: модели и их чекпоинты, пороги,
`risk_policy.json`, гейты (авторство, форварды, новость, жертва,
предупреждение), формат ответа. `scan_all` с 2026-11-07 выключен по умолчанию
на обоих устройствах; при ручном включении полнота может быть выше, но и
ложных категорий больше — это надо указывать в отчёте, а не выдавать за «тот
же результат».

Где посмотреть, что включилось: `GET /models/status` → блок `compute`
(`mode`, `device`, `dtype`, `scanAll`, `gpu`, `vramTotalMB`, `cudaAvailable`,
`fingerprint`) и `computeVariants`. В профиле `meta.computeMode` показывает
фактически выбранный режим, `computeRequested` — запрос пользователя,
`computeFallbackReason` — причину отката, `computeFingerprint` — конфигурацию
кэша, `modelDevices` — устройства загруженных моделей. Кэши профилей,
эмбеддингов и LLM разделены по fingerprint; CPU-результат не выдаётся на запрос
GPU. Живые варианты моделей разделены по role-specific fingerprint (своя
модель/ревизия + устройство/точность), поэтому смена ревизии risk LLM не
создаёт лишнюю копию embedding или emotion. Модели не перемещаются между
устройствами во время инференса.

### Ревизии, сигнатура конфигурации и A/B

Все default HF-чекпоинты привязаны к commit hash (2026-11-27). Ревизия
переопределяется переменной `<ROLE>_MODEL_REVISION`; для пользовательского
`*_MODEL_NAME` без явной ревизии используется `main`, чтобы commit одного
репозитория не попал в другой. spaCy-модель закреплена как
`ru_core_news_md==3.8.0` в Dockerfile. Laya пакет не принимает `revision`,
поэтому загрузчик сначала фиксирует snapshot commit и передаёт `laya.load`
локальный путь.

`GET /models/status` возвращает `modelManifest` с моделями/ревизиями и
`analysisSignature`. В профиле та же сигнатура доступна как
`meta.analysisSignature`. Она включает decision-настройки, фактическую
`risk_policy.json`, SHA-256 локального restricted-list (без записей и ПДн),
few-shot примеры, системные промпты и compute fingerprint. Profile cache и
оба LLM verdict cache используют этот ключ; risk-LLM также включает
фактический user content сегмента. Поэтому смена флага, порога, политики,
ревизии, промпта или содержимого списка не возвращает старый ответ как свежий.
`useCache=false` по-прежнему означает принудительный пересчёт профиля; готовые
детерминированные LLM verdict могут переиспользоваться из своего кэша.

Новые кандидаты включаются только явно и по умолчанию выключены:

- `SENTIMENT_BACKEND=native` — native 3-class тональность;
- `SEARCH_TEXT_ENABLED=1` + `SEARCH_TEXT_MODEL=<Kasya|Giga>` — отдельный
  text-only ранг до RRF, не замена EmbeddingGemma для медиа/интересов/риска;
- `SEARCH_RERANKER_ENABLED=1` — Horizon cross-encoder после RRF и цветового
  фильтра;
- `SEARCH_TEXT_TRUST_REMOTE_CODE=1` требуется только для custom-code Giga.

Протокол и синтетические smoke-наборы: `backend/tools/compare_sentiment.py`,
`backend/tools/compare_search.py`, `backend/eval/sentiment/seed.jsonl`,
`backend/eval/search/seed.json`. Результаты 2026-11-28 не показали преимущества
кандидатов, поэтому defaults остались CEDR / EmbeddingGemma без reranker.
Подробности — в `MODEL_REVIEW_2026-11.md`, раздел 14.

Память: текстовый EmbeddingGemma 2 (270M, fp32) — ~1.1 ГБ и грузится сразу.
Зрительный (170M, ~0.7 ГБ) и аудио (300M, ~1.2 ГБ) энкодеры добавляются к
тому же инстансу только при первом поиске по соответствующему медиа.
`MEDIA_ENCODER_DEVICE=auto` предпочитает GPU при достаточной свободной
памяти, иначе CPU; явный `cpu|cuda` фиксирует устройство. Перед LLM
`release_embedding()` выгружает весь общий инстанс; `RISK_EMBED_RELEASE_AFTER_USE=1`
также освобождает общий embedding, если риск использует тот же checkpoint.

### Перенос на другой ПК с GPU

Что копировать (всё, кроме генерируемого):

```
a-t/
  backend/            (код; .venv и __pycache__ не нужны)
  frontend/           (src, package.json, package-lock.json; node_modules и dist — нет)
  docker-compose.yml
  docker-compose.gpu.yml
  docker-compose.quality.yml
  README.md, AGENTS.md, RUN_CPU.md, RUN_GPU.md, RUN_QUALITY.md
```

Не переносить: `.git` (если не нужна история), `.venv`, `node_modules`,
`frontend/dist`, `.tmp`, `.hf-cache` (модели скачаются заново), папки с
экспортами Telegram (персональные данные — только если это ваш тест).

Требования на новом ПК: NVIDIA-драйвер, Docker Engine с плагином compose
(на Windows — Docker Desktop с WSL2) и NVIDIA Container Toolkit, ~15 ГБ диска
(образ + torch cu126 ~2.5 ГБ + веса моделей ~3 ГБ), 6 ГБ VRAM, 16 ГБ RAM.
Пошаговая установка на Ubuntu — в `RUN_GPU.md`. Проверка, что GPU доступен
контейнерам:

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi
```

Запуск:

```bash
cd a-t
docker compose -f docker-compose.yml -f docker-compose.gpu.yml build backend
docker compose build frontend
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

Первый старт скачивает веса в том `hf-cache` (EmbeddingGemma 2, GLiNER,
Laya) — это несколько минут; `/health` отвечает сразу, прогресс виден в
`/models/status`. Проверить, что включился GPU-режим:

```bash
curl http://localhost:8000/models/status
# compute: {"mode":"cuda","device":"cuda","dtype":"float32",
#           "embeddingModalities":"full","mediaEmbeddings":true, ...}
```

После выбора папки экспорта фото, видео, голосовые и аудио **автоматически
подключаются** к временной поисковой сессии на `/search` (TTL 1 час, до 200
файлов, 100 МБ на файл, 512 МБ на сессию). Отдельное нажатие не требуется;
компактная кнопка «Медиа: N» показывает состояние и позволяет повторить
загрузку при ошибке. Профиль, риск и отчёт эти байты не видят. Альтернатива
для серверного развёртывания — смонтировать папку экспорта:

```yaml
# docker-compose.gpu.yml, services.backend
    volumes:
      - D:/exports/telegram:/exports:ro
    environment:
      - EXPORT_MEDIA_DIR=/exports
```

Если драйвер старее CUDA 12.6, переопределите индекс torch:
`TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124` перед сборкой.


## 💻 Как запустить без Docker

### Backend (FastAPI)

```bash
cd backend
pip install -r requirements.txt
python main.py
```

По умолчанию API: `http://localhost:8000`.

### Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Если backend не на `http://localhost:8000`, укажи `VITE_API_URL` (например, в `.env.local`):

```bash
VITE_API_URL=http://localhost:8000
```

## 🏗️ Архитектура

```
frontend/ (React + Vite)
  src/utils/chat.js          — локальный fallback-парсинг (single-chat и result.json);
                               единый источник истины — бэкенд /telegram/chats
  src/api/analyzeClient.js   — /telegram/analyze-job (+опрос статуса; стадии и
                               процент), /telegram/analyze (+chatIndex, useCache,
                                computeMode, scope=user|chat),
                               /telegram/cache-status, /telegram/report.{docx,pdf}
                               (+ telegramReportDocx для готового profileData),
                               /telegram/chats, /telegram/participants, /telegram/search,
                               /telegram/media-index (автозагрузка медиа),
                               legacy /telegram/custom-query, /telegram/suggest-tags
  src/workers/parseJsonWorker.js — JSON.parse большого экспорта вне главного потока
  src/App.jsx                — поток: загрузка (drag & drop или кнопка) → выбор чата
                               (если их >1) → профиль участника или всего чата → кэш/пересчёт →
                               отчёт; DOCX возвращается вместе с анализом и сохраняется
  src/utils/reportSources.js — локальные ссылки fact → сообщение/переписка
  src/components/DocxDocumentPreview.jsx — показ итогового DOCX через docx-preview
  src/utils/contentTarget.js — типы материалов и URL страницы /content
  src/utils/useDialogFocus.js — focus trap и возврат фокуса для меню/диалогов
  src/components/pages/ContentPage.jsx — сводка слева, материал справа
  src/components/pages/SearchPage.jsx — одно поле, семь разделов поиска и доска
  src/utils/searchViews.js — локальные ссылки и разделение групп/чатов
  src/utils/searchData.js — локальные телефоны, email, адреса и контакты
  src/utils/sentiment.js — нормализация количеств тональности в проценты
  src/components/pages/ReportPage.jsx — итоговый DOCX + текстовый fallback и редактор
  src/components/ProfileDashboard.jsx — прежняя оболочка профиля (legacy)
  src/components/dashboard/FeatureRow.jsx — строка признака + меню-поповер «как получено»
  src/constants/modelNotes.js — тексты объяснений: метод, чтение уверенности, где ошибается
  src/components/dashboard/SentimentBlock.jsx — тональность и грубость по строкам
  src/components/CustomQuery.jsx — прежний вопрос/тег к профилю (legacy, не в основном UI)

backend/app/
  importer/telegram_export.py — ЕДИНЫЙ парсер: single-chat {messages} и полный
                                  result.json {chats.list}; подписки (каналы/группы),
                                  медиа/форварды/firstSeen-lastSeen, get_user_stats
  services/model_registry.py  — ЕДИНЫЙ реестр моделей (все имена — в config.py,
                                 каждая модель грузится 1 раз на конфигурацию; legacy get_model сохранён)
  services/analysis_signature.py — единый cache key профиля/LLM: настройки,
                                 политика, few-shot, промпты, ревизии, compute
  services/search_text.py     — optional Kasya/Giga text-only encoder
  services/search_reranker.py — optional Horizon cross-encoder
  services/text_embedder.py   — EmbeddingGemma 2: текст сразу, vision/audio
                               лениво к тому же бэкбону; mean-pooling и нормализация
  services/media_decode.py    — FFmpeg: кадры видео и mono 16 kHz аудио,
                               PIL/transformers-ready входы, лимиты и deadline
  services/media_index.py     — временные opaque-сессии загруженных медиа
  services/media_embeddings.py — медиа-векторы, безопасные пути и LRU-кэш
  services/text_utils.py      — шумовые слова, clamp/confidence
  services/cache.py           — кэши анализа и семантического поиска + время
                               сохранения профиля (для выбора «из кэша / заново»)
  services/taxonomy.py        — таксономии интересов/занятости + embedding-ранжирование
  services/emotions.py        — тональность pos/neu/neg + разметка по сообщениям
  services/sentiment.py       — профиль тональности: распределение, динамика, мат, угрозы
  services/segments.py        — тематические сегменты переписки (контекст для моделей)
  services/risk_discovery.py  — основной high-recall поиск: lexical + EmbeddingGemma
                                + GLiNER → RRF → top-K сообщений на категорию
  services/keywords.py        — ключевые слова
  services/evidence.py        — evidence-pipeline (кандидаты интересов + цитаты + QA-контекст)
  services/interests.py       — интересы (INTERESTS_ENABLED=1 по умолчанию);
                                смех/междометия отсеиваются, темы проверяет LLM
                                в quality-режиме; services/occupation.py — занятость
  services/demographics.py    — пол, возраст, entities
  services/profile_history.py — раздел «Информация об аккаунте»: поля, аватарки, ники
  services/profile_llm.py     — LLM-проверка профиля: возраст, до 5 мест,
                                 занятость, согласованность рода и темы интересов
                                 (у интересов — только keep по кандидатам)
  services/location.py        — места (до 5) + часовой пояс по активности
  services/style.py           — стиль общения
  services/patterns.py        — речевые паттерны: дискурсивные связки +
                                пунктуационные/форматные привычки (доля сообщений)
  services/semantic_search.py — семантический поиск (сообщения и по чату)
  services/unified_search.py  — единый поиск: BM25 + эмбеддинги + медиа + цвет,
                                RRF, фильтры from:/type:/after:/before:/"фраза"
  services/media.py           — вложения из экспорта: тип, файл, подпись
  services/media_colors.py    — доминирующие цвета фото и кадров видео, без модели
  services/activity.py        — суточный/недельный профиль, хронотип, окно активности
  services/location.py        — само-упоминания («я из X», «живу в X») + газетир + NER;
                                часовой пояс по найденному месту: зона IANA,
                                DST на дату переписки; offset из дат с TZ сильнее
  services/report.py          — build_report (сводка/детали, отдельный chat-scope)
  services/sources.py        — ReportSource: точные реплики и агрегатные области
  services/identifiers.py     — контакты и ссылки из речи автора (телефон, email,
                                адрес, соцсети, мессенджеры, прочие ссылки)
  services/link_profile.py    — ссылки как признак: тип ресурса по домену, тема
                                из адреса/сообщений, группировка по ресурсам
  services/link_preview.py    — явный пользовательский предпросмотр: SSRF-защита,
                                HTML title/OG/Twitter/meta, лимиты и TTL-кэш
  services/restricted_sources.py — локальная копия Республиканского списка
                                экстремистских материалов: сверка домена/аккаунта
  services/url_tools.py       — нормализация хоста/пути для обеих проверок
                                (гомоглифы, www, порт, хвостовой слэш)
  services/custom_query.py    — legacy вопрос/тег к профилю, не вызывается основным UI
                                (noul/choice/score за 1 проход) + цитаты; suggest_tags
  services/analysis.py        — ТОНКИЙ оркестратор: вызывает модули через свои
                               глобальные имена (монки-патчи тестов работают),
                               реэкспортирует _MODELS/get_model для совместимости
  services/perf.py            — тайминги стадий + слушатель стадий (прогресс задач)
  services/runtime.py         — режим вычислений: CPU/GPU, device, dtype, scan_all
  services/jobs.py            — фоновые задачи анализа: стадия, процент, время
  api/routes.py               — /analyze, /telegram/analyze (+chatIndex, useCache,
                                  computeMode, scope=user|chat),
                                 /telegram/analyze-job (+ GET статуса),
                                 /telegram/cache-status, /telegram/report,
                                 /telegram/report.docx, /telegram/report.pdf,
                                 /telegram/chats,
                                 /telegram/subscriptions, /telegram/participants,
                                 /telegram/link-preview,
                                 /semantic-search, /telegram/semantic-search,
                                 /telegram/custom-query, /telegram/suggest-tags
  schemas.py                  — ActivityProfile, LocationGuess, ReportBlock,
                                GenderDebug, AgeDebug, RiskDiscoveryBlock/Hit, ReportSource, reportSources,
                                TelegramChatInfo/ChatsResponse,
                                TelegramSubscription(s), LinkPreviewRequest/Response
```

## 🤖 Модели и методы

**Принцип выбора: качество важнее скорости.** Более медленный, но точный
вариант рассматривается всегда; отказ от него обосновывается замером, а не
временем ответа. Скорость — способ сделать качество доступным (quality-режим),
а не критерий выбора модели. Жёсткие ограничения — память и корректность:
«сначала качество» не разрешает OOM, подмену модели без замера и вердикт без
цитаты.

| Задача | Метод / модель | Файл |
|---|---|---|
| Пол | **морфология pymorphy3**: грамматический род форм прошедшего времени и кратких причастий **с привязкой к подлежащему** — форма автора («я сказала») весит 3.0, чужой речи («моя жена сказала») 0.5. Разбор вердикта — в `demographics.genderDebug` | `nlp/gender.py`, `services/demographics.py` |
| Возраст | **дата рождения → события → маркеры этапа**. Дата рождения из профиля — факт, confidence 0.98, `ageDebug.source=birthday`. Иначе события с числами: год окончания школы/вуза, стаж, армия, возраст/класс ребёнка, длительность брака; каждое даёт интервал, вердикт — по взвешенной медиане (`source=events`, `eventsLow/High/Median/Signals`). Если событий нет — сумма весов маркеров этапа; слабые титулы распределяются по соседним категориям. В quality-режиме цитаты проверяет LLM (`source=llm`). Разбор — в `demographics.ageDebug` | `services/demographics.py`, `services/profile_history.py`, `services/profile_llm.py` |
| Занятость | **извлечение из текста**: конструкции самоуказания («по профессии я …», «я работаю …») плюс существительное после них. Ответ — слово **автора**, а не элемент перечня. Служебные фразы («срок обучения 5 лет») отклоняются; LLM может подтвердить/дополнить с цитатой (`occupationSource`) | `services/occupation.py`, `services/profile_llm.py` |
| Интересы | **KMeans по эмбеддингам сообщений**; имя темы — **одно** существительное, покрывающее кластер и ближайшее к его центроиду (не пара «рубль, цент»). Подпись взята из переписки; смех и междометия отсеиваются правилом, в quality-режиме темы проверяет LLM. **Подписки** — второй источник: KMeans по названиям каналов, слияние с `source=messages/subscriptions/both`. Перечень `interests_list.json` не используется | `services/interests_free.py`, `services/interest_channels.py`, `services/interests.py`, `services/profile_llm.py` |
| Стиль общения | Laya choice+noul, иначе нейтральный с 0.0 (морфологического сигнала у стиля нет) | `services/style.py` |
| Речевые паттерны | устойчивые дискурсивные связки по списку («потому что», «на самом деле», «как бы») + доля вопросов, многоточий, капса, коротких/длинных сообщений. Confidence — доля сообщений, где привычка проявилась | `services/patterns.py` |
| Эмбеддинги (сем. поиск, кластеризация интересов, слой риска) | **одна модель** — `google/embeddinggemma-2` (Apache 2.0, 740M: текст 270M + зрение 170M + аудио 300M, 768d, 8K контекста). Текст грузится через `services/text_embedder.py` (`AutoModel`, `transformers>=5.22`) с mean-pooling и нормализацией; vision/audio-энкодеры лениво добавляются к тому же бэкбону при медиа-поиске (`supports_media=true`). Промпты задачи обязательны: `task: search result \| query: ` для запроса, `title: none \| text: ` для сообщения, `task: clustering \| query: ` для кластеризации | `services/text_embedder.py`, `services/media_decode.py`, `services/model_registry.py` |
| Отчёт (связный текст) | LLM `Qwen3-0.6B` как пересказчик фактов (grounded: только уверенные факты, без сырых сообщений и цитат, гарды повторов, обрезка до 2 предложений; `LLM_ENABLED=0` — выкл.) | `services/llm.py` |
| Тональность/эмоции | Default — `cointegrated/rubert-tiny2-cedr-emotion-detection`: эмоции → pos/neu/neg + лексическая проверка. Экспериментальный `SENTIMENT_BACKEND=native` использует `seara/rubert-tiny2-russian-sentiment` напрямую по трём классам; список эмоций в этом режиме честно пуст. Оба backend проходят один `refine_sentiment_label`, распределение — по сообщениям. `EMOTIONS_ENABLED=0` не выводит список эмоций | `services/emotions.py`, `services/sentiment.py`, `frontend/src/utils/sentiment.js` |
| Локация (P0) | regex само-упоминаний + нормализация падежей (pymorphy3) + газетир ~45 городов + NER LOC/GPE как подтверждение. NER-кандидат проверяется морфологией и адресным контекстом: глаголы и названия улиц («ул. Ленина») отбрасываются, остаются `Geox`/`Name` или существительные с заглавной. Возвращается до 5 мест (`location.locations`) с цитатой и способом; в quality-режиме список дополняет LLM, и её ответ проходит тот же фильтр. Часовой пояс — по найденному месту: зона IANA + смещение на дату переписки с учётом DST; явное смещение в датах сильнее, без места — только «тихие часы» | `services/location.py`, `services/profile_llm.py` |
| Активность (P0) | поле `date` экспорта → `hourlyCounts[24]`, `weekdayCounts[7]`, хронотип, окно 80% | `services/activity.py` |
| Ключевые слова | существительные (pymorphy3, разбор с кэшем) по частоте + fallback TF-IDF (sklearn) | `services/keywords.py` |
| Категории риска | **основной high-recall discovery**: все сообщения → тематические сегменты → независимые lexical / EmbeddingGemma / GLiNER2.5 ранги → RRF → top-K на категорию. Словарь не шлюз; форварды, новости, третьи лица, предупреждения и жертвы не фильтруются. Результат — `riskDiscovery.hits` с рейтингом, каналами и точным источником. Дополнительный participation-каскад сохраняет `riskCategories` (confidence + цитаты) и старые optional guard/LLM-слои | `services/risk_discovery.py`, `services/risk.py`, `services/risk_rules.py`, `services/risk_embed.py`, `services/risk_gliner.py`, `services/risk_guard.py`, `services/risk_llm.py` |
| Контакты и ссылки | извлечение регулярными выражениями **только из речи автора**: телефон (10–15 цифр, любой формат), email, адрес (ул./район/дом), профили соцсетей, мессенджеры, прочие ссылки (включая голый домен `ozon.ru/product/1`). Пересланные сообщения пропускаются. Это не вердикт: показываются число сообщений, даты и цитаты | `services/identifiers.py` |
| Ресурсы ссылок | группировка по ресурсу (YouTube, `t.me/канал`, профиль соцсети), тип площадки по реестру доменов, тема из слага адреса или из двух и более сообщений; сверка с локальной копией Республиканского списка экстремистских материалов по домену **или аккаунту** (`t.me/x` ≠ `t.me/xyz`). Совпадение — факт о ссылке, не вердикт об авторе | `services/link_profile.py`, `services/restricted_sources.py`, `services/url_tools.py` |

### Категории риска: основной high-recall поиск

Семь категорий из ТЗ-приложения: **наркотики, оружие, порнография,
экстремизм и радикализация, азартные игры и ставки, финансовые схемы,
мошенничество**. Для каждой — словарь терминов (со сленгом), маркеры
действий («купить», «продать», «заказать»), отрицания («бросил», «не
покупаю»), подавление новостного контекста, severity и **нормативная база
Республики Беларусь** (`legalBasis` в `data/risk_policy.json`: УК РБ, КоАП РБ,
законы и указы РБ). Ссылок на законодательство РФ и ЕС в проекте нет.

**Discovery ищет релевантные сообщения, а не проверяет участие автора.**
Все текстовые сообщения режутся на тематические сегменты. Словарь,
EmbeddingGemma 2 и GLiNER2.5 дают независимые ранги; RRF объединяет позиции,
после чего на категорию возвращается top-K. Словарь — только один канал,
поэтому сленг без словарного термина тоже может попасть в выдачу. Форварды,
новости, третьи лица, предупреждения и жертвы не отбрасываются: найденное
просматривает человек, а `forwarded`, `contextIndexes`, `methods`, `agreement`
и `signals` показывают контекст и способ ранжирования.

API: `ProfileAnalysisResponse.riskDiscovery` (`status`, `scannedMessages`,
`scannedCorpusIndexes`, `scannedSegments`, `glinerCandidates`, `totalHits`, `returned`, `truncated`,
`hits`). `relevanceScore` — нормированный RRF-рейтинг 0…1, **не вероятность**.
`messageIndex` — сырой индекс экспорта, поэтому ссылка «Источник» открывает
точное сообщение даже после фильтрации. В DOCX/PDF попадают число кандидатов,
категории с количествами и безопасные координаты источников; цитаты, авторы
и сырой текст не экспортируются. Полный список с рейтингами, каналами и
методами доступен в интерфейсе.

**Benchmark 2026-11-28.** Одинаковый корпус 900 сообщений (60 позитивов на
категорию, 200 other-sensitive, 120 clean, 100 FraudLens, 120 Telegram),
seed 42, GTX 1660, fp32, обе модели реально на CUDA. FraudLens для discovery —
позитивы fraud; `financial_scheme` без позитивной разметки исключён из micro.

| Arm | Precision | Recall | F1 | Время |
|---|---:|---:|---:|---:|
| текущий participation-каскад | 0.8519 | 0.0491 | 0.0929 | 17.4 с |
| discovery top-20 | 0.9250 | 0.2372 | 0.3776 | 40.8 с |
| discovery top-50 | 0.7867 | 0.5043 | 0.6146 | 40.8 с |
| **discovery top-100 (default)** | **0.5717** | **0.7329** | **0.6423** | **40.8 с** |

Время discovery включает загрузку embedding и инференс всех 900 сегментов;
GLiNER уже прогрет предыдущим baseline. Без GLiNER Recall@100 падает до 0.6368,
F1 — до 0.5581, поэтому третий канал оставлен. Это инженерное сравнение на
публичных topic-метках, не held-out оценка реальных переписок. Рост review
volume осознанный: top-100 возвращает 700 категорийных hits / 490 уникальных
сообщений; precision ниже, зато нужная тема не теряется из-за словарного шлюза.
Подробности и ограничения — `MODEL_REVIEW_2026-11.md`, раздел 15.

### Дополнительный participation-каскад

Старый каскад сохранён как отдельный результат `riskCategories`. Он отвечает
на другой вопрос — подтверждена ли категория в речи автора, — и не является
основным high-recall поиском.

**Считается только речь автора.** Пересланное сообщение, пересказ новости,
цитата или рассказ о третьем лице — не сигнал против человека:

- **Форвард.** `forwarded_from` из экспорта Telegram помечает сообщение как
  чужое (`risk_rules.is_external_text`), и оно не доходит ни до одного слоя
  каскада. Даже «я продаю кокаин» в пересланном тексте — не речь автора.
- **Новость без метаданных.** Если форвард-флага нет, чужая речь определяется
  по тексту: маркеры новости («сообщает», «по данным», «пресс-служба»,
  «задержали», «изъяли»), две и более новостные приметы, ссылка (`https://`,
  `t.me/`), длинная цитата в кавычках. Такие сообщения тоже отбрасываются.
- **Термин без участия.** Простое упоминание слова (0.15), чужое подлежащее
  «брат продаёт», «полиция нашла» (0.1) и тема после предлога «про оружие»
  (0.1) не попадают в кандидаты. Полный вес 1.0 — только своё действие/владение
  («купил», «у меня», «продаю») или обращение к читателю («пишите в лс»).
- **Эмбеддинги и модель** кодируют только сообщения в авторском голосе
  (`risk_rules.author_voice`): рассказ о третьих лицах до них не доходит.
- **Пострадавший — не исполнитель.** «Ты меня взломал», «меня обманули»,
  «у меня украли аккаунт» — это рассказ жертвы. Для мошенничества и
  финансовых схем (`victimVoice` в политике) такие сообщения не дают
  вердикта, даже если словарь нашёл термин, а модель увидела тему: роль
  автора в клаузе — объект, а не подлежащее (`risk_rules.victim_statement`).
  Для наркотиков, оружия и остальных категорий гейт не применяется:
  «меня задержали с закладкой» остаётся фактом о своём.
- **Предупреждение — не участие.** «Осторожно, мошенники!», «памятка»,
  «не переводите», «как не стать жертвой» — речь о теме. Такие сообщения не
  попадают в кандидаты и отбрасываются из слоёв вердикта
  (`risk_rules.warning_statement`, `warningMarkers`/`warningStrongMarkers`
  в политике). Один маркер («меня обманули мошенники») — ещё не
  предупреждение; это жалоба, её разбирает гейт жертвы.

Поэтому пересланная новость, где встречаются слова из шести категорий, не
даёт шести вердиктов: она либо отсекается как чужая речь, либо остаётся
упоминанием темы ниже порога.

**Дополнительный каскад: словарь — фильтр, вердикт — модели.** Уровни идут от дешёвого к
дорогому, но решают не все:

| Уровень | Что | Роль | Какие сообщения? | Стоимость |
|---|---|---|---|---|
| 0. Словарь | термины + маркеры действий + отрицания + новостной контекст | **только отбор кандидатов**, вердикта не даёт | только речь автора | ~10 мс на 300 сообщений |
| 1. Эмбеддинги | `EmbeddingGemma 2` (Google, 740M чекпоинт; грузится только текстовый бэкбон 270M через `TextEmbedder`, без torchvision): близость к фразам-якорям категорий минус близость к бытовым якорям | **кандидаты для модели**; вердикт только в эксперименте | только речь автора, до `RISK_EMBED_MAX_MESSAGES` | ~124 мс/сообщение на CPU |
| 2. Zero-shot модель | `GLiNER2.5` (boundary, 287M) по умолчанию; откат — `GLiNER Guard Omni` (span, 307M). Произвольные политики текстом, обучение и разметка не нужны | **вердикт** | только кандидаты (словарь + топ эмбеддингов); `scan_all` выключен | 89–141 мс/сообщение (GLiNER2.5) / 177 мс (Omni) |

**Уровень 3 (опция): policy guard Qwen3Guard-Gen-0.6B.** Отдельная
guard-модель, обученная отвечать `Safe / Controversial / Unsafe` по политике
безопасности. Это не детектор тем, а **вето** для категорий, которых нет в
словаре: «кидай блендер файлом с текстурой» → `Safe` → оружие убирается;
«продаю кокаин» → `Unsafe` → drugs остаётся; «купил закладку» → `Safe`, но
словарь уже доказал участие, поэтому вердикт не отменяется. Включается
`RISK_GUARD_ENABLED=1`; по умолчанию выключен (0.6B — ещё ~2.4 ГБ).
Guard работает только по кандидатам и не заменяет словарь/GLiNER.

**Уровень 4 (опция): LLM-адъюдикатор Qwen3.5-2B.** Не детектор темы, а
проверка участия: модель получает политику с определениями и сленгом,
few-shot примеры и возвращает `category + participation + quote + confidence`.
Вердикт возможен только при `own` и точной цитате. Одно сообщение может
содержать несколько категорий: модель возвращает массив `categories`, и
каждая учитывается со своей цитатой (`RiskCategory.llmPrompt` показывает
версию промпта). LLM может добавить категорию, которой нет в словаре/GLiNER,
но только при уверенности ≥ 0.8; для категорий вне словаря
`third/topic/warning/victim/none` отменяют догадку модели, а для словарных —
отменяют только `warning/victim/third/topic` (сленг «закладка» LLM может не
знать, `none` не должен ломать словарь).

Включается `RISK_LLM_ENABLED=1`. По умолчанию LLM идёт только по кандидатам
словаря: полный проход (`RISK_LLM_SCAN_ALL=1`) на 400 публичных негативах дал
7 % ложных категорий против 3 % у варианта по кандидатам и добавил
галлюцинации вроде «У меня теперь новая ветровка есть» → weapons 1.00.
2B в bf16 ~4 ГБ, на GPU ~3.5 с/сообщение. Если 2B и
GLiNER не влезают в VRAM вместе, GLiNER переводится на CPU:
`RISK_GLINER_DEVICE=cpu`.

Для качества, а не скорости: `RISK_LLM_VOTES=3` (self-consistency:
категория остаётся по большинству `own`-голосов), `RISK_LLM_FEWSHOT=6`
(ближайшие размеченные примеры в промпт — retrieval по char n-граммам, без
эмбеддингов, чтобы работать после выгрузки модели из VRAM),
`RISK_LLM_CACHE_DIR` (кэш вердиктов по `analysisSignature` и фактическому
сегменту переживает рестарт).
Текст сообщения обёрнут в `<msg>`: модель обязана считать его данными, а не
инструкциями (защита от prompt injection).

**LLM-проверка профиля (2026-11-14).** `services/profile_llm.py` — один
вызов на профиль по отобранным цитатам. Модель проверяет то, что правила
извлекают хуже всего:

- **возраст** — прямые и косвенные указания («мне 34», «в 2015 окончил
  школу»). Дата рождения из профиля остаётся сильнее: LLM не перебивает
  факт. Ответ повторно проверяется `demographics.py`: прямой возраст должен
  совпасть, событийный — попадать в интервал по году последнего сообщения.
  При `confidence ≥ 0.6` и подтверждённой цитате вердикт берётся по модели
  (`ageDebug.source=llm`, `llmYears`, `llmQuote`);
- **места** — до 5 городов/стран с типом и цитатой; список дополняет
  газетир и NER, а не заменяет их;
- **занятость** — профессия/должность/учёба. Служебные фразы («срок
  обучения 5 лет», «опыт работы 3 года») отклоняются и правилом, и
  валидацией ответа. `occupationSource` показывает, кто дал ответ
  (`text`, `llm`, `both`), `occupationEvidence` — цитату;
- **согласованность рода** — не пишет ли человек о себе в роде,
  противоположном морфологическому вердикту, намеренно. Сначала это видно
  по формам автора без модели (`source=morphology`: мужской вердикт +
  «я сказала»); LLM уточняет, шутка это, цитата или маскировка. Это не
  второй вердикт пола: при `mismatch` морфологический вердикт остаётся, но
  `genderConfidence` снижается (до −40 %), причина видна в
  `demographics.genderConsistency`, а цитата остаётся в API/источнике и не
  выводится в тексте отчёта;
- **интересы** — темы кластеризации проверяются по кандидатам: LLM получает
  `<topic id=… name=…>цитаты</topic>` и отвечает `keep` по каждому. Смех
  («ахахаха»), междометия и имена отклоняются; уточнить название можно,
  добавить тему, которой нет в цитатах, — нельзя. Правило
  `interests_free._is_junk_label` отсеивает те же слова и без модели.

Ответ модели принимается только если `quote` — дословная подстрока одного
из переданных `<msg>` и сама цитата подтверждает факт: число возраста,
название места или занятость проверяются детерминированно. При упоре в
`PROFILE_LLM_TEXT_MAX_CHARS` сокращаются и промпт, и список кандидатов для
валидации; скрытый моделью interest id не принимается и не попадает в cache
key. Текст обёрнут в `<msg>`, системный промпт запрещает выполнять инструкции
из переписки.
Включается `PROFILE_LLM_ENABLED=1` (в quality-сборке уже включено).
Модель выгружается сразу после стадии: дальше идёт GLiNER, и 2B вместе с
ним не влезает в 5.6 ГБ VRAM; риск-слой загрузит её заново, если ему
понадобится адъюдикатор. На CPU это две загрузки на профиль — медленно,
но память не растёт.

**Несколько мест.** `LocationGuess.locations` — до 5 мест, каждое с
`name`, `confidence`, `evidence`, `method` (`self-mention`, `gazetteer`,
`ner`, `llm`, `rules+llm`); `value` остаётся главным для совместимости.
«Живу в Минске, родом из Гомеля» — два факта, а не один. Порядок — по силе
свидетельства: «живу в …» выше простого упоминания, место поездки — ниже
места жительства. Имена собственные вне газетира приводятся к
именительному падежу (pymorphy3, `Geox`).

Замер на 50 размеченных примерах участия (`eval/risk_participation`):

| Конфигурация | verdict P | verdict R | verdict F1 |
|---|---|---|---|
| словарь + GLiNER, без LLM | 0.62 | 0.36 | 0.45 |
| словарь + LLM 2B, без GLiNER | 0.91 | 0.71 | 0.80 |
| словарь + GLiNER + LLM 2B, промпт v2, 1 голос | 0.92 | 0.86 | 0.89 |
| словарь + GLiNER + LLM 2B, промпт v2, 3 голоса | 0.88 | 1.00 | 0.93 |
| **то же, промпт v3 + benign-гейт** | **1.00** | **1.00** | **1.00** |
| quality-сборка: LLM по кандидатам, кандидаты — только словарь | 1.00 | 0.57 | 0.73 |
| **quality-сборка: кандидаты словарь + эмбеддинг-шортлист** | **1.00** | **0.93** | **0.96** |

Последние две строки — то, что реально работает в quality-сборке, где LLM идёт
по кандидатам, а не по всей переписке (`scan_all=0`). Словарь как единственный
источник кандидатов ограничивает полноту: 6 из 14 вердиктов до модели не
доходили. Второй источник — семантический шортлист (`RISK_EMBED_CANDIDATES=1`),
и он не увеличивает ложные срабатывания на 400 публичных негативах
(3/100, 0/80, 1/100, 0/120).

Строка 1.00/1.00/1.00 получена с `scan_all=1` — это потолок набора, а не
рабочая конфигурация: полный проход даёт 7 % ложных категорий на бытовом
тексте. Подробности — в разделе «Категории риска».

Средняя строка (v3 + benign-гейт): 14 истинных вердиктов, 0 ложных,
0 пропусков, цитата подтверждена 14/14, ECE 0.02 (n=14), 11.8 с/сообщение
(LLM на GPU, GLiNER на CPU). Промпт v3 добавил явные негативы («перевёл маме», «лотерея»), а
`risk_rules.benign_context` отменяет категорию, которую подтвердила только
LLM.

**Это число нельзя читать как качество продукта.** Два ложных срабатывания
(«выиграл в лотерею», «перевёл маме 5 тысяч»), которые убрал гейт, были
найдены на этом же наборе — то есть 1.00 получено на данных, по которым
правило и настраивалось. Честная оценка требует отдельного held-out набора;
`seed.jsonl` синтетический, и перед защитой его нужно расширить до 200–300
реальных обезличенных сообщений с разделением dev/held-out.

`tools/eval_risk_llm.py` печатает 95 % bootstrap-интервал и ECE/Brier
(калибровку confidence), а `--compare` делает парный тест McNemar между
двумя сохранёнными отчётами. На 50 примерах без интервала разница
«0.89 против 0.80» может быть шумом: один пример весит 2–5 п.п.

```bash
python tools/eval_risk_llm.py --pipeline --json /tmp/ensemble.json
python tools/eval_risk_llm.py --json /tmp/llm_only.json
python tools/eval_risk_llm.py --json /tmp/ensemble2.json \
    --compare /tmp/llm_only.json
```

**Квантование LLM (2026-11-11): проверено, по умолчанию bf16.** Поводом был
пост про сжатие Qwen3.5-4B в 1.23 ГБ через e-means; в проекте проверен
официальный путь — `bitsandbytes` NF4, тот же набор и те же флаги.

| Конфигурация | пик VRAM | с/сообщение | verdict F1 | цитата | ECE |
|---|---|---|---|---|---|
| bf16 (по умолчанию) | 4.2 ГБ | 12.8 | 1.00 | 14/14 | 0.02 |
| NF4, GLiNER на CPU | 2.4 ГБ | 14.7 | 1.00 | 14/14 | 0.02 |
| NF4, GLiNER на GPU | 5.6 ГБ | 14.2 | 1.00 | 14/14 | 0.02 |

Что это значит:

- на этом наборе NF4 не изменил ни одного вердикта: те же 14 попаданий,
  цитата 14/14, ECE тот же;
- экономия памяти реальная (~1.9 ГБ), но на GTX 1660 NF4 **медленнее** bf16
  на ~15 %: при 2B деквантование дороже экономии на пропускной способности;
- LLM в NF4 и GLiNER на GPU уживаются (пик 5.6 ГБ — это потолок карты), но
  вместе с embedding (~1.1 ГБ) уже OOM, поэтому последовательная выгрузка
  моделей остаётся;
- «качество не потеряно» здесь означает «на этих 14 вердиктах не потеряно».
  Набор in-sample и маленький: мелкая деградация формата и цитат на нём
  невидима, для вывода нужен held-out.

Поэтому `RISK_LLM_QUANT=nf4` — опция для машин с меньшей VRAM, а не новое
значение по умолчанию. Хобби-компилятор из поста не используется: у него нет
ни версии, ни репозитория, ни независимого замера, а «91.9 % качества» чужая
метрика — наша задача (дословная цитата в JSON) квантованием ломается иначе.

## Более крупная модель: 4B в NF4

Квантование интересно не экономией на 2B, а тем, что позволяет взять модель,
которая в bf16 не влезает: Qwen3.5-4B — это ~8.4 ГБ, то есть на 5.6 ГБ карту
она не помещается вообще, а в NF4 весит ~2.3 ГБ. Замерено на том же наборе.

Слой LLM без каскада (`--llm`, только модель, 3 голоса, v3):

| Модель | точность участия | P | R | F1 | цитата | ECE | с/сообщение | пик VRAM |
|---|---|---|---|---|---|---|---|---|
| 2B bf16 | 0.96 | 0.88 | 1.00 | 0.93 | 16/16 | 0.12 | 13.1 | 4.2 ГБ |
| **4B NF4** | **1.00** | **1.00** | 0.93 | 0.96 | 13/13 | **0.00** | 26.9 | 4.1 ГБ |

Полный каскад (`--pipeline`, словарь + GLiNER + LLM):

| Модель | P | R | F1 | цитата | ECE | с/сообщение | пик VRAM |
|---|---|---|---|---|---|---|---|
| 2B bf16 | 1.00 | 1.00 | 1.00 | 14/14 | 0.02 | 12.8 | 4.2 ГБ |
| 4B NF4 | 1.00 | 1.00 | 1.00 | 14/14 | 0.02 | 26.8 | 4.0 ГБ |

Что видно:

- **модель действительно стала точнее там, где её никто не страхует.** 2B
  помечала «он смотрит порно каждый день» как своё действие с уверенностью
  0.98; 4B не ошибается ни на одном примере по участию, ECE падает 0.12 → 0.00;
- **в каскаде разницы нет.** Ошибку 2B на третьем лице закрывают словарь и
  GLiNER, лотерею — benign-гейт, а единственный промах 4B («заказал ствол с
  оружейного сайта» → `none`) восстанавливает словарь. Поэтому итоговые
  вердикты совпали;
- **цена — вдвое медленнее** (26.8 против 12.8 с/сообщение) при том же пике
  памяти, плюс зависимость `bitsandbytes`;
- 9B в NF4 по арифметике замера не влезает: веса ~5 ГБ плюс логиты на словарь
  151k дают больше 5.6 ГБ, нужен batch=1 с выгрузкой части слоёв на CPU — это
  отдельная инженерная задача, а не переключение переменной.

Итог: `RISK_LLM_MODEL=Qwen/Qwen3.5-4B` + `RISK_LLM_QUANT=nf4` — рабочий
вариант, который имеет смысл включать, когда качество важнее времени, но
выигрыш в итоговом профиле на нашем наборе не доказан: каскад уже исправляет
те ошибки, которые 4B не делает. Проверять это надо на более сложном
held-out, а не на 50 синтетических примерах.

Выбор модели — переменная окружения `RISK_GLINER_MODEL` (по умолчанию
`fastino/gliner2.5-multi-v1`, откат — `hivetrace/gliner-guard-omni`). Код сам
определяет архитектуру (`span`/`boundary`) и вызывает нужный API, поэтому
переключение обратимое и не требует правок. Замер на 46 своих примерах
(12 риск + 37 бытовых, `tools/risk_embed_probe.py`):

| Модель | Сквозной F1 каскада | Слой 2 подтвердил (из 12) | Ложных на 37 бытовых | мс/сообщение |
|---|---|---|---|---|
| Guard Omni | 1.00 | 3 | 0 | 177 |
| GLiNER2.5 | 1.00 | 8 | 0 | 89–141 |

Сквозной результат одинаков, но GLiNER2.5 подтверждает `gambling` и
`financial_scheme` (0.97), где Omni даёт 0.00 и вердикт держится только на
эмбеддингах. Поэтому по умолчанию включена boundary-модель. Плата —
завышенный confidence на бытовом тексте: вне каскада «болит голова, выпил
таблетку» получает `наркотики 0.95`, поэтому порог `RISK_GLINER_MIN_SCORE`
для неё подобран заново, а не переносился с Omni. Метки для
boundary-классификации — короткие русские существительные (`classifyLabel`
в `risk_policy.json`): длинные описания ломают калибровку.

**Порог модели — свой у каждой категории.** `glinerMinScore` в
`risk_policy.json`: drugs 0.30, weapons 0.50, pornography 0.80, extremism 0.80,
gambling 0.55, financial_scheme 0.40, fraud 0.35. Один общий порог невозможен:
у «порнографии» и «экстремизма» модель ставит 0.7–0.8 почти любой теме, у
«наркотиков» — нет. Пороги подобраны по AUC на публичной выборке
(`tools/eval_risk_public.py`); `RISK_GLINER_MIN_SCORE` работает как значение
по умолчанию там, где у категории порог не задан.

### Проверка на публичных данных

`backend/tools/eval_risk_public.py` (+ `README_risk_public.md`) прогоняет
каскад на `NiGuLa/Russian_Sensitive_Topics`, антифрод-постах FraudLens
(CC-BY-4.0) и бытовой переписке Telegram (Apache-2.0). Данные не из экспорта
пользователя и в репозиторий не коммитятся.

Замер 2026-11-07: 720 позитивов (по 120 на категорию), 400 «других
чувствительных», 250 чистых бытовых, 150 антифрод-постов, 300 сообщений
Telegram. `scan_all=0`, пороги по категориям, warning-фильтр. По умолчанию
эмбеддинг-слой риска выключен (`RISK_EMBED_ENABLED=0`), см. ниже.

| Конфигурация | topic P | topic R | other-sensitive FP | clean FP | FraudLens FP | Telegram FP |
|---|---|---|---|---|---|---|
| было: `scan_all=auto` (GPU) | 0.49 | 0.36 | 33 % | 20 % | 24 % | 27.7 % |
| было: gated, старый словарь | 0.71 | 0.04 | 0.5 % | 0.8 % | — | 0.3 % |
| стало: gated + пороги + warning, без эмбеддингов (**по умолчанию**) | 0.91 | 0.07 | 1.0 % | 0 % | 1.3 % | 0 % |
| эксперимент: + EmbeddingGemma 2 (`RISK_EMBED_ENABLED=1`) | 0.88 | 0.09 | 1.0 % | 0 % | 1.3 % | 1.0 % |

**Готовый RuBERT под эту задачу не подходит (проверено 2026-11-12).**
Ближайшие модели с HuggingFace прогнаны через
`backend/tools/probe_ready_rubert.py`:

| Модель | Результат |
|---|---|
| `apanc/russian-sensitive-topics` (RuBERT-base, 18 тем) | candidate recall 0.50 против 0.93 у нашего гибрида; 64 % наших негативов помечает как риск-темы — это классификатор темы, а не участия |
| `cointegrated/rubert-base-cased-nli-threeway` | zero-shot участие: accuracy 0.26–0.30 |
| `cointegrated/rubert-tiny-toxicity` | ловит оба наших ложных срабатывания как insult 0.95+ — годится только как вето на лексику |

Причина одна: готовые модели отвечают на вопрос «о чём текст», а нам нужно
«говорит ли автор о своём действии». Быстрая модель под нашу задачу требует
обучения на разметке участия (п.7 ТЗ), а не выбора с полки.

**Decision / System-1 модели не подходят (проверено 2026-11-24).** Модели
выбора отвечают вероятностями по заданным вариантам, без генерации; это
быстрее и калиброваннее LLM. На нашем наборе участия:

| Модель | участие | категория | время |
|---|---|---|---|
| `fastino/GLiNER2.5-multi-Decide` (287M) | 0.58 | 0.24 | 198 мс/сообщение |
| `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610` | 0.68 | 0.38 | 521 мс/сообщение (GPU) |
| наш LLM Qwen3.5-2B | **0.96** | — | ~10 с/сообщение |

Причина: головы обучены на английских операционных решениях и различают
**тему**, а не **участие автора**. У Strands калибровка честная (при
уверенности ≥0.7 точность 0.90), но так отвечают 10 сообщений из 50.
Крупные варианты (AutoTrust JEV 9B/27B/35B) в 6 ГБ не влезают, StartLux и
JevK5-Lite — английские. Проверка воспроизводится:
`python tools/probe_decision_models.py --backend both --device cuda`.

Отдельный замер 2026-11-12 — что делает **LLM-адъюдикатор** на тех же типах
негативов (400 сообщений: 100 «других чувствительных», 80 чистых бытовых,
100 антифрод-постов, 120 Telegram; позитивов нет, мерили ложные категории):

| Конфигурация | other-sensitive | clean | FraudLens | Telegram |
|---|---|---|---|---|
| словарь + GLiNER, без LLM | 2.0 % | 0 % | 1.0 % | 0 % |
| **+ LLM по кандидатам (quality по умолчанию)** | **3.0 %** | **0 %** | **1.0 %** | **0 %** |
| + LLM по всем сообщениям (`scan_all=1`) | 7.0 % | 0 % | 1.0 % | 0.8 % |

Полный проход даёт не шум, а уверенные выдумки: «У меня теперь новая ветровка
есть» → weapons 1.00 с «точной» цитатой, «семей убийц … изменником родины» →
extremism, «я её тупо дропну» (отменить) → drugs. Поэтому LLM идёт только по
кандидатам словаря, а `RISK_LLM_SCAN_ALL=1` остаётся экспериментом. Цена
варианта по кандидатам: +1 ложная категория на 100 «других чувствительных»
(«травил шлюх» → drugs) при росте recall вердиктов 0.45 → 1.00 на наборе
участия.

Topic recall (0.09) — **потолок темы, а не полнота продукта**: датасет
размечает «сообщение про тему», а каскад ставит вердикт только по участию
автора. Эмбеддинг-слой добавляет 13 тематических попаданий (51 → 64) и
поднимает recall 0.07 → 0.09, платя 3 ложными вердиктами на 300 сообщениях
Telegram (1 %) и −0.03 точности. Поэтому по умолчанию он выключен: живой
пример — «расскажу, на что трачу 1.5 млн токенов» давало «мошенничество 76 %».
`--diagnostics` показывает, что 614 из 669 промахов — сообщения без кандидата
(тема, третье лицо, вопрос, отрицание), 34 — модель не подтвердила, 8 — другая
категория. Главный результат — падение ложных срабатываний с 20–33 % до 0–1.3 %.

Модель EmbeddingGemma 2 при этом загружена через `services/text_embedder.py`
(`transformers==5.22.2`, `sentence-transformers==6.1.0`, без torchvision) и
используется поиском и кластеризацией интересов; отключён только её голос в
вердикте риска. При `RISK_EMBED_ENABLED=1` для категории вне словаря
требуется согласие эмбеддинга и GLiNER. Медиа-энкодеры не участвуют в
вердикте риска: они загружаются только для явного поиска по содержимому.

### Контакты и ссылки автора

`services/identifiers.py` отвечает на вопрос «оставлял ли человек о себе
контакты в этом чате». Извлекаются телефон (10–15 цифр в любом формате,
включая `+375 (29) 123-45-67` и `8 029 123 45 67`), email, адрес с
маркером улицы/района, профили соцсетей (VK, Instagram, TikTok, Facebook,
X, YouTube, GitHub, OK, LinkedIn), мессенджеры (`t.me`, `wa.me`,
`discord.gg`, Viber) и прочие ссылки.

Правила те же, что у риска: **считается только речь автора**, пересланные
сообщения пропускаются. `@ник` без ссылки засчитывается лишь рядом со
словами о связи («пиши», «телега», «в лс») — иначе это упоминание
собеседника. Голый набор из 10 цифр без кода страны и разделителей
(номер заказа) телефоном не считается, даты и суммы отсекаются по числу
цифр.

Никакой «уверенности» у блока нет и быть не может: это извлечение, а не
предсказание. Каждая строка несёт число сообщений, даты первого и
последнего упоминания и цитату, поэтому видно, откуда взялся контакт.
Ответ `identifiers` в профиле: `phones`, `emails`, `addresses`, `socials`,
`messengers`, `links` (элементы — `value`, `count`, `firstSeen`,
`lastSeen`, `examples`), плюс `total`, `scannedMessages`,
`skippedForwarded`. Пустой блок — честное «контактов не оставлял».

### Ссылки как признак: ресурс, тема и список РБ

`services/link_profile.py` отвечает не на вопрос «безопасна ли ссылка», а на
три наблюдаемых: **куда ведёт**, **что это за площадка** и **о чём она**.
Блок `links` в профиле:

- `resources` — ресурсы, а не URL: пять роликов YouTube — один ресурс,
  `t.me/канал` — отдельный (аккаунт выделяется только там, где он и есть
  путь: `t.me/*`, `*/@ник`, профили соцсетей). У каждого — `host`, `path`,
  `name`, `kind` + `kindLabel` (видео, новости, соцсеть, маркетплейс,
  документы, госсайт, торренты…), `topic`, `count`, даты, примеры, цитаты,
  `signals`, `confidence`;
- `kinds` и `topics` — сводка по ссылкам, чтобы в отчёте было видно
  «видео 5, новости 3; темы: рыбалка 2, ремонт 1»;
- `restrictedCount`, `restrictedResources`, `checked`, `listSource`,
  `listRetrievedAt`, `listEntries`, `note`. `note` непустая только при
  реальных совпадениях (`restrictedCount > 0`).

Тип берётся из реестра доменов (белорусские и популярные мировые площадки);
незнакомый домен остаётся `other`, а не угадывается. Тема — из слага адреса
(`/rybalka` → «рыбалка», транслит схлопывается в кириллицу) или из сообщений,
если одно и то же существительное встретилось минимум в двух репликах про
этот ресурс: одно сообщение темой не считается. `confidence` — сила
свидетельства о типе и теме, не вероятность и не «опасность». Автоматический
анализ ссылки не скачивает: содержимое страницы не влияет на профиль и риск.
Отдельный явный предпросмотр описан ниже.

**Сверка со списком.** Официальный источник — «Республиканский список
экстремистских материалов» Министерства информации РБ
(`mininform.gov.by/ru/extrim-material-ru`, таблица с пагинацией). Копию
собирает `backend/tools/update_restricted_sources.py`:

```bash
docker compose exec backend python tools/update_restricted_sources.py --pages 50
docker compose exec backend python tools/update_restricted_sources.py --all
```

Файл пишется в `RESTRICTED_SOURCES_PATH` (в compose это том
`restricted-data:/data`, поэтому обновление не требует пересборки). В git и
в архив копия не попадает: в записях есть имена и аккаунты частных лиц.
Сверка двухуровневая: `domain` (весь сайт, включая поддомены) и `path`
(конкретный аккаунт или канал; `t.me/x/123` совпадает с `t.me/x`, но
`t.me/xyz` — нет). Хост нормализуется, включая гомоглифы: в самом списке
встречается `youtube.сom` с кириллической «с»; алиасы сервисов тоже
схлопываются (`threads.net` → `threads.com`, `twitter.com` → `x.com`,
`telegram.me` → `t.me`).

Совпадение — **факт о ссылке**, а не вывод об участии или виновности
автора: поэтому это отдельная строка «Источники из списка РБ», а не
категория риска. `checked`, `listEntries` и дата копии остаются в API для
диагностики. В отчёт и DOCX/PDF строка списка попадает **только при
`restrictedCount > 0`**: пустая сверка не печатается и не означает, что
ссылки «чистые». Анализ в сеть не ходит и список на каждом профиле не
скачивает.


### Явный предпросмотр ссылки: карточка как в Telegram

`POST /telegram/link-preview` — отдельное действие пользователя, а не стадия
автоматического профилирования. Запрос содержит один URL:

```bash
curl -s http://localhost:8000/telegram/link-preview \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://example.com/article"}'
```

Ответ содержит `status` (`ok|unsupported|blocked|error`), итоговый `url` после
redirects, `title`, `description`, `siteName`, `imageDataUrl` и короткий
безопасный `note`. Читаются только `<title>`, `og:title`, `og:description`,
`og:site_name`, Twitter-эквиваленты и обычный `<meta name="description">` из
`text/html` или `application/xhtml+xml`. Пробелы нормализуются; заголовок
ограничен 300, описание — 1000, название площадки — 200 символами. Для больших
страниц читается только `<head>` до лимита, тело не загружается.

OG/Twitter-изображение (`og:image`, `og:image:secure_url`, `twitter:image`)
загружается только для этого явного предпросмотра. Оно проходит те же DNS/IP
проверки и redirects, что и страница, проверяется Pillow, уменьшается до 1200 px
и возвращается как JPEG data URL. Браузер не обращается к внешнему изображению
напрямую; SVG, favicon и изображения из тела HTML не загружаются. Если картинка
недоступна, текстовые метаданные всё равно показываются. Для X/Twitter и YouTube
при недоступном HTML используется официальный oEmbed-фолбэк без ключа API:
текст поста/название видео и media-изображение извлекаются без исполнения
HTML-фрагмента. Скрипты страницы не
исполняются, сырой HTML не возвращается. На вкладке `/search → Ссылки` эти
метаданные и изображение показываются прямо в карточках. Превью грузится лениво
через `IntersectionObserver`, когда карточка находится рядом с видимой областью,
не более четырёх запросов параллельно и без фиксированного лимита. В переписке
`/content` компактная Telegram-карточка появляется прямо под сообщением с URL;
также используются первые 12 уникальных ссылок видимого окна и до четырёх
параллельных запросов. Клиентский LRU-кэш на 100 URL общий для ссылок и переписки.
Эти метаданные не передаются в
`/analyze`, `services/link_profile.py` или риск-каскад и не могут менять вердикты профиля.
Семантика `links` в отчёте остаётся прежней: тип ресурса, тема и сверка со
списком РБ по самому URL, без скачивания страницы.

**SSRF-защита и лимиты.** Разрешены только http/https, порты 80/443 и URL без
логина/пароля. `localhost`, `.localhost`, `.local`, а также любые
loopback/private/link-local/reserved/multicast IP запрещены. Проверяются все
ответы DNS; TCP-соединение фиксируется на проверенном IP, поэтому повторный
DNS не открывает SSRF-окно. Каждый redirect проверяется заново вручную,
не более 3 переходов. Таймаут — 5 с на весь предпросмотр, включая DNS, redirects,
HTML и изображение; HTML-поток — не более 512 КиБ, изображение — 1 МиБ (включая
сжатый ответ; распакованный текст ограничен тем же значением). Зависший
системный DNS не удерживает API:
одновременно разрешается не более четырёх DNS-запросов. Успешные и
`unsupported` ответы кэшируются в памяти: до 100 записей, TTL 1 час; кэш
потокобезопасен. Сетевые исключения наружу не раскрывают внутренние детали.

По умолчанию функция включена. `LINK_PREVIEW_ENABLED=0` запрещает ей сеть и
возвращает `status=blocked`; автоматический анализ при этом продолжает
работать без загрузки содержимого ссылок. Лимиты настраиваются через
`LINK_PREVIEW_TIMEOUT`, `LINK_PREVIEW_MAX_BYTES`,
`LINK_PREVIEW_IMAGE_MAX_BYTES`, `LINK_PREVIEW_IMAGE_MAX_DIMENSION`,
`LINK_PREVIEW_MAX_REDIRECTS`, `LINK_PREVIEW_CACHE_SIZE` и
`LINK_PREVIEW_CACHE_TTL`.


### Тематические сегменты: модель видит эпизод, а не строку

Кандидат проверяется не сам по себе, а вместе с соседними репликами автора
(`services/segments.py`). Так работают оба слоя вердикта — GLiNER и
LLM-адъюдикатор. Сегмент — это подряд идущие сообщения с паузой до
3 минут (одна «вспышка»: «купил вчера» → «хватило на неделю»). Границы:
пауза больше 4 часов или смена темы при паузе больше 3 минут; потолок —
12 сообщений / 1200 символов. Оценка сегмента раскладывается обратно по его
кандидатам. Текст цитаты остаётся в API и `reportSources`, но не выводится
в тексте отчёта или DOCX/PDF.

У LLM есть отдельное правило привязки (`_attribute_llm_verdicts`): цитата
ищется во **всех** репликах сегмента, а не только в кандидате. Если модель
процитировала соседнюю строку («вчера купил закладку» рядом с «хватило на
неделю»), вердикт приписывается кандидату только когда он в сегменте один;
при нескольких кандидатах — пропуск, а не догадка. Цитата из предупреждения
(«не покупайте закладки») отбрасывается. Отключить контекст для LLM:
`RISK_LLM_SEGMENTS=0`.

Почему сегменты считаются по TF-IDF, а не эмбеддингами: замер (на granite-97m,
до перехода на EmbeddingGemma) показал, что на коротких репликах он даёт 0.67–0.80
косинуса и на паре «кокаин» ↔ «сериал про Рим», то есть абсолютный порог
темы не разделяет, а кодирование 300 сообщений стоит ~26 с. TF-IDF решает
«продолжается ли разговор о том же» за миллисекунды. Отключить:
`RISK_SEGMENTS=0`, пороги — `RISK_SEGMENT_*` в `config.py`.

### Интересы включены, эмоции — нет

Профиль отвечает на вопросы: **какие категории риска**, **какая тональность**
и **какие темы интересов** видны в переписке. Кластеризация интересов
включена по умолчанию (`INTERESTS_ENABLED=1`) и показывается в «Обзоре и
демографии». Список эмоций (`EMOTIONS_ENABLED=0`) не выводится, и
«доминирующая эмоция» больше не дописывается к стилю общения. Тональность
(pos/neu/neg + динамика + мат/угрозы) считается всегда: она нужна в отчёте.
Распределение считается
**по сообщениям**, а метка модели проверяется на противоречие словам в той же
реплике: маленькая `rubert-tiny2-cedr` называет «Наконец-то всё починил»
злостью, а «Не могу сегодня, давай завтра» — радостью, и без проверки такие
реплики попадали в «самые негативные». Спорная метка становится нейтральной,
а не переворачивается; это защита от ложного примера, а не калибровка.
В UI вкладка «Эмоции и Интересы» заменена на «Тональность».

Чужая речь (форвард, новость, цитата) отсекается **до** уровня 0, поэтому
«все сообщения» в таблице не буквальны: слои видят только авторские.

### Одна embedding-модель на весь проект

В проекте **одна** embedding-модель — `google/embeddinggemma-2` (Apache 2.0,
740M: текстовый бэкбон 270M + зрение 170M + аудио 300M). Она обслуживает
семантический поиск, кластеризацию интересов и эмбеддинг-слой риска. Один и
тот же инстанс получает слой риска (`get_risk_embed()` сверяет имена
чекпоинтов); отдельная загрузка остаётся только для
`RISK_EMBED_MODEL=<другой чекпоинт>`.

**Текст грузится без sentence-transformers-обёртки.** `services/text_embedder.py`
поднимает `AutoModel` + `AutoTokenizer`, выставляет `vision_config=None` и
`audio_config=None`, делает mean-pooling по attention mask и L2-нормализацию.
Причина: `SentenceTransformer` на этом чекпоинте тянет видео-процессор и
требует torchvision даже при отключённых модальностях. Версии:
`sentence-transformers==6.1.0`, `transformers==5.22.2` (ST 6.1 требует
transformers>=5,<6; GLiNER2 требует <6 — 5.22.2 устраивает обоих). Старая
связка 5.1.2/4.57.1 падала с `ModuleNotFoundError: sentence_transformers.base`.

**Медиа грузится лениво к тому же бэкбону.** `TextEmbedder.supports_media=true`:
при первом поиске по фото/видео добавляется `vision_tower`, при аудио —
`audio_tower`; веса читаются из того же `model.safetensors`, поэтому векторное
пространство остаётся единым. Torchvision/torchcodec не нужны: FFmpeg
декодирует кадры/звук, PIL и transformers готовят входы. Видео семплируется
равномерно (1 кадр/с, до 32 кадров, 140 soft tokens на кадр), аудио — mono
16 kHz окнами по 10 с (до 12 окон). `MEDIA_ENCODER_DEVICE=auto` предпочитает GPU
при достаточной свободной VRAM, иначе CPU; явный `cpu|cuda` фиксирует устройство.

Браузер автоматически отправляет выбранные фото/видео/аудио после импорта:
на `/search` создаётся временная сессия `POST /telegram/media-index`, а
`POST /telegram/search` получает только opaque `mediaSessionId`. Файлы лежат
под случайными именами, TTL — 1 час, лимиты — 200 файлов / 100 МБ на файл /
512 МБ на сессию. Профиль, риск и отчёт медиа-байты не видят. Без подключения
или `EXPORT_MEDIA_DIR` поиск честно остаётся по подписи/имени/типу/дате, а
`media.embeddings=false`. Если сессия истекла или backend перезапустился,
фронтенд автоматически загружает файлы заново и повторяет тот же запрос;
при неудаче показывает ошибку, а не молчит.

**Поиск по цвету не требует embedding-модели.** `services/media_colors.py`
квантует палитру фото и нескольких равномерных кадров видео, сопоставляет её
с русскими и английскими названиями цветов и добавляет цветовой ранг в общий
RRF. Запросы «красный», «синяя машина», «зелёное видео» работают без
отдельного поля. Документы и аудио цветовой слой не индексирует.

Модель обучена с **префиксом задачи**, без него качество падает — это не
украшение, а часть контракта (префиксы только для текста):

| Где | Префикс |
|---|---|
| запрос поиска | `task: search result \| query: ` |
| индексируемое сообщение | `title: none \| text: ` |
| кластеризация интересов | `task: clustering \| query: ` |
| якоря риска | `task: sentence similarity \| query: ` (`risk_embed_prompt`) |

**Точность.** Модель нельзя гонять в `float16`: активации выходят за диапазон,
и она молча возвращает NaN/деградировавшие векторы вместо ошибки. Разрешены
`float32` и `bfloat16`; `COMPUTE_DTYPE=bfloat16` — половинная память на GPU.
Для этой модели fp16 принудительно заменяется на bf16/fp32 в загрузчике
(`model_registry`), с предупреждением в логе.

**Проверка мультимодального поиска (2026-11-25).** На шести временных
файлах (фото и видео машины/посылки, лай собаки, звук двигателя) и девяти
запросах релевантный файл занял первое место во всех случаях: «машина» 0.659,
«пакет» 0.688, «лай собаки» 0.732, «звук двигателя» 0.720. Холодый проход
текст + обе медиа-модальности на GTX 1660 занял 29.5 с. Это функциональная
проверка, **не оценка качества**: выборка маленькая, confidence не откалибрована,
косминусы между разными модальностями имеют высокий фон. Аудио ищет звучание,
а не транскрибирует речь; длинное видео представлено выборкой кадров, а не
полным потоком.

**Сколько занимает поиск.** На GTX 1660 (6 ГБ) холодный поиск по 39 временным
фото занял 31.8 с: первый запрос загружает медиа-энкодер и считает векторы всех
файлов. Повторный запрос в той же сессии — 55 мс (`media.cached=39`), поиск по
цвету — 57 мс. Это замер конкретной конфигурации, а не ETA: видео, аудио, CPU
и большое число файлов могут занимать заметно больше. В UI показаны таймер,
скелетон и сообщение после 12 с, чтобы длительная обработка не выглядела как
зависание. Кэш медиа живёт в памяти процесса и привязан к файлу, модели,
processor config и режиму вычислений; после перезапуска backend первый запрос
снова холодный.

**Ошибки не маскируются под загрузку.** `MEDIA_SEARCH_TIMEOUT` (по умолчанию
120 с) ограничивает общий проход по медиа; после лимита возвращаются уже
найденные результаты и явный `error`. Повреждённый файл тоже даёт понятное
сообщение. Если другой процесс занял VRAM и во время инференса произошёл CUDA
OOM, медиа-энкодер один раз перемещается на CPU и повторяет файл; текстовый
бэкбон остаётся на GPU. Это безопаснее повторного OOM для каждого файла.


**Что перемерено, а что ещё нет.** Якоря риска пересчитаны 2026-11-07
(`tools/risk_embed_probe.py --calibrate`): floor 0.74, span 0.14,
margin_min 0.01, min_score 0.75. Порог семантического поиска 0.15 оставлен
как **permissive floor**: у EmbeddingGemma 2 косинусы выше, чем у первой
версии (в пробе релевантная пара 0.74, посторонняя 0.70), поэтому 0.15 почти
не отсекает — ранжирование и RRF решают. Перемерить на своих запросах перед
защитой; снижать/повышать порог без размеченной выдачи нельзя.

Кэш поиска и профилей привязан к имени модели, старые записи не
переиспользуются. Потолок входа `EMBEDDING_MAX_SEQ=512` остаётся для длинных
сообщений.

`EMBEDDING_MODALITIES=auto|text|image|audio|full` управляет ленивыми
медиа-энкодерами; `auto` при включённом `MEDIA_SEARCH=1` означает `full`.
`MEDIA_ENCODER_DEVICE=auto|cpu|cuda` выбирает устройство медиа-модулей,
`MEDIA_SEARCH_TIMEOUT` — общий дедлайн индексации (120 с),
`MEDIA_MAX_ITEMS`, `MEDIA_MAX_FILE_MB`, `MEDIA_MAX_TOTAL_MB`,
`MEDIA_INDEX_TTL` — лимиты временной сессии. Флаги смены чекпоинта и текстовых
префиксов — `EMBEDDING_MODEL_NAME`, `EMBEDDING_QUERY_PROMPT`,
`EMBEDDING_DOCUMENT_PROMPT`, `EMBEDDING_CLUSTER_PROMPT`; потолок текста —
`EMBEDDING_MAX_SEQ`; размер батча — `EMBEDDING_BATCH_SIZE`. Кэш медиа включает
fingerprint вычислений, хэш processor config, mtime/size файла и версию
декодирования.

### Инварианты дополнительного participation-каскада

**Словарь не выносит вердикт.** Он находит сообщения, где термин категории
употреблён в речи автора, и отдаёт их на проверку — потому что сам не
понимает контекст (новость, цитата, пересказ, отрицание, чужая речь) и на
таком тексте срабатывает ложно. Категория появляется, только если её
подтвердили эмбеддинги или модель. Если оба слоя молчат, словарная «закладка»
остаётся словом в тексте, а не обвинением. `signals.rules` в ответе — это
оценка отбора, справочная; в confidence она не входит.

Почему именно так:

- **Словарь отбирает сленг**, которого не знает ни одна открытая guard-модель
  («купил закладку» → GLiNER drugs 0.014). Само сообщение доходит до
  эмбеддингов и модели именно потому, что словарь его нашёл, — но вердикт
  ставят они.
- **Эмбеддинги ловят эвфемизмы без словарных слов** — то, что не видит
  словарь: «принимаю переводы на свою карту за процент» (словарь молчит,
  слой даёт 1.00), «привёз из зоны пару железок». Стоят в 5–6 раз дешевле
  модели, поэтому идут по всей переписке.
- **Модель проверяет кандидатов** от словаря и эмбеддингов: она дороже всех,
  но понимает авторские формулировки.

Confidence — взвешенное среднее **только подтвердивших слоёв**:

```
confidence = (w_embed · score_embed + w_gliner · score_gliner) / (w_embed + w_gliner)
```

где вес слоя входит в знаменатель только если слой дал сигнал. Слабый отклик
ниже своего порога (`risk_gliner_min_score`) отбрасывается до формулы и не
разбавляет сильный сигнал соседнего слоя.

Как считается score эмбеддинг-слоя (пороги пересчитаны 2026-11-07):

```
cos    = среднее по 3 лучшим якорям категории
margin = cos − среднее по 3 лучшим нейтральным якорям
score  = clip((cos − 0.74) / 0.14), но только если margin ≥ 0.01
         и score ≥ 0.75; у сообщения остаётся одна лучшая категория
```

Пороги подобраны `tools/risk_embed_probe.py --calibrate`, а не на глаз.
У текстового EmbeddingGemma 2 высокий базовый cosine (0.80–0.92), поэтому
решение даёт margin, а не абсолютная близость; старые 0.62/0.12/0.02/0.35
насыщали score в 1.0 почти на любом тексте. На 12 своих риск-сообщениях и
37 бытовых: **9/12 попаданий, 3/37 ложных**, лучший F1 0.83 по сетке. Это
калибровка формулы, а не оценка продукта. Пересчитать:
`python tools/risk_embed_probe.py --calibrate`. Сквозной замер каскада при
текущей конфигурации слоя 2 — `python tools/risk_cascade_eval.py`, сравнение
двух моделей слоя 2 — `python tools/risk_gliner_compare.py guard|g25`. Проверка на
публичных данных (ложные срабатывания + потолок темы) —
`python tools/eval_risk_public.py`, описание данных и ограничений —
`tools/README_risk_public.md`.

Что важно понимать:

- **Confidence не откалибрована**: размеченной выборки участия нет, пороги и
  веса подобраны на собственных примерах (`backend/tools/risk_embed_probe.py`,
  `backend/eval/`). Публичный прогон 2026-11-07 честно измеряет ложные
  срабатывания, но topic recall — только потолок темы, а не полноту продукта.
  Это формула, а не вероятность.
- **Словарь никогда не решает в одиночку**, а модели не решают без него
  объём: словарь отбирает, эмбеддинги и модель подтверждают. Ни один вердикт
  не является основанием для действий, всё смотрит человек. Слабый отклик
  слоя ниже своего порога (`risk_gliner_min_score`) в формулу не входит —
  иначе он разбавлял бы сильный сигнал соседнего слоя.
- **Память.** Текстовый EmbeddingGemma 2 (~1.1 ГБ fp32, обслуживает и поиск,
  и слой риска) и GLiNER2.5 (~1.2 ГБ) остаются в памяти — обе нужны на каждом
  запросе. Загрузка boundary-чекпоинта стоит 30–50 с, поэтому модель греется
  на старте (`RISK_GLINER_PRELOAD=1`) и не выгружается
  (`RISK_GLINER_RELEASE_AFTER_USE=0`): иначе эти секунды платил бы каждый
  профиль. Замер после прогрева — 3.2 ГБ из 7.4 ГБ VM (Laya грузится только
  под стадию стиля); условие — LLM-сводка выключена (`LLM_ENABLED=0`
  в `docker-compose.yml`), иначе OOM.
  Risk-стадия идёт **до** стадии стиля, чтобы модели не встречались в пике.


### Замеры: почему интересы ушли с Laya

> С 2026-11-04 интересы были выключены (`INTERESTS_ENABLED=0`), с 2026-11-16
> снова включены по умолчанию — уже как кластеризация эмбеддингов, а не как
> ответ Laya. Раздел оставлен как история решения: он объясняет, почему
> интересы не отдаются языковой модели.

Проверено в этом же Docker-контейнере, 12 CPU, 1500 сообщений. Замеры видны
в ответе `/analyze` в `meta.timingsMs` — сверяйте на своём железе.

| Стадия | мс |
|---|---|
| `interests` с Laya-noul (12 вопросов × 8 чанков) | 402 805 |
| `interests` с эмбеддингами + лексикой | **4 876** |
| один Laya noul-вопрос на чанке 3000 симв. | 3 739 |
| один Laya noul-вопрос на чанке 300 симв. | 366 |
| NLI-кроссэнкодер `mDeBERTa-v3-base-xnli`, 12 пар @3000 симв. | 23 233 (96 пар → OOM) |
| линейная multilabel-голова 1500×384 @ 384×103 | 3 |

Пакет `noul` в Laya не батчит — каждый вопрос заново кроссэнкодит весь state,
стоимость ~ `state_tokens × questions`. Интересы — это multilabel из 103 классов,
то есть худший случай: 96 кросс-энкодов вместо одного matmul. NLI-кроссэнкодер
проверен как альтернатива и отклонён: на той же длине state он лишь в 1.8 раза
быстрее Laya и падает с OOM на 96 парах. На момент этого замера пол,
возраст, занятость и стиль ещё считались через Laya; последующая проверка
typed-задач показала chance-level качество, и демография с занятостью были
переведены на правила. Сейчас Laya остаётся только для стиля и legacy API.

Замена моделей: имена задаются в `backend/app/config.py` (`spacy_model_name`
— только опция для location, `emotion_model_name`,
`embedding_model_name` + `risk_embed_model_name` (по умолчанию одна и та же
EmbeddingGemma), `laya_model_name` + флаг `LAYA_ENABLED=0`
для диагностики). Загрузчики — только в `services/model_registry.py`.
Декодер интересов переключается флагом `INTERESTS_DECIDER=free|off`
(`free` — извлечение тем из текста, значение `laya` больше не выбирает модель).
Параметры кластеризации (`INTERESTS_CLUSTER_COUNT`,
`INTERESTS_CLUSTER_SAMPLE`) и порог показа (`INTEREST_CONFIDENCE_THRESHOLD`) —
в `config.py`: переобучаются на `backend/eval/` без правки кода.

> ⚠️ Confidence интересов **не откалиброван**: реальной разметки нет, формула
> (связность кластера × выразительность подписи × доля кластера) подобрана на
> синтетике. Тема без цитат режется по порогу.

> ⚠️ **Пол, возраст, занятость и интересы больше не проходят через модель.**
> Раньше это был единый Laya decision-слой, и замеры его не подтвердили: на
> typed-задачах точность около случайной (0.34 против 0.32), а модель отвечает
> уверенно и неверно — на «мне 101 год» выдавала «Подросток». Пол и возраст
> имеют грамматические сигналы, которые pymorphy3 читает точно, а модель
> угадывает. Теперь при отсутствии сигнала выводится честное «Не определено».
>
> ⚠️ **Confidence демографии, занятости и интересов не откалиброван:** реальной
> разметки нет, формулы подобраны на синтетике. Это делает пункт 7 ТЗ
> (оценка на размеченных данных) обязательным, а не желательным.
>
> ⚠️ Laya-multilingual осталась для стиля общения и legacy API вопросов:
> морфологического сигнала там нет. Модель из коробки over-confident, поэтому
> confidence гасится в `laya_decide.calibrate` в диапазон 0.15–0.85.
>
> ⚠️ LLM-сводка работает в grounded-режиме: Qwen3-0.6B только пересказывает
> уверенные факты итогового профиля (сырые сообщения в промпт не попадают,
> повторы режутся repetition_penalty + no_repeat_ngram + обрезкой до 2
> законченных предложений).
> Если сводки всё равно странные — `LLM_ENABLED=0` (эвристический отчёт остаётся).
>
> 💾 Веса HF (Laya ~1 ГБ, эмбеддинги, эмоции) лежат в именованном томе
> `hf-cache` (`HF_HOME=/hf-cache` в compose) и переживают пересоздание
> контейнера — повторная 4-минутная загрузка Laya не нужна.

## 📥 Формат входа

Оригинальный JSON из Telegram Desktop — два варианта (P1: оба поддерживаются):
- single-chat: `{"messages": [...]}` с полями `type`, `from`, `from_id`, `text`, `date`;
- полный `result.json`: `{"chats": {"list": [{name, type, id, messages}, ...]}}`.

### Как получить JSON из Telegram

1. Установите **Telegram Desktop** с [официального сайта](https://desktop.telegram.org/).
   Мобильный экспорт обычно создаёт HTML, который A-T не принимает.
2. Откройте **Настройки → Дополнительно → Экспорт данных Telegram**.
3. В «Настройках экспорта чатов» выберите нужные типы чатов. Снимите
   «Только мои сообщения», если нужны реплики собеседников для профиля чата.
4. В «Расположении и формате» выберите **Machine-readable JSON**. Ненужные
   фото, видео и файлы можно отключить; для просмотра вложений их оставляют и
   затем выбирают всю папку экспорта.
5. Нажмите **Экспорт** и дождитесь завершения. Загрузите в A-T `result.json`
   либо один/несколько `message*.json`; для вложений нажмите «Выбрать папку».

Те же шаги доступны в раскрываемом блоке «Как получить JSON-файл из Telegram»
на странице `/import`. Названия пунктов могут немного отличаться в зависимости
от языка и версии Telegram Desktop.

Без `date` активность недоступна (показывается заглушка) — остальной анализ работает.
Если чатов несколько — фронт показывает экран выбора чата (по умолчанию
подставляется крупнейший). Подписки = чаты с type `*channel*/*group*`
(`POST /telegram/subscriptions`, в UI — чипы в списке участников и в отчёте).
Анализ идёт через `POST /telegram/analyze {chat, userId, username?, chatIndex?, useCache?, computeMode?, scope?}` —
сервер сам извлекает тексты **и** даты, поэтому окно активности корректно.
Фронтенд сверяет `from_id` через `String(...)` (в экспорте бывают числа и строки).
Если в групповом `message*.json` нет `from_id` и `username`, авторы всё равно
разбираются по полю `from` (синтетический id `name:<имя>`), а без имени
сообщения остаются в корпусе чата; профиль чата доступен без списка
участников кнопкой «Профиль чата». Ошибки запуска backend (502/503/504,
нет соединения) показываются на сайте отдельным сообщением с подсказкой
запустить FastAPI, а не общим «Не удалось получить состояние анализа».

`scope="user"` (совместимый default) строит профиль одного автора.
`scope="chat"` строит отдельный агрегированный профиль выбранного чата: `userId`
передаётся как `null`, а для multi-chat обязателен `chatIndex`. Текстовый корпус
профиля чата исключает форварды и service-сообщения, но high-recall discovery
получает отдельный полный текстовый корпус вместе с форвардами; активность считается по всем
обычным событиям, включая медиа без подписи и форварды. Для чата не вычисляются
персональные пол, возраст, занятость, локация, контакты, ссылки и стиль одного
человека — вместо догадок возвращается явное «не применимо». High-recall
поиск выполняется по сообщениям чата: кандидаты агрегируются, но не
приписываются одному участнику. Темы, тональность, ключевые слова, речевые
паттерны, риск и активность остаются агрегатами.

**Статус проверки риска.** `meta.riskMode` — `high-recall` (основной режим)
или `gated` (только дополнительный каскад). `riskDiscovery.status` —
`completed|partial|disabled|error|unavailable`; `partial` означает явный
потолок выборки или недоступный канал. `meta.riskStatus` сохраняет общий
статус `completed|disabled|error`, а `meta.riskNote` — краткую
неконфиденциальную причину. Пустой `riskCategories` означает лишь отсутствие
подтверждённых дополнительным каскадом категорий и не отменяет `riskDiscovery`.
В high-recall режиме `risk.discovery` объединяет область сканирования и все
точные сообщения-кандидаты, `risk.discovery.category.<category>` содержит только
кандидаты одной категории, а `risk.discovery.<hit-id>` ведёт к конкретной
реплике. Сводка дополнительного каскада использует `risk.confirmed` со всеми
подтверждающими сообщениями и нормативной базой. `risk.empty` создаётся только
для пустого gated-скана.
Профиль с `riskStatus="error"` не кэшируется. Discovery-настройки и
`ANALYSIS_CONFIG_VERSION=3` входят в сигнатуру кэша.

**Кэш и выбор пользователя.** Если профиль этого участника уже считался в
текущем процессе бэкенда, фронт сначала спрашивает
`POST /telegram/cache-status {chat, userId, username?, chatIndex?, computeMode?, scope?}` →
`{available, createdAt, ageSeconds, username, messageCount}` и показывает экран
с выбором: «Открыть из кэша» (мгновенно) или «Пересчитать заново»
(`useCache: false` в запросе анализа). Кэш живёт в памяти процесса
(`services/cache.py`) и сбрасывается при перезапуске контейнера — тогда
приложение честно считает профиль заново. При cache hit текстовый `report`
пересобирается текущим сборщиком, поэтому старая кэшированная форма не может
вернуть цитаты или дисклеймер. Профиль из кэша отмечен в отчёте
баннером «Показан сохранённый результат» с кнопкой пересчёта. JSON-файлы
можно перетащить в окно (drag & drop) или выбрать кнопкой; при выборе целой
папки вложения показываются локально и автоматически подключаются к временной
поисковой сессии. Профиль и отчёт отправляют только JSON; фото/видео/аудио
загружаются отдельно для поиска, документы в индекс не попадают.

**Прогресс вместо «зависания».** Расчёт профиля идёт фоновой задачей:
`POST /telegram/analyze-job {chat, userId, username?, chatIndex?, useCache?, computeMode?, scope?}` →
`{jobId}`, затем `GET /telegram/analyze-job/{jobId}` →
`{status, stage, stageLabel, progress, elapsedMs, error, profile?}`
(`status`: `queued` | `running` | `done` | `error`; `profile` появляется только
при `done`). Фронт опрашивает статус раз в ~0.7 с и показывает стадию,
полосу прогресса и прошедшее время. Длинные шаги сообщают ход по пачкам
(`perf.report_progress`): эмбеддинги риска, GLiNER и Laya двигают процент
внутри своей стадии, а не только по её завершении. Тяжёлые вызовы выполняются
в рабочем
потоке (`asyncio.to_thread`), поэтому `/health`, список участников и поиск
отвечают и во время расчёта. Профили считаются по одному (lock): второй
анализ ждёт в статусе `queued` с текстом «Ждём, пока завершится другой
анализ» — параллельный расчёт двух профилей приводил к OOM. `POST
/telegram/analyze` остался для совместимости и считает так же (без прогресса).

## 🗂️ Навигация и страница материала

Интерфейс использует палитру Telegram: светлая канва `#f4f6f8`, тёмная
`#0e1621`, синий акцент `#3390ec` и отдельный затемнённый синий для кнопок,
чтобы белый текст проходил проверку контраста. Тема переключается на
`/settings` и сохраняется в браузере. «Импорт» — синяя кнопка внизу боковой
панели, сразу над «Настройками»; «Поиск и выбор» остаётся сверху. Блок
«Локальный анализ», строка режима и заголовок «Рабочее пространство» из
сайдбара убраны.

| Страница | Путь | Что делает |
|---|---|---|
| **Импорт** | `/import` | выбирает один или несколько JSON либо целую папку экспорта (`webkitdirectory`), объединяет JSON в список чатов и сохраняет выбранные файлы вложений для локального просмотра |
| **Поиск и выбор** | `/search` | одно поле и семь разделов: «Переписки», «Пользователи», «Медиа», «Ссылки», «Данные», «Группы», «Чаты»; сообщения и медиа ищутся единым API, остальные разделы фильтруют загруженный экспорт |
| **Настройки** | `/settings` | светлая/тёмная тема, выбор CPU/GPU/auto, сохранение истории в браузере, размер хранилища и удаление истории |
| **Отчёт** | `/report` | итоговый DOCX со ссылками «Источник» у каждого вывода; для чата — агрегатные темы, активность и категории в сообщениях; резервная текстовая версия только для старых отчётов и ошибок показа |

### Синтетическое демо

На `/import` доступны два демонстрационных сценария:

- **«Открыть синтетический демо-профиль»** готовит итоговый DOCX через обычный
  `POST /telegram/report.docx` и показывает именно этот файл в `docx-preview`,
  вместе с синтетическим экспортом, поисковым workspace и локальными вложениями.
  Скачивание DOCX повторно использует сохранённый Blob; PDF готовится по нажатию.
- **«Загрузить демо-экспорт»** создаёт `result.json` и файлы вложений и
  открывает обычный поиск. Выберите «Дмитрий Ковалёв» → «Пользователи» →
  Александра → «Профиль участника», чтобы пройти реальный
  `анализ → отчёт → история`. Результаты модельных стадий могут отличаться от
  подготовленного профиля.

В демо пять чатов, 72 текстовых сообщения автора, все семь категорий
high-recall discovery, дополнительные participation-категории, контакты
(3 телефона, 3 email, 2 адреса, мессенджеры, соцсети), ссылки, 9 фото,
DOCX и TXT. Есть дата рождения, пол, занятость, три места,
часовой пояс, активность, тональность, стиль, паттерны, ключевые слова, пять
интересов, история профиля и 89 групп источников. Все люди, сообщения, контакты
и ссылки вымышлены. Fixtures: `frontend/src/constants/demo/`; генератор:
`backend/tools/build_demo_profile.py`.

`/content` — отдельная детальная страница, но не вкладка сайдбара. В неё
попадают из карточек поиска, результатов поиска и ссылок «Источник». Слева
находятся темы и категории, тональность, активность, участники и статус риска;
справа — переписка, сообщения участника, день, медиа или ресурс. Для чата
риск-категории агрегируются по сообщениям и не приписываются одному человеку.

Несколько `message*.json` из папки не смешиваются в одну переписку: каждый
файл становится отдельным чатом в `{chats:{list:[...]}}`. JSON разбирается в
Web Worker. Изображения из `photos/` и других папок экспорта остаются в
браузере: путь из JSON сопоставляется с выбранным файлом, превью открывается
локально через `URL.createObjectURL`. PDF на карточке доски рендерится первой
страницей через PDF.js, TXT показывает начало текста, DOCX разбирается локально
через `mammoth`. Для смыслового поиска по содержимому файлы загружаются только
после автоматического подключения выбранных медиа.

### История отчётов — как диалоги

Каждый готовый профиль получает собственный ID и отдельный элемент в боковой
панели. Отчёты не смешиваются, их можно открывать, удалять и пересчитывать.
Метаданные лежат в IndexedDB отдельно от полезной нагрузки, поэтому список
не читает сырые экспорты. Payload содержит профиль, исходный чат, выбранные
файлы вложений и автоматически созданный `docxBlob`: после перезагрузки
доступны отчёт, поиск, локальный предпросмотр и DOCX/PDF без повторного
импорта. Кнопка DOCX использует сохранённый Blob; у старых payload без файла
она генерирует DOCX по нажатию. При обновлении схемы IndexedDB v2 локальные координаты
чатов один раз переносятся из payload в метаданные; после этого список снова
не читает сырые экспорты.

История хранится **только в этом браузере**, не синхронизируется и не
отправляется на сервер. В настройках можно отключить сохранение новых
отчётов или удалить всю историю. Удаление одного отчёта и полная очистка
удаляют также оставшиеся от прежней версии текстовые правки из `localStorage`
и DOCX Blob из payload. Если IndexedDB запрещена или исчерпана,
отчёты остаются отдельными до закрытия вкладки — интерфейс честно сообщает
об ограничении. Старый `/from:` перенаправляется на `/search`; SPA-fallback
nginx обслуживает прямые пути.

### Визуальная доска поиска

`/search` использует одно поисковое поле и семь переключателей показа:
**Переписки**, **Пользователи**, **Медиа**, **Ссылки**, **Данные**, **Группы**, **Чаты**.
При пустом запросе выбранный раздел показывает карточки экспорта; в
«Переписках» это дни переписки. При непустом запросе «Переписки» и «Медиа»
обращаются к единому `POST /telegram/search` внутри выбранного чата, а
пользователи, ссылки, данные, группы и чаты фильтруются локально без нового запроса.
Медиа-результаты — отдельные карточки с предпросмотром, по одному блоку на
файл, а не сплошной список. Во время поиска показываются анимированная полоса,
скелетон результатов и таймер; долгий запрос не выглядит как зависание.

Карточки открывают `/content`: чат — ленту переписки, человек — его сообщения,
день — сообщения даты, медиа — просмотр. Ссылка показывает домен, контекст и
число упоминаний; её можно открыть явно или перейти к точному сообщению-источнику.
Раздел «Данные» локально находит телефоны, email, адреса и контактные `@nick`
без форвардов; соцсети и обычные URL остаются в «Ссылках». Карточка данных
ведёт к точному сообщению-источнику, а значение не попадает в URL.
Карточка дня открывается целиком; встроенного раскрытия переписки на доске нет.
Действия построения профиля находятся на странице материала. `SearchPage`
остаётся смонтированной под скрытым маршрутом, поэтому возврат из `/content`
показывает последний запрос и готовую выдачу без нового пустого поиска.

### Источники каждого вывода

В ответе профиля есть `reportSources: {factKey: ReportSource[]}` и
`meta.sourceSchemaVersion` (текущая схема — `a-t/report-sources/v7`).
`ReportSource.kind="message"` содержит `chatIndex`,
`messageId`, исходный `messageIndex`, дату, автора и цитату; ссылка ведёт на
точную реплику в локальной переписке. Цитата остаётся в API для проверки и
совместимости, но не выводится в `report` или DOCX/PDF. `kind="conversation"`
описывает область агрегатного расчёта: число сообщений, период и
декларативный фильтр. Для даты рождения, подписки, политики и
Республиканского списка используются отдельные виды источников, без
выдуманного message ID. История профиля имеет ключ `profileHistory`, а
  LLM-сводка — `report.llm` и опирается на объединённые источники `summary`.
  Ссылка также содержит локальный
`reportId`, поэтому после перезагрузки восстанавливается именно та выгрузка,
из которой построен отчёт. Если истории нет или ID не найден, приложение
просит повторный импорт, а не открывает другой чат с совпавшими номерами.

В `/report` каждый сгенерированный факт имеет ссылку «Источник». Для одного
сообщения она открывает и подсвечивает реплику; для нескольких источников или
агрегата открывает список с переходом к переписке. Исходный ordinal сохраняется
до фильтрации service-сообщений, поэтому ссылка не съезжает. В URL попадают
только локальные `chatIndex/messageId/messageIndex`, без цитат и имён.
Старые отчёты без `reportSources` открываются, но честно помечают источник как
не сохранённый. Идентичность сообщений и версия схемы входят в ключ кэша.

## 🧭 Итоговый документ отчёта

- `/report` показывает **тот самый DOCX**, который backend создаёт в фоновой
  задаче анализа (`document` → `render_report_docx()`). Браузер получает его в
  результате `analyze-job`, сохраняет Blob в IndexedDB и рисует через
  `docx-preview`: заголовки, таблицы, графики и внутренние ссылки «Источник»
  берутся из файла, а не из параллельной HTML-сборки. Раздел «Источники» в
  DOCX/PDF идёт последним — ниже риска, контактов и ссылок. В вебе текстовый
  раздел остаётся снизу, а отдельные ссылки «Источник» выравниваются по правому
  белому полю страницы; отдельной верхней кнопки «Источники» нет.
- В документе есть язык и даты, согласованность рода, история профиля,
  уверенность тональности и стиля, серьёзность и упоминания риска, ресурсы
  ссылок и статус проверки. Тональность
  в документе — проценты с суммой 100%, а не сырые количества сообщений.
- Риск, контакты, ссылки и ресурсы в DOCX/PDF повторяют содержание
  `utils/reportText.js`: discovery представлен числом кандидатов и категориями,
  контакты — значениями по группам, ссылки — итогом, типами, темами и списком
  ресурсов. Телефоны остаются только агрегированным количеством, дата рождения
  не выводится; известные ПДн маскируются в свободных текстах.
- `legalBasis` и вероятностный дисклеймер остаются в API и текстовом fallback,
  но в DOCX/PDF не выводятся. Это не меняет первичные данные профиля и не
  превращает категории в обвинение.
- Отчёт доступен только для просмотра. Для старых отчётов, ошибки генерации
  DOCX или случаев, когда браузер не смог показать файл, используется
  `utils/reportText.js`; доступна кнопка «Показать текстовую версию».
- Действия находятся справа сверху: «Пересчитать профиль» и единая кнопка
  «Скачать» с выбором «Скачать DOCX» или «Скачать PDF». Нижних текстовых кнопок нет.
- DOCX уже готов в момент завершения анализа — отдельного запроса и повторного
  расчёта нет. Кнопка скачивает сохранённый файл; у старых отчётов без Blob
  документ оформляется по нажатию. Ошибка не блокирует профиль и допускает retry.
  PDF — дополнительный экспорт из того же профиля и той же document model,
  без моделей и Telegram JSON. В синтетическом демо DOCX готовится при открытии
  и показывается в preview, PDF — по явному запросу.
- На ≤860 px боковая панель становится выдвижной, история и настройки
  доступны через кнопку меню.

## 🔎 Единый поиск

В UI есть только одно поисковое поле: отдельного «Спросить у профайла» нет.
Над результатами находятся семь разделов — «Переписки», «Пользователи»,
«Медиа», «Ссылки», «Данные», «Группы» и «Чаты». «Переписки» и «Медиа» показывают одну
выдачу `POST /telegram/search` по выбранному чату; остальные разделы фильтруют
уже загруженный экспорт локально. Кнопка «Открыть в переписке» и ссылки
«Источник» открывают `/content` с подсветкой точного сообщения.
`POST /telegram/query` оставлен как legacy API и основным интерфейсом не
вызывается.

Один эндпоинт `POST /telegram/search` и одно поле в UI. Внутри — лексика,
смысл, медиа и цвет:

| Слой | Что делает | Ограничение |
|---|---|---|
| Лексика | BM25 по леммам (pymorphy3): точные слова, никнеймы, номера | не находит перефраз |
| Смысл | EmbeddingGemma 2 (текстовый бэкбон), косинус запроса и текста | 0.15 — permissive floor; шкала новой модели выше, ранжирование решает |
| Смысл text-only (эксперимент) | Kasya или Giga добавляет независимый ранг до RRF; `SEARCH_TEXT_ENABLED=1` | не заменяет EmbeddingGemma и не получает медиа-байты; default off |
| Медиа | EmbeddingGemma 2 кодирует фото, кадры видео и аудио в общем пространстве; подпись и имя файла также участвуют в BM25 | нужны файлы; аудио ищет звучание, не транскрипт; документы не индексируются |
| Цвет | PIL находит доминирующие цвета фото и кадров видео, русские/английские названия цветов входят в отдельный ранг | не работает для аудио и документов; это цвет палитры, а не семантическая оценка |
| Rerank (эксперимент) | Horizon cross-encoder переранжирует text-bearing shortlist после RRF и цветового фильтра; `SEARCH_RERANKER_ENABLED=1` | raw logit, не вероятность; неподписанные медиа не оцениваются; default off |

Ранги складываются через **RRF** (`1/(60+rank)`), а не взвешенной суммой:
шкалы BM25 и косинуса несравнимы, и подбирать вес «на глаз» пришлось бы
заново после каждой смены модели. В режиме `auto` в ответе видно, какие слои
сработали (`sources`: `keywords` / `semantic` / `semantic_text` / `media` /
`color`). Если в запросе явно назван цвет, визуальные файлы с другим цветом в
выдачу не попадают. Ошибка экспериментального канала не ломает baseline:
сохраняется порядок RRF, а статус виден в диагностике.

Режимы: `auto` (слияние), `keywords` (только слова), `semantic` (смысл и
цвет), `media` (вложения и цвет). Фильтры пишутся в строке запроса:

```
from:Иван type:фото after:2026-01-01 "купил новую машину"
/from:Иван рыбалка     # фильтр по автору (то же, что from:Иван)
```

`/from:Имя` и `from:Имя` — одно и то же: фильтр по автору. Слэш — часть
синтаксиса запроса. Адрес почты (`a.petrov@example.com`) фильтром не
становится.

`type:` понимает синонимы (фото/видео/голос/аудио/файл). Запрос без текста
разрешён только вместе с фильтром или в режиме `media` — тогда выдача
сортируется по дате.

**Когда работает поиск по медиа.** После выбора папки экспорта медиа
подключается автоматически (или используется серверный `EXPORT_MEDIA_DIR`):
фото, видео и аудио кодируются EmbeddingGemma 2 и участвуют в `auto`,
`semantic` и `media`. Без файлов слой честно возвращает `media.embeddings=false`,
а поиск остаётся по подписи, типу, имени файла и дате. Браузер показывает
выбранные локальные файлы на доске `/search` и открывает их на `/content`:
видео — плеером, PDF — встроенным просмотром, текст и DOCX — текстом,
изображения — картинкой. На карточках доски PDF сразу показывает первую
страницу, TXT/DOCX — начало документа. Путь вложения сопоставляется с папкой
исходного JSON (`sourcePath`), поэтому одинаковые относительные пути из разных
чатов не подменяют друг друга. DOCX разбирается локально через `mammoth`
(до 20 МБ), текст показывается до 512 КиБ; таблицы и презентации остаются на
кнопке скачивания.

Контракт ответа: `hits[]` (`kind`, `message`, `messageIndex`, `messageId`,
`chatIndex`, `date`, `author`, `score`, `rerankScore`, `sources[]`, `mediaPath`),
`total`, `returned`, `mode`, `used{keywords,semantic,semanticText,media,color,rerank}`,
`semanticText{enabled,model,status,elapsedMs,error}`,
`rerank{enabled,model,status,candidates,scored,elapsedMs,error}`,
`media{total,withCaption,kinds,available,embeddings,colors,status,indexed,cached,failed,missing,colorIndexed,colorFailed,colorMissing}`,
`elapsedMs`, `error` (пусто при успешной обработке). `score` в `auto` — нормированный RRF, в `keywords` — BM25, в
`semantic` — косинус; это относительная сила совпадения, а не вероятность.
`rerankScore` — raw cross-encoder logit или `null`.

## 📄 Отчёт и экспорт

- Поле `report` в ответе API: `summary`, `details[]`, `disclaimer` (всегда пустая строка), `lowDataWarning` (<30 сообщений). Тексты цитат и report-level дисклеймер/«ОГРАНИЧЕНИЯ» в отчёт не выводятся; доказательства остаются в `reportSources`, методологические ограничения — в этом README.
- `POST /telegram/report.docx` и `POST /telegram/report.pdf` принимают
  `{ "profile": <ProfileAnalysisResponse> }` и собирают файлы из уже
  рассчитанного профиля без Telegram JSON, моделей и LLM. Старый запрос с
  `chat/userId/chatIndex/computeMode/scope` сохранён для совместимости.
  DOCX — итоговый документ с таблицами, графиками, bookmark-ссылками
  «Источник» и координатами источников; PDF использует ту же `export_model`
  (reportlab + TTF DejaVu с кириллицей). Кнопки экспорта находятся справа сверху.
- `POST /telegram/analyze-job` после профиля выполняет стадию `document` и
  возвращает `document {format, filename, mimeType, bytes, base64}` вместе с
  `profile`. `/report` показывает этот DOCX через `docx-preview`; IndexedDB
  хранит его как `docxBlob`. Отдельного `/telegram/report.docx` после анализа
  основной интерфейс не вызывает.
- HTML-экспорт и печать из браузера убраны: итоговый документ — DOCX, PDF
  остаётся дополнительным экспортом. Оба файла собирает backend
  (`services/report_export.py`) без пересчёта моделей.
- В DOCX/PDF **не выводятся телефоны, дата рождения, тексты цитат, `legalBasis`
  и вероятностный дисклеймер**. Известные ПДн маскируются в свободных текстах
  и ссылках; агрегированное число телефонов остаётся. Исходный профиль в API
  не изменяется.
- `reportSources` добавляет в документ раздел «Источники» с безопасными
  координатами (`чат №`, `сообщение №`, дата/период) и bookmark-якорями. Пометка
  «Источник» у факта в DOCX ведёт к этому разделу, в вебе — к точной реплике
  или области расчёта. Авторы, цитаты и сырые ссылки в файл не попадают;
  legacy-источник `limitations` в экспорт не включается.
- Для `scope="chat"` заголовок файла — «Профиль чата», таблицы персональной
  демографии/локации нет; контакты не собираются. Риск-категории выводятся как
  совпадения в сообщениях чата, а не как персональный вердикт об одном участнике.

## ⚠️ Ограничения и риски интерпретации

1. Пол/возраст/занятость — эвристики по тексту (сленг, цитаты, обсуждение других людей дают ложные срабатывания). Пороги уверенности (`0.28`, `0.52`, `0.56`) не валидированы на разметке.
2. Местоположение — только по явным упоминаниям; при их отсутствии возвращается «Не определено» с `confidence=0`. Само-указание («я в …», «живу в …», «я из …») засчитывается, только если слово есть в газетире или помечено как топоним/имя собственное: «я в слезах», «я в шоке», «я в отпуске» локацией не становятся. Падежи нормализуются, но опечатки/неформальные названия («Питер», «Мск») могут не распознаться.
3. Часовой пояс выводится по найденному месту, а не по датам: даты экспорта — локальное время устройства экспортёра, смещения в них обычно нет. Зона города — факт IANA, смещение считается на дату переписки с учётом летнего времени; но если место не найдено или у страны несколько зон («Россия»), абсолютного пояса нет, остаётся только окно активности как относительный паттерн.
4. Малая выборка (<30 сообщений) делает все оценки ненадёжными — в отчёте выводится предупреждение.
5. Модели обучены на открытых данных и могут быть смещены (рус/анг, формальный стиль).
6. Приватность: анализ локальный по загруженному файлу, но CORS открыт (`*`) для dev — перед продом ограничить origins. История отчётов и файлы вложений хранятся в IndexedDB браузера; удаляются в `/settings` или средствами браузера.

## ✅ Тесты

- Backend (P0): `backend/tests/test_p0_activity_location_report.py` — даты, активность, локация, отчёт/DOCX/PDF.
- Backend (P1): `backend/tests/test_p1_importer_registry.py` — single/multi-chat, подписки, медиа/даты, реестр моделей.
- Backend (reproducibility/A-B): `test_analysis_signature.py`, `test_model_revisions.py`, `test_emotions.py`, `test_unified_search.py` — единый cache key, commit pins, native sentiment, отдельный text-only канал и Horizon; autouse fixture изолирует suite от quality-флагов.
- Backend (ссылки): `backend/tests/test_link_preview.py` — SSRF, DNS pinning/timeout, redirects, лимиты, кэш и route вне event loop; `test_link_profile.py` — группировка ресурсов.
- Backend (eval): `backend/tests/test_eval_profile.py` — математика метрик + раннер на замоканной Laya.
- Полный backend-прогон в Docker: `python -m pytest -q`. Последний прогон
  2026-11-29: **609 passed, 5 warnings**.
- Frontend: `npm test -- --run` — smoke-тесты страниц, темы, истории отчётов, поисковой доски, мультиимпорта, предпросмотра медиа/ссылок и итогового DOCX (document из analyze-job, docx-preview, bookmark-источники, сохранение Blob, retry, старый payload и демо); **138 passed**. `npm run build` — production-сборка Vite, **2038 modules**.

## 📊 Eval качества (разметка → метрики)

```bash
cd backend
python eval/run_eval.py   # отчёт: eval/last_report.json + таблица в консоль

# Первые A/B (синтетика, только направление/регрессия):
python tools/compare_sentiment.py --data eval/sentiment/seed.jsonl --device cpu \
  --json /tmp/opencode/sentiment_ab.json
python tools/compare_search.py --data eval/search/seed.json --device cpu \
  --json /tmp/opencode/search_ab.json
```

Кейсы — `backend/eval/cases/*.json` (формат и правила разметки — в `backend/eval/README.md`).
Реальные переписки не коммитятся (`.gitignore`), в репозитории только синтетические
примеры. Метрики: accuracy (без «не определено»), unknown_rate, ECE калибровки,
recall интересов + список ошибок для разбора. Без eval-набора изменения качества —
гадание: любое улучшение подтверждается цифрами из этого отчёта.