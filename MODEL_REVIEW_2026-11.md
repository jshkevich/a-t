# Аудит моделей и методов профайлинга — 27.11.2026

## 1. Итог

**Текущий стек остаётся baseline. Замена модели по качеству на русском языке не доказана ни для одной задачи профиля.** Основные проблемы сейчас — не «недостаточно мощная модель», а отсутствие реальной held-out разметки, неполное версионирование решений и несколько методологических ограничений.

Решения:

| Приоритет | Решение | Статус |
|---|---|---|
| **P0** | В quality-сборке выключить `RISK_GLINER_SCAN_ALL` (`1 → 0`) | Применено 2026-11-28 |
| **P0** | Исправить слияние интересов: `InterestScore` переписки теряется при наличии подписок | Применено 2026-11-28, регрессионный тест добавлен |
| **P0** | Не менять модели, пороги, политики и confidence до held-out оценки | Действует |
| **P1** | Ввести единую сигнатуру конфигурации анализа для profile cache и LLM verdict cache | Рекомендовано |
| **P1** | Проверить native 3-class тональность на одной и той же разметке | Самый ясный A/B |
| **P1** | Проверить cross-encoder после RRF на top 20–50 | Самый низкорисковый эксперимент поиска |
| **P2** | Сравнить Kasya/Giga как отдельный text-only канал, не заменяя EmbeddingGemma глобально | Эксперимент |
| **P2** | Проверить SlovNet/Otter как генераторы NER-кандидатов | Эксперимент |
| **P2** | Пересмотреть Laya для стиля после появления разметки стиля | Временный baseline |

**Ни одна новая guard/decision-модель не получила статус «заменить».** Точная цитата обязательна, но недостаточна: она подтверждает происхождение фрагмента, а не участие автора.

---

## 2. Как читать доказательства

В документе используются четыре уровня:

- **E1 — воспроизводимый замер проекта:** скрипт/тест в репозитории, зафиксированы данные, флаги и ревизия модели. Может подтверждать регрессию или инженерный эффект, но не качество на реальных пользователях без разметки.
- **E2 — локальное наблюдение:** один прогон, живой контейнер, снимок памяти. Полезен для обнаружения проблем, но не является бенчмарком.
- **E3 — первичный внешний источник:** model card, статья, официальный benchmark/MTEB PR. Подтверждает свойства чекпоинта и результаты на его тестах, но не переносит их автоматически на Telegram-профиль.
- **E4 — гипотеза/маркетинг:** пост, неопубликованный результат, аналогия с другой областью. Не используется для замены модели.

Ключевое ограничение: **реальной held-out выборки профилей нет**. Набор `backend/eval/risk_participation/seed.jsonl` содержит 50 синтетических примеров; F1 1.00 получен in-sample и не доказывает качество продукта.

---

## 3. Матрица решений по текущему стеку

| Задача | Текущий метод | Решение | Обоснование | Что нужно для следующего шага |
|---|---|---|---|---|
| Пол | pymorphy3, род форм с привязкой к подлежащему | **Оставить** | Прямой грамматический сигнал; регрессия на пересказе жены/дочки закрыта правилом и тестами. Модель zero-shot не имеет этого доказательства | Реальные профили с самоопределением; accuracy, unknown rate, ложная уверенность |
| Возраст | birthday → события с числами → маркеры этапа; LLM только с цитатой | **Оставить; проверить валидацию** | Факт даты рождения сильнее текста; события дают интервал, а не первый попавшийся маркер | Проверить арифметику возраста/дат и согласованность цитаты с результатом LLM; held-out по age band |
| Занятость | конструкции самоуказания + существительное; LLM с цитатой | **Оставить; проверить** | Возвращает слово автора, не элемент закрытого списка. Служебные фразы отбрасываются | Проверять не только substring цитаты, но и семантическую связь профессии с фразой |
| Интересы | KMeans EmbeddingGemma (K=10 по умолчанию, меньше на малых выборках) + метки сообщений и подписок | **Оставить метод; P0 исправить слияние** | Быстрее Laya и не ограничен закрытым перечнем; метки сообщений взяты из переписки, метки подписок — из названий каналов | Отсутствие noise class, стабильность K/выборки 600, recall@k и регрессионный тест слияния |
| Тональность | CEDR emotion → pos/neu/neg + лексические guard-правила | **Проверить в первую очередь** | Модель маленькая, но это не native 3-class классификатор; на коротких репликах есть подтверждённые ошибки | A/B с `seara/rubert-tiny2-russian-sentiment` на общей разметке |
| Стиль | Laya choice+noul | **Временно оставить; кандидат на замену** | Морфологического сигнала нет, но Laya медленная и переуверенная; typed-zero-shot провал не относится напрямую к стилю | Разметка friendly/neutral/skeptic/aggressive; сравнить Laya, правила и небольшой классификатор |
| Локация | gazetteer + regex + spaCy NER + адресный фильтр + IANA timezone | **Оставить; проверить NER-кандидатов** | Фильтр улиц/адресов и само-упоминаний важнее сырого entity F1; газетир мал, но даёт точный контроль | Span precision/recall, exact-city accuracy, false-address rate на 300–500 сообщениях |
| Риск | словарь → кандидаты → GLiNER2.5; опционально LLM/guard/embedding | **Оставить каскад; P0 выключить GLiNER scan_all в quality** | Полный проход GLiNER давал 20–33 % ложных категорий на бытовом/антифрод-тексте. Новые guard не показали advantage на `own/third/topic/warning/victim` | Held-out participation; FP на hard negatives; панель порогов; калибровка confidence |
| Поиск | BM25 + EmbeddingGemma 2 + медиа/цвет + RRF | **Оставить; проверить reranker** | RRF устойчив к разным шкалам; EmbeddingGemma нужен для медиа. Замена embedding глобально сломает интересы, risk-якоря и кэши | 100–200 запросов: nDCG@10, Recall@10/50, MRR, zero-result, p50/p95 |
| Итоговая сводка | grounded LLM, только факты без сырых сообщений | **Оставить; проверить лицензию/чекпоинт** | `LLM_ENABLED=0` в базовой сборке; задача — пересказ, не решение | Уточнить лицензию derivative-модели; сравнить с canonical `Qwen/Qwen3-0.6B` |

### Почему не заменять демографию LLM

Laya на typed-задачах давала около случайного уровня (0.342 против 0.318 в её карточке) и уверенно ошибалась на «мне 101 год». Для пола и возраста языковая модель не добавляет грамматического или арифметического доказательства. При отсутствии сигнала текущие правила честно возвращают «Не определено».

Базовые открытые компоненты: `pymorphy3` + `pymorphy3-dicts-ru` — MIT, spaCy — MIT, scikit-learn — BSD-3-Clause. Они не требуют GPU и не добавляют закрытых весов.

---

## 4. Риск, guard и LLM: проверенные кандидаты

| Кандидат | Что показывает первичный источник / локальный замер | Память и лицензия | Решение |
|---|---|---|---|
| `fastino/gliner2.5-multi-v1` | Локально подтверждает 8/12 риск-примеров против 3/12 у Omni; 89–141 мс/сообщение | 287M, raw F32 1.07 GiB, Apache-2.0 | **Оставить baseline** |
| `hivetrace/gliner-guard-omni` | Span-архитектура, откат без правок кода; на наборе медленнее и подтверждает меньше | 307M, Apache-2.0 | **Оставить как fallback** |
| `Qwen/Qwen3.5-2B` | Лучший вариант по умолчанию по скорости/памяти среди проверенных LLM; 4B точнее в LLM-only (1.00 против 0.96), но полный каскад дал те же вердикты | raw BF16 4.236 GiB; NF4 runtime ~2.4 GiB на 6 ГБ; Apache-2.0 | **Оставить опциональным quality-слоем** |
| `Qwen/Qwen3.5-4B` NF4 | Лучше LLM-only participation на in-sample, но end-to-end выигрыша нет; вдвое медленнее | runtime peak ~4.0 GiB; Apache-2.0 | **Не включать по умолчанию** |
| `Qwen/Qwen3Guard-Gen-0.6B` | На публичном замере guard on/off дал одинаковые метрики; полезен только как вето model-only кандидатов | raw BF16 1.40 GiB; fp32 runtime в проекте ~2.4 ГБ; Apache-2.0 | **Оставить выключенным** |
| `fastino/GLiNER2.5-multi-Decide` | Локально participation 0.58, category 0.24; 198 мс/сообщение | 287M, Apache-2.0 | **Отклонить как замену** |
| `StrandsAgents/strands-decider-2B-qwen3.5-v1-2610` | participation 0.68, category 0.38; при confidence ≥0.7 покрытие всего 20% | 2B, Apache-2.0 | **Отклонить как замену; возможен префильтр после разметки** |
| `doofz/THX-01` | Native `number/excerpt/cite`; русские 98.3/96.6 относятся к support tickets, не к риску | 322M, raw F16 0.60 GiB, Apache-2.0 | **Только эксперимент** |
| `vllm-sr/Vela-2.0-0.3B` | Safety AUC 0.871 на task families из обучения; не zero-shot participation | 307M, raw F32 1.15 GiB; Apache + upstream/Gemma terms требуют проверки | **Только эксперимент** |
| `musubilabs/policylm-1.7b` | Политики тестировались на английском; custom inference, отдельный процесс | 1.7B, raw ~3.235 GiB (BF16 + F32), Apache-2.0 | **Не внедрять в текущий стек** |
| `mistralai/Shieldstral-1.0-3B` | Русский поддерживается, но 3B не влезает в 6 ГБ; независимая работа показала возможность target rebinding | raw BF16 7.17 GiB, Apache-2.0 | **Отклонить для 6 ГБ** |
| `MoritzLaurer/mDeBERTa-v3-base-xnli...` | XNLI ru 0.803, но NLI не доказывает различение участия автора | 278.8M, raw F16 0.52 GiB, MIT | **Отклонить как прямой заменитель каскада** |
| Готовые RuBERT sensitive-topics / NLI / toxicity | Локально: topic classifier и NLI путают тему с участием; toxicity ловит лексику, но не категорию | Разные; часть лицензий ограничивает распространение | **Отклонить как основной слой** |

### Вывод по LLM

LLM нужен не для «понимания всего», а для проверки участия и возврата точной цитаты. Однако:

- точная цитата может быть настоящей подстрокой и при этом не иметь отношения к вердикту;
- always-on self-consistency не доказан как универсальное улучшение для малых моделей;
- 3 голоса утраивают стоимость; selective voting по неуверенным/спорным случаям — эксперимент, а не готовая замена;
- prompt injection защищён обёрткой `<msg>`, но это не гарантия корректности решения.

### LLM-сводка отчёта

| Чекпоинт | raw weights | Лицензия | Решение |
|---|---:|---|---|
| `DavidAU/Qwen3-0.6B-heretic-abliterated-uncensored` | 1.111 GiB BF16 | не объявлена в card metadata | Проверить upstream/LICENSE; базовая сборка оставляет `LLM_ENABLED=0` |
| `Qwen/Qwen3-0.6B` | 1.400 GiB BF16 | Apache-2.0 | Предпочтительный кандидат для A/B grounded-пересказа |

Замена здесь не влияет на демографию или риск: LLM получает только уже отобранные факты. Но даже в этой задаче нужно проверить, что canonical модель не ухудшает русский текст и не добавляет факты.

---

## 5. Тональность: самый ясный следующий A/B

Текущая CEDR — multilabel emotion model, 29.2M параметров, raw F32 0.109 GiB. В Hugging Face карточка не объявляет лицензию. Модель полезна как источник эмоций, но pos/neu/neg получаются mapping’ом и дополнительными правилами.

| Модель | Классы | raw weights | Лицензия | Решение |
|---|---|---|---|---|
| `cointegrated/rubert-tiny2-cedr-emotion-detection` | emotions → mapping | 0.109 GiB F32 | не указана | Baseline, проверить |
| `seara/rubert-tiny2-russian-sentiment` | native 3-class | 0.109 GiB F32 | MIT | **Первый кандидат** |
| `cointegrated/rubert-tiny-sentiment-balanced` | native 3-class | 0.044 GiB F32 | не указана | Меньше, но лицензия и качество не подтверждены |
| `blanchefort/rubert-base-cased-sentiment` | native 3-class | 0.664 GiB F32 | не указана | Крупнее и без лицензионного преимущества |

Протокол A/B:

1. Одинаковые сообщения, одинаковые train/dev/held-out разбиения по диалогам.
2. Сначала сравнить чистые модели без лексического post-processing.
3. Затем текущий mapping+rules против native 3-class+rules.
4. Метрики: macro-F1, per-class recall, confusion matrix, ECE/Brier, unknown/abstain rate.
5. Отдельно посмотреть короткие реплики, сарказм, эмодзи, мат, negation и бытовые договорённости.

До этого шага заменять CEDR нельзя: текущая модель маленькая, а ошибки уже частично компенсированы guard-правилами.

---

## 6. Эмбеддинги, поиск и NER

### 6.1. Эмбеддинги

| Модель | Размер / raw weights | Русские результаты | Лицензия | Решение |
|---|---|---|---|---|
| `google/embeddinggemma-2` | 740M total, 270M text; full raw BF16 1.387 GiB | MMTEB-v2 mean 61.36; MIRACL-ru hard-negatives ~0.689 в доступном прогоне | Apache-2.0 | **Оставить**: единое text/image/video/audio пространство |
| `Quakeer444/Kasya-embed-150M` | 149M; 0.555 GiB F32 | ruMTEB 73.37, retrieval 77.44; MIRACL 0.725, RuBQ 0.747 | Apache-2.0 | **Проверить отдельным text-only каналом** |
| `ai-sage/Giga-Embeddings-instruct-480M-0826` | 484M; 0.901 GiB BF16 | ruMTEB 70.98; MIRACL 0.710, RuBQ 0.736 | MIT | **Консервативный кандидат**, custom code |
| `deepvk/USER2-base` | 149M; 0.555 GiB F32 | MTEB-rus 61.12 | Apache-2.0 | Не показывает преимущества |
| `deepvk/USER-bge-m3` | 359M; 1.336 GiB F32 | MTEB-rus 62.80 | Apache-2.0 | Не приоритет |

Оговорки:

- Kasya обучалась на 15 из 23 задач ruMTEB, включая MIRACL; её высокая цифра не равна zero-shot качеству на Telegram.
- У Giga часть обучающих данных закрыта и требуется `trust_remote_code`.
- Сравнение моделей по разным MTEB-прогонам не apples-to-apples: ревизии датасетов, промпты и negative mining различаются.
- Если Kasya выиграет локально, это **новый text-only канал**, а не глобальная замена: интересы, risk-якоря, медиа и все кэши нужно пересчитывать отдельно.
- Префиксы задачи EmbeddingGemma — часть контракта. У кандидата могут быть другие требования к prompt; их нельзя переносить автоматически.

### 6.2. Rerankers

| Модель | Размер / raw weights | Результат | Решение |
|---|---|---|---|
| `Horizon-Labs/multilingual-reranker-base` | 307.5M; 1.146 GiB F32 | MIRACL-ru nDCG@10 0.846, RuBQ 0.842 | **Первый A/B после RRF**, top 20–50 |
| `Horizon-Labs/multilingual-reranker-small` | 140.6M; 0.524 GiB F32 | MIRACL-ru 0.790, RuBQ 0.826 | CPU fallback |
| `sshalimov04/ru-reranker-edge-150m` | 149.6M; 0.557 GiB F32 | RuBQ 0.839; результаты преимущественно self-eval | Параллельный CPU-кандидат |
| `Qwen/Qwen3-Reranker-0.6B` | 596M; 2.219 GiB fp32 | Без доказанного русского выигрыша | Не приоритет |
| `jinaai/jina-reranker-v3.5` | 596M | CC-BY-NC-4.0 | Не подходит для свободного распространения |

Reranker должен быть ленивым, работать только по shortlist и не менять BM25/dense индексы. Длинные сообщения нужно чанковать: Horizon обучался на 384 токенах, ru-edge — на 512.

### 6.3. NER

Текущий `spacy/ru_core_news_md`: MIT, модель 3.8.0, NER F1 0.9457 на её собственном benchmark. Это не оценка на Telegram, но модель дешёвая и предсказуемая.

- **SlovNet** — очень дешёвый fallback (MIT, ~2 МБ весов; вместе с Navec ~205 МБ RAM), но fixed PER/LOC/ORG и news-domain.
- **Otter cross-mmbert** — 308.8M, raw F32 1.15 GiB, Apache-2.0, custom code; open-type span NER. Только генератор кандидатов.

Финальное место всегда должно проходить через gazetteer, морфологию, self-mention и адресный фильтр. «ул. Ленина», «я в слезах» и «живу в Минске» должны различаться независимо от NER-модели.

### 6.4. Learned sparse

MILCO интересен как исследовательский sparse channel, но не как готовая замена BM25:

- опубликованный ID `650m`, а в бумаге оценивалась 560M-конфигурация — цифры нельзя автоматически переносить;
- custom code и inverted index увеличивают инженерную сложность;
- efficiency измерялась преимущественно на английском;
- медиа не поддерживает.

---

## 7. Память: веса ≠ пик процесса

### 7.1. Точные raw weights текущих чекпоинтов

Измерено по safetensors в `/hf-cache` контейнера. GiB = 2³⁰ байт.

| Чекпоинт | Ревизия | dtype | raw weights |
|---|---|---|---:|
| `google/embeddinggemma-2` | `f9972ac22e696a105c482202646979e33e4b5a1e` | BF16 | 1.387 GiB |
| `cointegrated/rubert-tiny2-cedr-emotion-detection` | `453ae93ca895c98cda29522c72b6fbc5a08067b9` | F32 | 0.109 GiB |
| `convaiinnovations/laya-multilingual` | `814e3248ffd0f3498e61968341eb7ecf45c32446` | F16 | 0.600 GiB |
| `fastino/gliner2.5-multi-v1` | `7b005274e82da37dcf1f5fd9d6a2ef413c6a004c` | F32 | 1.070 GiB |
| `Qwen/Qwen3.5-2B` | `15852e8c16360a2fea060d615a32b45270f8a8fc` | BF16 | 4.236 GiB |
| `Qwen/Qwen3Guard-Gen-0.6B` | `fada3b2f655b89601929198343c94cd2f64d93cc` | BF16 | 1.400 GiB |

Важно: raw weights не включают PyTorch allocator, активации, KV-кэш, tokenizer, временные буферы и фрагментацию. Поэтому сумма raw weights не является точным пиком RAM/VRAM.

### 7.2. Наблюдаемые бюджеты

- **Текущий контейнер:** снимок `docker stats` — 3.121 GiB RAM. Это не CPU-only benchmark и не точное разложение по моделям; на момент замера мог работать quality/GPU-профиль.
- **GPU 6 ГБ:** снимок Python-процесса — 2746 MiB. Это не peak, а состояние на момент наблюдения.
- **Qwen3.5-2B bf16:** raw 4.236 GiB + KV-кэш не оставляют безопасного запаса на 6 ГБ; в проекте генерация падала по OOM и уходила на CPU.
- **Qwen3.5-2B NF4:** измеренный runtime peak ~2.4 ГБ; quality-профиль из 8 сообщений — 92 с без OOM. NF4 медленнее bf16 примерно на 15 % на GTX 1660.
- **Медиа EmbeddingGemma:** vision/audio добавляются к тому же инстансу лениво. 39 фото: холодный поиск 31.8 с, повторный в той же сессии 55 мс.
- **Horizon reranker base:** raw 1.146 GiB; если добавить рядом с embedding и GLiNER, нужен lazy load/release.
- **Kasya как второй text-only embedding:** raw 0.555 GiB, но это дополнительный индекс и дополнительная память, а не бесплатная замена.
- **EmbeddingGemma 2:** fp16 запрещён моделью; допустимы fp32/bf16. MRL 256d уменьшает размер векторов/индекса, но не заменяет ограничение на dtype.

### 7.3. Вывод по памяти

Для 6 ГБ безопаснее последовательная загрузка, чем попытка удержать все модели одновременно. Quality-режим должен оставаться последовательным: profile LLM → release → GLiNER → release → risk LLM. Новые reranker/NER/embedding кандидаты не должны загружаться на старте.

---

## 8. Замеры и их пределы

### 8.1. Замеры проекта

- 290 сообщений, 12 CPU: demographics 4 мс, interests 1261 мс, style 15 851 мс, emotions 666 мс.
- Quality single-run на синтетическом профиле: `style=28.777 s`, `profile.llm=20.143 s`, `risk=20.003 s`, `risk.embed=6.725 s`, `risk.gliner=12.359 s`, `location=2.192 s`.
- 50 синтетических participation-примеров: каскад с LLM v3 + benign-гейт дал F1 1.00, ECE 0.02 на 14 вердиктах. Это in-sample и маленькая выборка.
- Публичный OOD stress test: полный GLiNER scan давал 20–33 % ложных категорий; gated + пороги + warning снизили их до 0–1.3 % на бытовом/антифрод-тексте.

Single-run timing не является бенчмарком: нет прогрева, повторов, распределения и одинаковой нагрузки. Его нельзя использовать как обещание latency.

Уровни: результаты `tools/*` и тестов — E1; single-run timing и снимки памяти — E2; model cards/MTEB/статьи — E3.

### 8.2. Чего аудит не доказал

- качества демографии, занятости, интересов и стиля на реальных людях;
- калиброванности confidence;
- преимущества новой embedding/NER/reranker модели на Telegram;
- качества quality-сборки именно с `RISK_GLINER_SCAN_ALL=1` на публичной выборке;
- безопасности always-on self-consistency для данной русской задачи;
- licenses для CEDR, sentiment-моделей без declared license и report-summary derivative.

---

## 9. Инженерные риски, которые важнее выбора модели

### 9.1. P0: quality-конфигурация противоречит собственным замерам

На момент аудита `docker-compose.quality.yml` содержал `RISK_GLINER_SCAN_ALL=1`,
хотя (исправлено в разделе 14):

- `RUN_QUALITY.md` ожидает `scanAll: false`; README описывает scan_all как выключенный по умолчанию, но его quality-абзац противоречит этому;
- базовый и GPU compose выключают scan_all;
- публичный замер показал 20–33 % ложных категорий при полном проходе GLiNER;
- ограничение `RISK_GLINER_MAX_MESSAGES_GPU=600` означает не «всю переписку», а **первые 600 сообщений**, а не равномерную выборку.

Рекомендуемый патч:

```diff
--- a/docker-compose.quality.yml
+++ b/docker-compose.quality.yml
@@
       - RISK_GLINER_PRELOAD=0
-      - RISK_GLINER_SCAN_ALL=1
+      # Только кандидаты словаря/эмбеддингов: полный проход GLiNER
+      # измеренно давал 20–33 % ложных категорий на бытовом тексте.
+      - RISK_GLINER_SCAN_ALL=0
       - RISK_GLINER_RELEASE_AFTER_USE=1
```

Согласовать документацию:

- `README.md`: quality включает LLM и GLiNER **по кандидатам**, а не «на всех авторских сообщениях».
- `RUN_QUALITY.md`: таблица `RISK_GLINER_SCAN_ALL=0`; убрать/переписать ограничение «quality с scan_all=1 ещё не замерен».
- `AGENTS.md`: quality-блок и связанные комментарии.
- `backend/app/config.py`: комментарии, которые всё ещё описывают quality как полный проход.

Минимальный documentation diff:

```diff
--- a/README.md
+++ b/README.md
@@
-Он включает GLiNER и LLM на всех авторских сообщениях, но разносит их по
-времени: GLiNER → выгрузка → LLM → выгрузка. Подробности — `RUN_QUALITY.md`.
+Он включает LLM-адъюдикацию и GLiNER по кандидатам, разнося модели по
+времени: GLiNER → выгрузка → LLM → выгрузка. Полный проход GLiNER остаётся
+экспериментом. Подробности — `RUN_QUALITY.md`.

--- a/RUN_QUALITY.md
+++ b/RUN_QUALITY.md
@@
-| `RISK_GLINER_SCAN_ALL` | 1 | GLiNER видит все авторские сообщения, словарь перестаёт быть воротами |
+| `RISK_GLINER_SCAN_ALL` | 0 | GLiNER проверяет кандидатов словаря/эмбеддингов; полный проход давал 20–33 % ложных категорий |
```

После применения прогнать `backend/tools/eval_risk_public.py` с точными quality-флагами. До этого нельзя называть новую комбинацию измеренной, но консервативный default уже оправдан существующими замерами.

### 9.2. P1: profile cache не версионирует все решения

`runtime.fingerprint()` включает device, dtype, modalities, `scanAll`, embedding/emotion/GLiNER/LLM checkpoints и quantization. В profile key отдельно добавлены profile LLM, risk enabled и source schema.

Но **не входят**, среди прочего:

- `RISK_LLM_ENABLED`, `RISK_LLM_PROMPT_VERSION`, `RISK_LLM_VOTES`;
- `RISK_LLM_SCAN_ALL`, `RISK_LLM_FEWSHOT`, `RISK_LLM_TEMPERATURE`, `RISK_LLM_SEGMENTS`;
- `RISK_GUARD_ENABLED`, guard checkpoint;
- `RISK_EMBED_ENABLED`, `RISK_EMBED_CANDIDATES`, embedding risk model;
- пороги, веса, `RISK_LLM_ADD_MIN_CONFIDENCE`;
- содержимое `risk_policy.json`;
- `INTERESTS_ENABLED`, `SUBSCRIPTIONS_INTERESTS`, `LLM_ENABLED`;
- часть лимитов profile LLM.

Из-за этого после изменения флагов тот же процесс может вернуть старый profile как свежий. `risk_llm._cache_key()` лучше: включает prompt version и votes, но всё ещё не включает few-shot, temperature, segmentation и политику.

Рекомендация: один `analysis_signature()` с хэшем всех decision-affecting settings и `risk_policy.json`, плюс monotonically increasing `ANALYSIS_CONFIG_VERSION`. Не собирать ключ из случайного набора полей вручную. `useCache=false` обходит только profile cache, но не verdict cache `risk_llm`; в quality-сборке он ещё и дисковый. До исправления ключа нужно очищать этот кэш или менять его версию — одного перезапуска backend недостаточно.

### 9.3. Method checks

- **Возраст LLM:** проверить, что quote действительно поддерживает возраст, а не просто содержит число.
- **Занятость LLM:** проверить связь названия профессии с самоуказанием, а не с чужим опытом.
- **Интересы:** K=10 — только default; на малых выборках K уменьшается. Noise/abstain отсутствует, выборка сообщений — 600. Метки подписок могут содержать до трёх терминов, а слияние источников сейчас имеет дефект типа (см. 9.7).
- **Тональность:** только последние 150 сообщений; на длинной истории это не «весь профиль».
- **Стиль Laya:** длинная история сжимается до 8 чанков, а внутри склейки берётся хвост; это покрытие периодов, а не полный текст.
- **Локация:** gazetteer ~45 городов; NER может расширять список кандидатов, но не должен обходить адресный фильтр. Само-упоминания собираются из последних 500 сообщений, поэтому ранний переезд может быть потерян.
- **Цитаты:** substring validation не доказывает groundedness факта.

### 9.4. Документация и package drift

- `backend/requirements.txt` пинит `laya==0.3.1`, тогда как актуальная model card/рекомендация пакета описывает другую версию (0.5). Обновление нельзя считать безопасной заменой: нужен отдельный A/B API, latency и качества стиля.
- `README.md`, `backend/app/config.py` и docstring `laya_decide.py` ещё содержат исторические формулировки «пол/возраст/занятость на Laya», хотя фактически эти задачи сняты с модели.
- `RUN_QUALITY.md` всё ещё говорит, что медиа-поиск выключен, хотя текущая сборка поддерживает автоматическую медиа-индексацию.

Это не меняет модель, но затрудняет воспроизведение аудита: перед защитой документацию нужно привести к фактическому `config.py` и compose.

### 9.5. Unit-тесты не изолированы от quality-окружения

`test_analyze_profile_uses_qa_local_detectors` включает `interests_enabled`, но не отключает `profile_llm_enabled`. В quality-контейнере это приводит к реальному запуску Qwen3.5-2B вместо заглушки. На занятой GPU NF4 не загрузился, bf16 тоже получил OOM, модель ушла на CPU, и один unit-тест не завершился за 300 секунд.

Это **не** доказательство OOM чистого quality-профиля: одновременно работали backend и тестовый процесс. Это доказательство проблемы изоляции тестов. Для unit suite нужны либо базовые env-переменные (`PROFILE_LLM_ENABLED=0`, `RISK_LLM_ENABLED=0`, `RISK_GLINER_ENABLED=0`, `RISK_EMBED_ENABLED=0`, `RISK_EMBED_CANDIDATES=0`), либо autouse fixture, запрещающий загрузку весов в `test_analysis_service.py`. Без последнего флага даже отключённый GLiNER не спасает: risk-стадия всё равно грузит embedding для шортлиста. В отдельном контейнере дополнительно нужны `WARMUP_MODELS=0` и `RISK_EMBED_PRELOAD=0`, иначе стартовый прогрев грузит модель и может получить OOM (exit 137). При этом `MEDIA_SEARCH`, `INTERESTS_ENABLED` и `SUBSCRIPTIONS_INTERESTS` должны сохранять свои defaults, а HF-кэш — быть подключён: иначе падают не модели, а тесты медиа/интересов из-за искусственно изменённого окружения.

### 9.6. Чекпоинты не привязаны к commit hash

Конфигурация задаёт HF ID без `revision`, поэтому при обновлении `main` результаты и память могут измениться без изменения кода. В аудите зафиксированы текущие ревизии, но для воспроизводимого замера нужно либо пиновать commit, либо сохранять manifest `{model, revision, dtype, transform, prompt version}` рядом с результатом.

### 9.7. P0: подписки могут стирать интересы переписки

На момент аудита `analysis.py` получал интересы сообщений как
`list[InterestScore]`, затем передавал их в `interest_channels.merge_interests()`.
Функция принимала только `dict` и молча пропускала объекты Pydantic:

```python
for item in list(message_interests or []) + list(channel_interests or []):
    if not isinstance(item, dict):
        continue
```

Поэтому если `_extract_channel_interests()` вернул непустой список, в результате остаются **только подписки**, а интересы переписки исчезают. Воспроизведение: `merge_interests([InterestScore(name="Рыбалка", confidence=0.8, evidence=["вчера на рыбалке"])], [{"name": "Крипта", ...}])` возвращает только `Крипта`. Тогда в profile path `source="both"` был фактически недостижим. Это противоречит контракту `source=messages/subscriptions/both` и требованию ТЗ об объединении двух источников.

Минимальный патч в `analysis.py`:

```diff
-                        interests = _merge_interests(interests, channel_interests)
+                        interests = _merge_interests(
+                            [
+                                item.model_dump()
+                                for item in interests
+                                if not _is_placeholder_interest(item)
+                            ],
+                            channel_interests,
+                        )
```

Нужны регрессионные тесты: разные темы сообщений/подписок сохраняются обе; совпадающая тема получает `source="both"`; без подписок результат не меняется; placeholder «Интересы не выражены» не попадает в результат рядом с реальной темой подписки. До исправления нельзя утверждать, что подписки корректно объединяются с интересами переписки.

---

## 10. План разметки и критерии внедрения

### 10.1. Общие правила

- Добровольное согласие и обезличивание; никаких реальных экспортов и ПДн в git.
- Разделение по пользователю/диалогу, а не случайное перемешивание сообщений: иначе соседние реплики утекают между train и held-out.
- Dev/held-out, например 70/30; held-out не использовать для настройки порогов.
- Два аннотатора минимум на 20 % выборки; Cohen’s kappa или Krippendorff alpha, затем adjudication.
- Зафиксировать primary metric и допустимую деградацию до эксперимента.

### 10.2. Минимальные наборы

| Задача | Минимум | Целевой объём | Метрики |
|---|---:|---:|---|
| Risk participation | 300 реальных сообщений | 1000–1500, все 7 категорий и hard negatives | macro-F1 участия, per-category P/R, FP rate, coverage, ECE/Brier |
| Демография/занятость | 100 профилей с явными самоопределениями | 200–300 | accuracy по age band, unknown rate, false certainty, quote support |
| Тональность | 500 сообщений | 1000–1500 | macro-F1, per-class recall, ECE/Brier, sarcasm/negation slices |
| Интересы | 100 диалогов по 30+ сообщений | 200–300 диалогов | precision@k, recall@k, no-interest accuracy, cluster stability |
| Локация/NER | 300 сообщений | 500–800 | span F1, exact-city accuracy, false-address rate, self/travel separation |
| Поиск | 100 запросов | 200–300 | nDCG@10, Recall@10/50, MRR, zero-result rate, p50/p95 |
| Стиль | 300 сообщений/профилей | 500+ | macro-F1, agreement, latency |

### 10.3. Критерий замены

Кандидат внедряется только если:

1. primary metric растёт на held-out;
2. парный bootstrap 95 % CI не включает нулевую разницу;
3. нет неприемлемого роста ложных вердиктов на hard negatives;
4. память и latency укладываются в бюджет 6 ГБ/CPU;
5. лицензия разрешает распространение и учебно-исследовательское использование;
6. кэши и пороги версионируются;
7. интерпретируемость не ухудшается: факт по-прежнему имеет источник.

Для риска отдельный контракт: **не повышать topic recall за счёт уверенных ложных обвинений**. Пустой результат при отсутствии сигнала лучше ложной категории.

---

## 11. Приоритетный порядок работ

1. **P0:** quality `RISK_GLINER_SCAN_ALL=0` + синхронизация README/RUN_QUALITY/AGENTS/config comments.
2. **P0:** исправить слияние `InterestScore` с подписками и добавить регрессионные тесты.
3. **P1:** единая сигнатура конфигурации для кэшей и pin/model manifest для воспроизводимости.
4. **P1:** изолировать unit-тесты от quality-флагов, чтобы тесты не загружали реальные веса.
5. **P1:** собрать первую реальную разметку тональности и participation; это две самые дорогие для интерпретации области.
6. **P1:** A/B native sentiment и Horizon reranker.
7. **P2:** Kasya/Giga text-only A/B; SlovNet/Otter candidate A/B.
8. **P2:** KMeans noise/abstain и стиль как отдельная задача.
9. **P3:** MILCO/learned sparse только если reranker не закрыл lexical recall.

---

## 12. Первичные источники

### Текущий стек

- [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2)
- [GLiNER2.5 multi v1](https://huggingface.co/fastino/gliner2.5-multi-v1), [paper](https://arxiv.org/abs/2507.18546)
- [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
- [Qwen3Guard-Gen-0.6B](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B), [paper](https://arxiv.org/abs/2510.14276)
- [Laya multilingual](https://huggingface.co/convaiinnovations/laya-multilingual)
- [CEDR emotion detection](https://huggingface.co/cointegrated/rubert-tiny2-cedr-emotion-detection)
- [spaCy ru_core_news_md](https://huggingface.co/spacy/ru_core_news_md)
- [Qwen3-0.6B canonical](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Текущий report-summary derivative](https://huggingface.co/DavidAU/Qwen3-0.6B-heretic-abliterated-uncensored)

### Кандидаты

- [Kasya-embed-150M](https://huggingface.co/Quakeer444/Kasya-embed-150M), [MTEB PR #875](https://github.com/embeddings-benchmark/results/pull/875)
- [Giga-Embeddings-480M](https://huggingface.co/ai-sage/Giga-Embeddings-instruct-480M-0826), [paper](https://arxiv.org/html/2608.23806v1), [MTEB PR #682](https://github.com/embeddings-benchmark/results/pull/682)
- [USER2-base](https://huggingface.co/deepvk/USER2-base), [USER-bge-m3](https://huggingface.co/deepvk/USER-bge-m3)
- [Horizon reranker base](https://huggingface.co/Horizon-Labs/multilingual-reranker-base), [small](https://huggingface.co/Horizon-Labs/multilingual-reranker-small)
- [ru-reranker-edge-150m](https://huggingface.co/sshalimov04/ru-reranker-edge-150m)
- [Otter cross-mmbert](https://huggingface.co/whoisjones/otter-cross-mmbert), [paper](https://aclanthology.org/2026.findings-emnlp.2403/)
- [SlovNet](https://github.com/natasha/slovnet)
- [MILCO](https://huggingface.co/omai-research/milco-650m), [paper](https://arxiv.org/html/2510.00671v2)
- [seara sentiment](https://huggingface.co/seara/rubert-tiny2-russian-sentiment), [balanced tiny](https://huggingface.co/cointegrated/rubert-tiny-sentiment-balanced), [blanchefort sentiment](https://huggingface.co/blanchefort/rubert-base-cased-sentiment)
- [THX-01](https://huggingface.co/doofz/THX-01)
- [Vela 2.0 0.3B](https://huggingface.co/vllm-sr/Vela-2.0-0.3B)
- [PolicyLM 1.7B](https://huggingface.co/musubilabs/policylm-1.7b)
- [Shieldstral 1.0 3B](https://huggingface.co/mistralai/Shieldstral-1.0-3B)
- [mDeBERTa XNLI](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)
- [Self-consistency for small models](https://arxiv.org/abs/2611.11201)

### Внутрирепозиторные доказательства

- `backend/app/config.py` — фактические флаги, модели и пороги.
- `backend/app/services/analysis.py` — profile cache key и порядок стадий.
- `backend/app/services/runtime.py` — `scan_all()` и compute fingerprint.
- `backend/app/services/risk.py` — candidate gates, cap first-N, атрибуция цитат.
- `backend/app/services/risk_llm.py`, `profile_llm.py` — LLM cache keys и quote validation.
- `backend/app/services/emotions.py`, `sentiment.py` — sample 150 и sentiment mapping.
- `backend/app/services/interests_free.py` — KMeans, sample 600, однословные метки сообщений.
- `backend/app/services/interest_channels.py` — метки подписок и дефект слияния типов.
- `backend/app/services/location.py` — gazetteer, NER и адресный фильтр.
- `backend/tools/eval_risk_public.py`, `backend/tools/probe_decision_models.py`, `backend/eval/risk_participation/README.md` — воспроизводимые замеры и их ограничения.
- `backend/tools/compare_sentiment.py`, `backend/tools/compare_search.py`, `backend/eval/sentiment/seed.jsonl`, `backend/eval/search/seed.json` — первые A/B и synthetic smoke-наборы.

---

## 13. Проверки аудита

- `npm run build` — успешно: Vite 8.3.5, 2035 модулей, production-сборка создана.
- Backend `python -m pytest -q` — **548 passed, 5 warnings** за 248.41 с. Прогон выполнен в отдельном CPU-контейнере с отключёнными `PROFILE_LLM_ENABLED`, `RISK_LLM_ENABLED`, `RISK_GUARD_ENABLED`, `RISK_GLINER_ENABLED`, `RISK_EMBED_ENABLED`, `RISK_EMBED_CANDIDATES` и прогревом; HF-кэш подключён, сеть отключена. Медиа и интересы сохраняли реальные defaults.
- Прямой запуск suite в прогретом quality-контейнере признан невалидным для unit-проверки: тесты загружали реальные модели и получали OOM/CPU fallback. Это зафиксировано в 9.5.
- Дефект `merge_interests()` воспроизведён на `InterestScore` + subscription dict; предложенный patch с `model_dump()` и фильтром placeholder проверен в памяти и формирует `source="both"` с объединёнными evidence.
- Независимая сверка документа повторно не нашла ошибок после исправлений.

Исходный код, модели, пороги и конфигурация в рамках аудита не изменялись. Оба P0-патча представлены как предложения, а не как применённые изменения.

---

## 14. Реализация P1 и первые A/B (2026-11-28)

Этот раздел фиксирует последующую реализацию. Оба P0-патча из раздела 9
применены 2026-11-28 после отдельного согласия; defaults моделей и порогов не
менялись.

### 14.1. Единая сигнатура и воспроизводимость

- Добавлен `services/analysis_signature.py`. Один SHA-256 ключ используется
  profile cache, risk-LLM verdict cache и profile-LLM cache. Включены decision
  settings, compute fingerprint, `risk_policy.json`, few-shot rows, фактические
  system prompts и source schema. Risk-LLM дополнительно включает отрендеренный
  user content сегмента, поэтому одинаковый target text в разных эпизодах не
  разделяет verdict.
- `meta.analysisSignature` и `/models/status` (`analysisSignature`,
  `modelManifest`) показывают конфигурацию. Search-only и link-preview настройки
  не инвалидируют профиль; media-настройки остаются в compute fingerprint.
  SHA-256 локального restricted-list входит в сигнатуру без записей и ПДн,
  поэтому hot reload списка инвалидирует старые факты о ссылках.
- Все default HF-чекпоинты закреплены commit hash. Для custom model без явной
  ревизии используется `main`, а не commit default-репозитория. Ревизии передаются
  через `AutoConfig`/`AutoTokenizer`/`AutoModel`/pipeline/SentenceTransformer/
  GLiNER/summary LLM/guard/shared LLM. Laya получает локальный pinned snapshot,
  так как `laya==0.3.1` не принимает `revision`. spaCy закреплён
  `ru_core_news_md==3.8.0` в Dockerfile.
- `runtime.fingerprint()` расширен ревизиями, active sentiment backend,
  risk-embed/guard/Laya/spaCy и summary quantization. Живые model variants
  используют role-specific key: checkpoint/ревизия роли + устройство/точность.
  Смена risk-LLM revision не создаёт лишние embedding/emotion экземпляры.
- Unit suite изолирован autouse fixture от quality LLM/guard/scan_all/preload,
  persist verdict cache и experimental sentiment/search flags.

### 14.2. Default-off экспериментальные каналы

- `SENTIMENT_BACKEND=cedr|native`: native Seara выдаёт три класса напрямую,
  не проходит через CEDR emotion mapping и возвращает `emotions=[]`. Оба
  backend используют один lexical guard.
- `SEARCH_TEXT_ENABLED=1`: Kasya или Giga добавляют отдельный text-only ранг
  **до RRF**. EmbeddingGemma остаётся основной embedding-моделью для медиа,
  интересов и риска. Giga custom code включается только явным
  `SEARCH_TEXT_TRUST_REMOTE_CODE=1` и грузится из pinned snapshot.
- `SEARCH_RERANKER_ENABLED=1`: Horizon cross-encoder переранжирует text-bearing
  shortlist **после RRF и цветового фильтра**. Неподписанные медиа не получают
  text score; `score` остаётся RRF, `rerankScore` — raw logit.
- API получил additive diagnostics: `used.semanticText/rerank`,
  `semanticText{}`, `rerank{}`, `hit.rerankScore`. Ошибка канала сохраняет
  baseline order. Пустые подписи медиа не кодируются semantic-каналами и
  получают только `media`/`color`/`keywords` источники.

### 14.3. Тональность: синтетический smoke A/B

30 сообщений, balanced 10/10/10, CPU, batch 16, ревизии закреплены. Bootstrap —
1000 resample по dialogueId; McNemar exact. Датасет:
`1de13b304122d3a7503bb10edceeb344d7240976f7396f79f8a9420badd43a28`.

| Arm | Accuracy | Macro-F1 | ECE | Brier | Guard flip |
|---|---:|---:|---:|---:|---:|
| CEDR raw | 0.7333 | 0.7337 | 0.1538 | 0.1621 | 0.2000 |
| CEDR + rules | **0.8333** | **0.8375** | 0.1161 | 0.1124 | 0.2000 |
| Native raw | 0.7667 | 0.7652 | 0.1643 | 0.1589 | 0.1000 |
| Native + rules | 0.7667 | 0.7622 | 0.0976 | 0.1438 | 0.1000 |

Native−CEDR refined: accuracy delta −0.0621, 95% CI [−0.2069, 0.1034];
macro-F1 delta −0.0764, 95% CI [−0.2249, 0.0680]; McNemar p=0.7266.
Warm inference на 30 сообщениях в последнем прогоне: CEDR 0.025 с, native
0.034 с; в повторах обе модели укладывались примерно в 0.03–0.04 с, стабильного
выигрыша по скорости нет. ECE/Brier здесь описывают top-label confidence после
lexical guard, а не нормированную сумму independent sigmoid scores CEDR.
Вывод: преимущества native не доказано; CEDR+rules остаётся default.

### 14.4. Поиск: синтетический smoke A/B

14 запросов / 40 сообщений, CPU fp32, top-50. Baseline уже близок к потолку
этого набора, поэтому результат особенно не стоит выдавать за оценку продукта.
SHA-256 датасета: `1d915a7e7f874c66bc8e84b85439159f1905038f9642925349a0d47ce9ed9512`.

| Arm | nDCG@10 | Recall@10 | Recall@50 | MRR | Zero | Warm p50/p95 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.7573 | 0.6964 | 0.6964 | 0.8571 | 14.3 % | <1/<1 мс |
| EmbeddingGemma | **0.9900** | **1.0000** | **1.0000** | **1.0000** | 0 % | 2044/2072 мс |
| EmbeddingGemma + Kasya | 0.9784 | 0.9857 | 1.0000 | 1.0000 | 0 % | 3046/3094 мс |
| EmbeddingGemma + Giga | 0.9800 | 1.0000 | 1.0000 | 1.0000 | 0 % | 15537/17690 мс |
| EmbeddingGemma + Horizon | 0.9628 | 0.9857 | 1.0000 | 1.0000 | 0 % | 3254/3342 мс |

Paired bootstrap по запросам (1000): Kasya ΔnDCG −0.0111, 95% CI
[−0.0308, 0.0076]; Giga −0.0098, 95% CI [−0.0290, 0.0075]; Horizon −0.0270,
95% CI [−0.0626, 0.0000]. Ни один кандидат не показал положительного выигрыша.

RSS процесса после загрузки: EmbeddingGemma 2068.3 МБ; +Kasya 2124.6 МБ;
+Giga 2670.8 МБ; +Horizon 3137.0 МБ. Это текущий RSS с уже загруженным primary,
не пик отдельной модели. Вывод: ни один кандидат не улучшил nDCG и все добавили
латентность; experimental flags остаются выключенными.

### 14.5. Проверки реализации

- Backend `python -m pytest -q` с quality-флагами окружения: **592 passed,
  5 warnings** за 43.99 с. Autouse fixture не дал тестам загрузить quality LLM
  и включить experimental sentiment/search каналы.
- Frontend `npm run build`: Vite 8.3.5, 2035 модулей; `npm test -- --run`:
  124 passed в 20 файлах.
- Реальные offline loader smoke: EmbeddingGemma, CEDR, Seara, Kasya, Giga,
  Horizon, GLiNER2.5 и Laya загрузились с закреплёнными ревизиями.
- JSON manifests: `/tmp/opencode/sentiment_ab.json`, `/tmp/opencode/search_ab.json`.

Ограничение прежнее: оба набора синтетические. Они проверяют корректность
интеграции, регрессии и направление A/B, но не заменяют реальную held-out
разметку Telegram. Модели, пороги и confidence по-прежнему не меняются без неё.

### 14.6. Независимое ревью и закрытые дефекты

- Profile-LLM теперь проверяет не только substring цитаты, но и смысловую
  опору: возраст через `demographics.py`, место/занятость через леммы.
- При budget truncation валидатор получает только фактически отрендеренные
  интересы; скрытый id не принимается и не влияет на cache key.
- Restricted-list hash входит в profile/LLM signature; подписки сериализуются
  JSON, поэтому разделитель `|` больше не создаёт cache collisions.
- Semantic-каналы пропускают пустые подписи медиа; A/B инструменты изолированы
  от ambient experimental flags.
- Custom checkpoint без ревизии явно идентифицируется как `main`; summary LLM
  соблюдает `COMPUTE_DTYPE=float32`; shared risk embedding освобождается по
  `RISK_EMBED_RELEASE_AFTER_USE=1`. Guard/Laya/spaCy singleton-и учитывают
  model/revision key и не возвращают старый checkpoint после смены настроек.

P0-патчи применены после отдельного согласия: `merge_interests()` принимает
`InterestScore` и dict, а quality `RISK_GLINER_SCAN_ALL=0` использует gated
режим дополнительного participation-каскада.

---

## 15. High-recall message discovery (2026-11-28)

### 15.1. Изменение задачи и решение

Основной вопрос риск-блока изменён с «участвовал ли автор» на «какие сообщения
релевантны категории и требуют просмотра человеком». Это другой контракт:
participation/external/warning/victim-фильтры в discovery не применяются,
обучение и обратная связь не используются.

Реализация `services/risk_discovery.py`:

1. все текстовые сообщения → тематические сегменты (`services/segments.py`);
2. независимые ранги lexical (`category_term_score`), EmbeddingGemma 2
   (`discoveryAnchors` + нейтральный фон) и GLiNER2.5;
3. RRF (`k=60`, channel limit 100) объединяет позиции;
4. top-K на каждую из семи категорий, по умолчанию K=100;
5. API `riskDiscovery.hits` содержит сырой `messageIndex`, контекст, каналы,
   сигналы и рейтинг. `relevanceScore` не вероятность и не вердикт об авторе.

Словарь перестал быть шлюзом. Дополнительный `riskCategories` сохранён для
совместимости и отвечает на старую participation-задачу.

### 15.2. Корпус и протокол

- `sensitive_topics.csv`: по 60 позитивов на drugs/weapons/pornography/
  extremism/gambling/fraud, 200 other-sensitive, 120 clean;
- `fraudlens.jsonl`: 100 постов, для discovery считаются fraud-позитивами;
- `tg_messages.jsonl`: 120 бытовых сообщений, поле `message`;
- seed 42, SHA-256 входных файлов
  `4fe65c1a07c9acf138f5927859844e655b485d9cdfa1e21e3300664e9cea4fc1`;
- GTX 1660, `COMPUTE_MODE=cuda`, fp32, `embedding` и `risk_gliner` реально
  `cuda`/`cuda:0` (`compute.modelDevices` в JSON);
- baseline и discovery получают одинаковый корпус. Даты разнесены на 5 часов,
  чтобы сравнение было message-level, а не случайной склейкой соседних строк.

`financial_scheme` не имеет позитивов в публичном датасете. Его предсказания
помечены `evaluated=false` и исключены из micro; считать их ложными нельзя.

### 15.3. Результаты

| Arm | Precision | Recall | F1 | Время |
|---|---:|---:|---:|---:|
| текущий participation-каскад | 0.8519 | 0.0491 | 0.0929 | 17.4 с |
| discovery top-5 | 0.9333 | 0.0598 | 0.1124 | 40.8 с |
| discovery top-10 | 0.9500 | 0.1218 | 0.2159 | 40.8 с |
| discovery top-20 | 0.9250 | 0.2372 | 0.3776 | 40.8 с |
| discovery top-50 | 0.7867 | 0.5043 | 0.6146 | 40.8 с |
| **discovery top-100** | **0.5717** | **0.7329** | **0.6423** | **40.8 с** |
| ablation: lexical + semantic, top-100 | 0.4967 | 0.6368 | 0.5581 | 29.6 с |

Discovery@100: 700 категорийных hits, 490 уникальных сообщений. Доля негативов,
попавших в top-100: clean 23/120 (19.17%), other-sensitive 64/200 (32%),
Telegram 21/120 (17.5%). Это цена высокого recall и ручного review workflow,
а не calibrated precision. На top-20 соответствующие доли были 0.83%, 3% и 0.83%.

GLiNER даёт измеримый вклад: без него Recall@100 падает на 9.61 п.п., F1 — на
0.0842. Поэтому все три канала оставлены, а полный проход GLiNER — default.
Ненулевой `RISK_DISCOVERY_GLINER_PER_CATEGORY` остаётся явной опцией shortlist
для CPU/benchmark, но не используется в production default.

Время 40.8 с включает загрузку embedding и инференс 900 сегментов; GLiNER уже
прогрет baseline. Это не замер холодного старта и не latency всего `/analyze`.
Первые CPU-прогоны занимали ~7.5 минуты; пользователь подтвердил, что это
приемлемо для CPU. На GPU ускорение основного discovery оказалось значительным.

### 15.4. Интеграция и совместимость

- `RISK_DISCOVERY_ENABLED=1`, `RISK_DISCOVERY_TOP_K=100`,
  `RISK_DISCOVERY_GLINER_PER_CATEGORY=0`, `RISK_VERDICT_ENABLED=1`.
- Additive `RiskDiscoveryBlock/Hit` в `ProfileAnalysisResponse`; старые клиенты
  игнорируют поле. `riskCategories`, confidence и evidence сохраняют старое
  значение дополнительного каскада.
- `meta.riskMode`, `riskDiscovery.status` и `/models/status.riskDiscovery`
  показывают фактический режим и покрытие.
- `SOURCE_SCHEMA_VERSION=a-t/report-sources/v7`: `risk.discovery` объединяет
  область сканирования и всех кандидатов, `risk.discovery.category.<category>`
  содержит кандидатов одной категории, `risk.discovery.<hit-id>` — точную
  реплику; сводка дополнительного каскада использует `risk.confirmed`.
  `risk.empty` только для пустого gated-скана.
- `ANALYSIS_CONFIG_VERSION=3`; discovery-настройки уже входят в общий settings
  snapshot. Cache hit проверяет режим и успешный discovery-статус.
- DOCX/PDF повторяют текстовый отчёт: число кандидатов, категории с количествами,
  контакты по группам, ссылки/типы/темы/ресурсы и безопасные координаты источников.
  Рейтинги, каналы, методы, цитаты, авторы и сырый текст остаются в API/UI.
  `legalBasis` и вероятностный дисклеймер в документ не выводятся.
- `/content` показывает кандидатов отдельно от подтверждённых категорий,
  открывает точное сообщение по сырому индексу и поддерживает «Показать ещё».

### 15.5. Ограничения

1. Публичные метки размечают тему, не релевантность для конкретного человека
   и не участие. FraudLens специально трактуется как fraud-topic.
2. Выборка и operating point не held-out; пороги не подбирались на отдельном
   dev-set. Это инженерное сравнение, а не доказательство качества продукта.
3. `financial_scheme` не оценён: позитивов нет.
4. Нет реальной разметки relevance, поэтому precision и review volume не
   откалиброваны. `relevanceScore` нельзя называть вероятностью.
5. Рост false-positive review volume ожидаем и документирован. Основной режим
   выбран потому, что цель — не потерять релевантное сообщение из-за словарного
   шлюза, а решение остаётся за человеком.

JSON прогонов (данные не коммитятся): `backend/eval-data/discovery_top100_gpu.json`,
`discovery_no_gliner_gpu.json`, `discovery_ab_gpu.json`.

### 15.6. Проверки реализации

- Backend `python -m pytest -q` с quality-флагами окружения: **609 passed,
  5 warnings** за 142.51 с. Autouse fixture не загрузил quality LLM/guard и не
  включил experimental sentiment/search каналы.
- Frontend `npm test -- --run`: **138 passed** в 21 файле (включая синтетическое демо).
- `npm run build`: Vite 8.3.5, 2038 модулей, успешно.
- `docker compose config --quiet` для base, base+GPU и base+GPU+quality: успешно.
- Отдельные регрессии проверяют отсутствие participation-фильтров в discovery,
  top-K/truncation, channel error, сырые индексы, forwarded-корпус chat scope,
  source schema v7, cache separation и отсутствие цитат/авторов в DOCX/PDF.

