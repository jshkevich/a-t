"""Каскадный детектор категорий риска.

Слои (от дешёвого к дорогому):
  0. Словарь (risk_rules) — НЕ вердикт: находит в речи автора сообщения с
     терминами категорий и отдаёт их на проверку модели. ~0 мс.
  1. Эмбеддинги EmbeddingGemma (risk_embed) — смысловая близость к якорям,
     все авторские сообщения до потолка выборки, ~124 мс каждое (CPU).
     **По умолчанию выключены для вердикта** (`RISK_EMBED_ENABLED=0`):
     меряют тему, а не участие. В эксперименте категория вне словаря
     требует согласия эмбеддинга и модели.
  2. GLiNER Guard Omni (risk_gliner) — zero-shot проверка кандидатов,
     ~254 мс на сообщение.

По умолчанию вердикт ставит модель по кандидатам словаря (и верхушке
эмбеддингов, если эксперимент включён). Словарь сам по себе не даёт
категорию: если модель молчит, «закладка» в тексте остаётся текстом, а не
обвинением. Это осознанное решение: словарь не понимает контекст (новость,
цитата, пересказ, отрицание, чужая речь) и на таком тексте срабатывает
ложно. Словарь полезен ровно как фильтр объёма — модель стоит 254 мс на
сообщение, и гонять её по всей переписке нельзя.

Почему порядок именно такой (замеры, CPU 12 ядер, этот контейнер):
- словарь стоит копейки и точно отбирает сообщения, где термин вообще есть;
- эмбеддинги в 7 раз дешевле модели, поэтому идут по всей переписке и
  расширяют список кандидатов: сообщение, где словарь не нашёл ни одного
  слова, но эмбеддинг увидел смысл, до модели всё-таки доходит;
- модель самая дорогая, поэтому работает только по кандидатам от двух
  первых слоёв, с потолком risk_gliner_max_messages.

Границы каскада (осознанное решение по CPU, а не по незнанию):
- если сообщение ниже потолка эмбеддинг-выборки и без словарных терминов,
  его не увидит никто; потолок задан в config (risk_embed_max_messages);
- категория, которой нет ни в словаре, ни в якорях, останется незамеченной:
  политика задаётся файлом data/risk_policy.json, а не обучением.

Чужая речь (форвард, новость, цитата, действие третьего лица) в вердикт не
идёт:
- пересланное сообщение (forwarded_from в экспорте) не является речью автора
  и отбрасывается до всех слоёв (risk_rules.is_external_text);
- словарь отбирает только своё действие/владение или обращение к читателю,
  иначе сообщение не попадает даже в кандидаты;
- предупреждение/памятка («осторожно, мошенники», «не переводите», «как не
  стать жертвой») — речь о теме, а не участие: такие сообщения не идут ни в
  кандидаты, ни в слои вердикта (risk_rules.warning_statement);
- эмбеддинги и модель видят только сообщения author_voice — сообщения про
  «брата» или «полицию» до них не доходят.
Это защита от ложных вердиктов: пересланная новость со словами из шести
категорий не должна давать шесть вердиктов человеку.

Модель по умолчанию работает только по кандидатам (`RISK_GLINER_SCAN_ALL=0`).
Полный проход по всей речи автора на публичной выборке давал 20–33 % ложных
категорий на бытовом и антифрод-тексте: GLiNER оценивает тему, а не участие.

Инварианты (те же, что у остальных вердиктов проекта):
- вердикт = confidence + evidence (цитаты подтвердившего слоя);
- нет сигнала от модели/эмбеддингов → категория не выводится вовсе;
- confidence не калибрована на разметке (её нет) — это формула, а не
  вероятность; порог и веса живут в config.py;
- ничего не блокируется и ни на что не влияет: только отчёт.
"""

from __future__ import annotations

import logging
import re

from app.config import settings
from app.services import risk_embed, risk_gliner, risk_guard, risk_llm, risk_rules
from app.services.perf import stage
from app.services.text_utils import _clamp_confidence

logger = logging.getLogger(__name__)

_NO_EVIDENCE_FACTOR = 0.75
# Новостной/официальный контекст: пересказ новости — не участие в теме.
# У правил этот коэффициент применяется, только если рядом нет маркера
# действия; у эмбеддингов маркеров действий нет, поэтому гасим всегда.
_CONTEXT_FACTOR = 0.4


def _message_text(item) -> str:
    if isinstance(item, dict):
        return str(item.get("text", "") or "")
    return str(item or "")


def _dampen_context(texts: list[str], scores: dict[str, dict[int, float]]) -> dict[str, dict[int, float]]:
    """Гасит эмбеддинг-сигнал в новостных/официальных сообщениях.

    Эмбеддинг меряет тему и не отличает «я купил закладку» от «полиция
    задержала закладчика». Новостной контекст определяет слой правил
    (risk_rules.in_context) — здесь его переиспользуем, чтобы у каскада
    было одно определение контекста, а не два разных.
    """
    min_score = float(settings.risk_embed_min_score)
    dampened: dict[str, dict[int, float]] = {}
    for category_id, bucket in scores.items():
        for index, value in bucket.items():
            text = texts[index] if 0 <= index < len(texts) else ""
            factor = _CONTEXT_FACTOR if risk_rules.in_context(text) else 1.0
            adjusted = round(float(value) * factor, 4)
            if adjusted < min_score:
                continue
            dampened.setdefault(category_id, {})[index] = adjusted
    return dampened


def _drop_warning_indexes(
    scores: dict[str, dict[int, float]],
    warnings: list[bool],
    keep: set[int],
) -> dict[str, dict[int, float]]:
    """Убрать предупреждения/памятки из слоя риска.

    «Осторожно, мошенники!», «как не стать жертвой», «не переводите» —
    речь о теме, а не участие автора. Словарь уже не отдаёт такие сообщения
    модели, но эмбеддинги и сегментная раскладка могут вернуть их обратно;
    поэтому фильтр стоит и здесь. ``keep`` — сообщения, которые словарь
    признал речью автора о своём действии.
    """
    cleaned: dict[str, dict[int, float]] = {}
    for category_id, bucket in scores.items():
        for index, value in bucket.items():
            index = int(index)
            if 0 <= index < len(warnings) and warnings[index] and index not in keep:
                continue
            cleaned.setdefault(category_id, {})[index] = float(value)
    return cleaned


def _author_indexes(texts: list[str], external: list[bool]) -> list[int]:
    """Индексы сообщений, написанных от лица автора (для эмбеддингов).

    Чужая речь (форвард, новость, цитата) и сообщения про третьих лиц
    («брат продаёт») не кодируются: эмбеддинг меряет тему и иначе припишет
    автору новость, которую он просто переслал.
    """
    indexes = [
        index
        for index, text in enumerate(texts)
        if not external[index] and risk_rules.author_voice(text)
    ]
    cap = int(settings.risk_embed_max_messages)
    if cap <= 0 or len(indexes) <= cap:
        return indexes
    # Равномерная выборка по оставшимся, а не первые N: риск-сообщения
    # размазаны по переписке (та же логика, что в risk_embed._select_indexes).
    step = len(indexes) / float(cap)
    return [indexes[int(i * step)] for i in range(cap)]


def _context_units(
    texts: list[str], candidates: list[int], dates: list | None
) -> tuple[list[str], list[list[int]], list[list[int]]]:
    """Единицы контекста для модели: сегмент, покрывающий кандидата.

    Возвращает три списка: тексты единиц, сообщения-кандидаты внутри каждой
    (по ним раскладывается оценка) и все сообщения единицы (по ним ищется
    цитата — она может принадлежать соседней реплике, а не кандидату).
    Пустой/выключенный сегментатор деградирует до «каждое сообщение — своя
    единица», то есть прежнего поведения.
    """
    if not settings.risk_segments_enabled:
        return (
            [texts[index] for index in candidates],
            [[index] for index in candidates],
            [[index] for index in candidates],
        )

    from app.services.segments import build_segments

    segments = build_segments(
        texts,
        dates,
        turn_gap_seconds=float(settings.risk_segment_turn_gap_seconds),
        max_gap_seconds=float(settings.risk_segment_max_gap_seconds),
        max_messages=int(settings.risk_segment_max_messages),
        max_chars=int(settings.risk_segment_max_chars),
        topic_threshold=float(settings.risk_segment_topic_threshold),
    )
    segment_of: dict[int, int] = {}
    for position, segment in enumerate(segments):
        for index in segment.indexes:
            segment_of[index] = position

    members: dict[int, list[int]] = {}
    for index in candidates:
        position = segment_of.get(index)
        if position is None:
            # Сообщение вне сегментов (пустой текст) — своя единица.
            position = -1 - index
            members[position] = [index]
            continue
        members.setdefault(position, []).append(index)

    unit_texts: list[str] = []
    unit_members: list[list[int]] = []
    unit_all: list[list[int]] = []
    for position in sorted(members):
        if position < 0:
            unit_texts.append(texts[members[position][0]])
            unit_all.append(list(members[position]))
        else:
            unit_texts.append(
                segments[position].text(
                    texts, int(settings.risk_segment_text_max_chars)
                )
            )
            unit_all.append(sorted(segments[position].indexes))
        unit_members.append(sorted(members[position]))
    return unit_texts, unit_members, unit_all


def _expand_unit_scores(
    unit_scores: dict[str, dict[int, float]], unit_members: list[list[int]]
) -> dict[str, dict[int, float]]:
    """Разложить оценки сегментов обратно по сообщениям-кандидатам."""
    expanded: dict[str, dict[int, float]] = {}
    for category_id, bucket in unit_scores.items():
        for position, score in bucket.items():
            try:
                members = unit_members[int(position)]
            except (IndexError, ValueError):
                continue
            target = expanded.setdefault(category_id, {})
            for index in members:
                if float(score) > target.get(index, 0.0):
                    target[index] = float(score)
    return expanded


def _quote_fragment(text: str, quote: str) -> str:
    """Найти в сообщении дословный фрагмент цитаты модели.

    Возвращает текст автора, а не нормализованную копию: цитата в отчёте
    должна быть подстрокой исходного сообщения. Регистр и повторные пробелы
    прощаются (модель их часто нормализует), склейка двух строк сегмента —
    тоже: тогда берётся самая длинная строка, которая есть в сообщении.
    """
    if not text or not quote:
        return ""
    if quote in text:
        return quote
    normalized_text = " ".join(str(text).split()).lower()
    normalized_quote = " ".join(str(quote).split()).lower()
    if normalized_quote and normalized_quote in normalized_text:
        # Регистр/пробелы отличаются, поэтому исходный кусок по индексам не
        # восстановить точно — отдаём сообщение целиком, оно дословное.
        return text
    for line in sorted(
        (line.strip() for line in str(quote).splitlines() if line.strip()),
        key=len,
        reverse=True,
    ):
        if line in text:
            return line
        if line.lower() in text.lower():
            return text
    return ""


def _attribute_llm_verdicts(
    unit_results: dict[int, dict],
    unit_members: list[list[int]],
    unit_all: list[list[int]],
    texts: list[str],
    warnings: list[bool],
) -> dict[int, dict]:
    """Разложить вердикты сегмента по сообщениям-кандидатам.

    Модель видит эпизод целиком, поэтому цитата может принадлежать соседней
    реплике: «вчера купил закладку» + «хватило на неделю» — один факт, но
    кандидатом может быть только вторая строка. Правила:

    - цитата ищется во **всех** сообщениях единицы, а не только в
      кандидатах, и в отчёт идёт дословный фрагмент автора;
    - вердикт, чья цитата стоит в предупреждении («не покупайте»),
      отбрасывается, как и в режиме по одному сообщению;
    - цитата из соседней реплики при **одном** кандидате приписывается
      ему — эпизод описывает его; при нескольких кандидатах это
      неоднозначно, и вердикт не выносится (лучше пропуск, чем догадка).
    """
    attributed: dict[int, dict] = {}
    for position, result in unit_results.items():
        try:
            members = unit_members[int(position)]
            members_all = unit_all[int(position)]
        except (IndexError, ValueError):
            continue
        items = result.get("verdicts")
        if not isinstance(items, list) or not items:
            items = [result]
        for item in items:
            quote = str(item.get("quote") or "").strip()
            source: int | None = None
            fragment = ""
            for index in members_all:
                fragment = _quote_fragment(texts[index], quote)
                if fragment:
                    source = int(index)
                    break
            if source is None:
                # Цитата не найдена дословно ни в одном сообщении эпизода:
                # вердикт без цитаты не выносится (инвариант проекта).
                continue
            if 0 <= source < len(warnings) and warnings[source]:
                continue
            if source in members:
                target = source
            elif len(members) == 1:
                # Цитата из соседней реплики: приписать её можно только
                # единственному кандидату единицы.
                target = members[0]
            else:
                # Несколько кандидатов и цитата не из их числа — непонятно,
                # кому принадлежит вердикт. Лучше пропуск, чем догадка.
                continue
            entry = attributed.setdefault(target, {"verdicts": []})
            # Метаданные ответа (версия промпта) относятся ко всей единице:
            # без них в категории не видно, каким промптом получен вердикт.
            for key in ("promptVersion", "cached"):
                if key in result and key not in entry:
                    entry[key] = result[key]
            copy = dict(item)
            copy["quote"] = fragment
            entry["verdicts"].append(copy)
    return attributed


def analyze_risk(
    messages: list, forwarded: list[bool] | None = None, dates: list | None = None
) -> list[dict]:
    """Вердикты по категориям риска для списка сообщений.

    Словарь только отбирает кандидатов; вердикт ставят эмбеддинги и модель.
    Если оба слоя молчат — пустой список, даже когда словарь нашёл термины.

    Для категорий с флагом ``victimVoice`` (мошенничество, финансовые схемы)
    не считаются сообщения, где автор — объект чужого действия: «ты меня
    взломал», «меня обманули» описывают пострадавшего, а не исполнителя.

    forwarded — флаги из экспорта Telegram (forwarded_from), параллельно
    messages. Форвард — не речь автора, поэтому он не участвует в вердикте.
    Для обычного /analyze флагов нет: чужая речь определяется по тексту
    (risk_rules.is_external_text).

    dates — даты сообщений (ISO). Нужны для сегментов: без них каждый ход
    считается отдельным, и модель снова видит одну строку.

    Возвращает список словарей под схему RiskCategory (пустой — если сигнала нет).
    """
    texts = [_message_text(item) for item in (messages or [])]
    if not any(text.strip() for text in texts):
        return []

    external = risk_rules.external_mask(texts, forwarded)
    scan = risk_rules.scan_messages(texts, forwarded)
    warnings = risk_rules.warning_mask(texts)
    # Кандидаты словаря — единственный источник, который отличает участие
    # автора от упоминания темы. Нужны и при scan_all: предупреждения,
    # попавшие в сегмент, не должны получать оценку модели.
    candidate_set = set(risk_rules.candidate_messages(texts, scan))

    # Уровень 1: эмбеддинги по авторским сообщениям — дешёвый способ найти
    # эвфемизмы без словарных терминов и расширить кандидатов для модели.
    embed_scores: dict[str, dict[int, float]] = {}
    embed_for_candidates = bool(getattr(settings, "risk_embed_candidates", False))
    if settings.risk_embed_enabled or embed_for_candidates:
        try:
            with stage("risk.embed"):
                indexes = _author_indexes(texts, external)
                embed_scores = risk_embed.score(texts, indexes) if indexes else {}
                if embed_scores:
                    embed_scores = _dampen_context(texts, embed_scores)
                    embed_scores = _drop_warning_indexes(
                        embed_scores, warnings, candidate_set
                    )
        except Exception:
            logger.exception("Risk: embedding stage failed, continuing without it")
            embed_scores = {}
        finally:
            if settings.risk_embed_release_after_use:
                risk_embed.release()

    # Уровень 2: модель по кандидатам. scan_all (полный проход по речи
    # автора) выключен по умолчанию: на публичной выборке он давал 20–33 %
    # ложных категорий на бытовом и антифрод-тексте, потому что модель
    # оценивает тему, а не участие. Включается RISK_GLINER_SCAN_ALL=1 для
    # замеров; тогда единственная защита — гейты ниже.
    from app.services import runtime

    scan_all = runtime.scan_all()
    gliner_scores: dict[str, dict[int, float]] = {}
    if settings.risk_gliner_enabled:
        if scan_all:
            candidates = {index for index in range(len(texts)) if not external[index]}
        else:
            candidates = set(candidate_set)
        # Повторная проверка: кандидат от правил мог оказаться чужой речью,
        # если флаг пришёл из метаданных, а не из текста. Предупреждения,
        # которых нет среди кандидатов словаря, тоже не идут модели.
        candidates = {
            index
            for index in candidates
            if not external[index]
            and risk_rules.author_voice(texts[index])
            and not (warnings[index] and index not in candidate_set)
        }
        if not scan_all:
            # Из эмбеддинг-слоя берём только верхушку: модель стоит 254 мс на
            # сообщение, и «все, где слой что-то увидел» — это десятки секунд.
            best_by_message: dict[int, float] = {}
            for bucket in embed_scores.values():
                for index, value in bucket.items():
                    index = int(index)
                    best_by_message[index] = max(best_by_message.get(index, 0.0), float(value))
            ranked = sorted(best_by_message.items(), key=lambda item: -item[1])
            limit_from_embed = max(0, int(settings.risk_gliner_max_from_embed))
            candidates.update(index for index, _ in ranked[:limit_from_embed])
        ordered = sorted(candidates)
        if ordered:
            cap = (
                int(settings.risk_gliner_max_messages_gpu)
                if scan_all
                else int(settings.risk_gliner_max_messages)
            )
            capped = ordered[: max(0, cap)]
            if len(capped) < len(ordered):
                logger.info(
                    "Risk: GLiNER capped %s -> %s messages", len(ordered), len(capped)
                )
            try:
                with stage("risk.gliner"):
                    # Модель видит сегмент, а не одиночную строку: эпизод
                    # «купил… где?… закладку» даёт вердикт, который по одной
                    # реплике не собрать. Оценка сегмента раскладывается
                    # обратно по его кандидатам — цитаты остаются исходными.
                    unit_texts, unit_members, _ = _context_units(
                        texts, capped, dates
                    )
                    unit_scores = risk_gliner.classify(
                        unit_texts,
                        list(range(len(unit_texts))),
                        max_chars=int(settings.risk_segment_text_max_chars),
                    )
                    gliner_scores = _expand_unit_scores(unit_scores, unit_members)
                    gliner_scores = _drop_warning_indexes(
                        gliner_scores, warnings, candidate_set
                    )
            except Exception:
                logger.exception("Risk: GLiNER stage failed, continuing with rules only")
                gliner_scores = {}
            finally:
                # Память: модель (~1.2 ГБ) выгружается сразу, иначе она
                # переживёт стадию и будет конкурировать с Laya за RAM.
                if settings.risk_gliner_release_after_use:
                    risk_gliner.release()

    policy = risk_rules.load_policy()
    meta_by_id = {
        category["id"]: category for category in policy.get("categories", [])
    }
    category_mins = {
        cid: float(meta.get("glinerMinScore") or settings.risk_gliner_min_score)
        for cid, meta in meta_by_id.items()
    }

    # Уровень 3 (опция): policy guard. Не детектор, а вето для категорий,
    # которых нет в словаре: Qwen3Guard отвечает Safe/Controversial/Unsafe
    # по своей политике безопасности. «Купил закладку» для него Safe, поэтому
    # словарные категории он не отменяет — только модельные догадки.
    guard_results: dict[int, dict] = {}
    if settings.risk_guard_enabled:
        # Только сообщения, которые реально проходят порог категории.
        # Иначе при scan_all=1 в guard уходит каждое сообщение с откликом
        # 0.01, и прогон на 900 сообщениях занимает десятки минут.
        guard_indexes: set[int] = set()
        for bucket in embed_scores.values():
            guard_indexes.update(int(index) for index in bucket)
        for cid, bucket in gliner_scores.items():
            min_score = category_mins.get(
                cid, float(settings.risk_gliner_min_score)
            )
            for index, score in bucket.items():
                if float(score) >= min_score:
                    guard_indexes.add(int(index))
        ordered_guard = sorted(guard_indexes)[
            : max(0, int(settings.risk_guard_max_messages))
        ]
        if ordered_guard:
            try:
                with stage("risk.guard"):
                    guard_results = risk_guard.classify(texts, ordered_guard)
            except Exception:
                logger.exception("Risk: guard stage failed, continuing without it")
                guard_results = {}
            finally:
                if settings.risk_guard_release_after_use:
                    risk_guard.release()

    # Уровень 4 (опция): LLM-адъюдикатор. Не детектор темы, а проверка
    # участия: own + точная цитата. Может подтвердить/добавить категорию,
    # а для категорий вне словаря — отменить догадку модели, если автор
    # говорит о третьем лице, новости, предупреждении или как пострадавший.
    llm_results: dict[int, dict] = {}
    if settings.risk_llm_enabled:
        if settings.risk_llm_scan_all:
            llm_indexes = [
                index
                for index, text in enumerate(texts)
                if not external[index] and risk_rules.author_voice(text)
            ]
        else:
            llm_indexes_set: set[int] = set(candidate_set)
            for cid, bucket in gliner_scores.items():
                min_score = category_mins.get(
                    cid, float(settings.risk_gliner_min_score)
                )
                for index, score in bucket.items():
                    if float(score) >= min_score:
                        llm_indexes_set.add(int(index))
            for bucket in embed_scores.values():
                llm_indexes_set.update(int(index) for index in bucket)
            llm_indexes = sorted(llm_indexes_set)
        if llm_indexes:
            # Последовательный quality-режим: перед 2B выгружаем GLiNER и
            # общую embedding-модель, иначе 2B не влезает в 5.7 ГБ VRAM.
            # Поиск загрузит embedding лениво при следующем запросе.
            if settings.risk_llm_free_gpu:
                try:
                    from app.services import model_registry

                    risk_gliner.release()
                    model_registry.release_embedding()
                except Exception:
                    logger.exception("Risk: GPU cleanup before LLM failed")
            try:
                with stage("risk.llm"):
                    if settings.risk_llm_segments_enabled:
                        # Та же нарезка, что у GLiNER: модель проверяет
                        # эпизод, а не изолированную строку. Вердикт потом
                        # раскладывается по кандидатам с дословной цитатой.
                        llm_texts, llm_members, llm_all = _context_units(
                            texts, llm_indexes, dates
                        )
                        unit_results = risk_llm.classify_many(
                            llm_texts, list(range(len(llm_texts)))
                        )
                        llm_results = _attribute_llm_verdicts(
                            unit_results, llm_members, llm_all, texts, warnings
                        )
                    else:
                        llm_results = risk_llm.classify_many(texts, llm_indexes)
            except Exception:
                logger.exception("Risk: LLM adjudicator failed, continuing without it")
                llm_results = {}
            finally:
                if settings.risk_llm_release_after_use:
                    risk_llm.release()

    # Категории, где LLM сказал own и подтвердил цитатой. Это отдельный
    # сигнал: он может добавить категорию, которой нет в словаре, но только
    # при confidence >= risk_llm_add_min_confidence. Одно сообщение может
    # содержать несколько категорий — LLM возвращает их списком, и каждая
    # учитывается отдельно со своей цитатой.
    llm_buckets: dict[str, dict[int, float]] = {}
    llm_quotes: dict[str, dict[int, str]] = {}
    llm_prompt_versions: set[str] = set()
    for index, result in llm_results.items():
        index = int(index)
        # Предупреждение/памятка — не участие, даже если LLM ошиблась.
        if 0 <= index < len(warnings) and warnings[index]:
            continue
        items = result.get("verdicts")
        if not isinstance(items, list) or not items:
            items = [result]
        for item in items:
            category = str(item.get("category") or "none")
            if category not in risk_llm.CATEGORIES:
                continue
            if str(item.get("participation") or "") != "own":
                continue
            if not item.get("grounded"):
                continue
            try:
                score = float(item.get("confidence") or 0.0)
            except (TypeError, ValueError):
                score = 0.0
            if score <= 0:
                continue
            score = min(1.0, score)
            bucket = llm_buckets.setdefault(category, {})
            bucket[index] = max(bucket.get(index, 0.0), score)
            quote = str(item.get("quote") or "").strip()
            if quote:
                llm_quotes.setdefault(category, {})[index] = quote
        version = str(result.get("promptVersion") or "").strip()
        if version:
            llm_prompt_versions.add(version)

    # Категории, где вердикт означает действие самого автора. Сообщение, в
    # котором автор — объект чужого действия («ты меня взломал», «меня
    # обманули», «у меня украли аккаунт»), для них не доказательство: человек
    # здесь пострадавший, а не исполнитель. Для остальных категорий гейт не
    # применяется: «меня задержали с закладкой» — всё ещё факт о своём.
    victim_categories = {
        category["id"]
        for category in policy.get("categories", [])
        if category.get("victimVoice")
    }
    victim = risk_rules.victim_mask(texts) if victim_categories else []
    # Категории, где словарь нашёл именно речь автора о своём действии
    # (strength >= 0.5). Для них вердикт может держаться на одном слое:
    # участие уже подтверждено словарём. Для остальных категорий (модель
    # «увидела» тему, которой в словаре не было) нужны ДВА независимых
    # сигнала — эмбеддинг и GLiNER должны согласиться по одной категории.
    rule_categories = {
        cid
        for cid, entry in scan.items()
        if any(
            int(hit.get("message_index", -1)) in candidate_set
            for hit in entry.get("hits", [])
        )
    }

    # Словарь — не слой вердикта, а фильтр: он находит сообщения, где термин
    # употреблён в речи автора, и отдаёт их модели. Вердикт ставят только
    # эмбеддинги и модель; если оба молчат, категории нет — даже когда
    # словарь нашёл десять знакомых слов (сленг, новость, цитата).
    # Эмбеддинг-шортлист не становится вердиктом: если включён только
    # RISK_EMBED_CANDIDATES, слой расширяет вход моделей, а категории из него
    # появляются лишь через GLiNER/LLM.
    embed_verdict = bool(settings.risk_embed_enabled)
    category_ids = (
        set(scan)
        | (set(embed_scores) if embed_verdict else set())
        | set(gliner_scores)
        | set(llm_buckets)
    )
    results: list[dict] = []
    for cid in category_ids:
        meta = meta_by_id.get(cid, {})
        entry = scan.get(cid) or {"score": 0.0, "hits": []}
        rules_score = float(entry.get("score") or 0.0)
        embed_bucket = (
            {
                int(index): float(score)
                for index, score in (embed_scores.get(cid) or {}).items()
            }
            if embed_verdict
            else {}
        )
        # Порог модели — свой у категории (glinerMinScore в risk_policy.json).
        # Замер на публичной выборке: у «порнографии» и «экстремизма» модель
        # ставит 0.7–0.8 почти любой теме, у «наркотиков» — нет. Один общий
        # порог либо пропускает бытовые темы, либо режет настоящие сигналы.
        category_min = float(
            meta.get("glinerMinScore") or settings.risk_gliner_min_score
        )
        gliner_bucket = {
            int(index): float(score)
            for index, score in (gliner_scores.get(cid) or {}).items()
            if float(score) >= category_min
        }
        llm_bucket = {
            int(index): float(score)
            for index, score in (llm_buckets.get(cid) or {}).items()
        }
        if cid in victim_categories:
            # Пострадавший — не исполнитель: убираем такие сообщения из
            # обоих слоёв до расчёта confidence и цитат.
            embed_bucket = {
                index: score
                for index, score in embed_bucket.items()
                if not victim[index]
            }
            gliner_bucket = {
                index: score
                for index, score in gliner_bucket.items()
                if not victim[index]
            }
            llm_bucket = {
                index: score
                for index, score in llm_bucket.items()
                if not victim[index]
            }
        embed_score = max(embed_bucket.values()) if embed_bucket else 0.0
        gliner_score = max(gliner_bucket.values()) if gliner_bucket else 0.0
        llm_score = max(llm_bucket.values()) if llm_bucket else 0.0
        # Явное предупреждение/жертва/третье лицо/тема от LLM отменяет
        # категорию даже при словарном термине. Это не «LLM не знает сленг»
        # (там participation=none и вето нет), а осознанная семантика:
        # «не покупайте закладки» и «меня обманули в казино» — не участие.
        if llm_results:
            rule_indexes = {
                int(hit.get("message_index", -1))
                for hit in entry.get("hits", [])
                if float(hit.get("strength", 0.0)) >= 0.5
            }
            checked = (
                set(embed_bucket)
                | set(gliner_bucket)
                | set(llm_bucket)
                | rule_indexes
            )
            participations = {
                str(llm_results[index].get("participation") or "")
                for index in checked
                if index in llm_results
            }
            if participations and participations <= {
                "warning", "victim", "third", "topic"
            }:
                continue
        # Для категории, которой нет в словаре, одного слоя недостаточно:
        # тема «деньги/токены» — ещё не мошенничество, а «блендер с
        # текстурой» — не оружие. Нужно согласие эмбеддинга и модели или
        # уверенный LLM-вердикт с точной цитатой.
        if cid not in rule_categories:
            llm_ok = llm_score >= float(settings.risk_llm_add_min_confidence)
            # Бытовая омонимия: LLM тоже ошибается («перевёл маме 5 тысяч»
            # → financial_scheme, «выиграл в лотерею» → gambling). Если
            # категорию не подтвердил ни словарь, ни GLiNER, ни эмбеддинги,
            # бытовой маркер из политики отменяет вердикт.
            if llm_ok and not (embed_score > 0.0 and gliner_score > 0.0):
                if any(
                    risk_rules.benign_context(cid, texts[index])
                    for index in llm_bucket
                ):
                    llm_ok = False
            if not (embed_score > 0.0 and gliner_score > 0.0) and not llm_ok:
                continue
            # Если LLM видел подтверждающие сообщения и ни одного не признал
            # речью автора (third/topic/warning/victim/none) — модельная
            # догадка отменяется. Словарные категории это не касается:
            # «купил закладку» LLM может не знать, но словарь уже доказал.
            if llm_results:
                confirmed = (
                    set(embed_bucket) | set(gliner_bucket) | set(llm_bucket)
                )
                seen = {index for index in confirmed if index in llm_results}
                own = {index for index in confirmed if index in llm_bucket}
                if seen and not own:
                    continue
        guard_signal: float | None = None
        if guard_results:
            confirmed = set(embed_bucket) | set(gliner_bucket) | set(llm_bucket)
            labels = {
                guard_results[index]["label"]
                for index in confirmed
                if index in guard_results
            }
            if labels:
                # Safe-вето только для категорий вне словаря: guard не знает
                # про личное употребление и иначе отменил бы «купил закладку».
                if cid not in rule_categories and labels <= {"Safe"}:
                    continue
                guard_signal = (
                    1.0 if "Unsafe" in labels
                    else 0.5 if "Controversial" in labels
                    else 0.0
                )
        if embed_score <= 0.0 and gliner_score <= 0.0 and llm_score <= 0.0:
            # Словарь нашёл термин, но ни один слой его не подтвердил.
            continue

        # Вес слоя, который дал сигнал, входит в знаменатель: один сильный
        # сигнал не должен разбавляться «пустым» соседним слоем.
        weight_embed = float(settings.risk_embed_weight) if embed_score > 0 else 0.0
        weight_gliner = float(settings.risk_gliner_weight) if gliner_score > 0 else 0.0
        weight_llm = float(settings.risk_llm_weight) if llm_score > 0 else 0.0
        total_weight = weight_embed + weight_gliner + weight_llm
        if total_weight <= 0:
            continue
        confidence = (
            weight_embed * embed_score
            + weight_gliner * gliner_score
            + weight_llm * llm_score
        ) / total_weight

        # Цитаты — только из слоёв, которые подтвердили категорию. Текст,
        # найденный словарём и не подтверждённый, доказательством не является.
        # При равном score сначала идут сообщения, которые сами были основанием
        # кандидата (словарь/эмбеддинги): иначе сегментная раскладка ставит
        # в цитаты случайные реплики эпизода («О», «База»).
        support = set(candidate_set) | set(embed_bucket) | set(llm_bucket)
        evidence_items: list[tuple[float, str]] = []
        for index, score in sorted(embed_bucket.items(), key=lambda kv: -kv[1])[:2]:
            evidence_items.append((float(score), texts[index][:220]))
        ranked_gliner = sorted(
            gliner_bucket.items(),
            key=lambda kv: (-kv[1], 0 if kv[0] in support else 1, int(kv[0])),
        )
        for index, score in ranked_gliner[:2]:
            evidence_items.append((float(score), texts[index][:220]))
        # Цитата LLM уже проверена на точную подстроку сообщения.
        for index, score in sorted(llm_bucket.items(), key=lambda kv: -kv[1])[:2]:
            quote = llm_quotes.get(cid, {}).get(index, "").strip()
            if quote:
                evidence_items.append((float(score), quote))
        # Дедуп по цитате, порядок — по убыванию вклада.
        seen: set[str] = set()
        evidence: list[str] = []
        for _weight, quote in evidence_items:
            quote = (quote or "").strip()
            if not quote or quote in seen:
                continue
            seen.add(quote)
            evidence.append(quote[:220])
            if len(evidence) >= int(settings.risk_evidence_limit):
                break

        # Упоминания — подтверждённые сообщения, бывшие основанием кандидата.
        # Если таких нет (scan_all увидел риск без словарного термина), берём
        # все подтверждённые: честнее показать больше, чем потерять вердикт.
        gliner_support = {index for index in gliner_bucket if index in support}
        mentioned: set[int] = (
            set(embed_bucket)
            | set(llm_bucket)
            | (gliner_support or set(gliner_bucket))
        )
        mentions = len(mentioned)

        confidence = _clamp_confidence(confidence)
        if not evidence:
            confidence = _clamp_confidence(confidence * _NO_EVIDENCE_FACTOR)
        if confidence < float(settings.risk_confidence_threshold):
            continue

        signals = {
            "rules": round(rules_score, 3),
            "embed": round(embed_score, 3),
            "gliner": round(gliner_score, 3),
        }
        if llm_score > 0:
            signals["llm"] = round(llm_score, 3)
        if guard_signal is not None:
            signals["guard"] = round(float(guard_signal), 3)
        results.append(
            {
                "category": cid,
                "name": str(meta.get("name") or cid),
                "severity": str(meta.get("severity") or "medium"),
                "confidence": round(confidence, 3),
                "mentions": int(mentions),
                "evidence": evidence,
                "signals": signals,
                # Версия промпта — часть разбора: по ней видно, каким
                # промптом получен вклад LLM, и можно ли сравнивать вердикты.
                "llmPrompt": (
                    sorted(llm_prompt_versions)[-1] if llm_prompt_versions else ""
                )
                if llm_score > 0
                else "",
                "legalBasis": str(meta.get("legalBasis") or ""),
            }
        )

    results.sort(key=lambda item: -item["confidence"])
    return results[: int(settings.risk_max_categories)]


__all__ = ["analyze_risk"]
