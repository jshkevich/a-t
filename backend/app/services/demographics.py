"""Демография: пол и возраст. Только морфология и правила, без моделей.

Политика модуля (AGENTS.md, запрет fallback): каждый вердикт либо подтверждён
правилом высокой точности, либо честно «Не определено». Второй decision-слой
не подключается — раньше им был Laya, и он на этой задаче выдавал уверенные
неверные ответы (например, на «мне 101 год» отвечал «Подросток»).

Пол определяется грамматическим родом форм прошедшего времени и кратких
причастий в сообщениях от первого лица: см. app.nlp.gender. Морфология
точнее любой модели zero-shot, потому что различает говорящего по свойству
языка, а не по оценке текста.

Возраст — только явные маркеры: число («мне 22») или однозначные признаки
жизненного этапа (школа / университет / работа / пенсия). Косвенные признаки
не додумываются: без маркера возраст не определяется вовсе.
"""

from __future__ import annotations

import logging
import re

from datetime import date

from app.nlp.gender import (
    AUTHOR_WEIGHT,
    explicit_matches,
    gender_report,
)
from app.services.laya_decide import message_text

logger = logging.getLogger(__name__)

_MALE = "Мужской"
_FEMALE = "Женский"
_UNKNOWN_GENDER = "Не определен"

# Пороги уверенности пола. Смысл: чем больше форм и чем чище их соотношение,
# тем надёжнее вывод.
#
# Пороги заданы в ВЕСАХ, а не в количествах: форма автора весит 3.0, чужая
# речь 0.5 (см. app.nlp.gender). Минимум 2.0 — это либо одна форма автора,
# либо четыре формы третьего лица. Та же граница, что была в прежней
# spaCy-реализации (`m_score + f_score < 2`).
GENDER_MIN_WEIGHT = 2.0
# Ниже этого преимущества вердикт не выносится: сигнал слабее шума.
GENDER_MIN_RATIO = 0.6
GENDER_EXPLICIT_CONFIDENCE = 0.92

# ---------------------------------------------------------------------------
# Возраст: категории по жизненным этапам.
#
# Шкала не пересекается (в прежней «25» попадал и в «Молодой (18-25)», и в
# «Взрослый (25-45)», что делало подписи неоднозначными) и границы выбраны
# так, чтобы различать не возраст как число, а положение в жизни: учёба,
# первая работа, семья и дети, зрелость, пенсия.
# ---------------------------------------------------------------------------
AGE_BANDS: tuple[tuple[int, int, str], ...] = (
    (14, 17, "Подросток (14-17)"),
    (18, 24, "Молодой (18-24)"),
    (25, 34, "Начало карьеры (25-34)"),
    (35, 44, "Зрелый (35-44)"),
    (45, 59, "Старший (45-59)"),
    (60, 100, "Пожилой (60+)"),
)

AGE_ABSENT = "Не определен"

# Число вне осмысленного диапазона («мне 5», «мне 101») — шутка или опечатка,
# а не сигнал возраста. Верхняя граница 100, а не больше: трёхзначный возраст
# в переписке надёжным признаком не является.
AGE_MIN_VALID = 14
AGE_MAX_VALID = 100


def _age_band(age_num: int) -> tuple[str, float] | None:
    if not AGE_MIN_VALID <= age_num <= AGE_MAX_VALID:
        return None
    for low, high, label in AGE_BANDS:
        if low <= age_num <= high:
            return label, 0.95
    return None


# ---------------------------------------------------------------------------
# Пол
# ---------------------------------------------------------------------------


def gender_debug_report(text: str) -> dict:
    """Раскладка вердикта пола для ответа API (schema.GenderDebug).

    Считается всегда, независимо от того, вынесен вердикт или нет: если
    пол определён неверно, по этой раскладке видно, какие слова и в каких
    клаузах дали вес каждой стороне.

    Источник определяется здесь же, а не передаётся снаружи: вердикт мог
    прийти из морфологии, и если подставить в поле «explicit» итоговый
    пол, разбор будет врать именно в том случае, ради которого он нужен.
    """
    report = gender_report(text or "")
    matches = explicit_matches(text or "")
    forms = list(report.get("forms") or [])
    for phrase, gender in matches:
        forms.append({
            "word": phrase.strip(),
            "clause": phrase.strip()[:160],
            "weight": AUTHOR_WEIGHT,
            "gender": "Мужской" if gender == "masc" else "Женский",
            "author": True,
        })
    forms.sort(key=lambda item: -item["weight"])

    masc, femn = report.get("masc", 0.0), report.get("femn", 0.0)
    for _phrase, gender in matches:
        if gender == "masc":
            masc += AUTHOR_WEIGHT
        else:
            femn += AUTHOR_WEIGHT
    total = masc + femn

    if matches:
        source = "morphology+explicit"
    elif report.get("total", 0.0) > 0:
        source = "morphology"
    else:
        source = "none"

    return {
        "source": source,
        "mascScore": round(masc, 2),
        "femaleScore": round(femn, 2),
        "totalScore": round(total, 2),
        "authorForms": sum(1 for form in forms if form.get("author")),
        "thirdPartyForms": sum(1 for form in forms if not form.get("author")),
        "forms": forms[:12],
        "skipped": list(report.get("skipped") or [])[:12],
        "explicitMatches": [
            {"phrase": phrase.strip(),
             "gender": "Мужской" if gender == "masc" else "Женский"}
            for phrase, gender in matches[:12]
        ],
    }


def _gender_scores(text: str) -> tuple[float, float]:
    """(вес мужской стороны, вес женской стороны) по всем сигналам.

    Самоопределение («я девушка», «я замужем») больше не переключатель, а
    обычный взвешенный сигнал: одно такое совпадение даёт столько же, сколько
    форма глагола от первого лица. Иначе единственное «я жена» в тексте
    перебивало несколько тысяч форм прошедшего времени и пол определялся
    наоборот.
    """
    report = gender_report(text or "")
    masc = report.get("masc", 0.0)
    femn = report.get("femn", 0.0)
    for _phrase, gender in explicit_matches(text or ""):
        if gender == "masc":
            masc += AUTHOR_WEIGHT
        else:
            femn += AUTHOR_WEIGHT
    return masc, femn


def _detect_gender_smart(messages: list) -> tuple[str, float]:
    """(пол, confidence). Без сигнала — честный «Не определен».

    Сигналы:
    1. Грамматический род форм прошедшего времени с привязкой к подлежащему:
       форма автора («я сказала») весит в 6 раз больше чужой речи
       («моя жена сказала»).
    2. Явное самоопределение («я парень», «я замужем») — тот же вес, что и
       форма автора, но не перебивает морфологию.

    Отбор сообщений с «я» здесь НЕ применяется: формы третьих лиц встречаются
    и внутри сообщений автора («я видел, как она работала»), поэтому привязка
    решается по клаузам, а не по сообщениям.
    """
    texts = [message_text(message) for message in (messages or [])]
    texts = [text for text in texts if text.strip()]
    if not texts:
        return _UNKNOWN_GENDER, 0.0

    full = "\n".join(texts)
    try:
        masc, femn = _gender_scores(full)
    except Exception:
        logger.exception("Morphological gender detection failed")
        return _UNKNOWN_GENDER, 0.0

    total = masc + femn
    if total < GENDER_MIN_WEIGHT:
        return _UNKNOWN_GENDER, 0.0
    if masc == femn:
        return _UNKNOWN_GENDER, 0.0

    ratio = max(masc, femn) / total
    if ratio < GENDER_MIN_RATIO:
        return _UNKNOWN_GENDER, 0.0
    winner = _MALE if masc > femn else _FEMALE
    # Confidence — доля веса победившей стороны, а не константа: так вердикт
    # показывает, насколько сигнал силён, и его можно откалибровать позже
    # на реальной разметке (AGENTS.md §7 п.7).
    return winner, round(ratio, 2)


# ---------------------------------------------------------------------------
# Возраст
# ---------------------------------------------------------------------------

_AGE_NUM_RE = re.compile(
    r"(?i)(?:^|[\s(])мне\s+(?:уже\s+|исполнилось\s+|стукнуло\s+)?"
    r"(\d{1,3})(?:\s*(?:лет|год|года|годик|годиков|годков|л\.)?)(?:[\s).,!?]|$)"
)
_AGE_LITERAL_RE = re.compile(
    r"(?i)\bя\s+(\d{1,2})\s*[-–]?\s*летн(?:ий|яя|ее|ие)\b"
)

# Признаки жизненного этапа: (категория, шаблон, вес).
#
# Вес отражает СПЕЦИФИЧНОСТЬ маркера, а не частотность. Прежняя схема брала
# первое совпадение по порядку, из-за чего «сын женился» перебивал «мои дети
# в школе» только потому, что стоял в кортеже раньше.
#
#   3.0 — маркер однозначно привязывает к этапу, вне соседних категорий;
#   1.5 — сильно характерно, но встречается и рядом по возрасту;
#   0.8 — типично для этапа, бывает и в соседних;
#   0.3 — нейтральная активность, лишь слегка наклоняет (дача, повышение).
#
# Повтор одного маркера учитывается до _AGE_MARKER_REPEAT_CAP: десять слов
# «студент» в одной переписке не должны весить десять раз больше одного.
_AGE_MARKER_REPEAT_CAP = 3
AGE_MIN_WEIGHT = 0.8
# Настоящая ничья (например, «мои внуки» без других признаков) — это
# отсутствие сигнала, а не вердикт: при 50/50 лучше не определять вовсе.
AGE_MIN_SHARE = 0.55

_AGE_MARKERS: tuple[tuple[str, str, float], ...] = (
    # --- Подросток (14-17) ---
    ("Подросток (14-17)", r"(?:пишу|готовлюсь\s+к|сдаю)\s+егэ", 3.0),
    ("Подросток (14-17)", r"я\s+в\s+\d{1,2}\s+классе|перешел\s+в\s+\d{1,2}\s+класс", 3.0),
    # «Одноклассники» бывают и у взрослого, который вспоминает школу, —
    # поэтому слабый вес. «Школьник» — только про себя: иначе «мой сын
    # школьник» делал автора подростком.
    ("Подросток (14-17)", r"\b(?:мои\s+)?одноклассник", 0.8),
    ("Подросток (14-17)", r"\bя\s+(?:ещё\s+)?школьн(?:ик|ица)\b", 2.0),
    ("Подросток (14-17)", r"задали\s+домашку|уроки\s+задал|решаю\s+домашк|сижу\s+на\s+уроках", 1.0),

    # --- Молодой (18-24) ---
    ("Молодой (18-24)", r"я\s+на\s+\d\s+курсе|учусь\s+на\s+\d\s+курсе", 3.0),
    ("Молодой (18-24)", r"пишу\s+курсач|дипломная\s+работа|защит(?:а|у)\s+диплома", 2.5),
    ("Молодой (18-24)", r"\bодногруппник|моя\s+зачетк|моя\s+стипенди", 1.5),
    # «Студент», «общежитие», «универ» без первого лица описывают и ребёнка
    # автора: «мой сын студент» не делает автора 20-летним.
    ("Молодой (18-24)", r"\bя\s+студент(?:ка)?\b|\bпишу\s+курсовую\b", 2.0),
    ("Молодой (18-24)", r"\bя\s+.*(?:общежити|общаг)|\bживу\s+в\s+(?:общежити|общаг)", 1.5),
    ("Молодой (18-24)", r"сессия\s+скоро|сессия\s+сдаю|защищаю", 1.0),
    ("Молодой (18-24)", r"\bя\s+(?:учусь\s+)?в\s+универ(?:е|ситете)|\bпоступил[а]?\s+в\s+универ", 1.5),

    # --- Начало карьеры (25-34) ---
    ("Начало карьеры (25-34)", r"первый\s+рабочий\s+день|начал(?:а)?\s+работать", 2.5),
    ("Начало карьеры (25-34)|Зрелый (35-44)", r"\bдекрет|первый\s+реб[её]нок|родил[ао]\s+реб[её]нка", 2.0),
    ("Начало карьеры (25-34)", r"первая\s+квартира|переезд\s+в\s+свою", 1.5),
    # Повышение и ипотека бывают и в 27, и в 40 — один шаг не выбираем.
    ("Начало карьеры (25-34)|Зрелый (35-44)", r"повышен(?:ие|ия|ился|илась)|зарплата\s+раст[её]т", 0.8),
    ("Начало карьеры (25-34)|Зрелый (35-44)", r"\bипотек", 1.5),
    ("Начало карьеры (25-34)", r"устроил(?:а)?\s+(?:в|на)\s+(?:новую\s+)?(?:работу|компан)", 0.5),

    # --- Зрелый (35-44) ---
    ("Зрелый (35-44)", r"мои\s+дети\s+в\s+школе|школьник(?:а)?\s+у\s+меня\s+в\s+классе", 2.5),
    ("Зрелый (35-44)", r"родительск(?:ое|ие|ая)\s+(?:собрание|встреч)", 2.0),
    # Руководящая должность не привязывает к одному этапу: тимлид бывает и
    # в 27, и в 50. Поэтому вес идёт в две соседние категории, а не в одну.
    ("Зрелый (35-44)|Старший (45-59)", r"управляю\s+(?:команд|отдел)|мой\s+отдел|мой\s+бизнес", 1.5),
    ("Зрелый (35-44)|Старший (45-59)", r"карьерный\s+рост|должность|директор", 1.0),
    ("Зрелый (35-44)|Старший (45-59)", r"\bменеджер", 0.8),
    ("Зрелый (35-44)|Старший (45-59)", r"начальник", 0.8),

    # --- Старший (45-59) ---
    ("Старший (45-59)", r"мои\s+дети\s+в\s+универ(?:е|се)|мои\s+дети\s+студент", 2.5),
    # Внуки — маркер, общий для 45-59 и 60+: иметь внуков можно и в 45, и в
    # 65. Он не решает в одиночку ни одну из двух категорий, поэтому весит
    # в обеих поровну и при отсутствии других признаков даёт честное
    # «Не определено», а не случайный выбор.
    ("Старший (45-59)|Пожилой (60+)", r"мои\s+внуки|мой\s+внук|моя\s+внучка", 1.5),
    ("Старший (45-59)", r"сын\s+женил(?:ся|ась)|дочь\s+вышла\s+замуж", 1.5),
    ("Старший (45-59)", r"почти\s+пенсия|скоро\s+на\s+пенси|до\s+пенсии", 1.5),
    ("Старший (45-59)", r"вышел\s+на\s+пенси|вышла\s+на\s+пенси", 0.5),

    # --- Пожилой (60+) ---
    ("Пожилой (60+)", r"я\s+на\s+пенси|я\s+пенсионер", 3.0),
    ("Пожилой (60+)", r"\bя\s+получил(?:а)?\s+пенси|приходится\s+лечиться|вста(?:л|ла)\s+на\s+уч[её]т", 2.5),
    # Дача бывает и у 35-летнего: слабый наклон, а не признак пенсии.
    ("Зрелый (35-44)|Старший (45-59)|Пожилой (60+)", r"\bдач(?:а|и)\b", 0.4),
    ("Пожилой (60+)", r"по\s+здоровью\s+не\s+хочу|врач\s+запретил", 1.0),
)

_COMPILED_AGE_MARKERS = tuple(
    (label, re.compile(pattern, re.IGNORECASE), weight)
    for label, pattern, weight in _AGE_MARKERS
)


def age_report(text: str) -> dict:
    """Разбор вердикта возраста: вес по каждой категории.

    Считается суммарно по ВСЕМ маркеры, а не «первое совпадение». Вердикт
    выносится по набравшей вес категории, если её доля достаточно велика.

    Категория в маркере может быть составной («A|B»): так помечаются признаки,
    одинаково свойственные двум соседним этапам. Они не решают задачу в
    одиночку, но складываются с более специфичными признаками.

    Возвращает и раскладку, чтобы вердикт можно было оспорить по цифрам.
    """
    scores: dict[str, float] = {}
    hits: list[dict] = []
    for label, pattern, weight in _COMPILED_AGE_MARKERS:
        found = min(len(pattern.findall(text or "")), _AGE_MARKER_REPEAT_CAP)
        if not found:
            continue
        gained = weight * found
        for single in label.split("|"):
            scores[single] = scores.get(single, 0.0) + gained
        hits.append({"marker": pattern.pattern[:40], "band": label,
                     "count": found, "weight": round(gained, 2)})

    total = sum(scores.values())
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    return {
        "scores": {label: round(score, 2) for label, score in scores.items()},
        "total": round(total, 2),
        "best": ranked[0][0] if ranked else AGE_ABSENT,
        "bestScore": round(ranked[0][1], 2) if ranked else 0.0,
        "share": round(ranked[0][1] / total, 2) if total else 0.0,
        "hits": sorted(hits, key=lambda hit: -hit["weight"])[:12],
    }


# ---------------------------------------------------------------------------
# Возраст по событиям: годы, стаж, армия, дети, брак.
#
# Категории по маркерам ошибаются на один шаг: «директор» бывает и в 27, и в
# 55, а «мои дети в школе» — и в 30, и в 50. Там, где в тексте есть число или
# год, возраст считается точнее: «в 2015 закончил школу» — это 27–30 лет на
# дату переписки, а не «Начало карьеры» потому, что так захотел маркер.
#
# Каждое событие даёт интервал, а не точку: человек мог окончить школу в 16
# или 19. Интервалы складываются в гистограмму 14–100, вердикт — по
# взвешенной медиане. Противоречивые события (школа в 2024 и «я на пенсии»)
# дают честное «Не определено», а не среднее между 18 и 70.
# ---------------------------------------------------------------------------

_AGE_EVENT_MIN_WEIGHT = 1.5
_AGE_EVENT_CONFLICT_GAP = 12
# Два события, которые не пересекаются и разнесены больше чем на 4 года,
# не могут быть оба про одного человека: «школа в 2015» и «20 лет стажа»
# дают 27–30 и 38–50, и медиана между ними — не возраст, а ошибка.
_AGE_EVENT_PAIR_GAP = 4

_CLAUSE_SPLIT_RE = re.compile(r"[.!?;\n]")
_OTHER_SUBJECT_RE = re.compile(
    r"(?i)\b(?:сын|дочь|сына|дочери|брат|сестра|муж|жена|мужа|жены|"
    r"он|она|они|отец|мать|папа|мама|родители|друг|подруга|коллега|"
    r"начальник|ребенок|ребёнок|дети|сыновья|дочки)\b"
)


def _author_clause(text: str, start: int) -> bool:
    """Относится ли событие к автору, а не к родственнику.

    «В 2015 закончил школу» — автор. «Сын в 2015 закончил школу» — сын, и
    приписывать его возраст автору нельзя. Смотрим клаузу до события: если
    там есть третье лицо и нет «я», событие чужое.
    """
    prefix = (text or "")[max(0, start - 90) : start]
    boundary = 0
    for match in _CLAUSE_SPLIT_RE.finditer(prefix):
        boundary = match.end()
    clause = prefix[boundary:]
    if _OTHER_SUBJECT_RE.search(clause) and not re.search(r"(?i)\b(?:я|мы)\b", clause):
        return False
    return True


def _reference_year_from_messages(messages: list) -> int:
    """Год последнего сообщения: возраст по событиям считается на него."""
    latest = None
    try:
        from app.importer.telegram_export import parse_message_date

        for message in messages or []:
            if not isinstance(message, dict):
                continue
            parsed = parse_message_date(message.get("date", ""))
            if parsed is not None and (latest is None or parsed > latest):
                latest = parsed
    except Exception:
        latest = None
    return latest.year if latest is not None else date.today().year


def explicit_age_years(text: str) -> int | None:
    """Явный возраст от первого лица: «мне 34», «я 17-летний»."""
    for pattern in (_AGE_NUM_RE, _AGE_LITERAL_RE):
        for match in pattern.finditer(text or ""):
            try:
                years = int(match.group(1))
            except (TypeError, ValueError):
                continue
            if AGE_MIN_VALID <= years <= AGE_MAX_VALID:
                return years
    return None


def age_events_report(text: str, reference_year: int | None = None) -> dict:
    """Интервалы возраста по событиям и взвешенная медиана.

    Возвращает `years=None`, если событий мало, они противоречат друг другу
    или относятся к родственникам. Это не ошибка: тогда работает старый
    разбор по маркерам.
    """
    source = str(text or "")
    year = int(reference_year or date.today().year)
    signals: list[dict] = []

    def add(name: str, low: float, high: float, weight: float, quote: str = "") -> None:
        lo = max(AGE_MIN_VALID, int(round(low)))
        hi = min(AGE_MAX_VALID, int(round(high)))
        if lo > hi:
            return
        signals.append(
            {
                "name": name,
                "low": lo,
                "high": hi,
                "weight": round(float(weight), 2),
                "quote": str(quote or "")[:120],
            }
        )

    # Год окончания школы/вуза/колледжа.
    for match in re.finditer(
        r"(?i)\bв\s+((?:19|20)\d{2})\s*(?:году)?\s+"
        r"(?:я\s+)?(?:закончил[а]?|окончил[а]?)\s+"
        r"(школ\w*|универ\w*|институт\w*|техникум\w*|колледж\w*|училищ\w*)",
        source,
    ):
        if not _author_clause(source, match.start()):
            continue
        grad_year = int(match.group(1))
        age_at_grad = year - grad_year
        if age_at_grad < 0:
            continue
        place = match.group(2).lower()
        if place.startswith("школ"):
            add("окончил школу", age_at_grad + 16, age_at_grad + 19, 3.0, match.group(0))
        elif place.startswith(("универ", "институт")):
            add("окончил вуз", age_at_grad + 21, age_at_grad + 25, 3.0, match.group(0))
        else:
            add("окончил колледж", age_at_grad + 19, age_at_grad + 23, 2.5, match.group(0))

    # «N лет назад закончил …».
    for match in re.finditer(
        r"(?i)\b(\d{1,2})\s+лет\s+назад\s+(?:я\s+)?"
        r"(?:закончил[а]?|окончил[а]?)\s+"
        r"(школ\w*|универ\w*|институт\w*|техникум\w*|колледж\w*|училищ\w*)",
        source,
    ):
        if not _author_clause(source, match.start()):
            continue
        ago = int(match.group(1))
        place = match.group(2).lower()
        if place.startswith("школ"):
            add("окончил школу", ago + 16, ago + 19, 3.0, match.group(0))
        elif place.startswith(("универ", "институт")):
            add("окончил вуз", ago + 21, ago + 25, 3.0, match.group(0))
        else:
            add("окончил колледж", ago + 19, ago + 23, 2.5, match.group(0))

    # Учёба автора: класс школы или курс вуза.
    for match in re.finditer(r"(?i)\bя\s+в\s+(\d{1,2})\s+классе", source):
        grade = int(match.group(1))
        if 1 <= grade <= 11:
            add("класс школы", grade + 6, grade + 8, 3.0, match.group(0))
    for match in re.finditer(r"(?i)\bя\s+на\s+(\d)\s+курсе", source):
        course = int(match.group(1))
        if 1 <= course <= 6:
            add("курс вуза", course + 16, course + 19, 3.0, match.group(0))

    # Стаж и работа.
    for match in re.finditer(
        r"(?i)\b(?:стаж|опыт\s+работы)\s+(?:уже\s+)?(\d{1,2})\s*(?:год|года|лет)",
        source,
    ):
        if not _author_clause(source, match.start()):
            continue
        tenure = int(match.group(1))
        add("стаж", tenure + 18, tenure + 25, 1.5, match.group(0))
    for match in re.finditer(
        r"(?i)\bработаю\s+(?:уже\s+)?(\d{1,2})\s*(?:год|года|лет)", source
    ):
        if not _author_clause(source, match.start()):
            continue
        tenure = int(match.group(1))
        add("работаю", tenure + 18, tenure + 30, 1.5, match.group(0))
    for match in re.finditer(r"(?i)\bработаю\s+с\s+((?:19|20)\d{2})", source):
        if not _author_clause(source, match.start()):
            continue
        tenure = year - int(match.group(1))
        if tenure >= 0:
            add("работаю с года", tenure + 18, tenure + 30, 1.5, match.group(0))

    # Армия — только настоящее время: «служил в армии» может быть 20 лет
    # назад, и делать автора 20-летним нельзя.
    for match in re.finditer(
        r"(?i)\b(?:я\s+служу\s+в\s+армии|я\s+в\s+армии|сейчас\s+в\s+армии|"
        r"срочная\s+служба|прохожу\s+службу)\b",
        source,
    ):
        if _author_clause(source, match.start()):
            add("армия", 18, 27, 1.5, match.group(0))

    # Пенсия автора.
    if re.search(r"(?i)\bя\s+(?:уже\s+)?(?:на\s+)?пенси(?:и|онер|онерка)", source):
        add("пенсия", 58, 75, 4.0, "я на пенсии")

    # Дети: возраст, класс или год рождения дают диапазон возраста родителя.
    for match in re.finditer(
        r"(?i)\b(?:сын|дочь|сыну|дочери|ребенок|ребёнок|ребёнку|ребёнка)"
        r"\D{0,25}?(\d{1,2})\s*(?:год|года|лет)",
        source,
    ):
        child_age = int(match.group(1))
        if 0 <= child_age <= 60:
            add("возраст ребёнка", child_age + 18, child_age + 45, 1.5, match.group(0))
    for match in re.finditer(
        r"(?i)\b(?:сын|дочь|ребенок|ребёнок)\D{0,25}?(\d{1,2})\s*класс", source
    ):
        grade = int(match.group(1))
        if 1 <= grade <= 11:
            child_age = grade + 6
            add("класс ребёнка", child_age + 18, child_age + 42, 1.5, match.group(0))
    for match in re.finditer(
        r"(?i)\b(?:сын|дочь|ребенок|ребёнок)\D{0,25}?(?:родился|родилась)\s+в\s+((?:19|20)\d{2})",
        source,
    ):
        child_age = year - int(match.group(1))
        if 0 <= child_age <= 60:
            add("год рождения ребёнка", child_age + 18, child_age + 45, 1.5, match.group(0))

    # Брак: «женат 10 лет» / «женаты с 2015».
    for match in re.finditer(
        r"(?i)\b(?:женат|замужем)\s+(?:уже\s+)?(\d{1,2})\s*(?:год|года|лет)",
        source,
    ):
        years = int(match.group(1))
        add("брак", years + 20, years + 30, 1.0, match.group(0))
    for match in re.finditer(r"(?i)\bженаты\s+с\s+((?:19|20)\d{2})", source):
        years = year - int(match.group(1))
        if years >= 0:
            add("брак", years + 20, years + 30, 1.0, match.group(0))

    if not signals:
        return {
            "years": None,
            "low": None,
            "high": None,
            "confidence": 0.0,
            "totalWeight": 0.0,
            "signals": [],
            "note": "",
        }

    # Парные противоречия: события не пересекаются и оба весомые.
    for index, first in enumerate(signals):
        for second in signals[index + 1 :]:
            if min(first["weight"], second["weight"]) < 1.5:
                continue
            separated = (
                first["high"] < second["low"] - _AGE_EVENT_PAIR_GAP
                or second["high"] < first["low"] - _AGE_EVENT_PAIR_GAP
            )
            if separated:
                return {
                    "years": None,
                    "low": None,
                    "high": None,
                    "confidence": 0.0,
                    "totalWeight": round(
                        sum(signal["weight"] for signal in signals), 2
                    ),
                    "signals": signals,
                    "note": "События в переписке противоречат друг другу.",
                }

    weights = [0.0] * (AGE_MAX_VALID + 1)
    total = 0.0
    for signal in signals:
        span = signal["high"] - signal["low"] + 1
        per_year = signal["weight"] / span
        for age in range(signal["low"], signal["high"] + 1):
            weights[age] += per_year
        total += signal["weight"]

    # Противоречия: два раздельных облака с большим разрывом. Среднее между
    # «школа в 2024» и «на пенсии» было бы бессмысленным.
    nonzero = [age for age in range(AGE_MIN_VALID, AGE_MAX_VALID + 1) if weights[age] > 1e-9]
    for left, right in zip(nonzero, nonzero[1:]):
        if right - left >= _AGE_EVENT_CONFLICT_GAP:
            left_weight = sum(weights[AGE_MIN_VALID : left + 1])
            right_weight = sum(weights[right:])
            if min(left_weight, right_weight) >= 0.25 * total:
                return {
                    "years": None,
                    "low": None,
                    "high": None,
                    "confidence": 0.0,
                    "totalWeight": round(total, 2),
                    "signals": signals,
                    "note": "События в переписке противоречат друг другу.",
                }

    if total < _AGE_EVENT_MIN_WEIGHT:
        return {
            "years": None,
            "low": None,
            "high": None,
            "confidence": 0.0,
            "totalWeight": round(total, 2),
            "signals": signals,
            "note": "Событий слишком мало для оценки возраста.",
        }

    def percentile(q: float) -> int:
        threshold = total * q
        running = 0.0
        for age in range(AGE_MIN_VALID, AGE_MAX_VALID + 1):
            running += weights[age]
            if running >= threshold:
                return age
        return AGE_MAX_VALID

    median = percentile(0.5)
    low = percentile(0.25)
    high = percentile(0.75)
    window = sum(weights[max(AGE_MIN_VALID, median - 5) : min(AGE_MAX_VALID, median + 5) + 1])
    concentration = window / total if total else 0.0
    confidence = round(
        min(0.9, 0.35 + 0.45 * concentration + 0.1 * min(1.0, total / 6.0)), 2
    )
    return {
        "years": median,
        "low": low,
        "high": high,
        "confidence": confidence,
        "totalWeight": round(total, 2),
        "signals": signals,
        "note": "",
    }


def _detect_age_by_rubert(messages: list) -> tuple[str, float]:
    """(категория возраста, confidence). Без сигнала — не определяем.

    Название функции сохранено для совместимости вызовов и тестов, хотя
    ни RuBERT, ни какая-либо модель здесь больше не участвует.

    Приоритет: явный возраст → события (год окончания, стаж, армия, дети) →
    признаки этапов. События сильнее маркеров: они дают число, а не рубрику.
    """
    if not messages:
        return AGE_ABSENT, 0.0

    texts = [message_text(message) for message in messages]
    full_text = " ".join(texts)
    reference_year = _reference_year_from_messages(messages)

    # 1. Явный возраст от первого лица — сильнейший сигнал.
    explicit = explicit_age_years(full_text)
    if explicit is not None:
        band = _age_band(explicit)
        if band:
            return band

    # 2. События: год окончания, стаж, армия, дети, брак.
    events = age_events_report(full_text, reference_year=reference_year)
    if events.get("years") is not None:
        band = _age_band(int(events["years"]))
        if band:
            return band[0], float(events["confidence"])
    elif events.get("note", "").startswith("События в переписке противоречат"):
        return AGE_ABSENT, 0.0

    # 3. Признаки жизненных этапов, накопленные по всем маркерам.
    report = age_report(full_text)
    if report["bestScore"] < AGE_MIN_WEIGHT:
        return AGE_ABSENT, 0.0
    if report["share"] < AGE_MIN_SHARE:
        return AGE_ABSENT, 0.0

    # Confidence — доля набранного веса: показывает, насколько сигнал чист.
    return report["best"], report["share"]

# ---------------------------------------------------------------------------
# Возраст из даты рождения в профиле (п.2 ТЗ)
# ---------------------------------------------------------------------------

_BIRTHDAY_DOTTED = re.compile(r"^(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{4})$")
_BIRTHDAY_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")


def parse_birthday(value: str) -> date | None:
    """Дата рождения из профиля. None — если года нет или формат незнаком.

    Поддерживаются два вида, которые реально встречаются в экспортах:
    «5.3.1990» (как собирает profile_history) и «1990-03-05» (ISO).
    Без года возраст не вычислим: «5 марта» — это дата, а не возраст.
    """
    text = str(value or "").strip()
    if not text:
        return None
    iso = _BIRTHDAY_ISO.match(text)
    if iso:
        year, month, day = (int(part) for part in iso.groups())
    else:
        dotted = _BIRTHDAY_DOTTED.match(text)
        if not dotted:
            return None
        day, month, year = (int(part) for part in dotted.groups())
    try:
        return date(year, month, day)
    except ValueError:
        return None


def gender_consistency_report(verdict: str, debug: dict | None) -> dict:
    """Найти формы противоположного рода от первого лица.

    Это детерминированная проверка до LLM: морфология уже знает, какие
    формы принадлежат автору, а какие — третьим лицам. Если вердикт
    «Мужской», а среди форм автора есть «сказала», это видно без модели.
    LLM добавляет объяснение (шутка, маскировка, цитата), но сам факт
    конфликта не должен теряться, если модель промолчала.
    """
    if not isinstance(debug, dict):
        return {}
    forms = [item for item in (debug.get("forms") or []) if item.get("author")]
    if not forms:
        return {}
    male = [item for item in forms if item.get("gender") == "Мужской"]
    female = [item for item in forms if item.get("gender") == "Женский"]
    if verdict == "Мужской" and female:
        direction = "male_verdict_female_forms"
        conflicting = female
    elif verdict == "Женский" and male:
        direction = "female_verdict_male_forms"
        conflicting = male
    else:
        return {}

    total_weight = sum(float(item.get("weight") or 0.0) for item in forms)
    conflict_weight = sum(float(item.get("weight") or 0.0) for item in conflicting)
    share = conflict_weight / total_weight if total_weight > 0 else 0.0
    quote = str(
        conflicting[0].get("clause") or conflicting[0].get("word") or ""
    ).strip()[:220]
    return {
        "mismatch": True,
        "direction": direction,
        "confidence": round(min(0.85, 0.45 + 0.5 * share), 2),
        "quote": quote,
        "note": (
            f"Форм противоположного рода от первого лица: {len(conflicting)} "
            f"из {len(forms)}. Это может быть шутка, цитата или намеренная "
            "смена рода — проверка LLM уточняет причину."
        ),
        "source": "morphology",
    }


def age_band_for_years(years: int) -> tuple[str, float] | None:
    """Публичная обёртка шкалы возрастов: (категория, вес) или None.

    Нужна LLM-слою и тестам: категория обязана считаться по той же шкале,
    что и маркеры, а не по второй копии границ в другом модуле.
    """
    try:
        return _age_band(int(years))
    except (TypeError, ValueError):
        return None


def age_from_birthday(birthday: str, reference: date | None = None) -> dict:
    """Возраст по дате рождения — факт из профиля, а не оценка по тексту.

    Возвращает пустой dict, если даты нет, год отсутствует или возраст вне
    осмысленного диапазона. Иначе: категория (та же шкала, что у маркеров),
    confidence 0.98, число лет и пометка, на какую дату считали.

    Почему reference, а не «сегодня»: профиль описывает переписку на дату
    экспорта, и возраст «на сегодня» менялся бы при повторном анализе того же
    чата. Берём дату последнего сообщения — она есть в данных и не плывёт.
    """
    born = parse_birthday(birthday)
    if born is None:
        return {}
    today = reference or date.today()
    years = today.year - born.year - (
        (today.month, today.day) < (born.month, born.day)
    )
    band = _age_band(years)
    if band is None:
        return {
            "age": "",
            "ageYears": years,
            "confidence": 0.0,
            "note": (
                f"Дата рождения даёт {years} лет — вне диапазона "
                f"{AGE_MIN_VALID}–{AGE_MAX_VALID}, вердикт не выносится."
            ),
        }
    label, _ = band
    return {
        "age": label,
        "ageYears": years,
        "confidence": 0.98,
        "note": (
            f"{years} лет на {today.isoformat()} — из даты рождения "
            f"в профиле, а не из текста."
        ),
    }
