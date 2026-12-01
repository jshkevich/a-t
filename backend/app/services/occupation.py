"""Занятость — извлечение из текста, без таксономии и без моделей.

Принцип: профессия берётся СОБСТВЕННЫМИ словами автора, а не выбирается из
заранее заданного списка. Словарь `occupations_list.json` для этого больше не
используется: закрытый перечень ограничивает результат теми профессиями,
которые кто-то заранее предположил, и выдаёт «не определено» там, где автор
написал что-то неожиданное.

Как это работает:

1. По тексту ищутся КОНСТРУКЦИИ самоуказания на работу: «я работаю …»,
   «моя работа — …», «по профессии …», «устроился в …», «окончил …» и т. п.
   Словарь здесь — не список профессий, а список грамматических зачин, то
   есть правила русского языка, а не перечень должностей.
2. Из найденных мест вырезается подстрока после зачины (1–4 значащих слова).
3. Кандидаты ранжируются по частоте и по длине: конкретное («врач-кардиолог»,
   «преподаватель английского») информативнее общего («работа»).
4. Вердикт выносится только при достаточной поддержке и явном преимуществе
   одного кандидата над остальными.

Модуль не гадает: без конструкции самоуказания занятость не определяется.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

from app.nlp.preprocess import get_morph, lemma_of, noun_lemma_of
from app.services.laya_decide import message_text
from app.services.text_utils import _clamp_confidence

logger = logging.getLogger(__name__)

_UNKNOWN = "Не определена (мало данных)"

# Конструкции самоуказания. ЗАЧИН — грамматика, а не профессия.
# Вес отражает силу свидетельства: прямое самообозначение («по профессии я
# врач») надёжнее упоминания работы вскользь («сегодня работаю»).
_REFERENCE_WEIGHTS: tuple[tuple[str, float], ...] = (
    (r"по\s+профессии\s+я\s+", 1.0),
    (r"по\s+профессии\s+", 0.9),
    (r"я\s*[:—-]\s*(?:врач|юрист|учител\w*|преподавател\w*|разработчик|дизайнер|инженер|"
     r"менеджер|программист|бухгалтер|фельдшер|медсестр\w*)\w*", 1.0),
    (r"моя\s+работа\s*[:—-]\s*", 0.8),
    (r"я\s+занимаюсь\s+", 0.7),
    (r"я\s+устроился\s+(?:в|на)\s+", 0.7),
    (r"я\s+устроилась\s+(?:в|на)\s+", 0.7),
    (r"устроился\s+(?:в|на)\s+", 0.6),
    (r"устроилась\s+(?:в|на)\s+", 0.6),
    (r"окончил\w*\s+(?:мед|пед|тех|физ|хим|биол|юрид|эконом)?(?:вуз|универ|институт|академ)\w*\s*", 0.7),
    (r"учусь\s+на\s+", 0.6),
    (r"учусь\s+(?:в|на)\s+", 0.5),
    (r"я\s+(?:уже\s+|давно\s+)?(?:работаю|работал|работала)\s+", 0.6),
    (r"я\s+работаю\s+", 0.6),
    (r"работаю\s+", 0.5),
)

_REFERRENCE_RE = re.compile(
    "|".join(f"(?:{pattern})" for pattern, _weight in _REFERENCE_WEIGHTS),
    re.IGNORECASE,
)

# Вес конструкции для конкретного совпадения: берём по самому «тяжёлому».
def _reference_weight(match_text: str) -> float:
    best = 0.0
    for pattern, weight in _REFERENCE_WEIGHTS:
        if re.match(pattern, match_text, re.IGNORECASE):
            best = max(best, weight)
    return best

# Слова, которые не являются названием занятости, а описывают процесс.
_STOP_HEADS = {
    "работа", "работать", "профессия", "профессия", "дело", "задача", "проект",
    "много", "немного", "сейчас", "раньше", "иногда", "иногда", "часто", "иногда",
    "уже", "давно", "теперь", "тогда", "после", "перед", "своя", "моя", "наша",
    "ваша", "их", "его", "ее", "том", "этом", "этом", "наш", "мой", "моей",
    "все", "всё", "там", "тут", "туда", "сюда", "меня", "тебя", "себя", "который",
}

# Слова, описывающие абстрактную сферу или метаданные учёбы/работы, а не
# профессию. «Срок обучения 5 лет» и «опыт работы 3 года» — не занятость:
# раньше «учусь на …» вырезало «срок обучения 5 лет» и профиль показывал
# это как профессию с уверенностью 66 %.
_SPHERE_HEADS = {
    "сфера", "область", "направление", "отрасль", "занятие", "курс",
    "срок", "обучение", "обученье", "стаж", "опыт", "график", "режим",
    "период", "длительность", "год", "месяц", "неделя", "день", "время",
}

# Места и организации: это не занятость. «учусь в универе» описывает
# место, а не должность, поэтому профиль получает честное «не определено».
_PLACE_HEADS = {
    "университет", "институт", "академия", "колледж", "школа", "гимназия",
    "лицей", "универ", "общага", "общежитие", "компания", "фирма", "офис",
    "банк", "клиника", "поликлиника", "больница", "школа", "завод", "предприятие",
    "работа", "проект",
}

# Головы, состоящие из цифр: «я учусь на 3 курсе» — не профессия.
_NUMERIC_RE = re.compile(r"^[\d\W_]+$")

_TAIL_RE = re.compile(r"[\s,.;:!?()\[\]«»\"'—-]+$")
_HEAD_RE = re.compile(r"^[\s,.;:!?()\[\]«»\"'—-]+")
# Граница клаузы: занятость кончается на запятой/точке, а не тянет за собой
# следующее сказуемое. Без этого «по профессии я врач, работаю в поликлинике»
# давало «врач работаю».
_CLAUSE_SPLIT_RE = re.compile(r"[,;.!?]")

# Предлоги, с которых начинается обстоятельство места/роли. Всё после них —
# не часть названия занятости («врачом в поликлинике» -> «врачом»).
_PREPOSITION_TAIL_RE = re.compile(
    r"\s+(?:в|во|на|по|для|от|у|с|к|за|как|при|про)\s+.*$", re.IGNORECASE
)

# Пороги решения. Ниже — вердикт не выносится.
MIN_CANDIDATE_HITS = 1
MIN_CANDIDATE_LENGTH = 3
MAX_CANDIDATE_WORDS = 4
MIN_CONFIDENCE = 0.45
# Во сколько раз кандидат-доминант должен превосходить второй, чтобы верить.
MIN_DOMINANCE = 1.0


def _slice_after_reference(text: str) -> list[tuple[str, float]]:
    """(подстрока, вес) после каждой конструкции самоуказания."""
    found: list[tuple[str, float]] = []
    for match in _REFERRENCE_RE.finditer(text or ""):
        tail = text[match.end(): match.end() + 80]
        cleaned = _TAIL_RE.sub("", tail).strip()
        if not cleaned:
            continue
        # Занятость кончается на границе клаузы: «врач, работаю в …» — это
        # профессия «врач», а не «врач работаю».
        cleaned = _CLAUSE_SPLIT_RE.split(cleaned, maxsplit=1)[0].strip()
        if not cleaned:
            continue
        # Обстоятельство места/роли отбрасываем: профессия — до предлога.
        cleaned = _PREPOSITION_TAIL_RE.sub("", cleaned).strip()
        if not cleaned:
            continue
        words = cleaned.split()
        found.append((" ".join(words[:MAX_CANDIDATE_WORDS]),
                      _reference_weight(match.group(0))))
    return found


def _normalize_candidate(fragment: str) -> tuple[str, str] | None:
    """(ключ, отображаемая форма) кандидата либо None.

    Ключ — лемма первого значащего слова, поэтому словоформы «врачом»,
    «врача», «врач» схлопываются в один кандидат. Отображаемая форма —
    по возможности именительный падеж: в профиле читается «врач», а не
    «врачом».
    """
    words = [word.strip(".,;:!?()«»\"'") for word in fragment.split()]
    words = [word for word in words if word]
    while words:
        if _NUMERIC_RE.match(words[0]):
            words.pop(0)
            continue
        lemma = lemma_of(words[0]).lower()
        if lemma in _STOP_HEADS or lemma in _SPHERE_HEADS or lemma in _PLACE_HEADS:
            words.pop(0)
            continue
        break
    if not words:
        return None

    head = words[0]
    lemma, is_noun = noun_lemma_of(head)
    # Название занятости — существительное. Глагол («моя работа: учить
    # детей») описывает задачи, а не должность, и в профиль не идёт.
    if not is_noun or lemma.lower() in _PLACE_HEADS:
        return None

    display = " ".join(words[:MAX_CANDIDATE_WORDS]).strip()
    if len(display) < MIN_CANDIDATE_LENGTH:
        return None
    return lemma.lower(), display


def collect_candidates(messages: list) -> dict[str, dict]:
    """{ключ: {display, weight, count}} по конструкциям самоуказания.

    Ключ — лемма первого значащего слова, поэтому словоформы «врачом»,
    «врача», «врач» схлопываются в один кандидат. Отображаемая форма — самая
    частая поверхностная запись, чтобы в отчёте звучало слово автора.
    """
    counts: dict[str, Counter] = {}
    weights: dict[str, float] = {}
    for message in messages or []:
        text = message_text(message).strip()
        if not text:
            continue
        for fragment, weight in _slice_after_reference(text):
            normalized = _normalize_candidate(fragment)
            if not normalized:
                continue
            key, display = normalized
            bucket = counts.setdefault(key, Counter())
            bucket[display] += 1
            # Сильнейшее свидетельство по кандидату, а не сумма: повторы
            # одной и той же формулировки не должны искусственно «удерживать»
            # вердикт так же, как независимые формулировки.
            weights[key] = max(weights.get(key, 0.0), weight)

    return {
        key: {
            "display": _pick_display(bucket),
            "count": sum(bucket.values()),
            "weight": weights.get(key, 0.0),
        }
        for key, bucket in counts.items()
    }


def _pick_display(bucket: Counter) -> str:
    """Отображаемая форма: именительный падеж, иначе самая частая.

    «я работаю врачом» даёт кандидата «врачом», но в профиле должно быть
    «врач». Именительный падеж берётся из того же набора словоформ, что уже
    встречались в тексте, поэтому это слово автора, а не догадка.
    """
    nominative = [form for form in bucket if _is_nominative(form)]
    if nominative:
        return max(nominative, key=lambda form: (bucket[form], -len(form)))
    return bucket.most_common(1)[0][0]


def _is_nominative(word: str) -> bool:
    """Именительный падеж единственного числа по разбору pymorphy."""
    try:
        parse = get_morph().parse(word)[0]
    except Exception:
        return False
    grammemes = parse.tag.grammemes
    return "NOUN" in grammemes and "nomn" in grammemes and "sing" in grammemes


def _confidence_for(weight: float, count: int, dominance: float) -> float:
    """Confidence из силы свидетельства, повторов и преимущества кандидата.

    Никакой модели здесь нет, поэтому confidence отражает только то, что
    действительно измеримо: насколько прямо человек назвал занятость, сколько
    раз и насколько его версия отличается от остальных. Без калибровки на
    разметке это оценка правдоподобия, а не вероятность (AGENTS.md §7 п.7).
    """
    support = min(1.0, weight * 0.7 + min(1.0, (count - 1) / 3.0) * 0.3)
    margin = min(1.0, (dominance - 1.0) / 2.0)
    return _clamp_confidence(0.65 * support + 0.35 * margin)


def extract_occupation(messages: list) -> tuple[str, float]:
    """(занятость, confidence). Без конструкций самоуказания — не определяем."""
    if not messages:
        return _UNKNOWN, 0.0
    try:
        candidates = collect_candidates(messages)
    except Exception:
        logger.exception("Occupation candidate collection failed")
        return _UNKNOWN, 0.0
    if not candidates:
        return _UNKNOWN, 0.0

    ranked = sorted(
        candidates.items(),
        key=lambda item: -(item[1]["weight"] + item[1]["count"] * 0.1),
    )
    best_key, best = ranked[0]
    if best["count"] < MIN_CANDIDATE_HITS:
        return _UNKNOWN, 0.0
    second_weight = ranked[1][1]["weight"] if len(ranked) > 1 else 0.0
    dominance = best["weight"] / max(second_weight, best["weight"] / 2.0)

    confidence = _confidence_for(best["weight"], best["count"], dominance)
    if confidence < MIN_CONFIDENCE:
        return _UNKNOWN, 0.0
    return best["display"], confidence


def occupation_evidence(messages: list, name: str, limit: int = 3) -> list[str]:
    """Цитаты-доказательства: сообщения, где занятость названа прямо."""
    needle = str(name or "").lower()
    if not needle:
        return []
    found: list[str] = []
    for message in reversed(messages or []):
        text = message_text(message).strip()
        if not text:
            continue
        if needle in text.lower() and _REFERRENCE_RE.search(text):
            found.append(text[:220])
        if len(found) >= limit:
            break
    return list(reversed(found))


# Совместимость с прежним вызывающим кодом.
def _extract_occupation_smart(messages: list) -> tuple[str, float]:
    return extract_occupation(messages)


def _extract_occupation_from_signal_context(signal_context: dict) -> tuple[str, float]:
    """Старый вызов принимал evidence-контекст.

    Сигнальный контекст больше не нужен: занятость берётся из самих
    сообщений, поэтому из контекста используются только тексты.
    """
    messages = list(signal_context.get("flat_messages") or [])
    if not messages:
        messages = [str(signal_context.get("context") or "")]
    return extract_occupation(messages)


def _is_unknown_occupation(value: str, confidence: float) -> bool:
    return confidence <= 0.0 or value.strip().lower().startswith("не определ")