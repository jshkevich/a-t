"""Грамматический род говорящего по морфологии (pymorphy3), без моделей.

Основание: русский прошедший время глагола и краткое причастие несут род
в окончании, поэтому «сказал» / «сказала» различаются грамматически, а не
оценочно. Это свойство языка, а не суждение модели, поэтому оно надёжнее
любого zero-shot и не требует ни Laya, ни обучающей выборки.

ГЛАВНОЕ ПРАВИЛО — привязка к подлежащему.

Родовые формы встречаются не только у автора. Переписка полна реплик
третьих лиц: «моя жена сказала», «дочка работала», «она читала». Форма от
слова «она» относится к жене, а не к тому, кто пишет. Если считать все формы
равнозначно, мужчина, который рассказывает о жене, определяется как женщина:
три женские формы чужой речи перевешивают его собственные три.

Поэтому форма получает вес в зависимости от того, кому она принадлежит:
    3.0 — в той же клаузе есть подлежащее «я» (автор говорит о себе);
    0.5 — «я» в клаузе нет (это либо третье лицо, либо косвенная речь).

Родовые формы делятся по клаузам (по знакам препинания и переносам строк),
поэтому «я видел, как она работала» даёт 3.0 за «видел» и 0.5 за «работала».

Прочие строгие правила, иначе точность падает:

1. Род берётся только у форм, где он грамматически обязателен:
   глагол прошедшего времени (`VERB` + `past`) и краткое причастие
   (`PRTS`) и краткое прилагательное (`ADJS`).
2. Существительные и наречия НЕ учитываются. Иначе «села» (деепричастие),
   «рада» и «малый» дают ложный род.
3. Если среди равных по вероятности разборов род различается, слово
   пропускается: точность здесь важнее полноты.
"""

from __future__ import annotations

import re
from functools import lru_cache

from app.nlp.preprocess import get_morph

# Формы, где род задан морфологически.
_GENDERED_POS = {"VERB", "PRTS", "ADJS"}
# Граммема женского рода в pymorphy3 — `femn`, а не `fem`.
_MASC = "masc"
_FEMN = "femn"

_RU_WORD_RE = re.compile(r"[а-яё]+", re.IGNORECASE)

# Явное самоопределение — маркер почти стопроцентный, вес максимальный.
#
# Отрицательный просмотр назад обязателен: без него «я жена» совпадает
# ВНУТРИ слова «моя», и мужчина, у которого в тексте есть «моя жена»,
# объявлялся женщиной. Это отдельная причина того же дефекта.
MASC_EXPLICIT_RE = re.compile(
    r"(?<![\w\-])я\s+(?:же\s+)?(?:парень|мужчина|муж|отец|пацан|мальчик)(?![\w\-])",
    re.IGNORECASE,
)
FEMN_EXPLICIT_RE = re.compile(
    r"(?<![\w\-])я\s+(?:же\s+)?(?:девушка|девочка|женщина|жена|мать|леди)(?![\w\-])",
    re.IGNORECASE,
)

# Семейное положение и родовые роли — только при наличии «я».
#
# Формы без «я» здесь недопустимы: «моя жена», «бабушка», «сестра» говорят о
# ЧЛЕНАХ СЕМЬИ, а не о поле говорящего. Предыдущая версия считала их и
# объявляла мужчину женщиной из-за слов «жена» и «бабушка» в его же тексте.
MASC_FORMS_RE = re.compile(
    r"(?<![\w\-])я\s+(?:уже\s+|давно\s+)?(?:женат|холост|отец|сын|брат|дед)(?![\w\-])",
    re.IGNORECASE,
)
FEMN_FORMS_RE = re.compile(
    r"(?<![\w\-])я\s+(?:уже\s+|давно\s+)?(?:замужем|замуж|мать|дочь|сестра|бабушка)(?![\w\-])",
    re.IGNORECASE,
)

_FIRST_PERSON_RE = re.compile(r"(?i)(?<![\w\-])я(?![\w\-])")

# Границы клаузы: знаки препинания и перевод строки. Внутри одной клаузы
# «я» и следующий за ним глагол относятся друг к другу.
_CLAUSE_SPLIT_RE = re.compile(r"[.!?,;:()\[\]{}—–\n\r]+")

# Вес формы в зависимости от наличия подлежащего «я» в той же клаузе.
# Соотношение 3.0 : 0.5 = 6 : 1 — то же, что применяла прежняя spaCy-реализация
# для глаголов с зависимостью nsubj = «я».
AUTHOR_WEIGHT = 3.0
THIRD_PARTY_WEIGHT = 0.5


@lru_cache(maxsize=200_000)
def _genders_of_word(word: str) -> frozenset[str]:
    """Рода, которые допускает слово. Пусто — слово род не задаёт.

    Берём несколько равных по вероятности разборов: если они дают разные
    рода, слово считается неоднозначным и отбрасывается вызывающим.
    """
    try:
        parses = get_morph().parse(word.lower())[:3]
    except Exception:
        return frozenset()

    found: set[str] = set()
    ambiguous = False
    for parse in parses:
        grammemes = parse.tag.grammemes
        if not _GENDERED_POS & grammemes:
            continue
        if "VERB" in grammemes and "past" not in grammemes:
            continue
        if _MASC in grammemes:
            found.add(_MASC)
        elif _FEMN in grammemes:
            found.add(_FEMN)
        else:
            ambiguous = True
            break
    if ambiguous or len(found) != 1:
        return frozenset()
    return frozenset(found)


def gender_report(text: str, limit: int = 12) -> dict:
    """Раскладка весов по родовым формам — для диагностики вердикта.

    Возвращает, какие именно слова дали вес мужской и женской стороне и в
    каких клаузах. Это нужно, чтобы увидеть, ПОЧЕМУ конкретный профиль получил
    тот или иной пол: без раскладки вердикт невозможно оспорить, а ошибка
    выглядит как «модель неправильная», хотя ошибка может быть в одном слове.

    Формат:
        {
          "masc": 9.0, "femn": 3.0, "total": 12.0,
          "forms": [{"word", "clause", "weight", "gender", "author"}],
          "skipped": [{"word", "reason"}],
        }
    """
    masc = femn = 0.0
    forms: list[dict] = []
    skipped: list[dict] = []

    for clause in _CLAUSE_SPLIT_RE.split(text or ""):
        if not clause.strip():
            continue
        has_author = bool(_FIRST_PERSON_RE.search(clause))
        weight = AUTHOR_WEIGHT if has_author else THIRD_PARTY_WEIGHT
        for word in _RU_WORD_RE.findall(clause.lower()):
            genders = _genders_of_word(word)
            if not genders:
                # Слово без рода либо с неоднозначным разбором: показываем
                # отдельно, потому что именно такие слова чаще всего
                # «теряют» настоящую форму («села» — деепричастие или глагол).
                parse = get_morph().parse(word)[0]
                grammemes = parse.tag.grammemes
                reason = "неоднозначный разбор" if "NOUN" not in grammemes else "нет рода"
                skipped.append({"word": word, "reason": reason})
                continue
            gender = _MASC if _MASC in genders else _FEMN
            if gender == _MASC:
                masc += weight
            else:
                femn += weight
            forms.append({
                "word": word,
                "clause": clause.strip()[:160],
                "weight": weight,
                "gender": "Мужской" if gender == _MASC else "Женский",
                "author": has_author,
            })

    forms.sort(key=lambda item: -item["weight"])
    return {
        "masc": round(masc, 2),
        "femn": round(femn, 2),
        "total": round(masc + femn, 2),
        "forms": forms[:limit],
        "skipped": skipped[:limit],
    }


def count_gender_forms(text: str) -> tuple[float, float]:
    """(вес мужских форм, вес женских форм) с привязкой к подлежащему.

    Возвращаются веса, а не количества: форма автора должна перевешивать
    чужую речь, иначе мужчина, пересказывающий жену, читается как женщина.
    """
    report = gender_report(text)
    return report["masc"], report["femn"]


def explicit_gender(text: str) -> str | None:
    """'Мужской' / 'Женский' по самоопределению, иначе None."""
    matches = explicit_matches(text)
    if not matches:
        return None
    masc = sum(1 for _phrase, gender in matches if gender == _MASC)
    femn = sum(1 for _phrase, gender in matches if gender == _FEMN)
    if masc == femn:
        return None
    return "Мужской" if masc > femn else "Женский"


def explicit_matches(text: str) -> list[tuple[str, str]]:
    """Все совпадения самоопределения: [(фраза, 'masc'|'femn'), ...].

    Отдельная функция, потому что самоопределение — это такой же сигнал, как
    и формы глаголов, и обязано попадать в разбор вердикта. Раньше оно
    работало как переключатель: одно совпадение «я жена» перебивало
    несколько тысяч форм прошедшего времени.
    """
    found: list[tuple[str, str]] = []
    for pattern, gender in (
        (MASC_EXPLICIT_RE, _MASC),
        (FEMN_EXPLICIT_RE, _FEMN),
        (MASC_FORMS_RE, _MASC),
        (FEMN_FORMS_RE, _FEMN),
    ):
        found.extend((match.group(0), gender) for match in pattern.finditer(text or ""))
    return found


def first_person_texts(messages: list) -> list:
    """Сообщения с «я»: только там род говорящего, а не собеседника."""
    items = [str(m or "") for m in (messages or [])]
    items = [text for text in items if text.strip()]
    if not items:
        return []
    first_person = [text for text in items if _FIRST_PERSON_RE.search(text)]
    return first_person if len(first_person) >= 5 else items