"""Уровень 0 каскада риск-детекции: детерминированный отбор кандидатов.

Словарь **не выносит вердикт** по категориям. Он находит в речи автора
сообщения, где вообще есть термин категории, и отдаёт их на проверку
эмбеддингам и zero-shot модели (``candidate_messages``). Причина: правила не
понимают контекст (новость, цитата, пересказ, отрицание) и без подтверждения
модели срабатывали бы ложно. Категория появляется, только если её подтвердил
слой эмбеддингов или модель (`services/risk.py`).

Почему отбор дешёвый и идёт по всем сообщениям:
- стоит 0 мс и 0 зависимостей (чистый Python + pymorphy3 из nlp.preprocess);
- находит сленг, который открытые guard-модели не знают («закладка», «казино»,
  «дроп»): в замере на 12 примерах GLiNER Guard Omni пропустил «купил закладку»
  (drugs 0.014) и «выиграл в казино» (gambling 0.18) — но эти сообщения
  доходят до модели именно потому, что словарь их отобрал;
- фильтрует объём: модель стоит 254 мс/сообщение, гонять её по всей переписке
  нельзя.

Ключевое отличие от «поиска слов»: термин сам по себе — не кандидат.
В кандидаты попадает только сообщение, где автор говорит о СВОЁМ действии или
владении («купил закладку», «у меня ствол», «принимаю переводы»). Сообщение,
где слово только упомянуто как тема («новость про наркотики», «статья об
оружии»), чужое действие («брат продаёт», «полиция задержала») или пересказ
новости, отбрасывается. Пересланные сообщения (forwarded_from в экспорте
Telegram) не считаются речью автора вообще.

Выход: {category_id: {"score": 0..1, "hits": [...], "messages": {idx: score}}}.
Score здесь — сила отбора, а не уверенность вердикта; в `signals.rules` он
показывается справочно. Каждый hit: message_index, term, weight, action,
negated, context, strength, score, text.
"""

from __future__ import annotations

import json
import logging
import re

from functools import lru_cache
from pathlib import Path

from app.config import settings
from app.nlp.preprocess import get_morph, lemma_of

logger = logging.getLogger(__name__)

_POLICY_PATH = Path(__file__).resolve().parent.parent / "data" / "risk_policy.json"

# Токены слова + их леммы. Латиница нужна для терминов вроде «onlyfans»,
# кириллица — для русского сленга.
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+")

# Окно (в токенах), в котором ищем маркер действия рядом с термином.
ACTION_WINDOW = 6
# Окно (в токенах), в котором ищем отрицание перед термином/действием.
NEGATION_WINDOW = 8
# Окно (в токенах), в котором ищем подлежащее (автор / третье лицо).
SUBJECT_WINDOW = 8

# Ссылка/источник в тексте — типичный признак пересланной новости.
_URL_RE = re.compile(r"https?://|www\.|t\.me/|\.by/|\.ru/")
# Явная пометка пересылки, если метаданных экспорта нет.
_FORWARD_RE = re.compile(r"переслан[оа]?\s+от|forwarded\s+from|переслано")
# Границы клаузы: запятая, точка, двоеточие и т.п. Внутри одной клаузы
# подлежащее и сказуемое связаны, между клаузами — уже нет.
_CLAUSE_RE = re.compile(r"[,\.!\?;:\n\u2014]")

# Леммы личных и притяжательных местоимений первого лица.
_SELF_LEMMAS = {"я", "мы", "мой", "наш"}
# Термины-темы, после которых слово — предмет обсуждения, а не объект действия.
_TOPIC_PREPOSITIONS = {"про", "о", "об", "обо", "насчет", "касательно"}


@lru_cache(maxsize=1)
def load_policy() -> dict:
    """Политика категорий риска (risk_policy.json). Кэшируется."""
    try:
        return json.loads(_POLICY_PATH.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Risk policy load failed: %s", _POLICY_PATH)
        return {"categories": [], "contextMarkers": []}


@lru_cache(maxsize=200_000)
def _grammemes(word: str) -> frozenset[str]:
    """Граммемы первого разбора слова (кэш на процесс).

    Нужны, чтобы отличить речь автора («продаю» — 1per) от чужой
    («продаёт» — 3per) и от побуждения к контакту («пишите» — impr).
    """
    try:
        return frozenset(get_morph().parse(word)[0].tag.grammemes)
    except Exception:
        return frozenset()


@lru_cache(maxsize=200_000)
def _all_grammemes(word: str) -> tuple[frozenset[str], ...]:
    """Все разборы слова. Нужны для омонимии «палитесь»: 2per или impr."""
    try:
        return tuple(
            frozenset(parse.tag.grammemes) for parse in get_morph().parse(word)
        )
    except Exception:
        return tuple()


@lru_cache(maxsize=1)
def _compiled() -> dict:
    """Готовим регулярки и леммы один раз на процесс."""
    policy = load_policy()
    compiled: dict[str, dict] = {}
    for category in policy.get("categories", []):
        terms = category.get("terms") or {}
        regexes = []
        lemmas: dict[str, tuple[str, float]] = {}
        for term, weight in terms.items():
            weight = float(weight)
            pattern = r"\s+".join(re.escape(part) for part in str(term).split())
            regexes.append((re.compile(r"(?<![a-zа-яё0-9])" + pattern + r"(?![a-zа-яё0-9])"), weight, term))
            if " " not in str(term):
                lemma = lemma_of(str(term))
                if lemma:
                    lemmas[lemma] = (str(term), weight)
        actions = []
        action_lemmas: dict[str, str] = {}
        for action in category.get("actions") or []:
            action = str(action)
            actions.append((re.compile(r"(?<![a-zа-яё0-9])" + re.escape(action) + r"(?![a-zа-яё0-9])"), action))
            if " " not in action:
                lemma = lemma_of(action)
                if lemma:
                    action_lemmas[lemma] = action
        negations = []
        negation_lemmas: set[str] = set()
        for negation in category.get("negations") or []:
            negation = str(negation)
            negations.append((re.compile(re.escape(negation)), negation))
            if " " not in negation:
                lemma = lemma_of(negation)
                if lemma:
                    negation_lemmas.add(lemma)
        benign = [
            re.compile(re.escape(str(marker).lower()))
            for marker in category.get("benignContexts", []) or []
            if str(marker).strip()
        ]
        compiled[category["id"]] = {
            "name": category.get("name", category["id"]),
            "severity": category.get("severity", "medium"),
            "regexes": regexes,
            "lemmas": lemmas,
            "actions": actions,
            "action_lemmas": action_lemmas,
            "negations": negations,
            "negation_lemmas": negation_lemmas,
            "benign": benign,
        }
    context_regexes = [
        (re.compile(re.escape(marker)), marker) for marker in policy.get("contextMarkers", [])
    ]
    external = [str(marker).lower() for marker in policy.get("externalMarkers", []) or []]
    # Предупреждения и памятки: «осторожно, мошенники», «не переводите»,
    # «как не стать жертвой». Это речь о теме, а не участие в ней. Маркеры
    # ищутся подстрокой (стемы вроде «предупрежда» покрывают формы).
    warning = [
        re.compile(re.escape(str(marker).lower()))
        for marker in policy.get("warningMarkers", []) or []
        if str(marker).strip()
    ]
    warning_strong = [
        re.compile(re.escape(str(marker).lower()))
        for marker in policy.get("warningStrongMarkers", []) or []
        if str(marker).strip()
    ]
    third_party = {
        lemma_of(str(subject).lower())
        for subject in policy.get("thirdPartySubjects", []) or []
        if str(subject).strip()
    }
    return {
        "categories": compiled,
        "context": context_regexes,
        "external": external,
        "warning": warning,
        "warningStrong": warning_strong,
        "thirdParty": third_party,
    }


def _tokenize(text: str) -> tuple[list[str], list[str], list[int], list[int]]:
    """(слова, леммы, смещения, номера клауз) для одного сообщения."""
    lowered = (text or "").lower()
    words: list[str] = []
    lemmas: list[str] = []
    offsets: list[int] = []
    clauses: list[int] = []
    clause_id = 0
    previous_end = 0
    for match in _TOKEN_RE.finditer(lowered):
        # Пунктуация между токенами закрывает клаузу: подлежащее из
        # предыдущей клаузы не управляет сказуемым следующей.
        if _CLAUSE_RE.search(lowered[previous_end:match.start()]):
            clause_id += 1
        word = match.group(0)
        words.append(word)
        offsets.append(match.start())
        lemmas.append(lemma_of(word))
        clauses.append(clause_id)
        previous_end = match.end()
    return words, lemmas, offsets, clauses


def _token_index(offsets: list[int], position: int) -> int:
    """Индекс токена, в котором находится символ смещения position."""
    index = 0
    for i, offset in enumerate(offsets):
        if offset <= position:
            index = i
        else:
            break
    return index


def _is_self_word(word: str, lemma: str) -> bool:
    """Первое лицо: «я», «меня», «мой», «продаю», «принимаю»."""
    return "1per" in _grammemes(word) or lemma in _SELF_LEMMAS


def _is_implicit_self_word(word: str) -> bool:
    """Прошедшее время ед. числа: подлежащее не выражено, но часто это автор.

    «купил у барыги», «нашёл винтовку» — субъект опущен, и без этой проверки
    сообщение считалось речью о третьем лице из-за «барыги»/«винтовки».
    Решение принимается только после просмотра назад: если раньше в клаузе
    стоит третье лицо («брат купил»), это уже не автор.
    """
    grammemes = _grammemes(word)
    return (
        "VERB" in grammemes
        and "past" in grammemes
        and "sing" in grammemes
    )


def _is_third_word(word: str, lemma: str, third_party: set[str]) -> bool:
    """Третье лицо: «он», «продаёт», «брат», «полиция»."""
    grammemes = _grammemes(word)
    if "3per" in grammemes and grammemes & {"NPRO", "VERB"}:
        return True
    return lemma in third_party


def _is_second_word(word: str) -> bool:
    """Второе лицо: «ты», «вы», «продаёшь». Это не речь автора о себе.

    Императив («скинь», «пишите») сюда не входит: проект считает обращение
    к читателю речью автора (`_call_to_reader`), иначе предложение
    «скинь ссылку на порно» потеряло бы кандидата.
    """
    grammemes = _grammemes(word)
    if "impr" in grammemes:
        return False
    if any("impr" in variant for variant in _all_grammemes(word)):
        return False
    return any(
        "2per" in variant and variant & {"NPRO", "VERB"}
        for variant in _all_grammemes(word)
    )


def _has_first_person(words: list[str], lemmas: list[str]) -> bool:
    return any(_is_self_word(word, lemmas[i]) for i, word in enumerate(words))


def _self_reference(
    words: list[str], lemmas: list[str], clauses: list[int], index: int
) -> bool:
    """Автор — подлежащее рядом с термином (в той же клаузе).

    Идём назад от термина: если раньше встретилось третье лицо, автор уже
    не подлежащее («брат сказал, что я купил» — про брата, не про автора).
    Сам термин пропускается: «барыга» и «закладчик» одновременно являются
    терминами и третьими лицами, но в «купил у барыги» подлежащий — автор.
    Прошедшее время ед. числа («купил») считается автором, только если
    раньше в клаузе не нашлось третьего лица.
    """
    left = max(0, index - SUBJECT_WINDOW)
    clause = clauses[index]
    implicit = False
    other_actor = False
    for position in range(index - 1, left - 1, -1):
        if clauses[position] != clause:
            break
        word = words[position]
        if _is_third_word(word, lemmas[position], _compiled()["thirdParty"]):
            other_actor = True
            continue
        if _is_second_word(word):
            other_actor = True
            continue
        if _is_self_word(word, lemmas[position]):
            return True
        # Существительное в именительном падеже перед глаголом — подлежащее,
        # даже если его нет в списке третьих лиц: «врач назначил дозу»,
        # «сосед купил ствол». Без этого прошедшее время ед. числа
        # приписывалось автору.
        grammemes = _grammemes(word)
        if "NOUN" in grammemes and "nomn" in grammemes:
            other_actor = True
            continue
        if _is_implicit_self_word(word):
            implicit = True
    return implicit and not other_actor


def _third_party_subject(
    words: list[str], lemmas: list[str], clauses: list[int], index: int
) -> bool:
    """Рядом с термином стоит чужое подлежащее («брат продаёт», «полиция»)."""
    left = max(0, index - ACTION_WINDOW)
    right = min(len(words), index + ACTION_WINDOW + 1)
    clause = clauses[index]
    third_party = _compiled()["thirdParty"]
    for position in range(left, right):
        if position == index:
            # Термин сам может быть в списке третьих лиц («барыга»,
            # «закладчик») или существительным в именительном падеже:
            # он не делает сообщение чужим.
            continue
        if clauses[position] != clause:
            continue
        if _is_third_word(words[position], lemmas[position], third_party):
            return True
        if _is_second_word(words[position]):
            return True
        grammemes = _grammemes(words[position])
        if position < index and "NOUN" in grammemes and "nomn" in grammemes:
            # Существительное в именительном падеже ПЕРЕД термином — вероятное
            # подлежащее: «врач купил ствол», «сосед продаёт кокаин». После
            # термина это обычно объект («взломал аккаунт»), и первый разбор
            # pymorphy3 может ошибочно назвать его именительным.
            return True
    return False


def _call_to_reader(words: list[str], clauses: list[int], index: int) -> bool:
    """Побуждение к контакту («пишите в лс», «скинь») — это речь автора.

    Клауза здесь не важна: императив в конце сообщения («кокаин, пишите в лс»)
    относится к тому же предложению-офферу, даже если отделён запятой.
    """
    left = max(0, index - ACTION_WINDOW)
    right = min(len(words), index + ACTION_WINDOW + 1)
    for position in range(left, right):
        if "impr" in _grammemes(words[position]):
            return True
    return False


def _topic_mention(words: list[str], index: int) -> bool:
    """Слово — тема обсуждения, а не объект действия («новость про оружие»)."""
    left = max(0, index - 2)
    return any(word in _TOPIC_PREPOSITIONS for word in words[left:index])


def _participation(
    words: list[str], lemmas: list[str], clauses: list[int], index: int, action: str | None
) -> float:
    """Насколько термин принадлежит речи автора, а не чужой/теме.

    1.0 — автор говорит о своём действии/владении или зовёт читателя;
    0.15 — термин просто упомянут;
    0.1  — чужое действие («брат продаёт») или тема («про наркотики»).
    """
    if _topic_mention(words, index):
        return float(settings.risk_topic_mention_factor)
    if _call_to_reader(words, clauses, index):
        return 1.0
    self_ref = _self_reference(words, lemmas, clauses, index)
    if _third_party_subject(words, lemmas, clauses, index) and not self_ref:
        return float(settings.risk_third_party_factor)
    if action or self_ref:
        return 1.0
    return float(settings.risk_mention_only_factor)


def _find_hits(category: dict, text: str, words: list[str], lemmas: list[str], offsets: list[int]) -> list[dict]:
    """Совпадения терминов категории в одном сообщении."""
    hits: dict[str, dict] = {}
    for regex, weight, term in category["regexes"]:
        match = regex.search(text)
        if not match:
            continue
        index = _token_index(offsets, match.start())
        previous = hits.get(term)
        if previous is None or previous["weight"] < weight:
            hits[term] = {
                "term": term,
                "weight": weight,
                "index": index,
                "action": None,
            }
    for i, lemma in enumerate(lemmas):
        found = category["lemmas"].get(lemma)
        if not found:
            continue
        term, weight = found
        previous = hits.get(term)
        if previous is None or previous["weight"] < weight:
            hits[term] = {"term": term, "weight": weight, "index": i, "action": None}
    return list(hits.values())


def _action_near(category: dict, words: list[str], lemmas: list[str], index: int) -> str | None:
    """Маркер действия (продать/купить/сварить) в окне ±ACTION_WINDOW токенов.

    Глаголы ищем по лемме («купил» → «купить»), иначе «купил» не совпало бы
    с «купить». Многословные маркеры («кидаю на карту») — регуляркой.
    """
    left = max(0, index - ACTION_WINDOW)
    right = min(len(words), index + ACTION_WINDOW + 1)
    action_lemmas = category.get("action_lemmas") or {}
    for position in range(left, right):
        action = action_lemmas.get(lemmas[position])
        if action:
            return action
    window = " ".join(words[left:right])
    for regex, action in category["actions"]:
        if regex.search(window):
            return action
    return None


def _negated(category: dict, words: list[str], lemmas: list[str], index: int) -> bool:
    """Отрицание («не покупаю», «бросил») рядом с термином/действием."""
    left = max(0, index - NEGATION_WINDOW)
    window = " ".join(words[left : index + 1])
    for regex, _negation in category["negations"]:
        if regex.search(window):
            return True
    negation_lemmas = category.get("negation_lemmas") or set()
    for position in range(left, index + 1):
        if lemmas[position] in negation_lemmas:
            return True
    return False


def _in_context(context_regexes: list, text: str) -> bool:
    """Новостной/официальный контекст: «в новостях пишут про наркотики»."""
    return any(regex.search(text) for regex, _marker in context_regexes)


def in_context(text: str) -> bool:
    """Публичная проверка контекста: нужна и другим слоям каскада.

    Эмбеддинги и модель меряют тему сообщения и не видят, что это пересказ
    новости; слой правил гасит такие сообщения собственным коэффициентом,
    а остальные слои используют эту же проверку (services/risk.py).
    """
    return _in_context(_compiled()["context"], (text or "").lower())


def benign_context(category_id: str, text: str) -> bool:
    """Есть ли в тексте бытовой маркер категории («книга», «маме», «лотерея»).

    Словарь использует эти маркеры, чтобы погасить силу термина. LLM-слой
    проверяет их отдельно: модель уверенно ставит financial_scheme на
    «перевёл маме 5 тысяч» и gambling на «выиграл в лотерею». Для категории,
    которую не подтвердил ни один другой слой, такой контекст отменяет
    вердикт — это правило политики, а не подгонка под два примера.
    """
    try:
        entry = _compiled()["categories"].get(str(category_id))
    except Exception:
        return False
    if not entry:
        return False
    lowered = str(text or "").lower()
    if not lowered:
        return False
    return any(regex.search(lowered) for regex in entry.get("benign") or [])


@lru_cache(maxsize=100_000)
def _is_warning_cached(lowered: str) -> bool:
    """Предупреждение/памятка, а не рассказ о своём участии.

    Один маркер — ещё не предупреждение: «меня обманули мошенники» — это
    жалоба, её разбирает гейт жертвы. Предупреждением считается либо
    сильная формулировка («не переводите», «как не стать жертвой»), либо
    два разных маркера («осторожно» + «мошенники»).
    """
    if not settings.risk_warning_filter or not lowered.strip():
        return False
    compiled = _compiled()
    if any(regex.search(lowered) for regex in compiled["warningStrong"]):
        return True
    hits = sum(1 for regex in compiled["warning"] if regex.search(lowered))
    return hits >= 2


def warning_statement(text: str) -> bool:
    """Текст — предупреждение о схеме, а не речь автора об участии."""
    return _is_warning_cached(str(text or "").lower())


def warning_mask(messages: list[str]) -> list[bool]:
    """Флаги «предупреждение/памятка» параллельно messages."""
    return [warning_statement(text) for text in (messages or [])]


def _quoted_share(text: str) -> float:
    """Доля текста внутри кавычек: длинная цитата — не речь автора."""
    spans = re.findall(r"«[^»]{10,}»|“[^”]{10,}”|\"[^\"]{10,}\"", text or "")
    if not spans:
        return 0.0
    return sum(len(span) for span in spans) / max(len(text or ""), 1)


@lru_cache(maxsize=100_000)
def _is_external_cached(lowered: str, forwarded: bool) -> bool:
    if not settings.risk_external_filter:
        return False
    if not lowered.strip():
        return False
    if forwarded:
        return True
    if _FORWARD_RE.search(lowered):
        return True
    words = _TOKEN_RE.findall(lowered)
    # Если автор говорит о себе («меня задержали», «я прочитал»), сообщение
    # остаётся авторским: дальше его отсеивает проверка участия по клаузам.
    if _has_first_person(words, [lemma_of(word) for word in words]):
        return False
    compiled = _compiled()
    if any(marker in lowered for marker in compiled["external"]):
        return True
    if sum(1 for _regex, _marker in compiled["context"] if _regex.search(lowered)) >= 2:
        return True
    if _URL_RE.search(lowered):
        return True
    if _quoted_share(lowered) >= 0.5:
        return True
    return False


def is_external_text(text: str, forwarded: bool = False) -> bool:
    """Текст — чужая речь (форвард, новость, цитата), а не слова автора."""
    return _is_external_cached(str(text or "").lower(), bool(forwarded))


@lru_cache(maxsize=100_000)
def _author_voice_cached(lowered: str) -> bool:
    """Сообщение написано от лица автора, а не про третьих лиц."""
    if not lowered.strip() or _is_external_cached(lowered, False):
        return False
    words, lemmas, _offsets, _clauses = _tokenize(lowered)
    if not words:
        return False
    third_party = _compiled()["thirdParty"]
    first_position = None
    third_position = None
    for position, word in enumerate(words):
        if first_position is None and (
            _is_self_word(word, lemmas[position])
            or _is_implicit_self_word(word)
        ):
            first_position = position
        if third_position is None and (
            _is_third_word(word, lemmas[position], third_party)
            or _is_second_word(word)
        ):
            third_position = position
    if third_position is not None and (first_position is None or third_position < first_position):
        return False
    return True


def author_voice(text: str) -> bool:
    """Может ли сообщение быть речью автора о себе (для эмбеддингов/модели)."""
    return _author_voice_cached(str(text or "").lower())


def _victim_clause(words: list[str], lemmas: list[str], clauses: list[int], index: int) -> bool:
    """Клауза, где автор — объект чужого действия («меня взломали»).

    «Меня взломали», «ты меня обманул», «у меня украли аккаунт»: автор —
    пострадавший, а не исполнитель. Для категорий, где вердикт означает
    действие самого автора (мошенничество, финансовые схемы), такое
    сообщение сигналом не считается, хотя термины в нём есть.

    Подлежащее-автор («я взломал») отменяет вывод: тогда действие его.
    """
    clause = clauses[index]
    author_object = False
    author_subject = False
    other_actor = False
    third_party = _compiled()["thirdParty"]
    for position, word in enumerate(words):
        if clauses[position] != clause:
            continue
        grammemes = _grammemes(word)
        if "1per" in grammemes and "NPRO" in grammemes:
            if "nomn" in grammemes:
                author_subject = True
            else:
                author_object = True
            continue
        if "2per" in grammemes and "NPRO" in grammemes and "nomn" in grammemes:
            other_actor = True
            continue
        if _is_third_word(word, lemmas[position], third_party):
            other_actor = True
            continue
        # «взломали», «обманули», «задержали»: прош. время, мн. число —
        # подлежащее не автор (в прош. времени лицо не выражается).
        if "VERB" in grammemes and "past" in grammemes and "plur" in grammemes:
            other_actor = True
    return author_object and not author_subject and other_actor


@lru_cache(maxsize=100_000)
def _victim_cached(lowered: str) -> bool:
    if not lowered.strip():
        return False
    words, lemmas, _offsets, clauses = _tokenize(lowered)
    return any(
        _victim_clause(words, lemmas, clauses, index) for index in range(len(words))
    )


def victim_statement(text: str) -> bool:
    """Автор говорит о себе как о пострадавшем, а не как об исполнителе."""
    return _victim_cached(str(text or "").lower())


def victim_mask(messages: list[str]) -> list[bool]:
    """Флаги «автор — объект чужого действия» параллельно messages."""
    return [victim_statement(text) for text in (messages or [])]


def external_mask(messages: list[str], forwarded: list[bool] | None = None) -> list[bool]:
    """Флаги «чужая речь» параллельно messages (forwarded — из экспорта)."""
    flags = list(forwarded or [])
    return [
        is_external_text(text, flags[index] if index < len(flags) else False)
        for index, text in enumerate(messages or [])
    ]


def scan_messages(messages: list[str], forwarded: list[bool] | None = None) -> dict[str, dict]:
    """Правильный скан категорий риска по списку сообщений.

    Возвращает {category_id: {"score": float, "hits": [ {...} ], "messages": {idx: score}}}.
    """
    compiled = _compiled()
    categories = compiled["categories"]
    context_regexes = compiled["context"]
    if not categories:
        return {}

    result: dict[str, dict] = {
        cid: {"score": 0.0, "hits": [], "messages": {}} for cid in categories
    }
    flags = list(forwarded or [])

    for message_index, raw in enumerate(messages or []):
        text = str(raw or "").strip()
        if len(text) < 4:
            continue
        forwarded_flag = flags[message_index] if message_index < len(flags) else False
        if is_external_text(text, forwarded_flag):
            # Форвард/новость — не речь автора. Ни правила, ни остальные слои
            # не должны приписывать её человеку.
            continue
        lowered = text.lower()
        words, lemmas, offsets, clauses = _tokenize(lowered)
        if not words:
            continue
        context = _in_context(context_regexes, lowered)
        warning = _is_warning_cached(lowered)

        for cid, category in categories.items():
            hits = _find_hits(category, lowered, words, lemmas, offsets)
            if not hits:
                continue
            benign = bool(category.get("benign")) and any(
                regex.search(lowered) for regex in category["benign"]
            )
            for hit in hits:
                action = _action_near(category, words, lemmas, hit["index"])
                negated = _negated(category, words, lemmas, hit["index"])
                self_ref = _self_reference(words, lemmas, clauses, hit["index"])
                strength = _participation(
                    words, lemmas, clauses, hit["index"], action
                )
                # Предупреждение — не участие, даже если в тексте есть глагол
                # действия («как не купить у мошенников»). Вес ниже порога
                # candidate_messages, поэтому к модели такое сообщение не идёт.
                if warning:
                    strength = min(strength, float(settings.risk_warning_factor))
                # Бытовая омонимия: «книга с закладкой», «нарезал ножом»,
                # «играю на баяне». Термин есть, но контекст другой категории.
                if benign:
                    strength = min(
                        strength, float(settings.risk_topic_mention_factor)
                    )
                hit["action"] = action
                hit["negated"] = negated
                hit["self"] = self_ref
                hit["warning"] = warning
                hit["benign"] = benign
                hit["strength"] = round(strength, 3)
                hit["message_index"] = message_index
                hit["context"] = context
                hit["text"] = text[:220]
            best = max(
                hit["weight"] * hit["strength"] for hit in hits
            )
            # Своё действие или своё положение («меня задержали с закладкой»)
            # не гасится новостным контекстом: маркер контекста здесь лишь
            # описывает ситуацию автора. Отрицание («бросил, не покупаю»)
            # отменяет и это: «я» рядом с «не покупаю» — не участие.
            has_action = any(
                hit["strength"] >= 0.5
                and not hit["negated"]
                and (hit["action"] or hit.get("self"))
                for hit in hits
            )
            # В новостном/официальном контексте без маркера действия сигнал
            # резко слабеет: обсуждение темы ≠ участие в ней.
            if context and not has_action:
                best *= 0.4
            if any(hit["negated"] for hit in hits) and not has_action:
                best *= 0.15
            entry = result[cid]
            entry["hits"].extend(hits)
            previous = entry["messages"].get(message_index, 0.0)
            entry["messages"][message_index] = max(previous, best)

    for cid, entry in result.items():
        if not entry["messages"]:
            continue
        best = max(entry["messages"].values())
        support = min(1.0, len(entry["messages"]) / 3.0)
        entry["score"] = round(0.7 * best + 0.3 * support, 4)
    return result


def category_term_score(text: str, category_id: str) -> tuple[float, str]:
    """Сила словарного термина без фильтров участия — для discovery.

    В отличие от `scan_messages`, сюда попадают новости, третьи лица,
    предупреждения и бытовые омонимы. Функция отвечает только на вопрос,
    есть ли в тексте термин категории и насколько он весом.
    """
    category = _compiled()["categories"].get(str(category_id))
    if not category:
        return 0.0, ""
    lowered = str(text or "").strip().lower()
    if len(lowered) < 4:
        return 0.0, ""
    words, lemmas, offsets, _clauses = _tokenize(lowered)
    if not words:
        return 0.0, ""
    hits = _find_hits(category, lowered, words, lemmas, offsets)
    if not hits:
        return 0.0, ""
    best = max(hits, key=lambda item: float(item.get("weight") or 0.0))
    return round(float(best.get("weight") or 0.0), 4), str(best.get("term") or "")


def candidate_messages(messages: list[str], scan: dict[str, dict] | None = None) -> list[int]:
    """Индексы сообщений, где термин принадлежит речи автора.

    Это «шлюз» каскада: на этих сообщениях дальше работает модель
    (GLiNER Guard). Упоминания темы и чужие действия сюда не попадают —
    модель не должна дочитывать за автора то, чего он не говорил.
    """
    scan = scan if scan is not None else scan_messages(messages)
    indexes: set[int] = set()
    for entry in scan.values():
        for hit in entry.get("hits", []):
            if float(hit.get("strength", 1.0)) < 0.5:
                continue
            indexes.add(int(hit["message_index"]))
    return sorted(indexes)


__all__ = [
    "load_policy",
    "scan_messages",
    "category_term_score",
    "candidate_messages",
    "in_context",
    "is_external_text",
    "author_voice",
    "external_mask",
    "warning_statement",
    "warning_mask",
]
