"""Интересы — извлечение тем из самого текста, без таксономии.

Прежний путь выбирал интересы из закрытого списка `interests_list.json`
(103 класса): cosine к эмбеддингам названий + сработавшие ключевые слова.
У подхода две принципиальные проблемы:

1. Список ограничивает результат тем, что кто-то предположил заранее.
   Переписка о предъявлятеле транспорта не попадала ни в одну рубрику и
   терялась, хотя это самый выраженный интерес человека в переписке.
2. Класс интереса отвечает на вопрос «какая рубрика ближе», а не «о чём
   человек говорит». Название рубрики — это чужое слово, а не его.

Здесь интересы выводятся из текста напрямую:

1. Сообщения кодируются эмбеддингами (EmbeddingGemma 2, текстовый бэкбон,
   CPU) с промптом
   задачи кластеризации.
2. Кластеризуются KMeans — это самостоятельный метод анализа, который в ТЗ
   был объявлен незакрытым (AGENTS.md §7 п.5).
3. Каждый кластер получает имя из своих же слов: термины, которые внутри
   кластера частЫ, а во всём корпусе редКИ (tf-idf по леммам).
4. Confidence — доля кластера в корпусе × связность (средняя близость к
   центроиду) × выразительность метки.

Названия интересов поэтому не кодируются: они дословно взяты из переписки.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

from app.config import settings
from app.nlp.preprocess import get_morph, preprocess_text
from app.services.perf import stage
from app.services.text_utils import _clamp_confidence, _is_noise_lemma

logger = logging.getLogger(__name__)

# Пороговые значения. Кластеры, которые не набирают минимальной массы или
# связности, в профиль не идут: иначе в интересах появляется «работа»
# потому, что человек один раз пожаловался на неё.
MIN_CLUSTER_SIZE = 4
MIN_COHESION = 0.18
MAX_INTERESTS = 8
# Метка — одно слово, а не пара. Пара «рубль, цент» или «майн, режим»
# читается как одна тема, хотя это два соседних по частоте термина из
# разных подтем кластера. Одно слово честнее: его можно проверить и
# переименовать моделью, а не разгадывать, что имелось в виду.
LABEL_TERMS = 1
MIN_TERM_LENGTH = 4
# Термин должен встречаться хотя бы в 40 % сообщений кластера. Иначе это
# случайное слово из одного сообщения, а не тема.
MIN_LABEL_COVERAGE = 0.4

# Смех, междометия и «слова» из повторов — не темы. pymorphy3 размечает
# «ахахах», «ммм» и «лола» (из «лол») как существительные, поэтому фильтра
# по части речи недостаточно: без этого метка интереса могла быть «ахахаха».
# Набор намеренно короткий: «мемы» и «приколы» могут быть настоящей темой,
# а вот смех — нет.
_JUNK_LABEL_RE = re.compile(
    r"(?i)^(?:"
    r"[ах]+|[хе]+|[хи]+"  # хаха, ахахах, хехе, хихи
    r"|[аоеиуыэюя]+"      # ааа, ооо, эээ
    r"|[мн]+"             # ммм
    r"|лол\w*|кек\w*"     # лол, лола (лемма «лол»), кек
    r")$"
)
_JUNK_LEMMAS = frozenset(
    {"ахах", "ахахах", "хах", "хахах", "хех", "хих", "лола", "кек",
     "ор", "ржа", "ржу", "ммм", "ааа", "ооо", "эээ"}
)


def _is_junk_label(lemma: str) -> bool:
    value = str(lemma or "").strip().lower()
    if not value:
        return True
    if value in _JUNK_LEMMAS:
        return True
    if _JUNK_LABEL_RE.match(value):
        return True
    # Три одинаковые буквы подряд в русском слове почти всегда означают
    # растянутый смех или крик, а не термин.
    return bool(re.search(r"(.)\1{2,}", value))


def _meaningful_lemmas(text: str) -> list[str]:
    return [lemma for lemma in preprocess_text(text) if not _is_noise_lemma(lemma)]


def _is_labelable_term(lemma: str) -> bool:
    """Метка интереса должна быть существительным и содержательной.

    Отсеиваются числительные («пять»), очень короткие слова и всё, что уже
    помечено как шум. Без этого в подписи попадает то, что не называет тему.
    """
    if len(lemma) < MIN_TERM_LENGTH or _is_noise_lemma(lemma):
        return False
    if _is_junk_label(lemma):
        return False
    try:
        parse = get_morph().parse(lemma)[0]
    except Exception:
        return False
    return "NOUN" in parse.tag.grammemes


def _candidate_terms(
    doc_lemmas: list[list[str]], labels: list[int], cluster: int, limit: int = 4
) -> list[str]:
    """Слова-кандидаты в метку: покрывают кластер, а не одно сообщение.

    Считается по документам, а не по вхождениям: иначе одно длинное
    сообщение перевешивает несколько коротких. Ранжирование — по покрытию
    кластера; редкие детали («щука») не должны обгонять тему («рыбалка»).
    """
    in_cluster = [doc for doc, label in zip(doc_lemmas, labels, strict=False) if label == cluster]
    if not in_cluster:
        return []

    cluster_docs = len(in_cluster)
    local = Counter()
    for doc in in_cluster:
        local.update(set(doc))

    scored: list[tuple[float, int, str]] = []
    for term, count in local.items():
        if not _is_labelable_term(term):
            continue
        coverage = count / cluster_docs
        if coverage < MIN_LABEL_COVERAGE:
            continue
        # Внутри кластера предпочитаем употребительное слово: тема — это
        # общее понятие, а не деталь. Частоту добивает выбор по близости к
        # центроиду в `_central_term`.
        scored.append((coverage, count, term))
    scored.sort(key=lambda item: (-item[0], -item[1]))
    return [term for _coverage, _count, term in scored[:limit]]


def _central_term(
    candidates: list[str], centroid, model, prefix: str = ""
) -> str:
    """Выбрать из кандидатов слово, ближайшее к центру кластера.

    Покрытие говорит, что слово частое, но не что оно центральное: «леска»
    и «рыбалка» обе покрывают кластер, а тема — «рыбалка». Эмбеддинг того
    же слова сравнивается с центроидом сообщений; это тот же инстанс
    модели, без второй модели и без таксономии.
    """
    if not candidates:
        return ""
    if len(candidates) == 1 or model is None:
        return candidates[0]
    try:
        import numpy as np

        embeddings = model.encode(
            [prefix + term for term in candidates],
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vectors = embeddings.cpu().numpy() if hasattr(embeddings, "cpu") else embeddings
        centre = np.asarray(centroid) / (np.linalg.norm(centroid) + 1e-9)
        scores = np.asarray(vectors) @ centre
        return candidates[int(np.argmax(scores))]
    except Exception:
        logger.exception("Interest label: semantic centrality failed")
        return candidates[0]


def _cluster_terms(doc_lemmas: list[list[str]], labels: list[int], cluster: int) -> list[str]:
    """Одна метка кластера — самое центральное слово из кандидатов.

    Без модели возвращается первый кандидат по покрытию: метка остаётся
    одним словом, а не парой «майн, режим».
    """
    return _candidate_terms(doc_lemmas, labels, cluster, limit=LABEL_TERMS)


def _label_of(terms: list[str]) -> str:
    return ", ".join(terms) if terms else ""


def extract_interests(messages: list[str]) -> list[dict]:
    """[{name, confidence, evidence}] — темы, извлечённые из текста.

    Пустой список означает «тем не выделено», а не «тем нет»: слишком мало
    материала или эмбеддер недоступен.
    """
    texts = [str(message or "").strip() for message in (messages or [])]
    texts = [text for text in texts if len(text) >= 12]
    if len(texts) < MIN_CLUSTER_SIZE:
        return []

    sample_limit = int(getattr(settings, "interests_cluster_sample", 600))
    if len(texts) > sample_limit:
        # Равномерный срез по всей истории, а не хвост: интересы распределены
        # по времени, и хвост смещал бы профиль в сторону последних тем.
        step = len(texts) / sample_limit
        texts = [texts[int(index * step)] for index in range(sample_limit)]

    try:
        from sklearn.cluster import KMeans

        from app.services.model_registry import get_embedding_model
    except Exception:
        logger.exception("Clustering dependencies unavailable")
        return []

    model = get_embedding_model()
    if model is None:
        return []

    doc_lemmas = [_meaningful_lemmas(text) for text in texts]
    if sum(1 for doc in doc_lemmas if doc) < MIN_CLUSTER_SIZE:
        return []

    cluster_count = int(getattr(settings, "interests_cluster_count", 10))
    cluster_count = max(2, min(cluster_count, len(texts) // MIN_CLUSTER_SIZE or 2))

    with stage("interests.cluster"):
        try:
            cluster_prompt = str(
                getattr(settings, "embedding_cluster_prompt", "") or ""
            )
            embeddings = model.encode(
                [cluster_prompt + text for text in texts],
                convert_to_tensor=True, normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = embeddings.cpu().numpy() if hasattr(embeddings, "cpu") else embeddings
            kmeans = KMeans(n_clusters=cluster_count, n_init=4, random_state=42)
            labels = kmeans.fit_predict(vectors)
        except Exception:
            logger.exception("Interest clustering failed")
            return []

        results: list[dict] = []
        for cluster in range(cluster_count):
            members = [text for text, label in zip(texts, labels, strict=False) if label == cluster]
            if len(members) < MIN_CLUSTER_SIZE:
                continue

            cohesion = _cohesion(vectors, kmeans.cluster_centers_[cluster], labels, cluster)
            if cohesion < MIN_COHESION:
                continue

            candidates = _candidate_terms(doc_lemmas, labels, cluster)
            term = _central_term(
                candidates,
                kmeans.cluster_centers_[cluster],
                model,
                cluster_prompt,
            )
            terms = [term] if term else []
            label = _label_of(terms)
            if not label:
                continue

            share = len(members) / len(texts)
            expression = _label_strength(doc_lemmas, labels, cluster, terms)
            confidence = _clamp_confidence(0.4 * cohesion + 0.35 * expression + 0.25 * min(1.0, share * 3))

            results.append({
                "name": label,
                "confidence": confidence,
                "evidence": members[:3],
                "size": len(members),
            })

    results.sort(key=lambda item: -item["confidence"])
    return _deduplicate(results)[:MAX_INTERESTS]


def _deduplicate(results: list[dict]) -> list[dict]:
    """Убрать темы, которые называют одно и то же разными словами.

    Кластеризация по эмбеддингам может разрезать одну тему надвое: «приём»
    и «пациент, приём» — это один интерес, а не два. Если термины новой темы
    уже вошли в принятую, тема поглощается ею; в отчёт попадает более
    сильный из двух вердиктов, но с объединёнными цитатами.
    """
    kept: list[dict] = []
    for candidate in results:
        candidate_terms = {term for term in candidate["name"].split(", ") if term}
        absorbed = False
        for index, existing in enumerate(kept):
            existing_terms = {term for term in existing["name"].split(", ") if term}
            if not candidate_terms or not existing_terms:
                continue
            if candidate_terms & existing_terms:
                existing["confidence"] = max(existing["confidence"], candidate["confidence"])
                merged = list(dict.fromkeys([*existing["evidence"], *candidate["evidence"]]))
                existing["evidence"] = merged[:3]
                absorbed = True
                break
        if not absorbed:
            kept.append(candidate)
    return kept


def _cohesion(vectors, centroid, labels, cluster: int) -> float:
    """Средняя косинусная близость членов кластера к его центроиду."""
    import numpy as np

    mask = np.asarray(labels) == cluster
    if not mask.any():
        return 0.0
    members = vectors[mask]
    centre = centroid / (np.linalg.norm(centroid) + 1e-9)
    similarity = members @ centre
    return float(max(0.0, np.mean(similarity)))


def _label_strength(doc_lemmas: list[list[str]], labels, cluster: int, terms: list[str]) -> float:
    """Насколько метка описывает именно свой кластер (0..1).

    Метка сильная, если её термины встречаются в заметной доле сообщений
    кластера и при этом редко вылезают за его пределы.
    """
    if not terms:
        return 0.0
    mask = [label == cluster for label in labels]
    in_cluster = [doc for doc, flag in zip(doc_lemmas, mask, strict=False) if flag]
    out_cluster = [doc for doc, flag in zip(doc_lemmas, mask, strict=False) if not flag]
    if not in_cluster:
        return 0.0

    coverage = sum(
        1 for doc in in_cluster if any(term in doc for term in terms)
    ) / len(in_cluster)
    leakage = 0.0
    if out_cluster:
        outside = sum(
            1 for doc in out_cluster if any(term in doc for term in terms)
        ) / len(out_cluster)
        leakage = min(1.0, outside * 3)
    return _clamp_confidence(coverage - leakage * 0.5)