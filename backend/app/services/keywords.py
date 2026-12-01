"""Ключевые слова (P1). Перенесено из analysis.py без изменения логики."""

from __future__ import annotations

import logging
from collections import Counter
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer

from app.config import settings
from app.nlp.preprocess import noun_lemma_of
from app.services.text_utils import _is_noise_lemma

logger = logging.getLogger(__name__)


def _extract_keywords(processed_messages: list[list[str]]) -> list[dict]:
    from app.schemas import KeywordScore

    started = perf_counter()
    all_lemmas = [word for msg in processed_messages for word in msg]
    if not all_lemmas:
        return [KeywordScore(keyword="анализ", confidence=0.0).model_dump()]

    try:
        # Собираем уникальные существительные из каждого сообщения
        # (чтобы считалась частота по сообщениям, а не количество повторений в одном)
        document_nouns: list[str] = []
        for msg in processed_messages:
            unique_nouns_in_msg = set()
            for lemma in msg:
                if _is_noise_lemma(lemma):
                    continue
                normal_form, is_noun = noun_lemma_of(lemma)
                if is_noun:
                    unique_nouns_in_msg.add(normal_form)
            document_nouns.extend(unique_nouns_in_msg)

        # Если нашли существительные — используем Counter вместо тяжелого itemset mining
        if document_nouns:
            counts = Counter(document_nouns)
            # Берем топ-12 самых частых слов
            top_singles = counts.most_common(12)

            if top_singles:
                # Максимальная частота для нормализации (уверенности)
                max_count = top_singles[0][1]
                return [
                    KeywordScore(
                        keyword=word,
                        confidence=round(count / max_count, 2),
                    ).model_dump()
                    for word, count in top_singles
                ]

        # Fallback: TF-IDF по всем леммам (оставлен без изменений)
        vectorizer = TfidfVectorizer(max_features=200)
        tfidf = vectorizer.fit_transform([" ".join(all_lemmas)])
        feature_names = vectorizer.get_feature_names_out().tolist()
        scores = tfidf.toarray()[0]
        top_indices = scores.argsort()[-10:][::-1]
        top_pairs = [(feature_names[i], float(scores[i])) for i in top_indices if scores[i] > 0]
        max_score = max((s for _, s in top_pairs), default=0.0) or 1.0
        return [
            KeywordScore(keyword=w, confidence=round(s / max_score, 2)).model_dump()
            for w, s in top_pairs
        ]
    except Exception:
        # Добавлено логирование ошибки, чтобы не было "тихого" падения
        logger.exception("Keyword extraction failed, using fallback stub")
        return [KeywordScore(keyword="анализ", confidence=0.0).model_dump()]
    finally:
        logger.info(
            "Keyword extraction done: messages=%s, elapsed_ms=%s",
            len(processed_messages),
            round((perf_counter() - started) * 1000)
        )


def _extract_frequent_keywords(processed_messages: list[list[str]], limit: int = 20) -> list[str]:
    """Return bounded frequent terms for the QA context.

    Full FP-growth can explode on chat data with a wide vocabulary. For the QA
    context we only need stable topical signals, so document frequency is safer.
    """
    if not processed_messages:
        return []

    max_messages = min(len(processed_messages), settings.max_messages_for_patterns, 800)
    document_frequency = Counter()
    for msg in processed_messages[:max_messages]:
        terms = {word for word in msg if not _is_noise_lemma(word)}
        document_frequency.update(terms)

    min_count = 2 if max_messages >= 20 else 1
    return [
        word
        for word, count in document_frequency.most_common(limit)
        if count >= min_count
    ]
