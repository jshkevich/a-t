"""Нормализация текста: лемматизация + токенизация.

Горячий путь всего анализа (вызывается на каждом сообщении несколько раз),
поэтому здесь два уровня кэша:

1. `_lemma` — поразрядный кэш разбора одного слова. Словарь чата конечен,
   повторов тысячи, а pymorphy3 — чистый Python: без кэша это минуты.
2. `preprocess_text` — кэш по целой строке (telegram-сообщения сильно
   повторяются: «ок», «спасибо», «договорились»).

Кэшируются только результаты разбора; на промахе поведение ровно прежнее.
Наружу отдаётся свежий список, поэтому вызывающий может его менять.
"""

from __future__ import annotations

import re
from functools import lru_cache

import pymorphy3

from app.nlp.langid import detect_language

_RU_WORD_RE = re.compile(r"[а-яё]+")
_EN_WORD_RE = re.compile(r"[a-z]+")


@lru_cache(maxsize=1)
def get_morph():
    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=200_000)
def lemma_of(word: str) -> str:
    """Нормальная форма одного слова (кэш разбора)."""
    return get_morph().parse(word)[0].normal_form


@lru_cache(maxsize=200_000)
def noun_lemma_of(word: str) -> tuple[str, bool]:
    """(лемма, является ли существительным) — один разбор вместо двух."""
    parse = get_morph().parse(word)[0]
    return parse.normal_form, "NOUN" in parse.tag.grammemes


@lru_cache(maxsize=20_000)
def _tokens(text: str) -> tuple[str, ...]:
    text = text.lower()
    lang, _conf = detect_language(text)

    if lang == "en":
        words = _EN_WORD_RE.findall(text)
        return tuple(word for word in words if len(word) > 2)

    # ru / mixed / unknown → стараемся извлечь русские леммы, а латиницу игнорируем
    words = _RU_WORD_RE.findall(text)
    return tuple(lemma_of(word) for word in words if len(word) > 2)


def preprocess_text(text: str) -> list[str]:
    """Леммы текста. Вызывающий получает свой список — можно менять."""
    return list(_tokens(text or ""))