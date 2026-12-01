"""Сравнение старой (spaCy, взвешенная по подлежащему) и новой (pymorphy3)
реализаций определения пола.

Старая версия (git HEAD, services/analysis.py::_detect_gender_smart):

    is_author = any(t.lemma_ == "я" and t.dep_ == "nsubj" for t in token.children)
    weight = 3.0 if is_author else 0.5
    if "Masc" in gender: m_score += weight
    elif "Fem" in gender: f_score += weight
    if m_score + f_score < 2: -> "Не определен"
    победитель = большее из m_score / f_score

Новая (services/demographics.py): подсчёт грамматического рода всех форм
прошедшего времени в сообщениях, где «я» встречается где угодно, с порогом
доминирования 0.75.

Гипотеза расхождения: новая версия не различает «я работала» (автор) и
«она работала» (третье лицо), если обе формы попали в сообщение с «я».
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import spacy  # noqa: E402

from app.services import demographics as D  # noqa: E402

_NLP = spacy.load("ru_core_news_md")


def old_detect(messages: list[str]) -> tuple[str, float]:
    """Ровно та логика, что была в git HEAD."""

    m_score, f_score = 0.0, 0.0
    for doc in _NLP.pipe(messages[-200:]):
        for token in doc:
            if token.pos_ == "VERB" and "Number=Sing" in str(token.morph):
                is_author = any(t.lemma_ == "я" and t.dep_ == "nsubj" for t in token.children)
                gender = token.morph.get("Gender")
                weight = 3.0 if is_author else 0.5
                if "Masc" in gender:
                    m_score += weight
                elif "Fem" in gender:
                    f_score += weight

    total = m_score + f_score
    if total < 2:
        return "Не определен", 0.0
    if m_score > f_score:
        return "Мужской", round(m_score / total, 2)
    return "Женский", round(f_score / total, 2)


CASES: dict[str, list[str]] = {
    "муж, автор коротко, вокруг женская речь": [
        "я устал",
        "я работаю",
        "она сказала что пойдёт завтра",
        "она работала до ночи",
        "она рассказала про свои планы",
        "она считала что так лучше",
    ],
    "муж, рассказывает о жене и дочери": [
        "моя жена сказала что передумала",
        "дочка работала в садике целый день",
        "она устала и рано легла",
        "она читала книгу весь вечер",
        "я забрал детей из садика",
        "я отвёз их к бабушке",
        "я помыл посуду после ужина",
    ],
    "муж, явно автор": [
        "я сказал что приду позже",
        "я был на работе целый день",
        "я хотел отдохнуть",
        "я купил продукты",
    ],
    "жена, явно автор": [
        "я сказала что приду позже",
        "я была на работе целый день",
        "я хотела отдохнуть",
        "я купила продукты",
    ],
    "муж, пересказывает чужой диалог": [
        "она спросила куда я иду",
        "я ответил что домой",
        "она сказала что передумала",
        "я подумал и пошёл",
        "она ждала у двери",
        "я позвонил ей потом",
    ],
    # --- Дальнейшие классы, добавленные после первого исправления ---
    "муж, вставки с цитатой жены в том же предложении": [
        "я спросил её: «ты работала вчера?» она ответила что нет",
        "я повесил трубку",
        "она работала до ночи",
        "я вышел из дома",
    ],
    "муж, упоминания матери и сестры": [
        "мать сказала что приедет на ужин",
        "сестра писала что задержится",
        "я отвезу их на вокзал",
        "я заберу чемодан",
    ],
    "жена, упоминания мужа": [
        "муж сказал что опоздает",
        "он работал целый день",
        "я готовила ужин",
        "я ждала его до ночи",
    ],
    "муж, без собственных форм (известное ограничение)": [
        "моя жена закончила работу",
        "бабушка звонила",
        "созвонились с сестрой",
    ],
    "муж, короткие бытовые реплики": [
        "я купил хлеб",
        "я позвонил",
        "я ушёл",
        "я устал очень",
        "я съел",
    ],
    "жена, короткие бытовые реплики": [
        "я купила хлеб",
        "я позвонила",
        "я ушла",
        "я устала очень",
        "я съела",
    ],
    "муж, переписка с матерью (она считает)": [
        "мама сказала что волнуется",
        "она переживала за меня",
        "я сказал что всё хорошо",
        "я позвонил домой",
    ],
}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    disagreements = 0
    for name, messages in CASES.items():
        old = old_detect(messages)
        new = D._detect_gender_smart(messages)
        flag = ""
        if old[0] != new[0]:
            flag = "  <-- РАСХОЖДЕНИЕ"
            disagreements += 1
        print(f"{name}")
        print(f"    старая (spaCy, взвешенная): {old[0]:12s} {old[1]}")
        print(f"    новая  (pymorphy, равные) : {new[0]:12s} {new[1]:.2f}{flag}")
    print(f"\nРасхождений: {disagreements} из {len(CASES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())