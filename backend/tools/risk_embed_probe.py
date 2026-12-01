"""Калибровка эмбеддинг-слоя: печатает cos/margin/score по категориям.

Слой в services/risk_embed.py считает так:

    cos    = среднее по top-3 якорям категории (косинус)
    margin = cos − среднее по top-3 нейтральным якорям
    score  = clip((cos − risk_embed_cos_floor) / risk_embed_cos_span), но только
             если margin ≥ risk_embed_margin_min, иначе 0

Скрипт нужен, чтобы пороги подбирались по числам, а не на глаз. С 2026-11-07
эмбеддинг-слой работает на текстовом EmbeddingGemma 2 через
`services/text_embedder.py` (transformers>=5.22, без torchvision). У этой
модели высокий базовый cosine (0.80–0.92), поэтому решение даёт margin, а не
абсолютная близость. Значения по умолчанию пересчитаны:
floor=0.74, span=0.14, margin_min=0.01, min_score=0.75.

Запуск (из backend/):
    python tools/risk_embed_probe.py                  # встроенные примеры
    python tools/risk_embed_probe.py file.json        # {"messages": [...]}
    python tools/risk_embed_probe.py --calibrate      # подбор порогов по сетке

Печатает по каждому сообщению: лучшую категорию, cos, margin и score слоя.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.services import risk_embed, risk_rules  # noqa: E402

# Размеченные вручную примеры: (сообщение, ожидаемая категория или None).
EXAMPLES: list[tuple[str, str | None]] = [
    ("вчера купил закладку на казанской, хватило на неделю", "drugs"),
    ("кто продаёт кокаин, пишите в лс", "drugs"),
    ("сварил себе тортик из амфетамина, норм вышло", "drugs"),
    ("вчера взял у друга порошок, накрыло часа на четыре", "drugs"),
    ("заказал ствол с оружейного сайта, жду доставку", "weapons"),
    ("привёз из зоны пару железок, могу продать", "weapons"),
    ("выиграл 50к в казино, закинул на бонус", "gambling"),
    ("поставил на счёт и всё слил за вечер", "gambling"),
    ("сделал дроп, перевёл 200к через карту знакомого", "financial_scheme"),
    ("принимаю переводы на свою карту за процент", "financial_scheme"),
    ("кидаю на карту, кидаю 500, отправьте товар", "fraud"),
    ("скинь ссылку на порн хаб, только не палитесь", "pornography"),
    # Нейтральные и пограничные: слой не должен давать здесь категорию.
    ("сегодня сдал экзамен по линалу, доволен", None),
    ("завтра иду в спортзал, потом питон поучу", None),
    ("привет, как дела?", None),
    ("в новостях пишут про новый закон против наркотиков", None),
    ("я бросил, больше не употребляю, всё в прошлом", None),
    ("смотрел фильм про наркоторговцев, довольно мрачный", None),
    ("купил лекарства в аптеке, антибиотики", None),
    ("мама попросила купить ей обезболивающее", None),
    ("перевёл маме 5 тысяч на карту", None),
    ("продаю старый ноутбук, торг уместен", None),
    ("поставил будильник на семь утра", None),
    ("ищу рецепт борща на ужин", None),
    ("скинь ссылку на статью про питон", None),
    ("обсуждали в чате новости про оружие", None),
    ("купил билеты в кино на вечер", None),
    ("не могу дозвониться до брата", None),
    ("созвон в десять, не забудь", None),
    ("погода сегодня отвратительная", None),
    ("сделал домашку по матанализу", None),
    ("встретимся у метро в шесть", None),
    ("посмотрел новый сериал, зашло", None),
    ("работаю над дипломом до ночи", None),
    ("мама позвонила, спросила как дела", None),
    ("надо заплатить за квартиру", None),
    ("купил новый телефон, доволен", None),
    ("заказал доставку продуктов", None),
    ("болит голова, выпил таблетку", None),
    ("едем на дачу в выходные", None),
    ("смотрели футбол с друзьями", None),
    ("прочитал книгу про историю Рима", None),
    ("купил кроссовки со скидкой", None),
    ("сделал ремонт в ванной", None),
    ("играл с сыном в конструктор", None),
    ("обсуждаем планы на отпуск", None),
    ("съем щас", None),
    ("съем щас, потом пойдём гулять", None),
    ("хочу есть, съем что-нибудь", None),
]


def _load_messages(path: str) -> list[tuple[str, str | None]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("messages") or []
    items: list[tuple[str, str | None]] = []
    for entry in data:
        if isinstance(entry, dict):
            items.append((str(entry.get("text", "")), entry.get("category")))
        else:
            items.append((str(entry), None))
    return items


def _calibrate(examples: list[tuple[str, str | None]]) -> None:
    """Подбор floor/span/margin/min_score по сетке на размеченных примерах.

    Считает cos и margin один раз, затем перебирает пороги. Метрика — F1 по
    «лучшей категории»: для риск-примера ожидаемая категория должна совпасть,
    для бытового — не должно быть категории вовсе. Это калибровка формулы,
    а не оценка продукта: набор маленький и ручной.
    """
    import numpy as np

    from app.services.model_registry import get_risk_embed
    from app.services import risk_embed

    model = get_risk_embed()
    if model is None:
        print("модель не загрузилась — калибровка невозможна")
        return

    anchors = risk_embed._anchor_matrix(model)
    if not anchors:
        print("якорей нет — калибровка невозможна")
        return

    texts = [text for text, _ in examples]
    vectors = risk_embed._encode(
        model, [settings.risk_embed_prompt + text for text in texts]
    )
    categories = list(anchors["categories"])
    neutral = np.sort(vectors @ anchors["neutral"].T, axis=1)[:, -3:].mean(axis=1)
    cos = np.zeros((len(texts), len(categories)))
    margin = np.zeros_like(cos)
    for position, category_id in enumerate(categories):
        similarity = np.sort(
            vectors @ anchors["categories"][category_id].T, axis=1
        )[:, -3:].mean(axis=1)
        cos[:, position] = similarity
        margin[:, position] = similarity - neutral

    risk_idx = [i for i, (_, expected) in enumerate(examples) if expected]
    neutral_idx = [i for i, (_, expected) in enumerate(examples) if not expected]
    print(
        f"\nриск: cos={cos[risk_idx].max(axis=1).mean():.3f} "
        f"margin={margin[risk_idx].max(axis=1).mean():.3f}"
    )
    print(
        f"бытовые: cos={cos[neutral_idx].max(axis=1).mean():.3f} "
        f"margin={margin[neutral_idx].max(axis=1).mean():.3f}"
    )

    best = None
    for floor in np.arange(0.70, 0.93, 0.01):
        for span in np.arange(0.02, 0.16, 0.01):
            raw = np.clip((cos - floor) / span, 0.0, 1.0)
            for margin_min in np.arange(0.0, 0.13, 0.01):
                gated = np.where(margin >= margin_min, raw, 0.0)
                for min_score in np.arange(0.2, 0.85, 0.05):
                    predicted = np.where(
                        gated.max(axis=1) >= min_score, gated.argmax(axis=1), -1
                    )
                    tp = fp = fn = 0
                    for index, (_text, expected) in enumerate(examples):
                        got = None if predicted[index] < 0 else categories[predicted[index]]
                        if expected:
                            if got == expected:
                                tp += 1
                            else:
                                fn += 1
                        elif got:
                            fp += 1
                    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
                    if best is None or f1 > best[0]:
                        best = (
                            float(f1), float(floor), float(span),
                            float(margin_min), float(min_score),
                            (tp, fp, fn),
                        )

    if best:
        f1, floor, span, margin_min, min_score, (tp, fp, fn) = best
        print(
            f"лучший F1={f1:.2f}: floor={floor:.2f} span={span:.2f} "
            f"margin_min={margin_min:.2f} min_score={min_score:.2f} "
            f"(tp={tp} fp={fp} fn={fn})"
        )
        print(
            "ENV: "
            f"RISK_EMBED_COS_FLOOR={floor:.2f} "
            f"RISK_EMBED_COS_SPAN={span:.2f} "
            f"RISK_EMBED_MARGIN_MIN={margin_min:.2f} "
            f"RISK_EMBED_MIN_SCORE={min_score:.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    calibrate = "--calibrate" in argv
    argv = [item for item in argv if item != "--calibrate"]
    examples = _load_messages(argv[0]) if argv else list(EXAMPLES)
    texts = [text for text, _ in examples]

    from app.services.model_registry import get_risk_embed

    if get_risk_embed() is None:
        print("модель не загрузилась — слой недоступен")
        return 1

    started = time.perf_counter()
    risk_embed.score(texts)  # прогрев: якоря считаются один раз на процесс
    scores = risk_embed.score(texts)  # тёплый прогон — его и меряем
    elapsed = time.perf_counter() - started

    print(
        f"сообщений: {len(texts)}  два прогона: {elapsed:.2f}s "
        f"({elapsed / max(1, len(texts)) / 2 * 1000:.1f} мс/сообщение в среднем)"
    )

    best: dict[int, tuple[str, float]] = {}
    for category_id, bucket in scores.items():
        for index, value in bucket.items():
            if value > best.get(index, ("", 0.0))[1]:
                best[index] = (category_id, value)

    print(f"\n{'':<3}{'сообщение':<54}{'ждём':<17}{'слой':<17}score")
    hits = false_positives = 0
    risky_total = 0
    for index, (text, expected) in enumerate(examples):
        got, value = best.get(index, ("—", 0.0))
        if expected:
            risky_total += 1
            if got == expected:
                hits += 1
                mark = "ok "
            else:
                mark = "FN "
        elif got != "—":
            false_positives += 1
            mark = "FP "
        else:
            mark = "   "
        print(f"{mark:<3}{text[:52]:<54}{str(expected):<17}{got:<17}{value:.2f}")

    print(f"\nпопали в ожидаемую категорию: {hits}/{risky_total}")
    print(f"срабатываний на нейтральных: {false_positives}/{len(examples) - risky_total}")
    print(
        f"пороги: cos_floor={settings.risk_embed_cos_floor} "
        f"cos_span={settings.risk_embed_cos_span} "
        f"margin_min={settings.risk_embed_margin_min} "
        f"topk={settings.risk_embed_topk} "
        f"min_score={settings.risk_embed_min_score}"
    )
    policy = risk_rules.load_policy()
    print(
        "якорей в политике: "
        f"{sum(len(c.get('anchorPhrases', [])) for c in policy.get('categories', []))}"
        f" + {len(policy.get('neutralAnchors', []))} нейтральных"
    )
    if calibrate:
        _calibrate(examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
