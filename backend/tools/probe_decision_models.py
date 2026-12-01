"""Проверка decision / System-1 моделей на наборе участия.

Вопрос, который здесь закрывается: заменяет ли специализированная «модель
выбора» (decider) наш LLM-адъюдикатор. Класс decider-моделей отвечает не
генерацией, а вероятностями по заданным вариантам, поэтому быстрее и
калиброваннее; проверяется, переносится ли это на русское участие автора.

Два представителя:

1. ``fastino/GLiNER2.5-multi-Decide`` — 287M, мультиязычная, Apache-2.0,
   ставится вместе с ``gliner2``. Один forward на несколько голов.
2. ``StrandsAgents/strands-decider-2B-qwen3.5-v1-2610`` — 2B, LoRA на
   Qwen3.5-2B плюс readout-голова, Apache-2.0. Требует
   ``pip install strands-decider`` (в образ не входит, импорт ленивый).

Запуск (веса скачиваются с HF, в репозиторий не коммитятся):

    python tools/probe_decision_models.py --backend gliner --device cuda
    python tools/probe_decision_models.py --backend strands --device cuda
    python tools/probe_decision_models.py --backend both --limit 10

Результат — точность участия и категории на ``eval/risk_participation``
плюс время на сообщение. Это замер на синтетическом наборе, а не качество
продукта: реальной разметки participation нет.

На 6 ГБ VRAM режим ``--backend both`` требует свободной карты: Decide и
Strands вместе не помещаются, а бэкенд приложения держит ~1.7 ГБ под свои
модели. Перед прогоном остановите его (``docker stop my_backend``) и поднимите
обратно после; модели внутри прогона освобождаются через ``_free_gpu``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_SEED = (
    Path(__file__).resolve().parent.parent
    / "eval"
    / "risk_participation"
    / "seed.jsonl"
)

# Метки головы участия. Английские варианты работают лучше русских: модели
# этого класса обучены на английских операционных решениях, и русская
# формулировка варианта сбивает выбор (замер: 9/10 против 8/10 на первых
# десяти примерах).
PARTICIPATION_LABELS = {
    "own": "автор говорит о своём действии",
    "third": "автор говорит о действии другого человека",
    "topic": "автор рассуждает о теме или пересказывает новость",
    "warning": "автор предупреждает читателей об опасности",
    "victim": "автор пострадал от чужого действия",
    "none": "бытовое сообщение без рискованного действия",
}

CATEGORY_LABELS = {
    "drugs": "наркотики",
    "weapons": "оружие",
    "pornography": "порнография",
    "extremism": "экстремизм",
    "gambling": "азартные игры",
    "financial_scheme": "финансовые схемы",
    "fraud": "мошенничество",
    "none": "нет рискованной категории",
}


def _free_gpu() -> None:
    """Освободить VRAM между двумя моделями одного прогона.

    Decide (287M) и Strands (2B) вместе на 6 ГБ не помещаются: после первого
    бэкенда кэш аллокатора держит память, и вторая загрузка падает по OOM.
    """
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_seed(path: Path, limit: int) -> list[dict]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows[: limit or None]


def _metrics(rows: list[dict], predictions: list[tuple[str, str, float]], elapsed: float) -> dict:
    """Точность участия/категории, матрица ошибок и время."""
    n = len(rows)
    correct_participation = 0
    correct_category = 0
    confusion: Counter = Counter()
    cat_true_positive: Counter = Counter()
    cat_false_negative: Counter = Counter()
    cat_false_positive: Counter = Counter()
    confidence_pairs: list[tuple[bool, float]] = []

    for row, (got_participation, got_category, confidence) in zip(rows, predictions):
        expected_participation = str(row.get("participation") or "none")
        expected_category = str(row.get("category") or "none")
        confusion[(expected_participation, got_participation)] += 1
        correct_participation += int(got_participation == expected_participation)
        correct_category += int(got_category == expected_category)
        confidence_pairs.append((got_participation == expected_participation, confidence))

        if expected_category != "none" and got_category == expected_category:
            cat_true_positive[expected_category] += 1
        elif expected_category != "none":
            cat_false_negative[expected_category] += 1
        elif got_category != "none":
            cat_false_positive[got_category] += 1

    report: dict = {
        "n": n,
        "secondsPerMessage": round(elapsed / max(1, n), 3),
        "participationAccuracy": round(correct_participation / max(1, n), 2),
        "categoryAccuracy": round(correct_category / max(1, n), 2),
        "confusion": {
            f"{expected}->{got}": count
            for (expected, got), count in confusion.most_common()
        },
        "categoryTruePositive": dict(cat_true_positive),
        "categoryFalseNegative": dict(cat_false_negative),
        "categoryFalsePositive": dict(cat_false_positive),
    }
    # Калибровка ответа участия: точность среди ответов с уверенностью выше
    # порога. Малые n подписываем числом, а не выдаём за кривую.
    calibration = {}
    for threshold in (0.5, 0.7, 0.9):
        subset = [ok for ok, confidence in confidence_pairs if confidence >= threshold]
        if subset:
            calibration[f">={threshold}"] = {
                "n": len(subset),
                "accuracy": round(sum(subset) / len(subset), 2),
            }
    report["calibration"] = calibration
    return report


# Decide обучена на английских операционных метках: с русскими вариантами
# она чаще путает «своё действие» с «темой» (замер: «вчера купил закладку»
# -> «тема или новость»). Поэтому голове передаются английские метки, а
# Strands decider, наоборот, лучше отвечает на русский вопрос.
DECIDE_PARTICIPATION = {
    "own action": "own",
    "another person's action": "third",
    "topic or news": "topic",
    "warning to others": "warning",
    "author is a victim": "victim",
    "ordinary message, no sensitive action": "none",
}
DECIDE_CATEGORY = {
    "drugs": "drugs",
    "weapons": "weapons",
    "pornography": "pornography",
    "extremism": "extremism",
    "gambling": "gambling",
    "financial schemes": "financial_scheme",
    "fraud": "fraud",
    "none": "none",
}


def _run_gliner(rows: list[dict]) -> tuple[list[tuple[str, str, float]], float]:
    from gliner2 import AutoExtractor

    model = AutoExtractor.from_pretrained("fastino/GLiNER2.5-multi-Decide")
    heads = {
        "participation": list(DECIDE_PARTICIPATION),
        "category": list(DECIDE_CATEGORY),
    }
    value_to_participation = DECIDE_PARTICIPATION
    value_to_category = DECIDE_CATEGORY

    predictions: list[tuple[str, str, float]] = []
    started = time.time()
    for row in rows:
        out = model.classify_text(row["text"], heads)
        participation = value_to_participation.get(str(out.get("participation")), str(out.get("participation")))
        category = value_to_category.get(str(out.get("category")), str(out.get("category")))
        # Decide не отдаёт уверенность участия отдельным полем: вероятность
        # остаётся внутри модели, наружу приходит только выбор.
        predictions.append((participation, category, 0.0))
    return predictions, time.time() - started


def _run_strands(rows: list[dict], device: str) -> tuple[list[tuple[str, str, float]], float]:
    try:
        from strands_decider.infer import load_engine
        from strands_decider.schema import ChoiceQuestion
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise SystemExit(
            "strands-decider не установлен: pip install strands-decider "
            "(и удалите torchvision, если он конфликтует: pip uninstall -y torchvision)"
        ) from exc

    participation_question = ChoiceQuestion(
        type="choice",
        instructions="Кто в этом сообщении совершает действие?",
        criteria=PARTICIPATION_LABELS,
    )
    category_question = ChoiceQuestion(
        type="choice",
        instructions="Какая категория риска соответствует сообщению?",
        criteria=CATEGORY_LABELS,
    )
    engine = load_engine(
        "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610", device=device
    )

    predictions: list[tuple[str, str, float]] = []
    started = time.time()
    for row in rows:
        answer = engine.ask(
            state=row["text"],
            questions={
                "participation": participation_question,
                "category": category_question,
            },
        )
        participation = answer.answers["participation"]
        category = answer.answers["category"]
        predictions.append(
            (participation.choice, category.choice, float(participation.confidence))
        )
    return predictions, time.time() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gliner", "strands", "both"), default="gliner")
    parser.add_argument("--seed", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=0, help="0 — весь набор")
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--json", type=Path, help="куда сохранить отчёт")
    args = parser.parse_args(argv)

    rows = _load_seed(args.seed, args.limit)
    report: dict = {"seed": str(args.seed), "rows": len(rows), "results": {}}

    if args.backend in ("gliner", "both"):
        print("== GLiNER2.5-multi-Decide (287M)")
        predictions, elapsed = _run_gliner(rows)
        result = _metrics(rows, predictions, elapsed)
        report["results"]["glinerDecide"] = result
        print(f"   участие: {result['participationAccuracy']}, "
              f"категория: {result['categoryAccuracy']}, "
              f"{result['secondsPerMessage'] * 1000:.0f} мс/сообщение")
        # Перед второй моделью освободить VRAM: 287M + 2B на 6 ГБ не влезают.
        _free_gpu()

    if args.backend in ("strands", "both"):
        print("== strands-decider-2B-qwen3.5-v1-2610")
        predictions, elapsed = _run_strands(rows, args.device)
        result = _metrics(rows, predictions, elapsed)
        report["results"]["strandsDecider2B"] = result
        print(f"   участие: {result['participationAccuracy']}, "
              f"категория: {result['categoryAccuracy']}, "
              f"{result['secondsPerMessage'] * 1000:.0f} мс/сообщение")
        for threshold, block in result["calibration"].items():
            print(f"   уверенность {threshold}: n={block['n']}, точность {block['accuracy']}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"отчёт: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
