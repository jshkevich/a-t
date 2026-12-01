"""Оценка LLM-адъюдикатора на размеченном наборе участия.

Набор ``eval/risk_participation/seed.jsonl`` — синтетические примеры
(7 категорий × own/third/topic/warning/victim + бытовые hard negatives).
Метки означают именно **участие автора**, а не тему сообщения. Это
принципиально: публичный sensitive-topics меряет тему, поэтому по нему
нельзя понять, исправляет ли LLM ложные вердикты.

Запуск (в контейнере, лучше на GPU):
    python tools/eval_risk_llm.py
    python tools/eval_risk_llm.py --limit 20
    python tools/eval_risk_llm.py --json /tmp/llm_eval.json

ENV: ``COMPUTE_MODE=cuda|cpu``, ``RISK_LLM_MODEL``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.services import risk_llm  # noqa: E402

DEFAULT_SEED = Path(__file__).resolve().parent.parent / "eval" / "risk_participation" / "seed.jsonl"


def _load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _bootstrap(
    outcomes: list[tuple[bool, bool]], rounds: int = 2000, seed: int = 42
) -> dict:
    """95 % доверительный интервал F1/recall/точности вердикта.

    На 50 примерах разница «0.89 против 0.80» легко может быть шумом: один
    пример весит 2–5 п.п. Без интервала цифры в отчёте выглядят точнее,
    чем есть на самом деле.
    """
    if not outcomes or rounds <= 0:
        return {}
    rng = random.Random(seed)
    size = len(outcomes)
    f1s: list[float] = []
    recalls: list[float] = []
    precisions: list[float] = []
    for _ in range(rounds):
        sample = [outcomes[rng.randrange(size)] for _ in range(size)]
        tp = sum(1 for predicted, expected in sample if predicted and expected)
        fp = sum(1 for predicted, expected in sample if predicted and not expected)
        fn = sum(1 for predicted, expected in sample if not predicted and expected)
        precision, recall, f1 = _prf(tp, fp, fn)
        f1s.append(f1)
        recalls.append(recall)
        precisions.append(precision)

    def _interval(values: list[float]) -> list[float]:
        values = sorted(values)
        low = values[max(0, int(0.025 * len(values)) - 1)]
        high = values[min(len(values) - 1, int(0.975 * len(values)))]
        return [round(low, 3), round(high, 3)]

    return {
        "f1": _interval(f1s),
        "recall": _interval(recalls),
        "precision": _interval(precisions),
    }


def _calibration(
    pairs: list[tuple[float, bool]], bins: int = 10
) -> dict:
    """ECE и Brier по предсказанным категориям: confidence ≈ вероятность?

    Считается только по сообщениям, где модель/каскад поставил вердикт:
    у «none» уверенность 0 по построению, и она бы искусственно улучшала
    калибровку.
    """
    if not pairs:
        return {"ece": None, "brier": None, "count": 0}
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for confidence, correct in pairs:
        index = min(bins - 1, max(0, int(confidence * bins)))
        buckets[index].append((confidence, correct))
    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        average_confidence = sum(item[0] for item in bucket) / len(bucket)
        accuracy = sum(1.0 for item in bucket if item[1]) / len(bucket)
        ece += len(bucket) / len(pairs) * abs(average_confidence - accuracy)
    brier = sum((confidence - (1.0 if correct else 0.0)) ** 2 for confidence, correct in pairs) / len(pairs)
    return {
        "ece": round(ece, 3),
        "brier": round(brier, 3),
        "count": len(pairs),
    }


def _chi2_sf_df1(statistic: float) -> float:
    """Выживающая функция хи-квадрат с 1 степенью свободы."""
    return math.erfc(math.sqrt(max(0.0, statistic) / 2.0))


def compare_reports(path_a: Path, path_b: Path) -> dict:
    """McNemar: различаются ли две конфигурации статистически.

    Сравниваются только строки, где одна конфигурация права, а другая нет.
    На 50 примерах нужен именно парный тест: сравнивать два F1 «на глаз»
    некорректно.
    """
    first = json.loads(path_a.read_text(encoding="utf-8"))
    second = json.loads(path_b.read_text(encoding="utf-8"))
    rows_a = first.get("rows") or []
    rows_b = second.get("rows") or []
    if not rows_a or len(rows_a) != len(rows_b):
        return {
            "error": "в отчётах нет совпадающих по длине rows; перезапустите с --json",
            "rowsA": len(rows_a),
            "rowsB": len(rows_b),
        }
    only_a = sum(1 for a, b in zip(rows_a, rows_b) if a.get("correct") and not b.get("correct"))
    only_b = sum(1 for a, b in zip(rows_a, rows_b) if b.get("correct") and not a.get("correct"))
    discordant = only_a + only_b
    statistic = (
        (abs(only_a - only_b) - 1) ** 2 / discordant if discordant else 0.0
    )
    p_value = _chi2_sf_df1(statistic)
    return {
        "onlyA": only_a,
        "onlyB": only_b,
        "discordant": discordant,
        "statistic": round(statistic, 3),
        "pValue": round(p_value, 4),
        "significant": p_value < 0.05,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--pipeline", action="store_true",
                        help="оценить полный risk.analyze_risk, а не только LLM")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--bootstrap", type=int, default=2000,
                        help="число bootstrap-итераций для 95%% CI (0 — выключить)")
    parser.add_argument("--compare", type=Path,
                        help="JSON-отчёт другой конфигурации: McNemar по строкам")
    args = parser.parse_args(argv)

    rows = _load(args.seed)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        print("пустой набор")
        return 1

    print(f"модель: {settings.risk_llm_model_name}; "
          f"квантование: {getattr(settings, 'risk_llm_quant', 'bf16')}; "
          f"примеров: {len(rows)}; "
          f"режим: {'pipeline' if args.pipeline else 'llm'}")
    predictions: list[dict] = []
    latencies: list[float] = []
    started = time.perf_counter()
    for index, row in enumerate(rows, 1):
        t0 = time.perf_counter()
        if args.pipeline:
            from app.services import risk

            verdicts = risk.analyze_risk([row["text"]])
            category = str(verdicts[0]["category"]) if verdicts else "none"
            result = {
                "category": category,
                "participation": "own" if category != "none" else "none",
                "quote": (verdicts[0].get("evidence") or [""])[0] if verdicts else "",
                "confidence": float(verdicts[0]["confidence"]) if verdicts else 0.0,
                "grounded": bool(verdicts and verdicts[0].get("evidence")),
            }
        else:
            result = risk_llm.classify(row["text"])
        latencies.append(time.perf_counter() - t0)
        predictions.append(result)
        if index % 10 == 0:
            print(f"  ... {index}/{len(rows)}", flush=True)
    total_seconds = time.perf_counter() - started

    participation_ok = 0
    category_tp = category_fp = category_fn = 0
    own_expected = own_predicted = own_correct = 0
    grounded_ok = grounded_total = 0
    fp_examples: list[dict] = []
    outcomes: list[tuple[bool, bool]] = []
    calibration_pairs: list[tuple[float, bool]] = []
    rows_out: list[dict] = []
    per_category: dict[str, dict[str, int]] = {
        cid: {"tp": 0, "fp": 0, "fn": 0} for cid in risk_llm.CATEGORIES
    }

    for row, result in zip(rows, predictions):
        expected_category = str(row.get("category") or "none")
        expected_participation = str(row.get("participation") or "none")
        got_category = str(result.get("category") or "none")
        got_participation = str(result.get("participation") or "none")

        if got_participation == expected_participation:
            participation_ok += 1

        # Вердикт = категория + участие author. Если модель сказала third/
        # topic/warning/victim/none, категория не становится вердиктом.
        if got_participation == "own" and got_category != "none":
            verdict_category = got_category
            own_predicted += 1
        else:
            verdict_category = "none"
        if expected_category != "none":
            own_expected += 1

        if expected_category != "none":
            if verdict_category == expected_category:
                category_tp += 1
                own_correct += 1
                per_category[expected_category]["tp"] += 1
            else:
                category_fn += 1
                per_category[expected_category]["fn"] += 1
        elif verdict_category != "none":
            category_fp += 1
            per_category[verdict_category]["fp"] += 1
            fp_examples.append(
                {
                    "text": row["text"],
                    "expected": expected_participation,
                    "got_category": got_category,
                    "got_participation": got_participation,
                    "confidence": result.get("confidence"),
                }
            )

        if verdict_category != "none":
            grounded_total += 1
            if result.get("grounded"):
                grounded_ok += 1

        predicted_positive = verdict_category != "none"
        expected_positive = expected_category != "none"
        outcomes.append((predicted_positive, expected_positive))
        if predicted_positive:
            calibration_pairs.append(
                (
                    float(result.get("confidence") or 0.0),
                    verdict_category == expected_category,
                )
            )
        rows_out.append(
            {
                "text": str(row["text"])[:200],
                "expectedCategory": expected_category,
                "expectedParticipation": expected_participation,
                "gotCategory": got_category,
                "gotParticipation": got_participation,
                "verdictCategory": verdict_category,
                "confidence": result.get("confidence"),
                "correct": (
                    verdict_category == expected_category
                    if expected_category != "none"
                    else verdict_category == "none"
                ),
            }
        )

    precision, recall, f1 = _prf(category_tp, category_fp, category_fn)
    own_precision, own_recall, own_f1 = _prf(own_correct, own_predicted - own_correct, own_expected - own_correct)
    total = len(rows)
    report = {
        "model": settings.risk_llm_model_name,
        "mode": "pipeline" if args.pipeline else "llm",
        "total": total,
        "participationAccuracy": round(participation_ok / total, 3),
        "categoryPrecision": round(precision, 3),
        "categoryRecall": round(recall, 3),
        "categoryF1": round(f1, 3),
        "categoryTp": category_tp,
        "categoryFp": category_fp,
        "categoryFn": category_fn,
        "ownExpected": own_expected,
        "ownPredicted": own_predicted,
        "ownCorrect": own_correct,
        "ownPrecision": round(own_precision, 3),
        "ownRecall": round(own_recall, 3),
        "ownF1": round(own_f1, 3),
        "groundedRate": round(grounded_ok / grounded_total, 3) if grounded_total else None,
        "groundedTotal": grounded_total,
        "latencyMeanSeconds": round(sum(latencies) / total, 2),
        "latencyTotalSeconds": round(total_seconds, 1),
        "byCategory": per_category,
        "falsePositives": fp_examples[:10],
        "ci": _bootstrap(outcomes, rounds=args.bootstrap),
        "calibration": _calibration(calibration_pairs),
        "rows": rows_out,
    }

    print("\n=== итог ===")
    if args.pipeline:
        # В pipeline-режиме участие выводится из вердикта («есть категория →
        # own»), поэтому accuracy участия тут ничего не значит: ожидаемые
        # third/topic/warning не могут совпасть по построению. Честная цифра
        # участия есть только в режиме --llm.
        print("participation accuracy: n/a (режим pipeline выводит участие из вердикта)")
    else:
        print(f"participation accuracy: {report['participationAccuracy']:.2f}")
    print(
        f"вердикты (own + категория): P={own_precision:.2f} R={own_recall:.2f} "
        f"F1={own_f1:.2f} (tp={own_correct} fp={own_predicted - own_correct} "
        f"fn={own_expected - own_correct})"
    )
    print(
        f"категория без участия: P={precision:.2f} R={recall:.2f} F1={f1:.2f} "
        f"(tp={category_tp} fp={category_fp} fn={category_fn})"
    )
    if report["groundedRate"] is not None:
        print(
            f"цитата подтверждена: {grounded_ok}/{grounded_total} "
            f"({report['groundedRate']:.2f})"
        )
    ci = report.get("ci") or {}
    if ci.get("f1"):
        print(
            f"95% CI: F1 {ci['f1'][0]:.2f}–{ci['f1'][1]:.2f}, "
            f"R {ci['recall'][0]:.2f}–{ci['recall'][1]:.2f}, "
            f"P {ci['precision'][0]:.2f}–{ci['precision'][1]:.2f}"
        )
    calibration = report.get("calibration") or {}
    if calibration.get("ece") is not None:
        print(
            f"калибровка confidence: ECE {calibration['ece']:.2f}, "
            f"Brier {calibration['brier']:.2f} (n={calibration['count']})"
        )
        if calibration["ece"] > 0.2:
            print("  confidence — формула, а не вероятность: не называть её вероятностью")
    print(
        f"время: {report['latencyMeanSeconds']} с/сообщение, "
        f"{report['latencyTotalSeconds']} с всего"
    )
    for category, counts in per_category.items():
        if counts["tp"] or counts["fp"] or counts["fn"]:
            print(
                f"  {category:<17} tp={counts['tp']} fp={counts['fp']} fn={counts['fn']}"
            )
    if fp_examples:
        print("\nложные категории:")
        for item in fp_examples[:5]:
            print(
                f"  «{item['text'][:80]}» -> {item['got_category']} "
                f"({item['got_participation']}, conf={item['confidence']})"
            )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nотчёт: {args.json}")

    if args.compare:
        print("\n=== McNemar против второй конфигурации ===")
        if not args.json:
            print("--compare требует --json: текущий отчёт нужно сохранить в файл")
        else:
            comparison = compare_reports(args.json, args.compare)
            if comparison.get("error"):
                print(comparison["error"])
            else:
                print(
                    f"только в первой верно: {comparison['onlyA']}; "
                    f"только во второй: {comparison['onlyB']}; "
                    f"p={comparison['pValue']} "
                    f"({'различие значимо' if comparison['significant'] else 'различие не значимо'})"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
