"""A/B тональности: CEDR+mapping/rules против native 3-class+rules.

Запуск (из backend):
    python tools/compare_sentiment.py --data eval/sentiment/seed.jsonl \
        --json /tmp/opencode/sentiment_ab.json

Seed синтетический: это smoke/регрессия, а не held-out качество на Telegram.
Модели грузятся последовательно, ревизии фиксируются в manifest.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.services.emotions import sentiment_from_result  # noqa: E402

LABELS = ("positive", "neutral", "negative")


def _rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return 0.0


def _release() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _metrics(
    y_true: list[str], y_pred: list[str], confidences: list[float] | np.ndarray
) -> dict:
    count = len(y_true)
    correct = sum(a == b for a, b in zip(y_true, y_pred))
    per_class = {}
    f1s = []
    confusion = {label: {other: 0 for other in LABELS} for label in LABELS}
    for truth, pred in zip(y_true, y_pred):
        confusion[truth][pred] += 1
    for label in LABELS:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in LABELS if other != label)
        fn = sum(confusion[label][other] for other in LABELS if other != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(confusion[label].values()),
        }
        f1s.append(f1)
    # Калибровка top-label: confidence и правильность относятся к одному и
    # тому же y_pred, включая lexical guard. Brier здесь — бинарная оценка
    # события «верный top-label», а не выдуманная нормировка sigmoid-оценок CEDR.
    confidence = np.asarray(confidences, dtype=np.float64)
    if confidence.shape != (count,):
        raise ValueError("confidences length must match predictions")
    confidence = np.clip(confidence, 0.0, 1.0)
    prediction_correct = np.asarray(
        [actual == predicted for actual, predicted in zip(y_true, y_pred)],
        dtype=np.float64,
    )
    ece = 0.0
    for low, high in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            ece += mask.mean() * abs(confidence[mask].mean() - prediction_correct[mask].mean())
    return {
        "n": count,
        "accuracy": round(correct / count, 4) if count else 0.0,
        "macroF1": round(float(np.mean(f1s)), 4),
        "perClass": per_class,
        "confusion": confusion,
        "ece": round(float(ece), 4),
        "brier": round(float(np.mean((confidence - prediction_correct) ** 2)), 4),
    }


def _slice_metrics(
    rows: list[dict], predictions: list[str], confidences: list[float]
) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[str(row.get("slice") or "all")].append(index)
    return {
        name: _metrics(
            [rows[index]["label"] for index in indexes],
            [predictions[index] for index in indexes],
            [confidences[index] for index in indexes],
        )
        for name, indexes in sorted(groups.items())
    }


def _bootstrap(rows: list[dict], left: list[str], right: list[str], runs: int, seed: int) -> dict:
    dialogues: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        dialogues[str(row.get("dialogueId") or row["id"])].append(index)
    groups = list(dialogues.values())
    truth = [row["label"] for row in rows]
    rng = np.random.default_rng(seed)
    accuracy_deltas = []
    f1_deltas = []
    for _ in range(runs):
        selected = [index for group in rng.integers(0, len(groups), len(groups)) for index in groups[int(group)]]
        sample_truth = [truth[index] for index in selected]
        sample_left = [left[index] for index in selected]
        sample_right = [right[index] for index in selected]
        left_metrics = _metrics(sample_truth, sample_left, np.zeros(len(selected)))
        right_metrics = _metrics(sample_truth, sample_right, np.zeros(len(selected)))
        accuracy_deltas.append(right_metrics["accuracy"] - left_metrics["accuracy"])
        f1_deltas.append(right_metrics["macroF1"] - left_metrics["macroF1"])
    return {
        "accuracyDelta": round(float(np.mean(accuracy_deltas)), 4),
        "accuracyDeltaCI95": [
            round(float(value), 4)
            for value in np.percentile(accuracy_deltas, [2.5, 97.5])
        ],
        "macroF1Delta": round(float(np.mean(f1_deltas)), 4),
        "macroF1DeltaCI95": [
            round(float(value), 4)
            for value in np.percentile(f1_deltas, [2.5, 97.5])
        ],
    }


def _mcnemar(truth: list[str], left: list[str], right: list[str]) -> dict:
    left_correct = np.array([a == b for a, b in zip(truth, left)])
    right_correct = np.array([a == b for a, b in zip(truth, right)])
    only_left = int(np.sum(left_correct & ~right_correct))
    only_right = int(np.sum(~left_correct & right_correct))
    discordant = only_left + only_right
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, k) for k in range(min(only_left, only_right) + 1))
        p_value = min(1.0, 2 * tail / (2 ** discordant))
    return {"onlyCedr": only_left, "onlyNative": only_right, "pValueExact": round(p_value, 4)}


def _run_model(
    rows: list[dict], backend: str, device: str, batch_size: int
) -> tuple[dict, list[str], list[str]]:
    from transformers import pipeline

    if backend == "native":
        name = settings.sentiment_model_name
        revision = settings.sentiment_model_revision
    else:
        name = settings.emotion_model_name
        revision = settings.emotion_model_revision
    texts = [str(row["text"]) for row in rows]
    rss_before = _rss_mb()
    started = datetime.now(timezone.utc).timestamp()
    pipe = pipeline(
        "text-classification",
        model=name,
        revision=revision or None,
        device=device,
        top_k=None,
    )
    load_seconds = round(datetime.now(timezone.utc).timestamp() - started, 3)
    rss_loaded = _rss_mb()
    cold_started = datetime.now(timezone.utc).timestamp()
    results = pipe(texts, batch_size=batch_size)
    cold_seconds = round(datetime.now(timezone.utc).timestamp() - cold_started, 3)
    warm_started = datetime.now(timezone.utc).timestamp()
    pipe(texts, batch_size=batch_size)
    warm_seconds = round(datetime.now(timezone.utc).timestamp() - warm_started, 3)
    decisions = [
        sentiment_from_result(result, text, backend)
        for result, text in zip(results, texts)
    ]
    if any(item is None for item in decisions):
        raise RuntimeError("sentiment pipeline returned an empty result")
    raw_predictions = [item["proposedSentiment"] for item in decisions]
    confidences = [item["score"] for item in decisions]
    refined = [item["sentiment"] for item in decisions]
    truth = [row["label"] for row in rows]
    report = {
        "model": name,
        "revision": revision,
        "loadSeconds": load_seconds,
        "coldInferenceSeconds": cold_seconds,
        "warmInferenceSeconds": warm_seconds,
        "rssBeforeLoadMb": rss_before,
        "rssAfterLoadMb": rss_loaded,
        "raw": _metrics(truth, raw_predictions, confidences),
        "refined": _metrics(truth, refined, confidences),
        "refinedSlices": _slice_metrics(rows, refined, confidences),
        "guardFlipRate": round(
            sum(a != b for a, b in zip(raw_predictions, refined)) / len(rows), 4
        ),
    }
    del pipe
    _release()
    return report, raw_predictions, refined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="eval/sentiment/seed.jsonl")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    path = Path(args.data)
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit("empty dataset")
    allowed = set(LABELS)
    if any(row.get("label") not in allowed for row in rows):
        raise SystemExit("labels must be positive|neutral|negative")
    if args.device == "auto":
        import torch

        device = 0 if torch.cuda.is_available() else -1
    else:
        device = 0 if args.device == "cuda" else -1

    cedr, cedr_raw, cedr_refined = _run_model(
        rows, "cedr", device, args.batch_size
    )
    native, native_raw, native_refined = _run_model(
        rows, "native", device, args.batch_size
    )
    truth = [row["label"] for row in rows]
    paired = {
        "raw": {
            "bootstrapNativeMinusCedr": _bootstrap(
                rows, cedr_raw, native_raw, args.bootstrap, args.seed
            ),
            "mcnemar": _mcnemar(truth, cedr_raw, native_raw),
        },
        "refined": {
            "bootstrapNativeMinusCedr": _bootstrap(
                rows, cedr_refined, native_refined, args.bootstrap, args.seed
            ),
            "mcnemar": _mcnemar(truth, cedr_refined, native_refined),
        },
    }
    payload = {
        "dataset": str(path),
        "datasetSha256": hashlib.sha256(raw).hexdigest(),
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "device": "cuda:0" if device == 0 else "cpu",
        "batchSize": args.batch_size,
        "truncation": "tokenizer/model default",
        "cedr": cedr,
        "native": native,
        "pairedNativeMinusCedr": paired,
        "limitations": [
            "Синтетический seed, не held-out Telegram-разметка.",
            "Score не откалиброван; ECE/Brier описывают top-label confidence.",
            "CEDR и native используют один и тот же production-адаптер top emotion.",
            "Brier — бинарная оценка правильности top-label после lexical guard.",
            "Модели грузятся последовательно; RSS после загрузки не пик.",
        ],
    }
    if args.json:
        output = Path(args.json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Dataset: {path} (n={len(rows)}, sha256={payload['datasetSha256'][:16]})")
    print("arm                         accuracy macro-F1    ECE  Brier guard-flip cold/warm s")
    for name, arm in (("CEDR raw", cedr["raw"]), ("CEDR + rules", cedr["refined"]),
                      ("Native raw", native["raw"]), ("Native + rules", native["refined"])):
        source = cedr if name.startswith("CEDR") else native
        print(
            f"{name:27s} {arm['accuracy']:8.4f} {arm['macroF1']:9.4f} "
            f"{arm['ece']:6.4f} {arm['brier']:6.4f} {source['guardFlipRate']:10.4f} "
            f"{source['coldInferenceSeconds']:7.3f}/{source['warmInferenceSeconds']:.3f}"
        )
    refined_pair = paired["refined"]
    print(
        "Native-CEDR refined: accuracy delta "
        f"{refined_pair['bootstrapNativeMinusCedr']['accuracyDelta']:+.4f} "
        f"CI95={refined_pair['bootstrapNativeMinusCedr']['accuracyDeltaCI95']}, "
        f"macro-F1 delta={refined_pair['bootstrapNativeMinusCedr']['macroF1Delta']:+.4f} "
        f"CI95={refined_pair['bootstrapNativeMinusCedr']['macroF1DeltaCI95']}, "
        f"McNemar p={refined_pair['mcnemar']['pValueExact']:.4f}"
    )
    if args.json:
        print(f"JSON: {args.json}")


if __name__ == "__main__":
    main()
