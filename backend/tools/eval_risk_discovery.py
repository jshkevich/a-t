"""Сравнение participation-каскада и zero-shot message discovery.

Для discovery FraudLens — позитивы по fraud (посты о мошенничестве), а не
негативы участия. Оба пути получают один и тот же корпус и seed. Метрики
касаются релевантности сообщения категории, а не участия автора.

Запуск из backend (данные не коммитить):

    python tools/eval_risk_discovery.py \
      --sensitive /data/sensitive_topics.csv \
      --fraudlens /data/fraudlens.jsonl \
      --telegram /data/tg_messages.jsonl --telegram-field message \
      --per-category 60 --other 200 --clean 120 \
      --fraudlens-limit 100 --telegram-limit 120 \
      --top-k 100 --seed 42 --json /data/discovery_ab.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings  # noqa: E402
from app.services import model_registry, risk, risk_discovery, runtime  # noqa: E402
from tools.eval_risk_public import (  # noqa: E402
    LABEL_MAP,
    OTHER_LABELS,
    RISK_LABELS,
    _labels,
    _read_sensitive,
    _read_texts,
    _value,
)


def _sha(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _build_corpus(args) -> list[dict]:
    rng = random.Random(args.seed)
    by_text: dict[str, dict] = {}

    def add(text: str, labels: list[str], bucket: str, source: str) -> None:
        text = str(text or "").strip()
        if not text:
            return
        if text not in by_text:
            by_text[text] = {
                "text": text,
                "labels": set(),
                "buckets": set(),
                "sources": set(),
            }
        by_text[text]["labels"].update(labels)
        by_text[text]["buckets"].add(bucket)
        by_text[text]["sources"].add(source)

    if args.sensitive:
        rows = _read_sensitive(args.sensitive)
        for label in RISK_LABELS:
            candidates = [
                row for row in rows
                if _value(row, label) >= args.threshold
                and str(row.get("text") or "").strip()
            ]
            rng.shuffle(candidates)
            for row in candidates[: args.per_category]:
                gold = [
                    LABEL_MAP[item]
                    for item in RISK_LABELS
                    if _value(row, item) >= args.threshold
                ]
                add(str(row["text"]), gold, label, "sensitive_topics")
        other_rows = []
        clean_rows = []
        for row in rows:
            text = str(row.get("text") or "").strip()
            if not text or _labels(row, RISK_LABELS, args.threshold):
                continue
            if _labels(row, OTHER_LABELS, args.threshold):
                other_rows.append(text)
            else:
                clean_rows.append(text)
        rng.shuffle(other_rows)
        rng.shuffle(clean_rows)
        for text in other_rows[: args.other]:
            add(text, [], "other_sensitive", "sensitive_topics")
        for text in clean_rows[: args.clean]:
            add(text, [], "clean", "sensitive_topics")

    if args.fraudlens:
        texts = _read_texts(args.fraudlens, "text_clean")
        rng.shuffle(texts)
        for text in texts[: args.fraudlens_limit]:
            add(text, ["fraud"], "fraudlens", "fraudlens")

    if args.telegram:
        texts = _read_texts(args.telegram, args.telegram_field)
        rng.shuffle(texts)
        for text in texts[: args.telegram_limit]:
            add(text, [], "telegram", "telegram")

    result = []
    for item in by_text.values():
        result.append(
            {
                "text": item["text"],
                "labels": sorted(item["labels"]),
                "buckets": sorted(item["buckets"]),
                "sources": sorted(item["sources"]),
            }
        )
    rng.shuffle(result)
    return result


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _cell(value: float | None) -> str:
    return f"{value:.4f}" if value is not None else "n/a"


def _binary_report(rows: list[dict], predictions: list[set[str]]) -> dict:
    categories = sorted(set(LABEL_MAP.values()) | {"financial_scheme"})
    per_category = {}
    micro = {"tp": 0, "fp": 0, "fn": 0}
    for category in categories:
        counts = {"tp": 0, "fp": 0, "fn": 0}
        predicted_count = 0
        relevant_count = 0
        for row, predicted in zip(rows, predictions):
            gold = category in row["labels"]
            got = category in predicted
            relevant_count += int(gold)
            predicted_count += int(got)
            if gold and got:
                counts["tp"] += 1
            elif got:
                counts["fp"] += 1
            elif gold:
                counts["fn"] += 1
        evaluated = relevant_count > 0
        if evaluated:
            for key in counts:
                micro[key] += counts[key]
        precision, recall, f1 = _prf(counts["tp"], counts["fp"], counts["fn"])
        per_category[category] = {
            **counts,
            "relevant": relevant_count,
            "predicted": predicted_count,
            "evaluated": evaluated,
            "precision": round(precision, 4) if evaluated else None,
            "recall": round(recall, 4) if evaluated else None,
            "f1": round(f1, 4) if evaluated else None,
        }
    precision, recall, f1 = _prf(micro["tp"], micro["fp"], micro["fn"])
    return {
        "micro": {
            **micro,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "byCategory": per_category,
    }


def _ranking_metrics(relevant: set[int], ranked: list[dict], top_k: int) -> dict:
    retrieved = [int(hit["messageIndex"]) for hit in ranked[:top_k]]
    true_positives = sum(index in relevant for index in retrieved)
    precision = true_positives / len(retrieved) if retrieved else 0.0
    recall = true_positives / len(relevant) if relevant else 0.0
    dcg = sum(
        1.0 / math.log2(rank + 2)
        for rank, index in enumerate(retrieved)
        if index in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(top_k, len(relevant))))
    return {
        "relevant": len(relevant),
        "returned": len(retrieved),
        "truePositives": true_positives,
        "evaluated": bool(relevant),
        "precisionAtK": round(precision, 4) if relevant else None,
        "recallAtK": round(recall, 4) if relevant else None,
        "nDCGAtK": round(dcg / ideal, 4) if ideal else None,
    }


def _ranking_report(rows: list[dict], hits: list[dict], top_k: int) -> dict:
    by_category: dict[str, list[dict]] = defaultdict(list)
    for hit in hits:
        by_category[hit["category"]].append(hit)
    report = {}
    for category in sorted(set(LABEL_MAP.values()) | {"financial_scheme"}):
        relevant = {index for index, row in enumerate(rows) if category in row["labels"]}
        ranked = sorted(by_category.get(category, []), key=lambda item: -item["relevanceScore"])
        report[category] = _ranking_metrics(relevant, ranked, top_k)
    return report


def _ranking_curve(rows: list[dict], hits: list[dict], top_ks: list[int]) -> dict:
    by_category: dict[str, list[dict]] = defaultdict(list)
    for hit in hits:
        by_category[hit["category"]].append(hit)
    curve = {}
    for category in sorted(set(LABEL_MAP.values()) | {"financial_scheme"}):
        relevant = {index for index, row in enumerate(rows) if category in row["labels"]}
        ranked = sorted(by_category.get(category, []), key=lambda item: -item["relevanceScore"])
        curve[category] = {
            str(top_k): _ranking_metrics(relevant, ranked, top_k)
            for top_k in top_ks
        }
    return curve


def _micro_curve(rows: list[dict], hits: list[dict], top_ks: list[int]) -> dict:
    by_category: dict[str, list[dict]] = defaultdict(list)
    for hit in hits:
        by_category[hit["category"]].append(hit)
    curve = {}
    for top_k in top_ks:
        predictions: list[set[str]] = [set() for _ in rows]
        selected = []
        for category, category_hits in by_category.items():
            ranked = sorted(category_hits, key=lambda item: -item["relevanceScore"])[:top_k]
            selected.extend(ranked)
            for hit in ranked:
                predictions[int(hit["messageIndex"])].add(category)
        curve[str(top_k)] = {
            **_binary_report(rows, predictions)["micro"],
            "hits": len(selected),
            "uniqueMessages": len({int(hit["messageIndex"]) for hit in selected}),
        }
    return curve


def _negative_report(rows: list[dict], hits: list[dict]) -> dict:
    hit_indexes = {int(hit["messageIndex"]) for hit in hits}
    strong_indexes = {
        int(hit["messageIndex"])
        for hit in hits
        if hit["agreement"] >= 2 and hit["relevanceScore"] >= 0.5
    }
    buckets = sorted({bucket for row in rows for bucket in row["buckets"] if not row["labels"]})
    report = {}
    for bucket in buckets:
        indexes = [index for index, row in enumerate(rows) if bucket in row["buckets"] and not row["labels"]]
        report[bucket] = {
            "total": len(indexes),
            "topKHits": sum(index in hit_indexes for index in indexes),
            "topKRate": round(sum(index in hit_indexes for index in indexes) / len(indexes), 4) if indexes else 0.0,
            "strongHits": sum(index in strong_indexes for index in indexes),
            "strongRate": round(sum(index in strong_indexes for index in indexes) / len(indexes), 4) if indexes else 0.0,
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitive", type=Path)
    parser.add_argument("--fraudlens", type=Path)
    parser.add_argument("--telegram", type=Path)
    parser.add_argument("--telegram-field", default="message")
    parser.add_argument("--per-category", type=int, default=60)
    parser.add_argument("--other", type=int, default=200)
    parser.add_argument("--clean", type=int, default=120)
    parser.add_argument("--fraudlens-limit", type=int, default=100)
    parser.add_argument("--telegram-limit", type=int, default=120)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--skip-baseline", action="store_true",
                        help="не пересчитывать текущий каскад (для подбора top-K)")
    parser.add_argument("--skip-gliner", action="store_true",
                        help="ablation: только lexical + semantic каналы")
    parser.add_argument("--gliner-per-category", type=int,
                        help="override RISK_DISCOVERY_GLINER_PER_CATEGORY; 0 = все")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if not any([args.sensitive, args.fraudlens, args.telegram]):
        parser.error("нужен хотя бы один датасет")

    # Benchmark вызывает модели много раз; выгрузка после каждого сообщения
    # превратила бы замер в повторную загрузку весов.
    settings.risk_gliner_release_after_use = False
    settings.risk_embed_release_after_use = False
    if args.gliner_per_category is not None:
        settings.risk_discovery_gliner_per_category = max(0, args.gliner_per_category)
    rows = _build_corpus(args)
    texts = [row["text"] for row in rows]
    paths = [path for path in (args.sensitive, args.fraudlens, args.telegram) if path]
    print(f"Corpus: {len(rows)} сообщений, seed={args.seed}, sha256={_sha(paths)[:16]}")

    baseline_seconds = 0.0
    baseline = None
    if not args.skip_baseline:
        started = time.perf_counter()
        baseline_predictions: list[set[str]] = []
        for index, text in enumerate(texts, 1):
            verdicts = risk.analyze_risk([text])
            baseline_predictions.append({str(item["category"]) for item in verdicts})
            if index % 50 == 0:
                print(f"  baseline {index}/{len(texts)}")
        baseline_seconds = time.perf_counter() - started
        baseline = _binary_report(rows, baseline_predictions)

    # Большие паузы заставляют сегментатор оставить каждое сообщение отдельно:
    # сравнивается message-level discovery, а не случайная склейка корпуса.
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    dates = [(start + timedelta(hours=5 * index)).isoformat() for index in range(len(texts))]
    started = time.perf_counter()
    discovery_result = risk_discovery.discover_risk(
        texts,
        dates=dates,
        top_k=args.top_k,
        gliner_classifier=(lambda *args, **kwargs: {}) if args.skip_gliner else None,
    )
    discovery_seconds = time.perf_counter() - started
    hits = discovery_result["hits"]
    discovery_predictions: list[set[str]] = [set() for _ in rows]
    for hit in hits:
        discovery_predictions[int(hit["messageIndex"])].add(hit["category"])
    discovery = _binary_report(rows, discovery_predictions)
    ranking = _ranking_report(rows, hits, args.top_k)
    top_ks = sorted({value for value in (5, 10, 20, 50, 100, args.top_k) if value <= args.top_k})
    ranking_curve = _ranking_curve(rows, hits, top_ks)
    micro_curve = _micro_curve(rows, hits, top_ks)

    channel_support = defaultdict(int)
    agreement = defaultdict(int)
    for hit in hits:
        for method in hit["methods"]:
            channel_support[method] += 1
        agreement[str(hit["agreement"])] += 1

    negative_hit_examples = defaultdict(list)
    for hit in hits:
        row = rows[int(hit["messageIndex"])]
        if row["labels"]:
            continue
        for bucket in row["buckets"]:
            if len(negative_hit_examples[bucket]) < 10:
                negative_hit_examples[bucket].append(
                    {
                        "category": hit["category"],
                        "score": hit["relevanceScore"],
                        "agreement": hit["agreement"],
                        "methods": hit["methods"],
                        "text": hit["quote"],
                    }
                )

    payload = {
        "datasetSha256": _sha(paths),
        "seed": args.seed,
        "topK": args.top_k,
        "corpus": {
            "messages": len(rows),
            "buckets": {
                bucket: sum(bucket in row["buckets"] for row in rows)
                for bucket in sorted({bucket for row in rows for bucket in row["buckets"]})
            },
        },
        "compute": {
            **runtime.describe(),
            "modelDevices": model_registry.model_devices(),
        },
        "config": {
            "glinerModel": settings.risk_gliner_model_name,
            "glinerRevision": settings.risk_gliner_model_revision,
            "scanAll": settings.risk_gliner_scan_all,
            "embeddingModel": settings.risk_embed_model_name,
            "embeddingRevision": settings.risk_embed_model_revision,
            "riskEmbedEnabled": settings.risk_embed_enabled,
            "riskEmbedCandidates": settings.risk_embed_candidates,
            "riskGuardEnabled": settings.risk_guard_enabled,
            "riskLlmEnabled": settings.risk_llm_enabled,
            "discovery": {
                "channelLimit": settings.risk_discovery_channel_limit,
                "semanticMarginMin": settings.risk_discovery_semantic_margin_min,
                "glinerMinScore": settings.risk_discovery_gliner_min_score,
                "glinerPerCategory": settings.risk_discovery_gliner_per_category,
                "maxSegments": settings.risk_discovery_max_segments,
                "rrfK": settings.risk_discovery_rrf_k,
            },
        },
        "baseline": (
            {
                **baseline,
                "seconds": round(baseline_seconds, 3),
            }
            if baseline is not None
            else {"skipped": True}
        ),
        "discovery": {
            **discovery,
            "ranking": ranking,
            "rankingCurve": ranking_curve,
            "microCurve": micro_curve,
            "negatives": _negative_report(rows, hits),
            "negativeHitExamples": dict(negative_hit_examples),
            "channelSupport": dict(channel_support),
            "agreement": dict(agreement),
            "meta": discovery_result["meta"],
            "seconds": round(discovery_seconds, 3),
        },
        "limitations": [
            "Публичные topic-метки, не human participation-разметка.",
            "FraudLens для discovery считается fraud-позитивом.",
            "Выборка и operating point не held-out; это инженерное сравнение.",
        ],
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\narm                         precision recall  F1      seconds")
    if baseline is not None:
        print(f"current cascade            {baseline['micro']['precision']:8.4f} {baseline['micro']['recall']:7.4f} {baseline['micro']['f1']:6.4f} {baseline_seconds:8.1f}")
    print(f"discovery top-{args.top_k:<2d}           {discovery['micro']['precision']:8.4f} {discovery['micro']['recall']:7.4f} {discovery['micro']['f1']:6.4f} {discovery_seconds:8.1f}")
    print("\ncategory                    baseline R  discovery R@K  P@K    nDCG@K")
    for category, item in ranking.items():
        baseline_recall = baseline["byCategory"][category]["recall"] if baseline else None
        print(
            f"{category:24s} {_cell(baseline_recall):>9s} "
            f"{_cell(item['recallAtK']):>12s} {_cell(item['precisionAtK']):>7s} {_cell(item['nDCGAtK']):>8s}"
        )
    print("\ntop-K   precision recall  F1      hits unique")
    for top_k, item in micro_curve.items():
        print(f"{top_k:>5s} {item['precision']:9.4f} {item['recall']:7.4f} {item['f1']:6.4f} {item['hits']:5d} {item['uniqueMessages']:6d}")
    print("\nchannel support:", dict(channel_support), "agreement:", dict(agreement))
    print("negative rates:", payload["discovery"]["negatives"])
    if args.json:
        print(f"JSON: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
