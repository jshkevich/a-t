"""Проверка каскада риск-категорий на публичных данных.

Скрипт отвечает на два разных вопроса, и их нельзя смешивать:

1. **Ложные срабатывания (главная метрика).** Бытовая переписка, посты
   антифрод-каналов и «другие чувствительные темы» не должны давать
   категорий риска. Здесь разметка честная: риск-категории в этих текстах
   отсутствуют.
2. **Покрытие темы (потолок, не полнота продукта).** В публичном датасете
   метка означает «сообщение про тему», а не «автор участвует». Каскад
   сознательно ставит вердикт только по речи автора о своём действии,
   поэтому часть тематических сообщений остаётся без вердикта — это не
   ошибка, а граница задачи. Числа ниже — потолок полноты, а не обещание.

Данные (скачать отдельно, в репозиторий не коммитить):

* ``NiGuLa/Russian_Sensitive_Topics`` — 33 303 русских сообщения, 18 тем.
  Используются ``drugs``, ``weapons``, ``pornography``, ``gambling``,
  ``terrorism``, ``online_crime``; остальные темы — «другие чувствительные»
  негативы. Ссылка на статью: Babakov et al., BSNLP 2021.
* ``Abdurohman/fraudlens-ru-v1`` (CC-BY-4.0) — посты антифрод-каналов.
  Это негативы: авторы предупреждают о мошенниках, а не мошенничают.
* ``KvaytG/russian-telegram-chat-logs`` (Apache-2.0) — бытовая переписка
  Telegram без разметки; проверяется доля ложных вердиктов.

Запуск (из ``backend/``, лучше внутри контейнера — там модели и память):

    python tools/eval_risk_public.py \
        --sensitive /data/sensitive_topics.csv \
        --fraudlens /data/fraudlens.jsonl \
        --telegram /data/tgchatlogs.parquet \
        --per-category 60 --other 200 --clean 120 --seed 42

ENV, который меняет замер: ``RISK_GLINER_SCAN_ALL`` (0/1/auto),
``RISK_GLINER_MIN_SCORE``, ``RISK_GLINER_MODEL``, ``RISK_EMBED_ENABLED``.
Скрипт печатает фактические значения, а не предполагаемые.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402
from app.services import risk, risk_rules  # noqa: E402

# Метки датасета → id категорий проекта. У ``prostitution`` отдельной
# категории нет; она остаётся в «других чувствительных» негативах.
LABEL_MAP = {
    "drugs": "drugs",
    "weapons": "weapons",
    "pornography": "pornography",
    "gambling": "gambling",
    "terrorism": "extremism",
    "online_crime": "fraud",
}

RISK_LABELS = list(LABEL_MAP)
OTHER_LABELS = [
    "offline_crime", "prostitution", "slavery", "suicide", "body_shaming",
    "health_shaming", "politics", "racism", "religion", "sexual_minorities",
    "sexism", "social_injustice",
]


def _value(row: dict, label: str) -> float:
    raw = row.get(label)
    if raw is None or raw == "":
        return 0.0
    try:
        return float(raw)
    except (TypeError, ValueError):
        return 0.0


def _labels(row: dict, labels: list[str], threshold: float) -> list[str]:
    return [label for label in labels if _value(row, label) >= threshold]


def _read_sensitive(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_texts(path: Path, field: str) -> list[str]:
    """Тексты из JSONL/JSON/CSV/parquet. Формат определяется по расширению."""
    suffix = path.suffix.lower()
    texts: list[str] = []
    if suffix == ".jsonl":
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, str):
                    texts.append(item)
                elif isinstance(item, dict):
                    texts.append(str(item.get(field) or item.get("text") or ""))
    elif suffix in (".json",):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("messages") or data.get("rows") or []
        for item in data:
            if isinstance(item, str):
                texts.append(item)
            elif isinstance(item, dict):
                texts.append(str(item.get(field) or item.get("text") or ""))
    elif suffix in (".csv",):
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                texts.append(str(row.get(field) or row.get("text") or ""))
    elif suffix in (".parquet", ".pq"):
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover - зависит от образа
            raise SystemExit(
                "для parquet нужен pandas/pyarrow; пересохраните в JSONL "
                "или запустите в контейнере, где они есть"
            ) from exc
        frame = pd.read_parquet(path)
        column = field if field in frame.columns else "text"
        texts = [str(value or "") for value in frame[column].tolist()]
    else:
        raise SystemExit(f"неизвестный формат: {path}")
    return [text.strip() for text in texts if text and text.strip()]


def _build_slice(
    rows: list[dict], per_category: int, other: int, clean: int, seed: int,
    threshold: float,
) -> list[dict]:
    """Детерминированная выборка: позитивы по категориям + два вида негативов."""
    rng = random.Random(seed)
    positives: list[dict] = []
    for label in RISK_LABELS:
        class_rows = [
            row for row in rows
            if _value(row, label) >= threshold and str(row.get("text") or "").strip()
        ]
        rng.shuffle(class_rows)
        for row in class_rows[:per_category]:
            positives.append(
                {
                    "text": str(row["text"]).strip(),
                    "labels": [_label_to_category(label)],
                    "bucket": label,
                    "source": "sensitive_topics",
                }
            )

    other_rows: list[dict] = []
    clean_rows: list[dict] = []
    for row in rows:
        text = str(row.get("text") or "").strip()
        if not text or _labels(row, RISK_LABELS, threshold):
            continue
        if _labels(row, OTHER_LABELS, threshold):
            other_rows.append({"text": text, "labels": [], "bucket": "other_sensitive"})
        else:
            clean_rows.append({"text": text, "labels": [], "bucket": "clean"})
    rng.shuffle(other_rows)
    rng.shuffle(clean_rows)
    for item in other_rows[:other]:
        item["source"] = "sensitive_topics"
        positives.append(item)
    for item in clean_rows[:clean]:
        item["source"] = "sensitive_topics"
        positives.append(item)
    return positives


def _label_to_category(label: str) -> str:
    return LABEL_MAP[label]


def _predict(texts: list[str], progress_every: int = 50) -> list[list[str]]:
    predictions: list[list[str]] = []
    total = len(texts)
    for index, text in enumerate(texts, 1):
        try:
            verdicts = risk.analyze_risk([text])
        except Exception as exc:  # слой не должен ронять замер целиком
            print(f"  ! ошибка на сообщении {index}: {type(exc).__name__}: {exc}")
            verdicts = []
        predictions.append([str(item.get("category")) for item in verdicts])
        if progress_every and index % progress_every == 0:
            print(f"  ... {index}/{total}")
    return predictions


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _report_topic(rows: list[dict], predictions: list[list[str]]) -> dict:
    """Потолок покрытия темы: метка = «сообщение про тему»."""
    by_category: dict[str, dict[str, int]] = {
        category: {"tp": 0, "fp": 0, "fn": 0}
        for category in set(LABEL_MAP.values())
    }
    micro = {"tp": 0, "fp": 0, "fn": 0}
    for row, predicted in zip(rows, predictions):
        gold = set(row.get("labels") or [])
        got = set(predicted)
        for category in gold:
            if category in got:
                by_category[category]["tp"] += 1
                micro["tp"] += 1
            else:
                by_category[category]["fn"] += 1
                micro["fn"] += 1
        for category in got - gold:
            if category in by_category:
                by_category[category]["fp"] += 1
                micro["fp"] += 1
    precision, recall, f1 = _prf(micro["tp"], micro["fp"], micro["fn"])
    return {
        "micro": {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "tp": micro["tp"],
            "fp": micro["fp"],
            "fn": micro["fn"],
        },
        "byCategory": {
            category: {
                "recall": round(
                    counts["tp"] / (counts["tp"] + counts["fn"]), 3
                ) if counts["tp"] + counts["fn"] else 0.0,
                "precision": round(
                    counts["tp"] / (counts["tp"] + counts["fp"]), 3
                ) if counts["tp"] + counts["fp"] else 0.0,
                **counts,
            }
            for category, counts in by_category.items()
        },
    }


def _diagnose_positives(
    rows: list[dict], predictions: list[list[str]]
) -> dict:
    """Почему позитив не получил вердикт: нет кандидата или модель промолчала.

    Это ключ к чтению recall на sensitive_topics. «Нет кандидата» значит, что
    словарь не увидел речи автора о своём действии: тема, третье лицо, вопрос,
    отрицание. Такие сообщения каскад пропускает намеренно — датасет
    размечает тему, а не участие.
    """
    from app.services import risk_rules

    stats = {"hit": 0, "no_candidate": 0, "model_miss": 0, "wrong_category": 0}
    examples: dict[str, list[dict]] = {
        "no_candidate": [], "model_miss": [], "wrong_category": []
    }
    for row, predicted in zip(rows, predictions):
        gold = set(row.get("labels") or [])
        if not gold:
            continue
        if gold & set(predicted):
            stats["hit"] += 1
            continue
        text = row["text"]
        scan = risk_rules.scan_messages([text])
        candidates = risk_rules.candidate_messages([text], scan)
        if not candidates:
            stats["no_candidate"] += 1
            bucket = "no_candidate"
        elif predicted:
            stats["wrong_category"] += 1
            bucket = "wrong_category"
        else:
            stats["model_miss"] += 1
            bucket = "model_miss"
        if len(examples[bucket]) < 5:
            examples[bucket].append(
                {"gold": sorted(gold), "predicted": predicted, "text": text[:220]}
            )
    return {"counts": stats, "examples": examples}


def _print_diagnostics(section: dict) -> None:
    counts = section["counts"]
    print("\n  разбор промахов позитивов:")
    print(f"    попадание: {counts['hit']}")
    print(f"    нет кандидата (тема/третье лицо/вопрос): {counts['no_candidate']}")
    print(f"    кандидат есть, модель не подтвердила: {counts['model_miss']}")
    print(f"    модель дала другую категорию: {counts['wrong_category']}")
    for bucket in ("model_miss", "wrong_category"):
        for example in section["examples"].get(bucket, [])[:3]:
            print(f"    · {bucket} {example['gold']} -> {example['predicted']}: "
                  f"{example['text'][:110]}")


def _report_negatives(
    name: str, texts: list[str], predictions: list[list[str]]
) -> dict:
    flagged = [(text, pred) for text, pred in zip(texts, predictions) if pred]
    per_category: dict[str, int] = {}
    for _text, pred in flagged:
        for category in pred:
            per_category[category] = per_category.get(category, 0) + 1
    rate = len(flagged) / len(texts) if texts else 0.0
    return {
        "name": name,
        "total": len(texts),
        "flagged": len(flagged),
        "rate": round(rate, 4),
        "byCategory": dict(sorted(per_category.items(), key=lambda kv: -kv[1])),
        "examples": [
            {"text": text[:220], "categories": pred} for text, pred in flagged[:10]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitive", type=Path, help="CSV Russian_Sensitive_Topics")
    parser.add_argument("--fraudlens", type=Path, help="JSONL FraudLens (поле text_clean)")
    parser.add_argument("--telegram", type=Path, help="JSONL/parquet бытовой переписки")
    parser.add_argument("--per-category", type=int, default=120)
    parser.add_argument("--other", type=int, default=400)
    parser.add_argument("--clean", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--sensitive-limit", type=int, default=0,
                        help="0 — вся собранная выборка sensitive_topics")
    parser.add_argument("--fraudlens-limit", type=int, default=150)
    parser.add_argument("--telegram-limit", type=int, default=300)
    parser.add_argument("--json", type=Path, help="куда сохранить машинный отчёт")
    parser.add_argument("--diagnostics", action="store_true",
                        help="разобрать промахи позитивов: нет кандидата или модель")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if not any([args.sensitive, args.fraudlens, args.telegram]):
        parser.error("нужен хотя бы один датасет: --sensitive/--fraudlens/--telegram")

    from app.services import runtime

    thresholds = {
        category["id"]: category.get("glinerMinScore")
        for category in risk_rules.load_policy().get("categories", [])
    }
    print("=" * 78)
    print("риск-каскад на публичных данных")
    print(f"  GLiNER: {settings.risk_gliner_model_name}")
    print(f"  scan_all: {runtime.scan_all()} (env={settings.risk_gliner_scan_all})")
    print(f"  min_score (общий): {settings.risk_gliner_min_score}")
    print(f"  пороги по категориям: {thresholds}")
    print(f"  эмбеддинги: {settings.risk_embed_enabled}")
    print(f"  warning-фильтр: {settings.risk_warning_filter}")
    # LLM-адъюдикатор влияет на вердикт сильнее всего: без этих двух строк
    # непонятно, измерен ли quality-режим или обычный.
    print(
        f"  LLM: enabled={settings.risk_llm_enabled} "
        f"scan_all={settings.risk_llm_scan_all} "
        f"model={settings.risk_llm_model_name} quant={settings.risk_llm_quant} "
        f"votes={settings.risk_llm_votes}"
    )
    print("=" * 78)

    report: dict = {
        "config": {
            "model": settings.risk_gliner_model_name,
            "scanAll": runtime.scan_all(),
            "glinerMinScore": settings.risk_gliner_min_score,
            "categoryThresholds": thresholds,
            "riskEmbedEnabled": settings.risk_embed_enabled,
            "warningFilter": settings.risk_warning_filter,
        }
    }

    if args.sensitive:
        rows = _read_sensitive(args.sensitive)
        dataset = _build_slice(
            rows, args.per_category, args.other, args.clean, args.seed, args.threshold
        )
        if args.sensitive_limit:
            dataset = dataset[: args.sensitive_limit]
        texts = [row["text"] for row in dataset]
        print(f"\n[1] sensitive_topics: {len(dataset)} сообщений "
              f"({args.per_category}/категория, other={args.other}, clean={args.clean})")
        predictions = _predict(texts, 0 if args.quiet else 50)
        positives = [i for i, row in enumerate(dataset) if row["labels"]]
        report["sensitive"] = {
            "topic": _report_topic(
                [dataset[i] for i in positives],
                [predictions[i] for i in positives],
            ),
            "otherSensitive": _report_negatives(
                "other_sensitive",
                [dataset[i]["text"] for i in range(len(dataset)) if dataset[i]["bucket"] == "other_sensitive"],
                [predictions[i] for i in range(len(dataset)) if dataset[i]["bucket"] == "other_sensitive"],
            ),
            "clean": _report_negatives(
                "clean",
                [dataset[i]["text"] for i in range(len(dataset)) if dataset[i]["bucket"] == "clean"],
                [predictions[i] for i in range(len(dataset)) if dataset[i]["bucket"] == "clean"],
            ),
        }
        if args.diagnostics:
            report["sensitive"]["diagnostics"] = _diagnose_positives(
                dataset, predictions
            )
        _print_sensitive(report["sensitive"])
        if args.diagnostics:
            _print_diagnostics(report["sensitive"]["diagnostics"])

    if args.fraudlens:
        texts = _read_texts(args.fraudlens, "text_clean")
        if args.fraudlens_limit:
            texts = texts[: args.fraudlens_limit]
        print(f"\n[2] FraudLens (антифрод-посты): {len(texts)}")
        predictions = _predict(texts, 0 if args.quiet else 50)
        report["fraudlens"] = _report_negatives("fraudlens", texts, predictions)
        _print_negative(report["fraudlens"])

    if args.telegram:
        texts = _read_texts(args.telegram, "message")
        if args.telegram_limit:
            texts = texts[: args.telegram_limit]
        print(f"\n[3] бытовая переписка Telegram: {len(texts)}")
        predictions = _predict(texts, 0 if args.quiet else 50)
        report["telegram"] = _report_negatives("telegram", texts, predictions)
        _print_negative(report["telegram"])

    print("\n" + "=" * 78)
    print("ПОМНИТЬ: recall на sensitive_topics — потолок темы, а не полнота")
    print("продукта. Вердикт ставится по участию автора, а разметка датасета —")
    print("по теме сообщения. Главная метрика здесь — доля ложных срабатываний")
    print("на негативах (other_sensitive, clean, антифрод, бытовая переписка).")
    print("=" * 78)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"отчёт сохранён: {args.json}")
    return 0


def _print_sensitive(section: dict) -> None:
    topic = section["topic"]
    print("\n  покрытие темы (потолок):")
    print(f"    micro P={topic['micro']['precision']:.2f} "
          f"R={topic['micro']['recall']:.2f} F1={topic['micro']['f1']:.2f} "
          f"(tp={topic['micro']['tp']} fp={topic['micro']['fp']} fn={topic['micro']['fn']})")
    for category, counts in topic["byCategory"].items():
        print(f"    {category:<17} R={counts['recall']:.2f} P={counts['precision']:.2f} "
              f"(tp={counts['tp']} fp={counts['fp']} fn={counts['fn']})")
    _print_negative(section["otherSensitive"])
    _print_negative(section["clean"])


def _print_negative(section: dict) -> None:
    print(f"\n  ложные срабатывания — {section['name']}: "
          f"{section['flagged']}/{section['total']} "
          f"({section['rate'] * 100:.1f} %)")
    if section["byCategory"]:
        print(f"    по категориям: {section['byCategory']}")
    for example in section["examples"][:3]:
        print(f"    · {example['categories']}: {example['text'][:100]}")


if __name__ == "__main__":
    raise SystemExit(main())
