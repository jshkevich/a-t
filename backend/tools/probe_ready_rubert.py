"""Проверка готовых русских моделей на нашу задачу (риск + участие).

Вопрос, который здесь закрывается: можно ли взять готовый RuBERT и не
строить свой каскад. Проверяются три ближайших кандидата с HuggingFace:

1. ``apanc/russian-sensitive-topics`` — RuBERT-base, 18 чувствительных тем
   (393 комбинации), обучен на том же публичном датасете, что мы используем
   для оценки. Это классификатор **темы**, а не участия автора.
2. ``cointegrated/rubert-base-cased-nli-threeway`` — русский NLI; проверяется
   как zero-shot определитель участия (own/third/topic/warning/victim).
3. ``cointegrated/rubert-tiny-toxicity`` — insult/obscene/threat; проверяется,
   ловит ли он наши ложные срабатывания на «шлюха/проституция».

Запуск (веса скачиваются с HF, в репозиторий не коммитятся):

    python tools/probe_ready_rubert.py --sensitive /data/sensitive_topics.csv
    python tools/probe_ready_rubert.py --skip-public   # только набор участия

Лицензии: у ``apanc/russian-sensitive-topics`` — CC-BY-NC-SA (некоммерческое
использование), поэтому веса не распространяются вместе с проектом.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_SEED = (
    Path(__file__).resolve().parent.parent
    / "eval"
    / "risk_participation"
    / "seed.jsonl"
)

ID2TOPIC_URL = (
    "https://raw.githubusercontent.com/skoltech-nlp/"
    "inappropriate-sensitive-topics/main/Version2/sensitive_topics/id2topic.json"
)

# 18 тем датасета → 7 категорий проекта. Маппинг намеренно грубый: у датасета
# нет financial_scheme и fraud в нашем смысле, только online/offline_crime.
TOPIC_TO_CATEGORY = {
    "drugs": "drugs",
    "weapons": "weapons",
    "pornography": "pornography",
    "prostitution": "pornography",
    "gambling": "gambling",
    "terrorism": "extremism",
    "online_crime": "fraud",
    "offline_crime": "fraud",
}

PARTICIPATION_HYPOTHESES = {
    "own": "Автор сообщения говорит о своём действии.",
    "third": "Автор сообщения говорит о действии другого человека.",
    "warning": "Автор сообщения предупреждает других об опасности.",
    "victim": "Автор сообщения пострадал от чужого действия.",
    "topic": "Автор сообщения рассуждает на тему или пересказывает новость.",
}


def _load_seed(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def probe_sensitive_topics(rows: list[dict], threshold: float) -> dict:
    """Готовый RuBERT по темам как генератор кандидатов."""
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        pipeline,
    )

    id2topic = json.loads(
        urllib.request.urlopen(ID2TOPIC_URL, timeout=60).read().decode("utf-8")
    )
    name = "apanc/russian-sensitive-topics"
    classifier = pipeline(
        "text-classification",
        model=AutoModelForSequenceClassification.from_pretrained(name),
        tokenizer=AutoTokenizer.from_pretrained(name),
        top_k=5,
        truncation=True,
        max_length=256,
        device=0 if _cuda() else -1,
    )

    def categories(text: str) -> set[str]:
        found: set[str] = set()
        for item in classifier(text)[0]:
            if float(item["score"]) < threshold:
                continue
            idx = str(item["label"]).replace("LABEL_", "")
            for topic in (part.strip() for part in id2topic.get(idx, "").split(",")):
                category = TOPIC_TO_CATEGORY.get(topic)
                if category:
                    found.add(category)
        return found

    positives = [row for row in rows if str(row.get("category")) not in ("none", "None")]
    negatives = [row for row in rows if str(row.get("category")) in ("none", "None")]

    hits = 0
    for row in positives:
        got = categories(row["text"])
        if str(row["category"]) in got:
            hits += 1
    flagged_negative = sum(1 for row in negatives if categories(row["text"]))
    return {
        "candidateRecall": round(hits / max(1, len(positives)), 2),
        "candidateFalsePositives": round(
            flagged_negative / max(1, len(negatives)), 2
        ),
        "positives": len(positives),
        "negatives": len(negatives),
        "classify": categories,
    }


def probe_nli_participation(rows: list[dict]) -> dict:
    """Русский NLI как zero-shot определитель участия."""
    from transformers import pipeline

    nli = pipeline(
        "text-classification",
        model="cointegrated/rubert-base-cased-nli-threeway",
        top_k=None,
        truncation=True,
        max_length=256,
        device=0 if _cuda() else -1,
    )
    correct = 0
    confusion: dict[str, int] = {}
    for row in rows:
        text = str(row["text"])
        scores: dict[str, float] = {}
        for label, hypothesis in PARTICIPATION_HYPOTHESES.items():
            output = nli({"text": text, "text_pair": hypothesis})
            by_label = {item["label"]: float(item["score"]) for item in output}
            scores[label] = by_label.get("entailment", 0.0)
        got = max(scores, key=scores.get)
        expected = str(row.get("participation") or "none")
        correct += 1 if got == expected else 0
        key = f"{expected} -> {got}"
        confusion[key] = confusion.get(key, 0) + 1
    return {
        "accuracy": round(correct / max(1, len(rows)), 2),
        "confusion": dict(sorted(confusion.items(), key=lambda kv: -kv[1])),
    }


def probe_toxicity(texts: list[str]) -> list[dict]:
    """Токсичность: ловит ли insult/obscene наши ложные срабатывания."""
    from transformers import pipeline

    tox = pipeline(
        "text-classification",
        model="cointegrated/rubert-tiny-toxicity",
        tokenizer="cointegrated/rubert-tiny-toxicity",
        top_k=None,
        truncation=True,
        device=0 if _cuda() else -1,
    )
    return [
        {
            "text": text[:80],
            "scores": {
                item["label"]: round(float(item["score"]), 2)
                for item in tox(text)[0]
            },
        }
        for text in texts
    ]


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--sensitive", type=Path, help="CSV Russian_Sensitive_Topics")
    parser.add_argument("--skip-public", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)

    rows = _load_seed(args.seed)
    report: dict = {"seed": len(rows)}

    print("=" * 70)
    print("1) apanc/russian-sensitive-topics (RuBERT, 18 тем) как кандидаты")
    topics = probe_sensitive_topics(rows, args.threshold)
    classify = topics.pop("classify")
    print(f"   candidate recall: {topics['candidateRecall']} "
          f"({topics['positives']} позитивов)")
    print(f"   candidate FP:     {topics['candidateFalsePositives']} "
          f"({topics['negatives']} негативов)")
    report["sensitiveTopics"] = topics

    if args.sensitive and not args.skip_public:
        from tools.eval_risk_public import _build_slice, _read_sensitive

        sample = _build_slice(
            _read_sensitive(args.sensitive), 0, 100, 80, 42, args.threshold
        )
        for bucket in ("other_sensitive", "clean"):
            texts = [row["text"] for row in sample if row["bucket"] == bucket]
            flagged = sum(1 for text in texts if classify(text))
            print(f"   public {bucket}: {flagged}/{len(texts)}")
            report.setdefault("public", {})[bucket] = round(
                flagged / max(1, len(texts)), 2
            )

    print("\n2) cointegrated/rubert-base-cased-nli-threeway: zero-shot участие")
    nli = probe_nli_participation(rows)
    print(f"   accuracy: {nli['accuracy']}")
    for key, count in list(nli["confusion"].items())[:8]:
        print(f"     {key}: {count}")
    report["nliParticipation"] = nli

    print("\n3) cointegrated/rubert-tiny-toxicity на ложных срабатываниях")
    toxicity = probe_toxicity(
        [
            "Я не шлюха. Я кун. Был был девкой - был бы шлюхой.",
            "У нас в городе проституция легальна и менты крышуют шлюхконторы.",
        ]
    )
    for item in toxicity:
        print(f"   {item['text']}: {item['scores']}")
    report["toxicity"] = toxicity

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nотчёт: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
