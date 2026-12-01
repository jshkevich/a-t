"""Раннер eval-набора: cases/*.json → метрики по категориям → отчёт.

Запуск (из backend/):
    python -m eval.run_eval                 # все кейсы, отчёт в eval/last_report.json
    python -m eval.run_eval --cases eval/cases --report eval/last_report.json

Кейс — см. eval/cases/example_synthetic_01.json и eval/README.md.
Требует загруженную Laya (первый запуск качает ~1 ГБ в HF-кэш).
Без Laya все предсказания будут «не определено» — отчёт честно покажет
unknown_rate=1.0, это тоже полезный сигнал, а не падение.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# Bootstrap sys.path, чтобы работало и `python eval/run_eval.py`, и `python -m eval.run_eval`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = EVAL_DIR / "cases"
DEFAULT_REPORT = EVAL_DIR / "last_report.json"

UNKNOWN_INTEREST = "Интересы не выражены"


def load_cases(cases_dir: Path) -> tuple[list[dict], list[str]]:
    """Загрузить и провалидировать кейсы. Возвращает (cases, errors)."""
    cases: list[dict] = []
    errors: list[str] = []
    files = sorted(cases_dir.glob("*.json"))
    if not files:
        errors.append(f"no case files in {cases_dir}")
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{path.name}: invalid JSON ({exc})")
            continue
        if not isinstance(data, dict) or not data.get("id"):
            errors.append(f"{path.name}: missing 'id'")
            continue
        messages = data.get("messages")
        if not isinstance(messages, list) or not any(str(m).strip() for m in messages):
            errors.append(f"{path.name}: 'messages' must be a non-empty list")
            continue
        expected = data.get("expected")
        if not isinstance(expected, dict) or not expected:
            errors.append(f"{path.name}: 'expected' must be a non-empty dict")
            continue
        cases.append(data)
    return cases, errors


def _is_unknown_interest(name: str) -> bool:
    from eval.metrics import is_unknown_prediction

    return is_unknown_prediction(name)


def evaluate_case(case: dict) -> dict:
    """Прогнать один кейс через боевые функции. Возвращает per-field итоги."""
    from app.services import demographics as demo
    from app.services import interests as inter
    from app.services import occupation as occ

    messages = [str(m) for m in case["messages"]]
    expected = case.get("expected") or {}
    out: dict = {"id": case["id"]}

    age, age_conf = demo._detect_age_by_rubert(messages)
    out["age"] = {"got": age, "confidence": age_conf, "expected": expected.get("age")}

    gender, gender_conf = demo._detect_gender_smart(messages)
    out["gender"] = {"got": gender, "confidence": gender_conf, "expected": expected.get("gender")}

    interests = inter._extract_interests_dynamic(messages)
    names = [i.name for i in interests if not _is_unknown_interest(i.name)]
    out["interests"] = {"got": names, "expected": expected.get("interests") or []}

    occupation, occ_conf = occ._extract_occupation_smart(messages)
    out["occupation"] = {"got": occupation, "confidence": occ_conf, "expected": expected.get("occupation")}

    return out


def summarize(evaluations: list[dict]) -> dict:
    """Свести per-case итоги в метрики + список ошибок для разбора."""
    from eval.metrics import accuracy, ece, interest_recall, is_unknown_prediction

    def field_pairs(field: str) -> list[tuple[str | None, str | None]]:
        return [(e[field].get("got"), e[field].get("expected")) for e in evaluations]

    def correctness(field: str, got: str | None, exp: str | None) -> bool | None:
        if not exp or is_unknown_prediction(got):
            return None
        return str(got or "").strip().lower() == str(exp).strip().lower()

    report: dict = {"n_cases": len(evaluations)}
    errors: list[dict] = []

    for field in ("age", "gender", "occupation"):
        pairs = field_pairs(field)
        report[field] = accuracy(pairs)
        flags: list[tuple[bool, float]] = []
        for e in evaluations:
            got = e[field].get("got")
            exp = e[field].get("expected")
            c = correctness(field, got, exp)
            if c is None:
                continue
            flags.append((c, e[field].get("confidence", 0.0)))
            if not c:
                errors.append({"id": e["id"], "field": field, "expected": exp,
                               "got": got, "confidence": e[field].get("confidence")})
        report[field]["ece"] = ece(flags)

    recalls: list[float] = []
    for e in evaluations:
        r = interest_recall(e["interests"]["got"], e["interests"]["expected"])
        if r["n"]:
            recalls.append(r["recall"])
        if r.get("missed"):
            errors.append({"id": e["id"], "field": "interests",
                           "expected": e["interests"]["expected"],
                           "got": e["interests"]["got"], "missed": r["missed"]})
    report["interests"] = {
        "n": len(recalls),
        "recall": round(sum(recalls) / max(len(recalls), 1), 3) if recalls else 1.0,
    }
    report["errors"] = errors
    return report


def run(cases_dir: Path = DEFAULT_CASES, report_path: Path = DEFAULT_REPORT) -> dict:
    cases, load_errors = load_cases(cases_dir)
    started = time.perf_counter()
    evaluations = []
    runtime_errors: list[str] = []
    for case in cases:
        try:
            evaluations.append(evaluate_case(case))
        except Exception as exc:  # кейс не должен ронять весь прогон
            logger.exception("Eval failed on %s", case.get("id"))
            runtime_errors.append(f"{case.get('id')}: {exc}")
    report = summarize(evaluations)
    report["elapsed_s"] = round(time.perf_counter() - started, 1)
    report["load_errors"] = load_errors
    report["runtime_errors"] = runtime_errors
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _print_report(report: dict) -> None:
    print(f"cases: {report['n_cases']}  elapsed: {report.get('elapsed_s')}s")
    for field in ("age", "gender", "occupation"):
        m = report[field]
        print(f"  {field:10s} acc={m['accuracy']:.3f} unknown={m['unknown_rate']:.3f} "
              f"ece={m.get('ece', 0):.3f} n={m['n']}")
    print(f"  interests  recall={report['interests']['recall']:.3f} n={report['interests']['n']}")
    if report.get("load_errors"):
        print("  LOAD ERRORS:")
        for e in report["load_errors"]:
            print(f"    - {e}")
    if report.get("runtime_errors"):
        print("  RUNTIME ERRORS:")
        for e in report["runtime_errors"]:
            print(f"    - {e}")
    if report.get("errors"):
        print(f"  MISTAKES ({len(report['errors'])}):")
        for e in report["errors"][:20]:
            print(f"    - [{e['id']}] {e['field']}: expected={e.get('expected')} got={e.get('got')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Eval профайлинга по размеченным кейсам")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s [%(name)s] %(message)s")
    report = run(args.cases, args.report)
    _print_report(report)
    print(f"report written to {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
