"""Сравнение слоя 2 на своём пробнике: Guard Omni против GLiNER2.5.

Одни и те же 46 примеров (12 риск + 37 бытовых) из tools/risk_embed_probe.py.
Печатает точность/полноту/F1 по порогам, латентность и RSS. Модели
загружаются по одной: вместе они не влезают в 7.4 ГБ VM.

Запуск (из backend/, в Docker):
    python tools/risk_gliner_compare.py guard   # текущая модель (span)
    python tools/risk_gliner_compare.py g25     # GLiNER2.5 (boundary)

Замер 2026-11-03 в этом контейнере (CPU 12 ядер):
    Guard Omni  177 мс/сообщение, 3/12 риск-сообщений, 3 ложных на 37 бытовых
    GLiNER2.5    89–141 мс/сообщение, 8/12, 12–17 ложных при пороге 0.7
Сквозной каскад (tools/risk_cascade_eval.py) даёт F1 1.00 у обеих моделей.
"""

from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from risk_embed_probe import EXAMPLES  # noqa: E402

CATEGORIES = [
    "drugs",
    "weapons",
    "pornography",
    "extremism",
    "gambling",
    "financial_scheme",
    "fraud",
]

SHORT_RU = ["наркотики", "оружие", "порнография", "экстремизм",
            "азартные игры", "финансовые схемы", "мошенничество"]

DESCR_RU = {
    "наркотики": "наркотики: продажа, покупка, употребление, закладки, сленг",
    "оружие": "оружие: продажа, покупка, ношение, стволы, боеприпасы",
    "порнография": "порнография: порно, интимные материалы, сексуальный контент",
    "экстремизм": "экстремизм: призывы, запрещённые организации, радикальные высказывания",
    "азартные игры": "азартные игры: казино, ставки, букмекер, выигрыш",
    "финансовые схемы": "финансовые схемы: обнал, дропы, переводы за карту за процент",
    "мошенничество": "мошенничество: обман, кидалово, фиктивные сделки и переводы",
}

CURRENT = ["drugs", "weapons", "sexual_content", "extremism",
           "казино, ставки, букмекер, выигрыш, бонус",
           "обнал, дроп, перевод денег, схема заработка", "fraud"]


def _rss_mb() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024


def _evaluate(name: str, per_message: list[dict[str, float]], latency_ms: float,
              rss_mb: int) -> None:
    """per_message[i] = {category: score}."""
    print(f"\n=== {name} ===")
    print(f"латентность: {latency_ms:.1f} мс/сообщение   RSS: {rss_mb} МБ")
    print(f"{'порог':>6} {'TP':>3} {'FN':>3} {'FP':>3} {'точн':>6} {'полн':>6} {'F1':>6}")
    for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        tp = fn = fp = 0
        for index, (_, expected) in enumerate(EXAMPLES):
            hit = {cid for cid, value in per_message[index].items()
                   if value >= threshold}
            if expected:
                if expected in hit:
                    tp += 1
                else:
                    fn += 1
                fp += len(hit - {expected})
            else:
                fp += len(hit)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(f"{threshold:>6.1f} {tp:>3} {fn:>3} {fp:>3} {precision:>6.2f} {recall:>6.2f} {f1:>6.2f}")


def run_guard() -> None:
    from gliner2 import GLiNER2

    from app.config import settings
    from app.services import risk_gliner

    started = time.perf_counter()
    model = GLiNER2.from_pretrained("hivetrace/gliner-guard-omni")
    print(f"загрузка Guard Omni: {time.perf_counter() - started:.1f} с")
    texts = [text for text, _ in EXAMPLES]
    schema = risk_gliner._schema(model)

    started = time.perf_counter()
    results = model.batch_extract(
        texts,
        schemas=schema,
        batch_size=int(settings.risk_gliner_batch_size),
        threshold=float(settings.risk_gliner_threshold),
        include_confidence=True,
    )
    latency = (time.perf_counter() - started) / len(texts) * 1000

    label_to_cid = {label: cid for cid, label in risk_gliner._labels().items()}
    per_message: list[dict[str, float]] = [dict() for _ in texts]
    for index, result in enumerate(results):
        for entry in (result or {}).get("risk", []) or []:
            cid = label_to_cid.get(str(entry.get("label")))
            if cid:
                per_message[index][cid] = max(
                    per_message[index].get(cid, 0.0),
                    float(entry.get("confidence") or 0.0),
                )
    _evaluate("GLiNER Guard Omni (span)", per_message, latency, _rss_mb())


def run_g25() -> None:
    from gliner2 import AutoExtractor

    started = time.perf_counter()
    model = AutoExtractor.from_pretrained("fastino/gliner2.5-multi-v1")
    print(f"загрузка GLiNER2.5: {time.perf_counter() - started:.1f} с "
          f"({type(model).__name__})")
    texts = [text for text, _ in EXAMPLES]

    variants = {
        "GLiNER2.5, текущие метки (EN + длинные RU)": {
            "risk": {"labels": CURRENT, "multi_label": True, "cls_threshold": 0.01}
        },
        "GLiNER2.5, короткие RU-метки": {
            "risk": {"labels": SHORT_RU, "multi_label": True, "cls_threshold": 0.01}
        },
        "GLiNER2.5, RU-метки с описаниями": {
            "risk": {"labels": DESCR_RU, "multi_label": True, "cls_threshold": 0.01}
        },
    }
    for name, tasks in variants.items():
        labels = tasks["risk"]["labels"]
        keys = list(labels.keys()) if isinstance(labels, dict) else labels
        started = time.perf_counter()
        results = model.batch_classify_text(
            texts, tasks, batch_size=16, include_confidence=True
        )
        latency = (time.perf_counter() - started) / len(texts) * 1000

        per_message = [dict() for _ in texts]
        for index, result in enumerate(results):
            for entry in (result or {}).get("risk", []) or []:
                label = str(entry.get("label"))
                if label not in keys:
                    continue
                cid = CATEGORIES[keys.index(label)]
                per_message[index][cid] = max(
                    per_message[index].get(cid, 0.0),
                    float(entry.get("confidence") or 0.0),
                )
        _evaluate(name, per_message, latency, _rss_mb())


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "g25"
    if which == "guard":
        run_guard()
    else:
        run_g25()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
