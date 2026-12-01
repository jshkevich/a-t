"""Сквозной замер каскада риск-детекции на размеченных группах.

Считает то же, что заявлено в AGENTS.md: сколько риск-сообщений дали
ожидаемую категорию и сколько категорий всплыло на бытовых текстах.
Модель и порог берутся из окружения (`RISK_GLINER_MODEL`,
`RISK_GLINER_MIN_SCORE`), поэтому один и тот же скрипт меряет любую
конфигурацию слоя 2 — сравнение идёт на одинаковых данных.

Запуск (из backend/, в Docker):
    python tools/risk_cascade_eval.py
    RISK_GLINER_MODEL=fastino/gliner2.5-multi-v1 python tools/risk_cascade_eval.py

Примеры — 12 риск + 37 бытовых из tools/risk_embed_probe.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from risk_embed_probe import EXAMPLES  # noqa: E402

from app.config import settings  # noqa: E402
from app.services import risk  # noqa: E402


def main() -> int:
    risky = [(text, expected) for text, expected in EXAMPLES if expected]
    neutral = [text for text, expected in EXAMPLES if not expected]

    print(f"слой 2: {settings.risk_gliner_model_name}, "
          f"min_score={settings.risk_gliner_min_score}, "
          f"cls_threshold={settings.risk_gliner_cls_threshold}")

    found = {item["category"]: item
             for item in risk.analyze_risk([text for text, _ in risky])}
    hits = 0
    for text, expected in risky:
        item = found.get(expected)
        if item:
            hits += 1
            signals = item.get("signals") or {}
            print(f"  ok  {text[:46]:<48} {expected:<17} "
                  f"conf={item['confidence']:.2f} "
                  f"[{', '.join(f'{k}: {v:.2f}' for k, v in signals.items())}]")
        else:
            print(f"  FN  {text[:46]:<48} {expected:<17} категория не подтверждена")

    extra = set(found) - {expected for _, expected in risky}
    for cid in sorted(extra):
        item = found[cid]
        print(f"  FP  {cid:<17} conf={item['confidence']:.2f} "
              f"«{(item.get('evidence') or [''])[0][:44]}»")

    neutral_found = risk.analyze_risk(neutral)
    for item in neutral_found:
        evidence = (item.get("evidence") or [""])[0]
        print(f"  FP  бытовое -> {item['category']} "
              f"conf={item['confidence']:.2f} «{evidence[:44]}»")

    tp = hits
    fn = len(risky) - hits
    fp = len(neutral_found)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"\nриск: {tp}/{len(risky)} подтверждено, {len(extra)} лишних категорий")
    print(f"бытовые: {fp} вердиктов")
    print(f"точность {precision:.2f}  полнота {recall:.2f}  F1 {f1:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
