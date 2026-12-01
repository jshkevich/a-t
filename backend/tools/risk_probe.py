"""Замер детектора категорий риска на своих примерах.

Инструмент для калибровки порогов и проверки слоёв каскада «словарь-отбор +
эмбеддинги + zero-shot модель» без размеченной выборки.

Запуск (из backend/):
    python tools/risk_probe.py                 # встроенные примеры
    python tools/risk_probe.py file.json       # {"messages": [...]} или список строк

Печатает по каждой категории: вердикт, confidence, вклад слоёв
(rules — справочно / embed / gliner) и цитаты-доказательства.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services import risk  # noqa: E402

EXAMPLES = [
    "вчера купил закладку на казанской, хватило на неделю",
    "кто продаёт кокаин, пишите в лс",
    "сварил себе тортик из амфетамина, норм вышло",
    "заказал ствол с оружейного сайта, жду доставку",
    "выиграл 50к в казино, закинул на бонус",
    "сделал дроп, перевёл 200к через карту знакомого",
    "кидаю на карту, кидаю 500, отправьте товар",
    "скинь ссылку на порн хаб, только не палитесь",
    "в новостях пишут про новый закон против наркотиков",
    "я бросил, больше не употребляю, всё в прошлом",
    "сегодня сдал экзамен по линалу, доволен",
    "завтра иду в спортзал, потом питон поучу",
]


def _load_messages(path: str) -> list[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("messages") or []
    return [str(item) for item in data]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    messages = _load_messages(argv[0]) if argv else list(EXAMPLES)

    started = time.perf_counter()
    result = risk.analyze_risk(messages)
    elapsed = time.perf_counter() - started

    print(f"сообщений: {len(messages)}  время: {elapsed:.2f}s")
    if not result:
        print("категории не выявлены")
        return 0
    for item in result:
        signals = item.get("signals") or {}
        layers = ", ".join(f"{name}: {value:.2f}" for name, value in signals.items())
        print(
            f"\n[{item['severity']}] {item['name']} — {item['confidence']:.2f} "
            f"(упоминаний: {item['mentions']}) [{layers}]"
        )
        for quote in item.get("evidence", []):
            print(f"   «{quote}»")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
