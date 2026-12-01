"""Сквозная проверка профиля: пол, возраст, интересы, занятость."""

import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, ".")

from app.services.analysis import analyze_profile

CASES = {
    "зрелый": [
        "мои дети в школе", "родительское собрание", "управляю командой",
        "сегодня много работал", "забрал детей из школы",
    ],
    "молодой": [
        "сижу на парах", "пишу курсач", "скоро сессия",
        "сдал зачетку", "живу в общаге",
    ],
    "пожилой": ["я на пенсии", "дача", "врач запретил нагрузки"],
    "всего понемногу": ["универ", "дача", "повышение", "привет"],
    "внуки без прочего": ["мои внуки приезжали"],
}

lines = []
for name, msgs in CASES.items():
    msgs = msgs * 6
    r = analyze_profile(f"u_{name}", msgs)
    d = r.demographics
    a = d.ageDebug
    lines.append(name)
    lines.append(f"   возраст : {d.age} ({d.ageConfidence})")
    if a and a.scores:
        lines.append(f"   веса    : {a.scores}  доля={a.share}")
    lines.append(f"   пол     : {d.gender} ({d.genderConfidence})")
    lines.append(f"   занятость: {d.occupation}")
    lines.append(f"   интересы: {[i.name for i in r.topicsAndInterests][:3]}")

open(r"C:\Users\user\AppData\Local\Temp\e2e.txt", "w", encoding="utf-8").write("\n".join(lines))
print("ok")
