"""Живая проверка вердикта возраста через API."""

import json
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CASES = {
    "зрелый (дети в школе)": ["мои дети в школе", "родительское собрание", "управляю командой"],
    "молодой (универ)": ["сижу на парах", "пишу курсач", "скоро сессия"],
    "пожилой": ["я на пенсии", "дача", "врач запретил нагрузки"],
    "всего понемногу": ["универ", "дача", "повышение", "привет"],
    "внуки без прочего": ["мои внуки приезжали"],
}

lines = []
for name, msgs in CASES.items():
    body = json.dumps({"username": f"age_{name}", "messages": msgs}).encode("utf-8")
    r = json.load(urllib.request.urlopen(
        urllib.request.Request("http://localhost:8000/analyze", data=body,
                               headers={"Content-Type": "application/json"}),
        timeout=900))
    d = r["demographics"]
    a = d.get("ageDebug") or {}
    lines.append(f"{name}")
    lines.append(f"   ВОЗРАСТ: {d['age']} ({d['ageConfidence']})")
    lines.append(f"   веса   : {a.get('scores')}  доля={a.get('share')}")

open(r"C:\Users\user\AppData\Local\Temp\age.txt", "w", encoding="utf-8").write("\n".join(lines))
