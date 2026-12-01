"""Модуль временных паттернов активности (P0).

Строит суточный (24ч) и недельный (7 дней) профиль по полю `date`
из Telegram Desktop export. Даты в экспорте — локальное время
экспортировавшего клиента, поэтому абсолютный часовой пояс
не восстанавливается; возвращается окно активности + честная оговорка.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime


WEEKDAY_RU = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


def _chronotype(hourly: list[int]) -> tuple[str, float]:
    total = sum(hourly) or 1
    night = sum(hourly[0:6]) / total
    morning = sum(hourly[6:12]) / total
    day = sum(hourly[12:18]) / total
    evening = sum(hourly[18:24]) / total
    scores = {
        "ночной тип («сова»)": night,
        "утренний тип («жаворонок»)": morning,
        "дневной тип": day,
        "вечерний тип": evening,
    }
    label = max(scores, key=lambda k: scores[k])
    conf = round(scores[label], 2)
    # Если распределение почти равномерное — уверенность низкая
    if max(night, morning, day, evening) < 0.35:
        return "смешанный тип", round(max(night, morning, day, evening), 2)
    return label, conf


def _parse_datetimes(raw: list) -> list[datetime]:
    from app.importer.telegram_export import parse_message_date

    out: list[datetime] = []
    for value in raw or []:
        if isinstance(value, datetime):
            out.append(value)
        elif isinstance(value, str):
            dt = parse_message_date(value)
            if dt is not None:
                out.append(dt)
    return out


def analyze_activity(datetimes_raw: list | None) -> dict:
    """Вернуть словарь ActivityProfile (совместим со схемой API)."""
    datetimes = _parse_datetimes(datetimes_raw)
    hourly = [0] * 24
    weekday = [0] * 7
    for dt in datetimes:
        try:
            hourly[dt.hour] += 1
            weekday[dt.weekday()] += 1
        except (AttributeError, ValueError):
            continue

    total = len(datetimes)
    if total == 0:
        return {
            "hourlyCounts": hourly,
            "weekdayCounts": weekday,
            "totalWithDates": 0,
            "coverage": 0.0,
            "peakHours": [],
            "peakWeekdays": [],
            "chronotype": "Не определён (нет дат в экспорте)",
            "chronotypeConfidence": 0.0,
            "activeWindow": "—",
            "timezoneNote": (
                "В экспорте нет дат сообщений — активность оценить нельзя. "
                "Убедитесь, что загружен оригинальный JSON из Telegram Desktop."
            ),
        }

    # Топ-3 часа и топ-2 дня недели
    ranked_hours = sorted(range(24), key=lambda h: hourly[h], reverse=True)
    peak_hours = [h for h in ranked_hours[:3] if hourly[h] > 0]
    ranked_days = sorted(range(7), key=lambda d: weekday[d], reverse=True)
    peak_days = [WEEKDAY_RU[d] for d in ranked_days[:2] if weekday[d] > 0]

    chrono, chrono_conf = _chronotype(hourly)

    # Окно активности: диапазон часов, покрывающий ~80% сообщений
    ordered = sorted(range(24), key=lambda h: hourly[h], reverse=True)
    acc, window_hours = 0, []
    for h in ordered:
        acc += hourly[h]
        window_hours.append(h)
        if acc / total >= 0.8:
            break
    window_hours.sort()
    if window_hours:
        active_window = f"{window_hours[0]:02d}:00–{window_hours[-1]:02d}:59"
    else:
        active_window = "—"

    # coverage: доля будет посчитана вызывающим кодом (нужен total сообщений);
    # здесь ставим 1.0 как "все переданные даты валидны", вызывающий перезапишет.
    return {
        "hourlyCounts": hourly,
        "weekdayCounts": weekday,
        "totalWithDates": total,
        "coverage": 1.0,
        "peakHours": peak_hours,
        "peakWeekdays": peak_days,
        "chronotype": chrono,
        "chronotypeConfidence": chrono_conf,
        "activeWindow": active_window,
        "timezoneNote": (
            "Даты в экспорте Telegram — локальное время устройства, "
            "выполнившего экспорт. Сдвиг часового пояса автора сообщений "
            "по ним восстановить точно нельзя; используйте окно активности "
            "как относительный паттерн."
        ),
    }
