"""Тесты новых признаков: часовой пояс, история профиля, интересы подписок."""

from __future__ import annotations

from datetime import date

import pytest

from app.config import settings
from app.schemas import InterestScore
from app.services import interest_channels, profile_history
from app.services.location import estimate_timezone


def test_timezone_from_explicit_offsets():
    dates = [
        "2024-01-01T10:00:00+03:00",
        "2024-01-02T18:30:00+03:00",
        "2024-01-03T09:00:00+03:00",
    ]
    result = estimate_timezone(dates, [0] * 24)
    assert result["timezoneOffsetHours"] == 3
    assert result["timezoneConfidence"] > 0.5


def test_timezone_naive_dates_do_not_invent_offset():
    """Naive-даты не дают абсолютного пояса — это ограничение, а не догадка."""
    hourly = [0] * 24
    for hour in range(3, 8):
        hourly[hour] = 0
    for hour in list(range(9, 24)) + [0, 1, 2]:
        hourly[hour] = 10
    result = estimate_timezone(["2024-01-01T12:00:00"], hourly)
    assert result["timezoneOffsetHours"] is None
    assert "Тихие часы" in result["timezoneNote"]
    assert result["timezoneConfidence"] > 0


def test_timezone_too_little_data():
    result = estimate_timezone([], [0] * 24)
    assert result["timezoneOffsetHours"] is None
    assert result["timezoneConfidence"] == 0.0


def test_profile_history_parsed():
    raw = {
        "personal_information": {
            "first_name": "Иван",
            "birthday": {"day": 5, "month": 3, "year": 1990},
        },
        "profile_pictures": [
            {"date": "2020-01-01T00:00:00"},
            {"date": "2023-06-01T00:00:00"},
        ],
        "former_usernames": ["old_nick", "older_nick"],
    }
    result = profile_history.extract_profile_history(raw)
    assert result["available"] is True
    assert result["fields"]["first_name"] == "Иван"
    assert result["fields"]["birthday"] == "5.3.1990"
    assert result["avatarCount"] == 2
    assert result["avatarFirstDate"] == "2020-01-01"
    assert result["usernames"] == ["old_nick", "older_nick"]


def test_profile_history_absent_is_honest():
    result = profile_history.extract_profile_history({"messages": []})
    assert result["available"] is False
    assert "Информация об аккаунте" in result["note"]


def test_subscription_interests_need_enough_channels(monkeypatch):
    monkeypatch.setattr(settings, "subscriptions_interests_enabled", True)
    assert interest_channels.extract_channel_interests(["Канал", "Новости"]) == []


def test_subscription_interests_unavailable_model(monkeypatch):
    monkeypatch.setattr(settings, "subscriptions_interests_enabled", True)
    monkeypatch.setattr(
        "app.services.model_registry.get_embedding_model", lambda: None
    )
    names = [f"Канал про тему {index}" for index in range(8)]
    assert interest_channels.extract_channel_interests(names) == []


def test_merge_interests_marks_both_sources():
    merged = interest_channels.merge_interests(
        [{"name": "футбол", "confidence": 0.5, "evidence": ["играл в футбол"]}],
        [{"name": "Футбол", "confidence": 0.7, "evidence": ["Футбол Today"],
          "source": "subscriptions"}],
    )
    assert len(merged) == 1
    assert merged[0]["source"] == "both"
    assert merged[0]["confidence"] == 0.7
    assert "Футбол Today" in merged[0]["evidence"]


def test_merge_interests_keeps_message_models_and_marks_both():
    message_interests = [
        InterestScore(
            name="футбол", confidence=0.5, evidence=["играл в футбол"]
        ),
        InterestScore(
            name="рыбалка", confidence=0.8, evidence=["ездил на рыбалку"]
        ),
    ]
    merged = interest_channels.merge_interests(
        message_interests,
        [
            {
                "name": "Футбол",
                "confidence": 0.7,
                "evidence": ["Футбол Today"],
                "source": "subscriptions",
            },
            {
                "name": "крипта",
                "confidence": 0.6,
                "evidence": ["Крипта Today"],
                "source": "subscriptions",
            },
        ],
    )
    by_name = {item["name"].lower(): item for item in merged}
    assert set(by_name) == {"футбол", "рыбалка", "крипта"}
    assert by_name["футбол"]["source"] == "both"
    assert by_name["рыбалка"]["source"] == "messages"
    assert by_name["крипта"]["source"] == "subscriptions"


def test_parse_birthday_formats():
    from datetime import date

    from app.services.demographics import parse_birthday

    assert parse_birthday("5.3.1990") == date(1990, 3, 5)
    assert parse_birthday("05.03.1990") == date(1990, 3, 5)
    assert parse_birthday("1990-03-05") == date(1990, 3, 5)
    assert parse_birthday("5.3") is None      # без года возраст не вычислим
    assert parse_birthday("") is None
    assert parse_birthday("31.02.1990") is None  # несуществующая дата


def test_age_from_birthday_counts_before_and_after_birthday():
    from datetime import date

    from app.services.demographics import age_from_birthday

    before = age_from_birthday("5.3.1990", reference=date(2024, 1, 5))
    after = age_from_birthday("5.3.1990", reference=date(2024, 6, 5))
    assert before["ageYears"] == 33
    assert after["ageYears"] == 34
    assert before["age"] == after["age"] == "Начало карьеры (25-34)"
    assert before["confidence"] == 0.98


def test_age_from_birthday_respects_band_edges():
    from datetime import date

    from app.services.demographics import age_from_birthday

    # 18 лет ровно и 17 лет — разные категории, граница не «съезжает».
    assert age_from_birthday("5.3.2006", reference=date(2024, 3, 5))["age"] == "Молодой (18-24)"
    assert age_from_birthday("5.3.2007", reference=date(2024, 3, 5))["age"] == "Подросток (14-17)"


def test_age_from_birthday_rejects_out_of_range():
    from datetime import date

    from app.services.demographics import age_from_birthday

    # «Дата рождения» из 2020 года при переписке 2024-го — не возраст 4 года,
    # а мусор в профиле: вердикт не выносится.
    result = age_from_birthday("1.1.2020", reference=date(2024, 1, 5))
    assert result["age"] == ""
    assert result["confidence"] == 0.0
    assert "вне диапазона" in result["note"]


def _day_activity(active_from=9, active_to=23):
    hourly = [0] * 24
    for hour in range(active_from, active_to):
        hourly[hour] = 10
    return hourly


def test_user_offset_turns_quiet_hours_into_absolute_window():
    result = estimate_timezone(
        ["2024-01-01T12:00:00"], _day_activity(), user_offset=3
    )
    assert result["timezoneOffsetHours"] == 3
    assert result["timezoneConfidence"] >= 0.5
    assert "настройкой установки" in result["timezoneNote"]
    assert "в UTC" in result["timezoneNote"]


def test_timezone_comes_from_detected_location():
    """Пояс не спрашивается у человека: он берётся от найденного места."""
    result = estimate_timezone(
        ["2024-01-01T12:00:00"],
        _day_activity(),
        locations=[{"name": "Минск", "confidence": 0.95}],
        reference=date(2024, 1, 15),
    )
    assert result["timezoneOffsetHours"] == 3
    assert result["timezoneZone"] == "Europe/Minsk"
    assert "Минск" in result["timezoneNote"]
    assert "в UTC" in result["timezoneNote"]
    assert "Смещение на" not in result["timezoneNote"]
    assert "летнее время" not in result["timezoneNote"]


def test_timezone_from_location_respects_dst():
    """Летнее время: Париж зимой UTC+1, летом UTC+2."""
    winter = estimate_timezone(
        [], [], locations=[{"name": "Париж", "confidence": 0.9}],
        reference=date(2024, 1, 15),
    )
    summer = estimate_timezone(
        [], [], locations=[{"name": "Париж", "confidence": 0.9}],
        reference=date(2024, 7, 15),
    )
    assert winter["timezoneOffsetHours"] == 1
    assert summer["timezoneOffsetHours"] == 2
    assert winter["timezoneZone"] == summer["timezoneZone"] == "Europe/Paris"


def test_timezone_city_zone_is_not_the_same_for_all_of_russia():
    """Владивосток не должен получать московский пояс."""
    result = estimate_timezone(
        [], [], locations=[{"name": "Владивосток", "confidence": 0.9}]
    )
    assert result["timezoneZone"] == "Asia/Vladivostok"
    assert result["timezoneOffsetHours"] == 10


def test_timezone_unknown_country_does_not_invent_zone():
    """«Россия» без города — несколько зон, подставлять Москву нельзя."""
    result = estimate_timezone(
        [], [], locations=[{"name": "Россия", "confidence": 0.8}]
    )
    assert result["timezoneOffsetHours"] is None
    assert result["timezoneZone"] == ""


def test_explicit_dates_win_over_location():
    dates = ["2024-01-01T10:00:00+02:00", "2024-01-02T10:00:00+02:00"]
    result = estimate_timezone(
        dates, _day_activity(), locations=[{"name": "Минск", "confidence": 0.9}]
    )
    assert result["timezoneOffsetHours"] == 2
    assert result["timezoneZone"] == "Europe/Minsk"


def test_user_offset_without_data_is_not_confirmed():
    result = estimate_timezone([], [0] * 24, user_offset=-5)
    assert result["timezoneOffsetHours"] == -5
    assert result["timezoneConfidence"] == 0.4
    assert "не подтверждён" in result["timezoneNote"]


def test_explicit_dates_win_over_user_offset():
    dates = ["2024-01-01T10:00:00+02:00", "2024-01-02T10:00:00+02:00"]
    result = estimate_timezone(dates, _day_activity(), user_offset=3)
    assert result["timezoneOffsetHours"] == 2
    assert "расходится" in result["timezoneNote"]


def test_naive_dates_without_user_offset_still_refuse_to_guess():
    result = estimate_timezone(["2024-01-01T12:00:00"], _day_activity())
    assert result["timezoneOffsetHours"] is None
    assert "Тихие часы" in result["timezoneNote"]


def test_cache_key_separates_timezones(monkeypatch):
    from app.services import analysis

    first = analysis._profile_cache_key("alex", ["я в Минске"], utc_offset=3)
    second = analysis._profile_cache_key("alex", ["я в Минске"], utc_offset=8)
    third = analysis._profile_cache_key("alex", ["я в Минске"])
    assert len({first, second, third}) == 3


def test_request_offset_overrides_setting(monkeypatch):
    from app.config import settings
    from app.services import analysis

    monkeypatch.setattr(settings, "user_utc_offset", 5)
    assert analysis._effective_utc_offset() == 5
    assert analysis._effective_utc_offset(2) == 2
