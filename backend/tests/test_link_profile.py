"""Ссылки как признак профиля: тип ресурса, тема, группировка, список РБ."""

import json

import pytest

from app.services import restricted_sources
from app.services.link_profile import analyze_links


def test_resource_type_comes_from_registry():
    result = analyze_links(
        [
            "смотри https://www.youtube.com/watch?v=abc",
            "новости https://onliner.by/news/123",
            "заказал на ozon.ru/product/1",
        ]
    )
    by_host = {(item["host"], item["path"]): item for item in result["resources"]}
    youtube = by_host[("youtube.com", "")]
    assert youtube["kind"] == "video"
    assert youtube["kindLabel"] == "видео"
    assert youtube["name"] == "YouTube"
    assert by_host[("onliner.by", "")]["kind"] == "news"
    assert by_host[("ozon.ru", "")]["kind"] == "marketplace"


def test_unknown_host_stays_other_and_low_confidence():
    result = analyze_links(["вот https://unknown-zone.example/page"])
    item = result["resources"][0]
    assert item["kind"] == "other"
    assert item["confidence"] < 0.5
    # Домена нет в реестре — название остаётся хостом, а не выдумкой.
    assert item["name"] == "unknown-zone.example"


def test_videos_are_grouped_by_host_but_counted_separately():
    result = analyze_links(
        [
            "https://www.youtube.com/watch?v=one",
            "https://youtube.com/watch?v=two",
        ]
    )
    assert result["resourcesTotal"] == 1
    item = result["resources"][0]
    assert item["host"] == "youtube.com"
    assert item["count"] == 2
    assert len(item["examples"]) == 2
    assert item["examples"][0] != item["examples"][1]


def test_telegram_channel_is_a_separate_resource():
    result = analyze_links(
        ["канал t.me/notes", "пост t.me/notes/15", "другой t.me/other"]
    )
    by_path = {item["path"]: item for item in result["resources"]}
    assert by_path["notes"]["count"] == 2
    assert by_path["other"]["count"] == 1
    assert by_path["notes"]["kind"] == "messenger"


def test_topic_from_url_slug():
    result = analyze_links(["https://site.by/rybalka"])
    assert result["resources"][0]["topic"] == "рыбалка"
    assert any("тема из адреса" in signal for signal in result["resources"][0]["signals"])


def test_topic_from_messages_requires_repetition():
    repeated = analyze_links(
        [
            "вчера был на рыбалке https://example.org/a",
            "рыбалка снова удалась https://example.org/b",
        ]
    )
    assert repeated["resources"][0]["topic"] == "рыбалка"

    single = analyze_links(["вчера был на рыбалке https://example.org/a"])
    assert single["resources"][0]["topic"] == ""


def test_account_name_is_not_a_topic():
    result = analyze_links(["мой профиль https://vk.com/ivan_petrov"])
    assert result["resources"][0]["topic"] == ""
    assert result["resources"][0]["path"] == "ivan_petrov"


def test_bare_domain_is_a_link():
    result = analyze_links(["заказал на ozon.ru/product/123"])
    assert result["resourcesTotal"] == 1
    assert result["resources"][0]["host"] == "ozon.ru"


def test_forwarded_messages_are_not_counted():
    result = analyze_links(
        ["мой https://example.org/a", "переслано https://example.org/b"],
        forwarded=[False, True],
    )
    assert result["scannedMessages"] == 1
    assert result["skippedForwarded"] == 1
    assert result["total"] == 1


def test_empty_when_no_links(tmp_path, monkeypatch):
    monkeypatch.setenv("RESTRICTED_SOURCES_PATH", str(tmp_path / "absent.json"))
    restricted_sources.reset_cache()
    result = analyze_links(["привет", "как дела"])
    assert result["total"] == 0
    assert result["resources"] == []
    assert result["checked"] is False
    assert result["listEntries"] == 0
    assert result["note"] == ""


def test_missing_list_state_stays_in_api_without_report_note(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "RESTRICTED_SOURCES_PATH", str(tmp_path / "absent.json")
    )
    restricted_sources.reset_cache()
    result = analyze_links(["https://example.org/a"])
    assert result["checked"] is False
    assert result["listEntries"] == 0
    assert result["restrictedCount"] == 0
    assert result["note"] == ""


@pytest.fixture
def restricted_list(tmp_path, monkeypatch):
    path = tmp_path / "restricted.json"
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "source": "Республиканский список экстремистских материалов",
                "sourceUrl": "https://example.org/list",
                "retrievedAt": "2026-11-16",
                "records": 1,
                "items": [
                    {"host": "bad.example", "pathKey": "", "label": "Материал", "listedAt": "2026-11-10"}
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("RESTRICTED_SOURCES_PATH", str(path))
    restricted_sources.reset_cache()
    yield path
    restricted_sources.reset_cache()


def test_clean_links_do_not_write_list_note_or_entry_count(restricted_list):
    result = analyze_links(["https://example.org/ok"])
    assert result["checked"] is True
    assert result["listEntries"] == 1
    assert result["restrictedCount"] == 0
    assert result["note"] == ""


def test_empty_block_has_no_list_note_even_when_list_is_loaded(restricted_list):
    result = analyze_links(["привет"])
    assert result["checked"] is True
    assert result["listEntries"] == 1
    assert result["restrictedCount"] == 0
    assert result["note"] == ""


def test_restricted_resources_are_not_dropped_by_cap(restricted_list):
    """Потолок списка не должен скрывать совпадение со списком РБ."""
    messages = [f"https://site{index}.example/page" for index in range(25)]
    messages.append("https://bad.example/x")
    result = analyze_links(messages)
    assert any(item["restricted"] for item in result["resources"])


def test_restricted_match_is_a_fact_on_the_resource(restricted_list):
    result = analyze_links(["смотри https://bad.example/page", "https://example.org/ok"])
    assert result["checked"] is True
    bad = next(item for item in result["resources"] if item["host"] == "bad.example")
    assert bad["restricted"] is True
    assert bad["restrictedLabel"] == "Материал"
    assert bad["restrictedListedAt"] == "2026-11-10"
    assert result["restrictedCount"] == 1
    assert result["restrictedResources"] == ["bad.example"]
    assert any("Республиканским списком" in signal for signal in bad["signals"])
    assert "Обнаружено совпадений со списком: 1" in result["note"]
    assert "2026-11-16" in result["note"]
    assert "записей" not in result["note"]
