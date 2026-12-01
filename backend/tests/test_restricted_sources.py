"""Сверка ссылок с локальной копией Республиканского списка."""

import json

import pytest

from app.services import restricted_sources


def _write(path, items, **extra):
    payload = {
        "schema": 1,
        "source": "Тестовый список",
        "sourceUrl": "https://example.org/list",
        "retrievedAt": "2026-11-16",
        "records": len(items),
        "items": items,
        **extra,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def list_file(tmp_path, monkeypatch):
    path = tmp_path / "restricted.json"
    _write(
        path,
        [
            {"host": "example.by", "pathKey": "", "label": "Сайт", "listedAt": "2026-11-01"},
            {"host": "t.me", "pathKey": "bad_channel", "label": "Канал", "listedAt": "2026-11-02"},
            {"host": "threads.com", "pathKey": "@bad_user", "label": "Аккаунт", "listedAt": "2026-11-03"},
            {"host": "youtube.сom", "pathKey": "@bad", "label": "Канал YouTube", "listedAt": "2026-11-04"},
        ],
    )
    monkeypatch.setenv("RESTRICTED_SOURCES_PATH", str(path))
    restricted_sources.reset_cache()
    yield path
    restricted_sources.reset_cache()


def test_domain_entry_covers_site_and_subdomains(list_file):
    assert restricted_sources.match_url("https://example.by/")["label"] == "Сайт"
    assert restricted_sources.match_url("https://www.example.by/page/1")["label"] == "Сайт"
    assert restricted_sources.match_url("https://m.example.by")["label"] == "Сайт"


def test_lookalike_domain_is_not_a_match(list_file):
    assert restricted_sources.match_url("https://notexample.by/") is None
    assert restricted_sources.match_url("https://example.by.evil.org/") is None


def test_path_entry_matches_post_but_not_similar_name(list_file):
    assert restricted_sources.match_url("https://t.me/bad_channel") is not None
    assert restricted_sources.match_url("https://t.me/bad_channel/123") is not None
    assert restricted_sources.match_url("https://t.me/bad_channel2") is None
    assert restricted_sources.match_url("https://t.me/other/123") is None


def test_homoglyph_host_is_folded(list_file):
    """В самом списке встречается youtube.сom с кириллической «с»."""
    hit = restricted_sources.match_url("https://www.youtube.com/@bad/videos")
    assert hit is not None
    assert hit["host"] == "youtube.com"


def test_service_aliases_are_matched(list_file):
    """threads.net и telegram.me — те же аккаунты, что threads.com и t.me."""
    assert restricted_sources.match_url("https://threads.net/@bad_user") is not None
    assert restricted_sources.match_url("https://telegram.me/bad_channel") is not None


def test_status_describes_the_copy(list_file):
    status = restricted_sources.status()
    assert status["available"] is True
    assert status["entries"] == 4
    assert status["retrievedAt"] == "2026-11-16"
    assert status["source"] == "Тестовый список"


def test_missing_file_is_not_a_clean_result(tmp_path, monkeypatch):
    """Нет копии — сверка не выполнялась, а не «ссылки чистые»."""
    monkeypatch.setenv("RESTRICTED_SOURCES_PATH", str(tmp_path / "absent.json"))
    restricted_sources.reset_cache()
    status = restricted_sources.status()
    assert status["available"] is False
    assert restricted_sources.match_url("https://example.by/") is None
    assert status["error"]


def test_empty_list_is_unavailable(tmp_path, monkeypatch):
    path = tmp_path / "empty.json"
    _write(path, [])
    monkeypatch.setenv("RESTRICTED_SOURCES_PATH", str(path))
    restricted_sources.reset_cache()
    assert restricted_sources.status()["available"] is False


def test_copy_is_reloaded_when_file_changes(list_file):
    """Список обновляют без перезапуска: меняется файл — меняется ответ."""
    assert restricted_sources.status()["entries"] == 4
    _write(
        list_file,
        [
            {"host": "example.by", "pathKey": ""},
            {"host": "t.me", "pathKey": "bad_channel"},
            {"host": "threads.com", "pathKey": "@bad_user"},
            {"host": "youtube.сom", "pathKey": "@bad"},
            {"host": "new.example", "pathKey": "", "label": "Новый"},
        ],
    )
    # mtime может совпасть по разрешению ФС — размер отличается, этого достаточно.
    assert restricted_sources.status()["entries"] == 5
    assert restricted_sources.match_url("https://new.example/") is not None
