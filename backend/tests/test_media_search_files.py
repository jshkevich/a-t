from pathlib import Path

import pytest

from app.config import settings
from app.services import media_index
from app.services.media_decode import (
    MediaDecodeError,
    _audio_starts,
    _audio_token_count,
    _check_file,
    _run_limited,
)


@pytest.fixture(autouse=True)
def clean_sessions():
    media_index.reset_sessions()
    yield
    media_index.reset_sessions()


def test_media_session_keeps_duplicate_paths_scoped():
    session = media_index.create_session()
    media_index.add_bytes(session, source_path="Export/A/message1.json", relative_path="photos/a.jpg", data=b"a")
    media_index.add_bytes(session, source_path="Export/B/message1.json", relative_path="photos/a.jpg", data=b"b")
    status = media_index.finalize_session(session)
    assert status["files"] == 2
    first = media_index.resolve_path(session.id, "Export/A/message1.json", "photos/a.jpg")
    second = media_index.resolve_path(session.id, "Export/B/message1.json", "photos/a.jpg")
    assert first != second
    assert Path(first).read_bytes() == b"a"
    assert Path(second).read_bytes() == b"b"
    assert media_index.resolve_path(session.id, "Export/C/message1.json", "photos/a.jpg") is None


def test_media_session_rejects_traversal_and_duplicates():
    session = media_index.create_session()
    with pytest.raises(media_index.MediaIndexError):
        media_index.add_bytes(session, source_path="Export/A/message1.json", relative_path="../secret", data=b"x")
    media_index.add_bytes(session, source_path="Export/A/message1.json", relative_path="a.jpg", data=b"x")
    with pytest.raises(media_index.MediaIndexError):
        media_index.add_bytes(session, source_path="Export/A/message1.json", relative_path="a.jpg", data=b"y")


def test_media_session_expires(monkeypatch):
    monkeypatch.setattr(settings, "media_index_ttl", 60)
    session = media_index.create_session()
    session.last_used_at -= 61
    assert media_index.get_session(session.id) is None
    assert not session.directory.exists()


def test_audio_windows_cover_short_and_sample_long_files():
    assert _audio_starts(5, 10, 12) == [(0.0, 5.0)]
    short = _audio_starts(25, 10, 12)
    assert len(short) == 3
    assert short[0][0] == 0
    assert short[-1][0] + short[-1][1] == pytest.approx(25)
    long = _audio_starts(300, 10, 12)
    assert len(long) == 12
    assert long[0][0] == 0
    assert long[-1][0] == pytest.approx(290)


def test_audio_token_count_matches_two_stride_two_layers():
    import torch

    assert _audio_token_count(torch.ones(199, dtype=torch.bool), 280) == 50
    assert _audio_token_count(torch.ones(1000, dtype=torch.bool), 280) == 250
    assert _audio_token_count(torch.ones(2000, dtype=torch.bool), 280) == 280
    padded = torch.ones(264, dtype=torch.bool)
    padded[260] = False
    assert _audio_token_count(padded, 280) == 65


def test_media_file_size_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "media_max_file_mb", 1)
    path = tmp_path / "large.bin"
    path.write_bytes(b"x" * (1024 * 1024 + 1))
    with pytest.raises(MediaDecodeError):
        _check_file(str(path))


def test_limited_process_has_a_deadline():
    import sys

    with pytest.raises(MediaDecodeError):
        _run_limited([sys.executable, "-c", "import time; time.sleep(2); print('x')"], 1024, timeout=0.05)
