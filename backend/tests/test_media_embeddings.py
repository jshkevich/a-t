"""Медиа-эмбеддинги EmbeddingGemma 2: вход, кэш, отказ без файлов."""

from pathlib import Path

from app.services import media_embeddings


class FakeModel:
    """Модель-заглушка: медиа → [1, 0], текст запроса → [1, 0]."""

    def __init__(self):
        self.calls = 0

    def encode(self, payloads, **kwargs):
        self.calls += 1
        return [[1.0, 0.0] for _ in payloads]


class LazySignatureModel(FakeModel):
    """Как TextEmbedder: настройки декодера известны только после encode()."""

    def __init__(self):
        super().__init__()
        self.media_encoding_signature = ""

    def encode_media(self, payloads, **kwargs):
        result = super().encode(payloads, **kwargs)
        self.media_encoding_signature = "processor-config-v1"
        return result


def test_lazy_media_signature_does_not_break_cache(tmp_path):
    media_embeddings.reset_cache()
    photo = tmp_path / "cat.jpg"
    photo.write_bytes(b"not-a-real-jpeg")
    model = LazySignatureModel()
    items = [{"messageIndex": 1, "kind": "photo", "path": "cat.jpg"}]

    first = {"encoded": 0, "cached": 0, "failed": 0, "missing": 0}
    media_embeddings.encode_items(model, str(tmp_path), items, stats=first)
    assert first["encoded"] == 1
    assert model.media_encoding_signature == "processor-config-v1"

    second = {"encoded": 0, "cached": 0, "failed": 0, "missing": 0}
    media_embeddings.encode_items(model, str(tmp_path), items, stats=second)
    assert second == {"encoded": 0, "cached": 1, "failed": 0, "missing": 0, "timedOut": False, "error": ""}
    assert model.calls == 1


def test_media_timeout_returns_explicit_error(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from app.config import settings

    media_embeddings.reset_cache()
    (tmp_path / "cat.jpg").write_bytes(b"not-a-real-jpeg")
    ticks = iter([0.0, 1.0])
    monkeypatch.setattr(media_embeddings, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(settings, "media_search_timeout", 0.5)
    model = FakeModel()
    stats = {}

    vectors = media_embeddings.encode_items(
        model,
        str(tmp_path),
        [{"messageIndex": 1, "kind": "photo", "path": "cat.jpg"}],
        stats=stats,
    )

    assert vectors == {}
    assert model.calls == 0
    assert stats["timedOut"] is True
    assert "превышен лимит" in stats["error"]


def test_media_failure_is_reported_to_caller(tmp_path):
    class FailingModel(FakeModel):
        def encode(self, payloads, **kwargs):
            raise RuntimeError("decode failed")

    media_embeddings.reset_cache()
    (tmp_path / "broken.jpg").write_bytes(b"broken")
    stats = {}
    vectors = media_embeddings.encode_items(
        FailingModel(),
        str(tmp_path),
        [{"messageIndex": 1, "kind": "photo", "path": "broken.jpg"}],
        stats=stats,
    )

    assert vectors == {}
    assert stats["failed"] == 1
    assert "не удалось обработать 1" in stats["error"]


def test_missing_files_are_skipped(tmp_path):
    media_embeddings.reset_cache()
    items = [{"messageIndex": 7, "kind": "photo", "path": "photos/none.jpg"}]
    assert media_embeddings.encode_items(FakeModel(), str(tmp_path), items) == {}


def test_photo_vector_is_cached_and_scored(tmp_path):
    media_embeddings.reset_cache()
    photo = Path(tmp_path) / "photos"
    photo.mkdir()
    (photo / "cat.jpg").write_bytes(b"not-a-real-jpeg")

    model = FakeModel()
    items = [{"messageIndex": 3, "kind": "photo", "path": "photos/cat.jpg"}]
    vectors = media_embeddings.encode_items(model, str(tmp_path), items)
    assert vectors[3] == [1.0, 0.0]

    # Второй вызов не кодирует файл заново: попадание в кэш.
    calls_before = model.calls
    media_embeddings.encode_items(model, str(tmp_path), items)
    assert model.calls == calls_before

    scores = media_embeddings.score_items(model, str(tmp_path), "кот", items)
    assert scores[3] == 1.0


def test_unknown_kind_is_skipped(tmp_path):
    media_embeddings.reset_cache()
    file_path = Path(tmp_path) / "files"
    file_path.mkdir()
    (file_path / "doc.pdf").write_bytes(b"%PDF")
    items = [{"messageIndex": 5, "kind": "file", "path": "files/doc.pdf"}]
    assert media_embeddings.encode_items(FakeModel(), str(tmp_path), items) == {}


def test_session_resolver_uses_source_scope(tmp_path):
    media_embeddings.reset_cache()
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    paths = {
        ("Export/A/message1.json", "photos/photo.jpg"): str(first),
        ("Export/B/message1.json", "photos/photo.jpg"): str(second),
    }
    items = [
        {"messageIndex": 1, "kind": "photo", "path": "photos/photo.jpg", "sourcePath": "Export/A/message1.json"},
        {"messageIndex": 2, "kind": "photo", "path": "photos/photo.jpg", "sourcePath": "Export/B/message1.json"},
    ]
    vectors = media_embeddings.encode_items(
        FakeModel(), None, items, resolver=lambda source, path: paths[(source, path)]
    )
    assert set(vectors) == {1, 2}


def test_server_media_root_rejects_traversal_and_symlink_escape(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    outside = tmp_path / "secret.jpg"
    outside.write_bytes(b"secret")
    (root / "escape.jpg").symlink_to(outside)
    assert media_embeddings.media_input(
        {"kind": "photo", "path": "../secret.jpg"}, str(root)
    ) is None
    assert media_embeddings.media_input(
        {"kind": "photo", "path": "escape.jpg"}, str(root)
    ) is None


def test_cosine_handles_bad_vectors():
    assert media_embeddings.cosine([], []) == 0.0
    assert media_embeddings.cosine([1.0, 0.0], [1.0]) == 0.0
    assert media_embeddings.cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert media_embeddings.cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
