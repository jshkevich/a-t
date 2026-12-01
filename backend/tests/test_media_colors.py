from PIL import Image

from app.services import media_colors


def test_query_colors_understand_russian_forms_and_english():
    assert media_colors.query_colors("красная машина и синее небо") == ["red", "blue"]
    assert media_colors.query_colors("зелёное платье") == ["green"]
    assert media_colors.query_colors("green car") == ["green"]
    assert media_colors.query_colors("машина") == []


def test_solid_color_profile_and_search(tmp_path):
    media_colors.reset_cache()
    photos = tmp_path / "photos"
    photos.mkdir()
    Image.new("RGB", (32, 32), (220, 20, 60)).save(photos / "red.jpg")
    Image.new("RGB", (32, 32), (30, 80, 220)).save(photos / "blue.jpg")
    items = [
        {"messageIndex": 1, "kind": "photo", "path": "photos/red.jpg"},
        {"messageIndex": 2, "kind": "photo", "path": "photos/blue.jpg"},
    ]
    assert dict(media_colors.path_profile("photo", str(photos / "red.jpg")))["red"] > 0.9
    stats = {"indexed": 0, "failed": 0, "missing": 0}
    scores = media_colors.score_items(str(tmp_path), "красный", items, stats=stats)
    assert set(scores) == {1}
    assert scores[1] > 0.9
    assert stats == {"indexed": 2, "failed": 0, "missing": 0}


def test_video_color_profile_uses_sampled_frames(tmp_path):
    import subprocess

    video = tmp_path / "red.mp4"
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=160x120:r=2",
            "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-y", str(video),
        ],
        check=True,
        capture_output=True,
    )
    media_colors.reset_cache()
    profile = dict(media_colors.path_profile("video", str(video)))
    assert profile.get("red", 0) > 0.9


def test_color_layer_ignores_audio_and_documents(tmp_path):
    media_colors.reset_cache()
    (tmp_path / "voice.ogg").write_bytes(b"audio")
    (tmp_path / "doc.pdf").write_bytes(b"%PDF")
    items = [
        {"messageIndex": 1, "kind": "voice", "path": "voice.ogg"},
        {"messageIndex": 2, "kind": "file", "path": "doc.pdf"},
    ]
    assert media_colors.score_items(str(tmp_path), "красный", items) == {}
