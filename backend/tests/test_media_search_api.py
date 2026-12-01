import json


def test_media_capabilities_do_not_load_files(client):
    response = client.get("/telegram/media-capabilities")
    assert response.status_code == 200
    body = response.json()
    assert body["enabled"] is True
    assert body["model"] == "google/embeddinggemma-2"
    assert body["maxItems"] >= 1


def test_media_index_upload_and_delete(client):
    manifest = [{"sourcePath": "Export/A/message1.json", "path": "photos/a.jpg", "kind": "photo"}]
    response = client.post(
        "/telegram/media-index",
        data={"manifest": json.dumps(manifest)},
        files={"files": ("a.jpg", b"image-bytes", "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["files"] == 1
    assert body["bytes"] == len(b"image-bytes")
    session_id = body["mediaSessionId"]
    deleted = client.delete(f"/telegram/media-index/{session_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True


def test_media_index_rejects_manifest_mismatch(client):
    response = client.post(
        "/telegram/media-index",
        data={"manifest": json.dumps([])},
        files={"files": ("a.jpg", b"image-bytes", "image/jpeg")},
    )
    assert response.status_code == 400


def test_search_rejects_expired_media_session(client):
    response = client.post(
        "/telegram/search",
        json={"chat": {"messages": []}, "query": "машина", "mediaSessionId": "missing"},
    )
    assert response.status_code == 410


def test_search_rejects_media_dir_outside_configured_root(client):
    response = client.post(
        "/telegram/search",
        json={"chat": {"messages": []}, "query": "машина", "mediaDir": "/etc"},
    )
    assert response.status_code == 400
