"""Безопасный откат медиа-энкодера на CPU при внезапной нехватке VRAM."""

import threading
from types import SimpleNamespace

import torch

from app.services import media_decode
from app.services.text_embedder import TextEmbedder


class FakeModule:
    def __init__(self):
        self.device = "cuda"

    def to(self, *args, **kwargs):
        self.device = args[0] if args else kwargs.get("device")
        return self


class FakeMultimodalModel:
    def __init__(self):
        self.calls = 0
        self.vision_tower = FakeModule()
        self.embed_vision = FakeModule()

    def __call__(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise torch.OutOfMemoryError("test CUDA OOM")
        assert self.vision_tower.device == "cpu"
        assert self.embed_vision.device == "cpu"
        assert kwargs["pixel_values"].device.type == "cpu"
        return SimpleNamespace(last_hidden_state=torch.ones(1, 2, 4))


def test_media_encoder_retries_on_cpu_after_cuda_oom(monkeypatch):
    embedder = object.__new__(TextEmbedder)
    embedder.supports_media = True
    embedder.device = "cuda"
    embedder.media_devices = {"vision": "cuda"}
    embedder._media_lock = threading.RLock()
    embedder._inference_lock = threading.Lock()
    embedder.model = FakeMultimodalModel()
    embedder.tokenizer = object()
    embedder.enable_media = lambda required: True
    embedder._media_processors = lambda: (object(), object(), {})

    prepared = {
        "input_ids": torch.tensor([[1, 2]]),
        "attention_mask": torch.ones(1, 2, dtype=torch.long),
        "pixel_values": torch.ones(1, 3, 2, 2),
    }
    monkeypatch.setattr(media_decode, "prepare_media", lambda *args, **kwargs: prepared)
    original_to = torch.Tensor.to

    def fake_to(tensor, *args, **kwargs):
        if args and str(args[0]).startswith("cuda"):
            return tensor
        return original_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", fake_to)

    vectors = embedder.encode_media([{"kind": "photo", "path": "photo.jpg"}])

    assert vectors.shape == (1, 4)
    assert embedder.model.calls == 2
    assert embedder.media_devices["vision"] == "cpu"
