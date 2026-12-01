"""EmbeddingGemma 2: текст сразу, зрение/аудио — лениво к тому же бэкбону.

Текстовый путь не требует torchvision/torchcodec и остаётся прежним. Для
медиа к уже загруженной модели добавляются зрительный и/или аудиоэнкодеры из
того же safetensors-чекпоинта. Векторы всех модальностей получаются одним и
тем же `language_model`, поэтому поиск «машина» по фото работает без CLIP и
без второго векторного пространства.

Медиа-энкодеры по умолчанию (`MEDIA_ENCODER_DEVICE=auto`) предпочитают GPU,
если свободной VRAM достаточно, иначе считаются на CPU. Это не должно
вытеснять GLiNER/LLM из 6 ГБ VRAM; явный `cpu` запрещает GPU для медиа.
"""

from __future__ import annotations

import glob
import gc
import hashlib
import json
import logging
import threading
from pathlib import Path

logger = logging.getLogger(__name__)


class TextEmbedder:
    """Mean-pooling энкодер с интерфейсом `encode` и отдельным `encode_media`."""

    def __init__(
        self,
        model_name: str,
        max_seq_length: int = 512,
        device: str = "cpu",
        dtype=None,
        batch_size: int = 32,
        revision: str = "",
    ) -> None:
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        self.model_name = model_name
        self.revision = str(revision or "")
        self.max_seq_length = int(max_seq_length)
        self.batch_size = max(1, int(batch_size))
        self.device = device
        self.supports_media = "embeddinggemma-2" in str(model_name).lower()
        self.media_devices: dict[str, str] = {}
        self._media_lock = threading.RLock()
        self._inference_lock = threading.Lock()
        self._processor_config: dict | None = None
        self.media_encoding_signature = ""
        self._image_processor = None
        self._audio_extractor = None
        self._snapshot_dir: str | None = None

        config = AutoConfig.from_pretrained(model_name, revision=self.revision or None)
        # Нетекстовые энкодеры добавляются только enable_media(). Так текстовый
        # поиск, интересы и риск не платят за 470M лишних параметров.
        if hasattr(config, "vision_config"):
            config.vision_config = None
        if hasattr(config, "audio_config"):
            config.audio_config = None

        load_dtype = dtype if dtype is not None else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=self.revision or None
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            config=config,
            revision=self.revision or None,
            torch_dtype=load_dtype,
        )
        try:
            self.model.to(device)
        except Exception:
            logger.exception(
                "TextEmbedder: не удалось перевести модель на %s, остаёмся на CPU",
                device,
            )
            self.device = "cpu"
            self.model.to("cpu")
        self.model.eval()

        parameters = sum(p.numel() for p in self.model.parameters())
        logger.info(
            "TextEmbedder loaded: %s (%.1fM params, device=%s, dtype=%s, media=%s)",
            model_name,
            parameters / 1e6,
            self.device,
            load_dtype,
            self.supports_media,
        )

    # ------------------------------------------------------------------ text

    def encode(
        self,
        texts,
        batch_size: int | None = None,
        normalize_embeddings: bool = False,
        convert_to_numpy: bool = True,
        convert_to_tensor: bool = False,
        show_progress_bar: bool = False,
        **kwargs,
    ):
        """Векторы для списка строк (или одной строки)."""
        import numpy as np
        import torch

        single = isinstance(texts, str)
        batch_texts = [texts] if single else list(texts or [])
        if not batch_texts:
            if convert_to_tensor:
                return torch.empty((0, 768))
            return np.empty((0, 768), dtype=np.float32)
        if any(not isinstance(text, str) for text in batch_texts):
            raise ValueError("TextEmbedder.encode supports text only; use encode_media")

        step = max(1, int(batch_size or self.batch_size))
        chunks: list[torch.Tensor] = []
        self.model.eval()
        for start in range(0, len(batch_texts), step):
            batch = batch_texts[start : start + step]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.inference_mode():
                output = self.model(**encoded)
            hidden = output.last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            if normalize_embeddings:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            chunks.append(pooled.detach().to("cpu"))

        vectors = torch.cat(chunks, dim=0)
        if convert_to_tensor:
            return vectors
        if convert_to_numpy:
            return vectors.numpy()
        return vectors.tolist()

    # ------------------------------------------------------------------ media

    @property
    def loaded_media_modalities(self) -> set[str]:
        return set(self.media_devices)

    def _allowed_modalities(self) -> set[str]:
        from app.services import runtime

        value = runtime.embedding_modalities()
        if value == "full":
            return {"vision", "audio"}
        if value in ("image", "audio"):
            return {value}
        return set()

    def _choose_media_device(self, modality: str) -> str:
        import torch

        from app.config import settings
        from app.services import runtime

        requested = str(getattr(settings, "media_encoder_device", "auto") or "auto").lower()
        if requested not in ("auto", "cpu", "cuda"):
            requested = "auto"
        if requested == "cpu" or not runtime.is_gpu():
            return "cpu"
        if requested == "cuda":
            return "cuda"
        # auto: не занимать VRAM под энкодер, если GLiNER/LLM уже рядом.
        need = 900 * 1024 * 1024 if modality == "vision" else 1600 * 1024 * 1024
        try:
            free, _ = torch.cuda.mem_get_info()
            return "cuda" if free >= need else "cpu"
        except Exception:
            return "cpu"

    def _snapshot(self) -> str:
        if self._snapshot_dir is None:
            from huggingface_hub import snapshot_download

            self._snapshot_dir = snapshot_download(
                self.model_name,
                revision=self.revision or None,
                allow_patterns=["*.safetensors", "*.safetensors.index.json", "processor_config.json"],
            )
        return self._snapshot_dir

    def _load_processor_config(self) -> dict:
        if self._processor_config is None:
            path = Path(self._snapshot()) / "processor_config.json"
            self._processor_config = json.loads(path.read_text(encoding="utf-8"))
            raw = json.dumps(self._processor_config, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.media_encoding_signature = hashlib.sha256(raw).hexdigest()[:16]
        return self._processor_config

    @staticmethod
    def _weight_files(snapshot: str) -> list[str]:
        index = Path(snapshot) / "model.safetensors.index.json"
        if index.is_file():
            try:
                names = sorted(set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()))
                return [str(Path(snapshot) / name) for name in names]
            except (KeyError, ValueError, TypeError):
                logger.warning("Не удалось прочитать safetensors index, используем *.safetensors")
        return sorted(glob.glob(str(Path(snapshot) / "*.safetensors")))

    def _read_prefix(self, prefix: str) -> dict:
        from safetensors import safe_open

        state: dict = {}
        for path in self._weight_files(self._snapshot()):
            with safe_open(path, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key.startswith(prefix):
                        state[key[len(prefix) :]] = handle.get_tensor(key)
        if not state:
            raise RuntimeError(f"В чекпоинте нет весов {prefix}")
        return state

    def _attach_modality(self, modality: str, target: str) -> None:
        """Создать и загрузить только vision/audio tower + проекцию."""
        import torch
        from transformers import AutoConfig, AutoModel
        from transformers.models.embedding_gemma2.modeling_embedding_gemma2 import (
            EmbeddingGemma2MultimodalEmbedder,
        )

        full = AutoConfig.from_pretrained(
            self.model_name, revision=self.revision or None
        )
        tower_prefix = "vision_tower." if modality == "vision" else "audio_tower."
        embed_prefix = "embed_vision." if modality == "vision" else "embed_audio."
        modality_config = full.vision_config if modality == "vision" else full.audio_config
        if modality_config is None:
            raise RuntimeError(f"EmbeddingGemma 2 не имеет {modality} encoder")

        def build():
            tower = AutoModel.from_config(modality_config)
            embed = EmbeddingGemma2MultimodalEmbedder(modality_config, full.text_config)
            tower.load_state_dict(self._read_prefix(tower_prefix), strict=True, assign=True)
            embed.load_state_dict(self._read_prefix(embed_prefix), strict=True, assign=True)
            return tower.eval(), embed.eval()

        try:
            tower, embed = build()
            weight_dtype = next(self.model.parameters()).dtype
            tower.to(device=target, dtype=weight_dtype)
            embed.to(device=target, dtype=weight_dtype)
        except torch.OutOfMemoryError:
            if target == "cpu":
                raise
            logger.warning(
                "Недостаточно VRAM для медиа-энкодера (%s); повторяем на CPU", modality
            )
            gc.collect()
            torch.cuda.empty_cache()
            tower, embed = build()
            target = "cpu"

        if modality == "vision":
            self.model.vision_tower = tower
            self.model.embed_vision = embed
            self.model.config.vision_config = full.vision_config
        else:
            self.model.audio_tower = tower
            self.model.embed_audio = embed
            self.model.config.audio_config = full.audio_config
        self.media_devices[modality] = target
        logger.info("EmbeddingGemma 2 media encoder attached: %s on %s", modality, target)

    def enable_media(self, required: str) -> bool:
        """Добавить нужный энкодер. False — режим/чекпоинт не поддерживает его."""
        if not self.supports_media or required not in ("vision", "audio"):
            return False
        with self._media_lock:
            if required not in self._allowed_modalities():
                return False
            if required in self.media_devices:
                return True
            try:
                target = self._choose_media_device(required)
                self._attach_modality(required, target)
                return True
            except Exception:
                logger.exception("Не удалось включить медиа-энкодер %s", required)
                return False

    def _media_processors(self):
        config = self._load_processor_config()
        if self._image_processor is None:
            from transformers.models.gemma4.image_processing_pil_gemma4 import (
                Gemma4ImageProcessorPil,
            )

            self._image_processor = Gemma4ImageProcessorPil(**config["image_processor"])
        if self._audio_extractor is None:
            from transformers.models.gemma4.feature_extraction_gemma4 import (
                Gemma4AudioFeatureExtractor,
            )

            self._audio_extractor = Gemma4AudioFeatureExtractor(**config["feature_extractor"])
        return self._image_processor, self._audio_extractor, config

    def _move_media_to_cpu(self, modality: str) -> None:
        """Освободить VRAM после OOM, сохранив текстовый бэкбон на GPU."""
        import torch

        tower_name = "vision_tower" if modality == "vision" else "audio_tower"
        embed_name = "embed_vision" if modality == "vision" else "embed_audio"
        for name in (tower_name, embed_name):
            module = getattr(self.model, name, None)
            if module is not None:
                module.to("cpu")
        self.media_devices[modality] = "cpu"
        gc.collect()
        torch.cuda.empty_cache()
        logger.warning("EmbeddingGemma 2 media encoder %s moved to CPU after CUDA OOM", modality)

    def encode_media(
        self,
        payloads,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        convert_to_tensor: bool = False,
        **kwargs,
    ):
        """Векторы фото/видео/аудио: [{kind, path}, ...].

        Декодирование ограничено по размеру/времени в `media_decode`. Батч
        намеренно равен одному: 32 кадра видео уже занимают десятки МБ.
        """
        import numpy as np
        import torch

        from app.services.media_decode import prepare_media

        single = isinstance(payloads, dict)
        items = [payloads] if single else list(payloads or [])
        if not items:
            empty = torch.empty((0, 768)) if convert_to_tensor else np.empty((0, 768), dtype=np.float32)
            return empty
        if not self.supports_media:
            raise ValueError("Этот embedding-чекпоинт не поддерживает медиа")

        image_processor, audio_extractor, processor_config = self._media_processors()
        vectors: list[torch.Tensor] = []
        # Медиа-инференс последовательный: два видео одновременно легко
        # приводят к OOM даже на GPU, где каждый по отдельности помещается.
        with self._inference_lock:
            for item in items:
                kind = str(item.get("kind") or "")
                path = str(item.get("path") or "")
                modality = "vision" if kind in ("photo", "sticker", "video") else "audio"
                if kind in ("photo", "sticker", "video"):
                    if not self.enable_media("vision"):
                        raise ValueError("Зрительный энкодер выключен или недоступен")
                elif kind in ("voice", "audio"):
                    if not self.enable_media("audio"):
                        raise ValueError("Аудиоэнкодер выключен или недоступен")
                else:
                    raise ValueError(f"Неподдерживаемый тип медиа: {kind}")

                prepared = prepare_media(
                    kind,
                    path,
                    tokenizer=self.tokenizer,
                    image_processor=image_processor,
                    audio_extractor=audio_extractor,
                    processor_config=processor_config,
                )
                media_device = self.media_devices["vision" if kind in ("photo", "sticker", "video") else "audio"]
                model_inputs = {}
                for key, value in prepared.items():
                    if key == "input_ids":
                        model_inputs[key] = value.to(self.device)
                    elif key == "attention_mask":
                        model_inputs[key] = value.to(self.device)
                    elif key.startswith("input_features"):
                        model_inputs[key] = value.to(media_device)
                    elif key.startswith("pixel_values") or key.endswith("position_ids") or key == "num_frames_per_video":
                        model_inputs[key] = value.to(media_device)
                try:
                    with torch.inference_mode():
                        output = self.model(**model_inputs)
                except torch.OutOfMemoryError:
                    if not str(media_device).startswith("cuda"):
                        raise
                    # Другой процесс мог занять VRAM уже после выбора устройства.
                    # Один повтор на CPU безопаснее, чем OOM для каждого файла.
                    logger.warning(
                        "CUDA OOM while encoding %s; retrying media encoder on CPU",
                        kind,
                    )
                    self._move_media_to_cpu(modality)
                    for key, value in list(model_inputs.items()):
                        if key.startswith("input_features") or key.startswith("pixel_values") or key.endswith("position_ids"):
                            model_inputs[key] = value.to("cpu")
                    with torch.inference_mode():
                        output = self.model(**model_inputs)
                hidden = output.last_hidden_state
                mask = model_inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                if normalize_embeddings:
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                if not bool(torch.isfinite(pooled).all()):
                    raise ValueError("EmbeddingGemma 2 вернула нечисловой медиа-вектор")
                vectors.append(pooled[0].detach().to("cpu"))

        result = torch.stack(vectors)
        if convert_to_tensor:
            return result
        if convert_to_numpy:
            return result.numpy()
        return result.tolist()


__all__ = ["TextEmbedder"]
