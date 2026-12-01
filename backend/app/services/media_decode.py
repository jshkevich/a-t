"""Безопасное декодирование фото, видео и аудио для EmbeddingGemma 2.

FFmpeg вызывается только как процесс с массивом аргументов (без shell).
Читается ограниченный объём stdout, каждый вызов имеет общий deadline.
torchvision/torchcodec не нужны: PIL отвечает за кадры, transformers — за
патчи/мел-спектр. Видео семплируется равномерно (1 кадр/с, потолок 32), аудио
приводится к mono 16 kHz и покрывается окнами по 10 с (до 12 окон).
"""

from __future__ import annotations

import json
import math
import os
import selectors
import subprocess
import time
from pathlib import Path

from app.config import settings


class MediaDecodeError(ValueError):
    pass


def _max_file_bytes() -> int:
    return max(1, int(settings.media_max_file_mb)) * 1024 * 1024


def _check_file(path: str) -> Path:
    value = Path(path)
    try:
        stat = value.stat()
    except OSError as exc:
        raise MediaDecodeError("Медиафайл недоступен") from exc
    if not value.is_file():
        raise MediaDecodeError("Медиафайл недоступен")
    if stat.st_size <= 0 or stat.st_size > _max_file_bytes():
        raise MediaDecodeError("Медиафайл пуст или превышает лимит размера")
    return value


def _run_limited(args: list[str], max_bytes: int, timeout: float | None = None) -> bytes:
    import tempfile

    deadline = time.monotonic() + float(timeout or settings.media_decode_timeout)
    process = None
    selector = None
    try:
        with tempfile.TemporaryFile() as errors:
            process = subprocess.Popen(
                args,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=errors,
                bufsize=0,
            )
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ)
            chunks: list[bytes] = []
            size = 0
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise MediaDecodeError("Превышено время декодирования медиа")
                events = selector.select(remaining)
                if not events:
                    raise MediaDecodeError("Превышено время декодирования медиа")
                chunk = os.read(process.stdout.fileno(), 64 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise MediaDecodeError("Декодированное медиа превышает лимит")
                chunks.append(chunk)
            try:
                code = process.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as exc:
                raise MediaDecodeError("Превышено время декодирования медиа") from exc
            if code != 0:
                raise MediaDecodeError("FFmpeg не смог декодировать медиа")
            return b"".join(chunks)
    except FileNotFoundError as exc:
        raise MediaDecodeError("FFmpeg не установлен на сервере") from exc
    except MediaDecodeError:
        raise
    except subprocess.TimeoutExpired as exc:
        raise MediaDecodeError("Превышено время декодирования медиа") from exc
    finally:
        if selector is not None:
            selector.close()
        if process is not None:
            if process.poll() is None:
                process.kill()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            if process.stdout is not None:
                process.stdout.close()


def _probe(path: Path) -> dict:
    raw = _run_limited(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=width,height",
            "-of",
            "json",
            str(path),
        ],
        64 * 1024,
        timeout=min(15.0, float(settings.media_decode_timeout)),
    )
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise MediaDecodeError("FFprobe вернул некорректные метаданные") from exc
    streams = value.get("streams") or []
    width = height = 0
    if streams and isinstance(streams[0], dict):
        width = int(streams[0].get("width") or 0)
        height = int(streams[0].get("height") or 0)
    try:
        duration = float((value.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        duration = 0.0
    if not math.isfinite(duration) or duration < 0:
        duration = 0.0
    return {"duration": duration, "width": width, "height": height}


def _token_ids(tokenizer, blocks: list[str]):
    text = "".join(blocks)
    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=False,
    )
    if int(encoded["input_ids"].shape[-1]) > 8192:
        raise MediaDecodeError("Медиа превышает контекст EmbeddingGemma 2")
    return encoded


def _image_block(tokenizer, count: int) -> str:
    return f"{tokenizer.boi_token}{tokenizer.image_token * int(count)}{tokenizer.eoi_token}"


def _video_block(tokenizer, count: int) -> str:
    return f"{tokenizer.boi_token}{tokenizer.video_token * int(count)}{tokenizer.eoi_token}"


def _audio_token_count(mask, cap: int) -> int:
    # Повторяем именно subsampling маски аудиоэнкодера. Последний mel-frame
    # может быть уже невалидным, поэтому одной формулы длины недостаточно.
    import torch

    value = torch.as_tensor(mask, dtype=torch.bool).reshape(-1)
    for _ in range(2):
        value = value[::2]
    return min(int(value.sum().item()), int(cap))


def _audio_block(tokenizer, count: int) -> str:
    return f"{tokenizer.boa_token}{tokenizer.audio_token * int(count)}{tokenizer.eoa_token}"


def _prepare_image(path: Path, tokenizer, image_processor) -> dict:
    from PIL import Image, ImageOps, UnidentifiedImageError

    try:
        with Image.open(path) as source:
            width, height = source.size
            if width * height > 40_000_000:
                raise MediaDecodeError("Изображение превышает лимит пикселей")
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        if isinstance(exc, MediaDecodeError):
            raise
        raise MediaDecodeError("Не удалось прочитать изображение") from exc
    inputs = image_processor([image], return_tensors="pt")
    count = int(inputs.pop("num_soft_tokens_per_image")[0])
    inputs.update(_token_ids(tokenizer, [_image_block(tokenizer, count)]))
    return inputs


def _prepare_video(path: Path, tokenizer, image_processor, processor_config: dict | None = None) -> dict:
    import numpy as np
    from PIL import Image

    info = _probe(path)
    duration = info["duration"]
    max_frames = max(1, int(settings.media_video_max_frames))
    if duration > 0:
        count = min(max_frames, max(1, int(math.ceil(duration))))
        fps = count / duration
    else:
        count = max_frames
        fps = 1.0

    width, height = info["width"], info["height"]
    if width <= 0 or height <= 0:
        raise MediaDecodeError("FFprobe не вернул размеры видео")
    factor = min(1.0, 768.0 / max(width, height))
    out_width = max(2, int(width * factor) // 2 * 2)
    out_height = max(2, int(height * factor) // 2 * 2)
    frame_bytes = out_width * out_height * 3
    raw = _run_limited(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-an",
            "-vf",
            f"fps={fps:.8f},scale={out_width}:{out_height}",
            "-frames:v",
            str(count),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        frame_bytes * count + 1024,
    )
    if len(raw) < frame_bytes:
        raise MediaDecodeError("Видео не содержит декодируемых кадров")
    frames = min(count, len(raw) // frame_bytes)
    pixel_values = []
    position_ids = []
    blocks: list[str] = []
    video_tokens = int((processor_config or {}).get("video_processor", {}).get("max_soft_tokens") or 140)
    for index in range(frames):
        start = index * frame_bytes
        array = np.frombuffer(raw[start : start + frame_bytes], dtype=np.uint8)
        image = Image.frombytes("RGB", (out_width, out_height), array.tobytes())
        inputs = image_processor([image], return_tensors="pt", max_soft_tokens=video_tokens)
        count_tokens = int(inputs.pop("num_soft_tokens_per_image")[0])
        pixel_values.append(inputs["pixel_values"])
        position_ids.append(inputs["image_position_ids"])
        blocks.append(_video_block(tokenizer, count_tokens))
    return {
        "pixel_values_videos": torch_cat(pixel_values, dim=0),
        "video_position_ids": torch_cat(position_ids, dim=0),
        "num_frames_per_video": frames_tensor(frames),
        **_token_ids(tokenizer, blocks),
    }


def torch_cat(values, dim: int):
    import torch

    return torch.cat(values, dim=dim)


def frames_tensor(value: int):
    import torch

    return torch.tensor([int(value)], dtype=torch.long)


def _audio_starts(duration: float, window: float, max_windows: int) -> list[tuple[float, float]]:
    if duration <= 0:
        return [(0.0, window * max_windows)]
    if duration <= window:
        return [(0.0, duration)]
    capacity = window * max_windows
    if duration <= capacity:
        count = max(1, int(math.ceil(duration / window)))
    else:
        count = max_windows
    last = max(0.0, duration - window)
    starts = [last * index / max(1, count - 1) for index in range(count)]
    return [(start, min(window, duration - start)) for start in starts]


def _prepare_audio(path: Path, tokenizer, audio_extractor, processor_config: dict) -> dict:
    import numpy as np

    info = _probe(path)
    window = max(1.0, float(settings.media_audio_window_seconds))
    max_windows = max(1, int(settings.media_audio_max_windows))
    ranges = _audio_starts(info["duration"], window, max_windows)
    waveforms: list[np.ndarray] = []
    sample_rate = 16000
    for start, length in ranges:
        max_bytes = int((length + 0.5) * sample_rate * 4)
        raw = _run_limited(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-ss",
                f"{start:.3f}",
                "-i",
                str(path),
                "-t",
                f"{length:.3f}",
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-f",
                "f32le",
                "pipe:1",
            ],
            max_bytes,
        )
        if len(raw) < sample_rate // 10 * 4:
            raise MediaDecodeError("Аудио не содержит декодируемого звука")
        waveform = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<f4").astype(np.float32)
        waveforms.append(waveform)
    inputs = audio_extractor(
        waveforms,
        sampling_rate=sample_rate,
        return_tensors="pt",
        padding=True,
    )
    cap = int(processor_config.get("audio_seq_length") or 280)
    blocks = [
        _audio_block(tokenizer, _audio_token_count(mask, cap))
        for mask in inputs["input_features_mask"]
    ]
    inputs.update(_token_ids(tokenizer, blocks))
    return inputs


def visual_frames(kind: str, path: str, *, max_frames: int | None = None):
    """Небольшие RGB-кадры для цветового анализа без загрузки vision-модели."""
    from PIL import Image, ImageOps, UnidentifiedImageError

    source = _check_file(path)
    if kind in ("photo", "sticker"):
        try:
            with Image.open(source) as image:
                frame = ImageOps.exif_transpose(image).convert("RGB")
                frame.load()
                return [frame]
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise MediaDecodeError("Не удалось прочитать изображение") from exc
    if kind != "video":
        raise MediaDecodeError(f"Неподдерживаемый тип медиа: {kind}")

    import numpy as np

    info = _probe(source)
    duration = info["duration"]
    cap = max(1, int(max_frames or settings.media_color_video_frames))
    if duration > 0:
        count = min(cap, max(1, int(math.ceil(duration))))
        fps = count / duration
    else:
        count = cap
        fps = 1.0
    width, height = info["width"], info["height"]
    if width <= 0 or height <= 0:
        raise MediaDecodeError("FFprobe не вернул размеры видео")
    factor = min(1.0, 160.0 / max(width, height))
    out_width = max(2, int(width * factor) // 2 * 2)
    out_height = max(2, int(height * factor) // 2 * 2)
    frame_bytes = out_width * out_height * 3
    raw = _run_limited(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-an",
            "-vf",
            f"fps={fps:.8f},scale={out_width}:{out_height}",
            "-frames:v",
            str(count),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        frame_bytes * count + 1024,
    )
    if len(raw) < frame_bytes:
        raise MediaDecodeError("Видео не содержит декодируемых кадров")
    frames = min(count, len(raw) // frame_bytes)
    result = []
    for index in range(frames):
        start = index * frame_bytes
        array = np.frombuffer(raw[start : start + frame_bytes], dtype=np.uint8)
        result.append(Image.frombytes("RGB", (out_width, out_height), array.tobytes()))
    return result


def prepare_media(
    kind: str,
    path: str,
    *,
    tokenizer,
    image_processor=None,
    audio_extractor=None,
    processor_config: dict | None = None,
) -> dict:
    """Подготовить один файл к `EmbeddingGemma2Model.forward`."""
    source = _check_file(path)
    if kind in ("photo", "sticker"):
        if image_processor is None:
            raise MediaDecodeError("Зрительный процессор недоступен")
        return _prepare_image(source, tokenizer, image_processor)
    if kind == "video":
        if image_processor is None:
            raise MediaDecodeError("Зрительный процессор недоступен")
        return _prepare_video(source, tokenizer, image_processor, processor_config)
    if kind in ("voice", "audio"):
        if audio_extractor is None or not processor_config:
            raise MediaDecodeError("Аудиопроцессор недоступен")
        return _prepare_audio(source, tokenizer, audio_extractor, processor_config)
    raise MediaDecodeError(f"Неподдерживаемый тип медиа: {kind}")
