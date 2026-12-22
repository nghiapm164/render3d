"""Tách nền bằng mô hình ONNX (U²-Net / ISNet, giấy phép Apache-2.0) để tạo mặt nạ hiện vật.

Mặt nạ dùng cho:
* COLMAP ``--ImageReader.mask_path``: file ``<tên ảnh>.png`` (ví dụ ``img_0001.jpg.png``), 0 = bỏ qua.
* OpenMVS ``--mask-path``: file ``<tên không đuôi>.mask.png`` cạnh ảnh đã khử méo, nhãn 0 = bỏ qua.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageFilter

from .. import paths
from .errors import CancelledError, Render3DError
from .tools import download_file

REMBG_BASE = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"


@dataclass(frozen=True)
class MaskModel:
    key: str
    label: str
    file: str
    size: int  # byte
    input_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    @property
    def url(self) -> str:
        return REMBG_BASE + self.file


MODELS: dict[str, MaskModel] = {
    "isnet-general-use": MaskModel(
        "isnet-general-use", "ISNet (chính xác, 179 MB)", "isnet-general-use.onnx", 178648008, 1024,
        (0.485, 0.456, 0.406), (1.0, 1.0, 1.0),
    ),
    "u2net": MaskModel(
        "u2net", "U²-Net (176 MB)", "u2net.onnx", 175997641, 320,
        (0.485, 0.456, 0.406), (0.229, 0.224, 0.225),
    ),
    "u2netp": MaskModel(
        "u2netp", "U²-Net nhẹ (4.6 MB, nhanh)", "u2netp.onnx", 4574861, 320,
        (0.485, 0.456, 0.406), (0.229, 0.224, 0.225),
    ),
}


def model_path(key: str) -> Path:
    return paths.models_dir() / MODELS[key].file


def ensure_model(key: str, progress: Callable[[float, str], None] | None = None,
                 cancel: threading.Event | None = None) -> Path:
    if key not in MODELS:
        raise Render3DError(f"Không có mô hình tách nền '{key}'.")
    m = MODELS[key]
    path = model_path(key)
    if path.is_file() and path.stat().st_size == m.size:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    manual = f"Hoặc tải {m.url} trên máy khác rồi chép vào {path} (đúng {m.size} byte), hoặc tắt Tách nền."
    try:
        download_file(m.url, path, m.size, progress, cancel, manual_hint="")
    except CancelledError:
        raise
    except Render3DError as exc:  # giữ nguyên nguyên nhân (mạng, chứng chỉ, ổ đĩa đầy…)
        raise Render3DError(f"Không tải được mô hình tách nền {m.label}: {exc.message}",
                            hint=((exc.hint + " ") if exc.hint else "") + manual, detail=exc.detail) from exc
    except Exception as exc:
        raise Render3DError(f"Không tải được mô hình tách nền {m.label}.", hint=manual, detail=repr(exc)) from exc
    return path


class BackgroundRemover:
    def __init__(self, key: str, threads: int = 0) -> None:
        import onnxruntime as ort

        self.model = MODELS[key]
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        available = ort.get_available_providers()
        providers = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in available]
        providers.append("CPUExecutionProvider")
        path = model_path(key)
        if not path.is_file():
            raise Render3DError(f"Chưa có mô hình {self.model.label}.")
        self.session = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, img: Image.Image) -> np.ndarray:
        """Xác suất là hiện vật (H×W float32, 0..1) theo kích thước ảnh gốc."""
        m = self.model
        rgb = img.convert("RGB")
        small = rgb.resize((m.input_size, m.input_size), Image.Resampling.LANCZOS)
        arr = np.asarray(small, dtype=np.float32)
        arr = arr / max(float(arr.max()), 1e-6)
        arr = (arr - np.array(m.mean, np.float32)) / np.array(m.std, np.float32)
        tensor = arr.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.session.run(None, {self.input_name: tensor})[0]
        pred = out[0, 0] if out.ndim == 4 else out[0]
        lo, hi = float(pred.min()), float(pred.max())
        pred = (pred - lo) / (hi - lo) if hi > lo else np.zeros_like(pred)
        prob = Image.fromarray((pred * 255).astype(np.uint8), "L").resize(rgb.size, Image.Resampling.BILINEAR)
        return np.asarray(prob, dtype=np.float32) / 255.0


def postprocess_mask(prob: np.ndarray, dilate_ratio: float = 0.01) -> Image.Image:
    """Ngưỡng 0.5, giữ vùng lớn, nới rộng nhẹ để không mất mép hiện vật. Trả về ảnh L (255 = hiện vật)."""
    mask = (prob >= 0.5).astype(np.uint8) * 255
    img = Image.fromarray(mask, "L")
    h, w = mask.shape
    k = max(3, int(round(max(h, w) * dilate_ratio)) | 1)
    if k > 1:
        # MaxFilter với nhân lớn chậm → thu nhỏ, nới, phóng lại.
        scale = 4
        small = img.resize((max(1, w // scale), max(1, h // scale)), Image.Resampling.BILINEAR)
        ks = max(3, (k // scale) | 1)
        small = small.filter(ImageFilter.MaxFilter(ks))
        grown = small.resize((w, h), Image.Resampling.BILINEAR)
        img = Image.fromarray(np.maximum(np.asarray(img), np.asarray(grown)))
        img = img.point(lambda v: 255 if v >= 128 else 0)
    return img


def generate_masks(
    images_dir: Path,
    names: list[str],
    masks_dir: Path,
    model_key: str,
    threads: int = 0,
    progress: Callable[[float, str], None] | None = None,
    cancel: threading.Event | None = None,
) -> list[str]:
    """Tạo mặt nạ cho COLMAP (``masks_dir/<tên ảnh>.png``). Trả về danh sách cảnh báo."""
    remover = BackgroundRemover(model_key, threads)
    warnings: list[str] = []
    for i, name in enumerate(names):
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        img = Image.open(images_dir / name)
        prob = remover.predict(img)
        mask = postprocess_mask(prob)
        frac = float((np.asarray(mask) > 0).mean())
        if frac < 0.01:
            warnings.append(f"{name}: không nhận ra hiện vật (mặt nạ gần như trống) — dùng toàn ảnh.")
            mask = Image.new("L", img.size, 255)
        elif frac > 0.97:
            warnings.append(f"{name}: hiện vật chiếm gần hết khung hình.")
        out = masks_dir / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        mask.save(out)
        if progress:
            progress((i + 1) / len(names), f"Mặt nạ {i + 1}/{len(names)}")
    return warnings
