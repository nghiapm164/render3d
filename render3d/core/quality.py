"""Kiểm tra chất lượng bộ ảnh trước khi dựng: mờ, tối/cháy sáng, trùng lặp, độ phân giải, trộn máy ảnh."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image, ImageOps

from .images import open_image

ANALYSIS_SIZE = 1024


@dataclass
class PhotoQuality:
    name: str
    width: int
    height: int
    sharpness: float  # phương sai Laplacian trên ảnh xám 1024 px
    brightness: float  # 0..255
    dark_pct: float  # % điểm ảnh gần đen
    bright_pct: float  # % điểm ảnh cháy sáng
    dhash: int
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["dhash"] = f"{self.dhash:016x}"
        return d


@dataclass
class QualityReport:
    photos: list[PhotoQuality]
    warnings: list[str]
    duplicates: list[tuple[str, str]]

    @property
    def flagged(self) -> int:
        return sum(1 for p in self.photos if p.issues)

    def to_dict(self) -> dict:
        return {
            "photos": [p.to_dict() for p in self.photos],
            "warnings": self.warnings,
            "duplicates": [list(d) for d in self.duplicates],
        }


def laplacian_variance(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def dhash(gray_img: Image.Image, size: int = 8) -> int:
    small = np.asarray(gray_img.resize((size + 1, size), Image.Resampling.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def analyze_image(path: Path, name: str | None = None) -> PhotoQuality:
    img = open_image(path)
    img = ImageOps.exif_transpose(img) or img
    w, h = img.size
    gray = img.convert("L")
    scale = ANALYSIS_SIZE / max(w, h)
    if scale < 1:
        gray = gray.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.uint8)
    return PhotoQuality(
        name=name or Path(path).name,
        width=w,
        height=h,
        sharpness=laplacian_variance(arr),
        brightness=float(arr.mean()),
        dark_pct=float((arr < 8).mean() * 100.0),
        bright_pct=float((arr > 250).mean() * 100.0),
        dhash=dhash(gray),
    )


def analyze_set(
    paths: Sequence[Path],
    names: Sequence[str] | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> QualityReport:
    photos: list[PhotoQuality] = []
    for i, p in enumerate(paths):
        try:
            photos.append(analyze_image(Path(p), names[i] if names else None))
        except Exception as exc:
            q = PhotoQuality(Path(p).name, 0, 0, 0.0, 0.0, 0.0, 0.0, 0)
            q.issues.append(f"Không đọc được ảnh: {exc}")
            photos.append(q)
        if progress:
            progress((i + 1) / max(1, len(paths)), f"Kiểm tra ảnh {i + 1}/{len(paths)}")

    warnings: list[str] = []
    valid = [p for p in photos if p.width > 0]
    n = len(valid)
    if n < 20:
        warnings.append(
            f"Chỉ có {n} ảnh. Nên có ít nhất 20–30 ảnh chụp vòng quanh hiện vật, chồng lấn 60–70 %."
        )
    if valid:
        med_sharp = statistics.median(p.sharpness for p in valid) or 1.0
        for p in valid:
            if p.sharpness < 0.35 * med_sharp:
                p.issues.append("Có thể bị mờ/rung (độ nét thấp hơn nhiều so với các ảnh khác)")
            if p.brightness < 40 or p.dark_pct > 40:
                p.issues.append("Ảnh quá tối")
            if p.bright_pct > 25:
                p.issues.append("Nhiều vùng cháy sáng")
            if max(p.width, p.height) < 1000:
                p.issues.append(f"Độ phân giải thấp ({p.width}×{p.height})")
        sizes = {(p.width, p.height) for p in valid} | {(p.height, p.width) for p in valid}
        if len({tuple(sorted(s)) for s in sizes}) > 2:
            warnings.append("Bộ ảnh có nhiều kích thước khác nhau (có thể từ nhiều máy ảnh) — vẫn xử lý được.")
        blurry = sum(1 for p in valid if any("mờ" in i for i in p.issues))
        if blurry > max(2, 0.2 * n):
            warnings.append(f"{blurry} ảnh có thể bị mờ — nên chụp lại với chân máy/tốc độ nhanh hơn.")

    duplicates: list[tuple[str, str]] = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            if hamming(valid[i].dhash, valid[j].dhash) <= 2:
                duplicates.append((valid[i].name, valid[j].name))
    if duplicates:
        for a, b in duplicates:
            for p in valid:
                if p.name == b:
                    p.issues.append(f"Gần như trùng với {a}")
        warnings.append(f"{len(duplicates)} cặp ảnh gần như trùng nhau (không có lợi cho dựng 3D).")
    return QualityReport(photos=photos, warnings=warnings, duplicates=duplicates)
