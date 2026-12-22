"""Đọc và chuẩn hóa ảnh: xoay theo EXIF, đổi HEIC→JPG, đặt tên ASCII, thu nhỏ, nhóm theo máy ảnh."""

from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

from PIL import Image, ImageOps, TiffImagePlugin

from .errors import CancelledError, Render3DError

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".heic", ".heif"}

# Thẻ EXIF
TAG_ORIENTATION = 0x0112
TAG_MAKE = 0x010F
TAG_MODEL = 0x0110
IFD_EXIF = 0x8769
TAG_FOCAL = 0x920A
TAG_FOCAL_35 = 0xA405
TAG_FOCAL_PLANE_X = 0xA20E
TAG_FOCAL_PLANE_Y = 0xA20F
TAG_FOCAL_PLANE_UNIT = 0xA210

_heif_registered = False
_heif_lock = threading.Lock()


def _register_heif() -> None:
    global _heif_registered
    with _heif_lock:
        if _heif_registered:
            return
        try:
            from pillow_heif import register_heif_opener

            register_heif_opener()
        except Exception:  # pragma: no cover - thư viện tùy chọn
            pass
        _heif_registered = True


def natural_key(text: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def list_images(folder: Path, recursive: bool = False) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    it = folder.rglob("*") if recursive else folder.iterdir()
    files = [p for p in it if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS and not p.name.startswith(".")]
    return sorted(files, key=lambda p: natural_key(str(p.relative_to(folder))))


def open_image(path: Path) -> Image.Image:
    if Path(path).suffix.lower() in (".heic", ".heif"):
        _register_heif()
    img = Image.open(path)
    img.load()
    return img


@dataclass
class PreparedImage:
    name: str  # tên tương đối trong thư mục images (ví dụ img_0001.jpg hoặc g02/img_0005.jpg)
    source: str
    width: int
    height: int
    orig_width: int
    orig_height: int
    make: str = ""
    model: str = ""
    focal_mm: float = 0.0
    focal_35mm: float = 0.0
    group: int = 1

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "PreparedImage":
        known = {k: data[k] for k in cls.__dataclass_fields__ if k in data}
        return cls(**known)

    def camera_key(self) -> tuple:
        # 35 mm tương đương phân biệt ảnh zoom số / cắt cảm biến (cùng ống kính, cùng kích thước ảnh)
        return (self.make.strip().lower(), self.model.strip().lower(), self.width, self.height,
                round(self.focal_mm, 1), round(self.focal_35mm))


def _rational(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        try:
            num, den = value
            return float(num) / float(den) if den else 0.0
        except Exception:
            return 0.0


def read_camera_info(img: Image.Image) -> dict:
    info = {"make": "", "model": "", "focal_mm": 0.0, "focal_35mm": 0.0}
    try:
        exif = img.getexif()
    except Exception:
        return info
    info["make"] = str(exif.get(TAG_MAKE, "") or "").strip("\x00 ").strip()
    info["model"] = str(exif.get(TAG_MODEL, "") or "").strip("\x00 ").strip()
    try:
        sub = exif.get_ifd(IFD_EXIF)
    except Exception:
        sub = {}
    info["focal_mm"] = _rational(sub.get(TAG_FOCAL, 0))
    info["focal_35mm"] = _rational(sub.get(TAG_FOCAL_35, 0))
    return info


def _clean_exif_bytes(exif: Image.Exif | None, scale: float = 1.0) -> bytes | None:
    """Giữ EXIF (máy ảnh, tiêu cự) để COLMAP ước lượng tiêu cự; bỏ hướng xoay. Khi ảnh bị thu nhỏ
    (``scale`` < 1), nhân độ phân giải mặt cảm biến theo tỉ lệ (thẻ tính theo số điểm ảnh) — máy ảnh
    không ghi tiêu cự 35 mm vẫn giữ được tiêu cự ước lượng cho COLMAP."""
    if exif is None or not len(exif):
        return None
    try:
        exif[TAG_ORIENTATION] = 1
        sub = exif.get_ifd(IFD_EXIF)  # get_ifd trả về dict được Exif lưu lại → sửa trực tiếp
        if scale != 1.0:
            for tag in (TAG_FOCAL_PLANE_X, TAG_FOCAL_PLANE_Y):
                if tag in sub:
                    value = _rational(sub[tag]) * scale
                    if value > 0:
                        sub[tag] = TiffImagePlugin.IFDRational(value)
                    else:
                        sub.pop(tag, None)
        sub.pop(0x927C, None)  # MakerNote: lớn và hay hỏng khi ghi lại
        return exif.tobytes()
    except Exception:
        return None


def prepare_one(src: Path, dest: Path, max_size: int, quality: int = 95) -> PreparedImage:
    img = open_image(src)
    orig_w, orig_h = img.size
    cam = read_camera_info(img)
    try:
        exif_orig = img.getexif()
    except Exception:
        exif_orig = None
    img = ImageOps.exif_transpose(img) or img
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (128, 128, 128))
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    elif img.mode != "RGB":
        img = img.convert("RGB")
    w, h = img.size
    scale = 1.0
    if max_size and max(w, h) > max_size:
        scale = max_size / float(max(w, h))
        img = img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.LANCZOS)
    exif_bytes = _clean_exif_bytes(exif_orig, scale)
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs = {"quality": quality, "subsampling": 0 if quality >= 90 else 2}
    if exif_bytes:
        save_kwargs["exif"] = exif_bytes
    try:
        img.save(dest, "JPEG", **save_kwargs)
    except Exception:
        save_kwargs.pop("exif", None)  # EXIF lạ không ghi lại được → lưu không EXIF
        img.save(dest, "JPEG", **save_kwargs)
    return PreparedImage(
        name=dest.name,
        source=str(src),
        width=img.size[0],
        height=img.size[1],
        orig_width=orig_w,
        orig_height=orig_h,
        make=cam["make"],
        model=cam["model"],
        focal_mm=cam["focal_mm"],
        focal_35mm=cam["focal_35mm"],
    )


def assign_groups(images: list[PreparedImage]) -> int:
    """Gán nhóm máy ảnh (cùng hãng, đời máy, kích thước, tiêu cự). Trả về số nhóm."""
    keys: dict[tuple, int] = {}
    for im in images:
        key = im.camera_key()
        if key not in keys:
            keys[key] = len(keys) + 1
        im.group = keys[key]
    return len(keys)


def prepare_images(
    sources: Iterable[Path],
    dest_dir: Path,
    max_size: int,
    progress: Callable[[float, str], None] | None = None,
    cancel: threading.Event | None = None,
) -> tuple[list[PreparedImage], list[str]]:
    """Sao chép & chuẩn hóa ảnh vào ``dest_dir``; trả về (ảnh đã chuẩn hóa, lỗi từng ảnh).

    Ảnh của nhiều máy ảnh/tiêu cự khác nhau được tách thư mục con g01, g02… để COLMAP
    dùng chung thông số trong từng nhóm (single_camera_per_folder).
    """
    sources = [Path(s) for s in sources]
    if not sources:
        raise Render3DError("Không có ảnh nào để xử lý.")
    dest_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[PreparedImage] = []
    errors: list[str] = []
    for i, src in enumerate(sources):
        if cancel is not None and cancel.is_set():
            raise CancelledError()
        name = f"img_{i + 1:04d}.jpg"
        try:
            prepared.append(prepare_one(src, dest_dir / name, max_size))
        except Exception as exc:  # ảnh hỏng: bỏ qua và báo
            errors.append(f"{src.name}: {exc}")
        if progress:
            progress((i + 1) / len(sources), f"Ảnh {i + 1}/{len(sources)}")
    if errors and not prepared:
        raise Render3DError("Không đọc được ảnh nào.", detail="\n".join(errors[:20]))
    groups = assign_groups(prepared)
    if groups > 1:
        for im in prepared:
            sub = f"g{im.group:02d}"
            (dest_dir / sub).mkdir(exist_ok=True)
            (dest_dir / im.name).replace(dest_dir / sub / im.name)
            im.name = f"{sub}/{im.name}"
    return prepared, errors


def make_thumbnail(path: Path, size: int = 192) -> Image.Image:
    img = open_image(path)
    img = ImageOps.exif_transpose(img) or img
    img.thumbnail((size, size), Image.Resampling.BILINEAR)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img
