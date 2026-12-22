"""Đọc/ghi mô hình thưa của COLMAP (cameras/images/points3D, dạng .bin hoặc .txt).

Định dạng nhị phân đã đối chiếu với COLMAP 4.2.1 (src/colmap/scene/reconstruction_io_binary.cc)
và trình đọc của OpenMVS 2.4.0 (InterfaceCOLMAP).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# id → (tên, số tham số) theo src/colmap/sensor/models.h (COLMAP 4.2.1)
CAMERA_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
    11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16),
    12: ("SIMPLE_DIVISION", 4),
    13: ("DIVISION", 5),
    14: ("SIMPLE_FISHEYE", 3),
    15: ("FISHEYE", 4),
    16: ("EUCM", 6),
    17: ("EQUIRECTANGULAR", 2),
}
MODEL_IDS = {name: mid for mid, (name, _) in CAMERA_MODELS.items()}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    def intrinsics(self) -> tuple[float, float, float, float]:
        """(fx, fy, cx, cy) — bỏ qua méo."""
        p = self.params
        if self.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE",
                          "RADIAL_FISHEYE", "SIMPLE_DIVISION", "SIMPLE_FISHEYE"):
            return float(p[0]), float(p[0]), float(p[1]), float(p[2])
        return float(p[0]), float(p[1]), float(p[2]), float(p[3])


@dataclass
class ImageRec:
    id: int
    qvec: np.ndarray  # (w, x, y, z) — cam_from_world
    tvec: np.ndarray
    camera_id: int
    name: str
    num_points2d: int = 0
    num_points3d: int = 0

    def rotation(self) -> np.ndarray:
        return qvec_to_rotmat(self.qvec)

    def center(self) -> np.ndarray:
        R = self.rotation()
        return -R.T @ self.tvec

    def up_vector(self) -> np.ndarray:
        """Hướng "lên" của ảnh trong hệ thế giới (trục y của camera COLMAP hướng xuống)."""
        return -self.rotation()[1, :]

    def view_dir(self) -> np.ndarray:
        return self.rotation()[2, :]


@dataclass
class Points3D:
    xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    rgb: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.uint8))
    error: np.ndarray = field(default_factory=lambda: np.zeros(0))
    track_len: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))


@dataclass
class SparseModel:
    cameras: dict[int, Camera]
    images: dict[int, ImageRec]
    points: Points3D
    path: Path | None = None

    @property
    def num_images(self) -> int:
        return len(self.images)

    @property
    def num_points(self) -> int:
        return int(len(self.points.xyz))

    def mean_reprojection_error(self) -> float:
        return float(self.points.error.mean()) if len(self.points.error) else 0.0

    def mean_track_length(self) -> float:
        return float(self.points.track_len.mean()) if len(self.points.track_len) else 0.0

    def camera_centers(self) -> np.ndarray:
        return np.array([im.center() for im in self.images.values()]) if self.images else np.zeros((0, 3))

    def camera_ups(self) -> np.ndarray:
        return np.array([im.up_vector() for im in self.images.values()]) if self.images else np.zeros((0, 3))

    def stats(self) -> dict:
        return {
            "registered_images": self.num_images,
            "points3d": self.num_points,
            "mean_reprojection_error_px": round(self.mean_reprojection_error(), 3),
            "mean_track_length": round(self.mean_track_length(), 2),
            "cameras": len(self.cameras),
        }


# ---------------------------------------------------------------- math
def qvec_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = np.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q if q[0] >= 0 else -q


# ---------------------------------------------------------------- reading
class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 0

    def read(self, fmt: str):
        size = struct.calcsize(fmt)
        vals = struct.unpack_from("<" + fmt, self.data, self.pos)
        self.pos += size
        return vals

    def cstring(self) -> str:
        end = self.data.index(b"\x00", self.pos)
        s = self.data[self.pos:end].decode("utf-8", errors="replace")
        self.pos = end + 1
        return s

    def array(self, dtype: np.dtype, count: int) -> np.ndarray:
        dtype = np.dtype(dtype)
        arr = np.frombuffer(self.data, dtype=dtype, count=count, offset=self.pos)
        self.pos += dtype.itemsize * count
        return arr


def read_cameras_bin(path: Path) -> dict[int, Camera]:
    r = _Reader(Path(path).read_bytes())
    (n,) = r.read("Q")
    cams: dict[int, Camera] = {}
    for _ in range(n):
        cam_id, model_id, width, height = r.read("iiQQ")
        if model_id not in CAMERA_MODELS:
            raise ValueError(f"Unknown COLMAP camera model id {model_id}")
        name, nparams = CAMERA_MODELS[model_id]
        params = np.array(r.read("d" * nparams))
        cams[cam_id] = Camera(cam_id, name, int(width), int(height), params)
    return cams


_P2D = np.dtype([("x", "<f8"), ("y", "<f8"), ("id", "<i8")])


def read_images_bin(path: Path) -> dict[int, ImageRec]:
    r = _Reader(Path(path).read_bytes())
    (n,) = r.read("Q")
    images: dict[int, ImageRec] = {}
    for _ in range(n):
        (image_id,) = r.read("I")
        q = np.array(r.read("dddd"))
        t = np.array(r.read("ddd"))
        (cam_id,) = r.read("I")
        name = r.cstring()
        (npts,) = r.read("Q")
        pts = r.array(_P2D, npts)
        images[image_id] = ImageRec(image_id, q, t, cam_id, name, int(npts), int((pts["id"] != -1).sum()))
    return images


def read_points3d_bin(path: Path) -> Points3D:
    r = _Reader(Path(path).read_bytes())
    (n,) = r.read("Q")
    xyz = np.empty((n, 3))
    rgb = np.empty((n, 3), np.uint8)
    err = np.empty(n)
    tl = np.empty(n, np.int64)
    head = struct.Struct("<Q3d3Bd")
    for i in range(n):
        vals = head.unpack_from(r.data, r.pos)
        r.pos += head.size
        xyz[i] = vals[1:4]
        rgb[i] = vals[4:7]
        err[i] = vals[7]
        (length,) = r.read("Q")
        tl[i] = length
        r.pos += 8 * length  # (image_id uint32, point2D_idx uint32) × length
    return Points3D(xyz, rgb, err, tl)


def read_cameras_txt(path: Path) -> dict[int, Camera]:
    cams: dict[int, Camera] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        cam_id, model, w, h = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
        cams[cam_id] = Camera(cam_id, model, w, h, np.array([float(v) for v in parts[4:]]))
    return cams


def read_images_txt(path: Path) -> dict[int, ImageRec]:
    images: dict[int, ImageRec] = {}
    lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if not ln.startswith("#")]
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        parts = line.split()
        image_id = int(parts[0])
        q = np.array([float(v) for v in parts[1:5]])
        t = np.array([float(v) for v in parts[5:8]])
        cam_id = int(parts[8])
        name = " ".join(parts[9:])
        pts = lines[i + 1].split() if i + 1 < len(lines) else []
        ids = [int(pts[k]) for k in range(2, len(pts), 3)]
        images[image_id] = ImageRec(image_id, q, t, cam_id, name, len(ids), sum(1 for v in ids if v != -1))
        i += 2
    return images


def read_points3d_txt(path: Path) -> Points3D:
    xyz, rgb, err, tl = [], [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        xyz.append([float(p[1]), float(p[2]), float(p[3])])
        rgb.append([int(p[4]), int(p[5]), int(p[6])])
        err.append(float(p[7]))
        tl.append((len(p) - 8) // 2)
    if not xyz:
        return Points3D()
    return Points3D(np.array(xyz), np.array(rgb, np.uint8), np.array(err), np.array(tl, np.int64))


def read_model(path: Path) -> SparseModel:
    path = Path(path)
    if (path / "cameras.bin").is_file():
        model = SparseModel(
            read_cameras_bin(path / "cameras.bin"),
            read_images_bin(path / "images.bin"),
            read_points3d_bin(path / "points3D.bin") if (path / "points3D.bin").is_file() else Points3D(),
        )
    elif (path / "cameras.txt").is_file():
        model = SparseModel(
            read_cameras_txt(path / "cameras.txt"),
            read_images_txt(path / "images.txt"),
            read_points3d_txt(path / "points3D.txt") if (path / "points3D.txt").is_file() else Points3D(),
        )
    else:
        raise FileNotFoundError(f"Không thấy mô hình COLMAP trong {path}")
    model.path = path
    return model


def count_images_bin(path: Path) -> int:
    with open(path, "rb") as fh:
        return struct.unpack("<Q", fh.read(8))[0]


def find_models(sparse_root: Path) -> list[Path]:
    """Các thư mục mô hình con (0, 1, …) của mapper, sắp theo số ảnh giảm dần."""
    found = []
    root = Path(sparse_root)
    if not root.is_dir():
        return []
    candidates = [root] + [d for d in root.iterdir() if d.is_dir()]
    for d in candidates:
        if (d / "images.bin").is_file():
            found.append((count_images_bin(d / "images.bin"), d))
        elif (d / "images.txt").is_file():
            found.append((len(read_images_txt(d / "images.txt")), d))
    found.sort(key=lambda t: (-t[0], str(t[1])))
    return [d for _, d in found]


# ---------------------------------------------------------------- writing (kiểm thử, công cụ giả lập)
def write_model_bin(model: SparseModel, path: Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "cameras.bin", "wb") as fh:
        fh.write(struct.pack("<Q", len(model.cameras)))
        for cam in sorted(model.cameras.values(), key=lambda c: c.id):
            fh.write(struct.pack("<iiQQ", cam.id, MODEL_IDS[cam.model], cam.width, cam.height))
            fh.write(struct.pack("<" + "d" * len(cam.params), *cam.params))
    with open(path / "images.bin", "wb") as fh:
        fh.write(struct.pack("<Q", len(model.images)))
        for im in sorted(model.images.values(), key=lambda i: i.id):
            fh.write(struct.pack("<I", im.id))
            fh.write(struct.pack("<4d", *im.qvec))
            fh.write(struct.pack("<3d", *im.tvec))
            fh.write(struct.pack("<I", im.camera_id))
            fh.write(im.name.encode("utf-8") + b"\x00")
            fh.write(struct.pack("<Q", 0))
    with open(path / "points3D.bin", "wb") as fh:
        pts = model.points
        fh.write(struct.pack("<Q", len(pts.xyz)))
        for i in range(len(pts.xyz)):
            fh.write(struct.pack("<Q3d3Bd", i + 1, *pts.xyz[i], *(int(c) for c in pts.rgb[i]), float(pts.error[i])))
            fh.write(struct.pack("<Q", 0))


def project(camera: Camera, R: np.ndarray, t: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Chiếu điểm 3D (N,3) vào ảnh (bỏ qua méo). Trả về (uv (N,2), độ sâu (N,))."""
    Xc = X @ R.T + t
    z = Xc[:, 2]
    fx, fy, cx, cy = camera.intrinsics()
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * Xc[:, 0] / z + cx
        v = fy * Xc[:, 1] / z + cy
    return np.stack([u, v], axis=1), z
