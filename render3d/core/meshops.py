"""Hậu xử lý lưới: thành phần liên thông, xoay đứng, chuẩn hóa tỉ lệ, cắt theo mặt nạ."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .meshio import Mesh, select_faces

# ===================================================================== thành phần liên thông


def _find_roots(parent: np.ndarray) -> np.ndarray:
    while True:
        grand = parent[parent]
        if np.array_equal(grand, parent):
            return parent
        parent = grand


def vertex_components(num_vertices: int, faces: np.ndarray) -> np.ndarray:
    """Nhãn thành phần liên thông cho từng đỉnh (union–find vector hóa, chỉ numpy)."""
    parent = np.arange(num_vertices, dtype=np.int64)
    if not len(faces):
        return parent
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a = edges[:, 0]
    b = edges[:, 1]
    for _ in range(100_000):  # mỗi vòng giảm số gốc; thực tế hội tụ sau vài vòng
        ra = parent[a]
        rb = parent[b]
        hi = np.maximum(ra, rb)
        lo = np.minimum(ra, rb)
        diff = hi != lo
        if not diff.any():
            break
        # Nối gốc lớn hơn vào gốc nhỏ hơn rồi nén đường đi.
        np.minimum.at(parent, hi[diff], lo[diff])
        parent = _find_roots(parent)
    return _find_roots(parent)


def face_components(mesh: Mesh) -> tuple[np.ndarray, np.ndarray]:
    """(nhãn thành phần cho từng mặt 0..K-1, số mặt của từng thành phần)."""
    vlabels = vertex_components(mesh.num_vertices, mesh.faces)
    flabels = vlabels[mesh.faces[:, 0]] if len(mesh.faces) else np.zeros(0, np.int64)
    uniq, inv, counts = np.unique(flabels, return_inverse=True, return_counts=True)
    return inv, counts


@dataclass
class CleanupStats:
    components: int
    kept_components: int
    faces_before: int
    faces_after: int

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def keep_main_components(mesh: Mesh, min_ratio: float = 0.10) -> tuple[Mesh, CleanupStats]:
    """Giữ thành phần lớn nhất và các thành phần có ≥ ``min_ratio`` số mặt của nó."""
    if mesh.num_faces == 0:
        return mesh, CleanupStats(0, 0, 0, 0)
    labels, counts = face_components(mesh)
    largest = counts.max()
    keep_comp = counts >= max(1, min_ratio * largest)
    keep_comp[np.argmax(counts)] = True
    keep = keep_comp[labels]
    out = select_faces(mesh, keep)
    return out, CleanupStats(len(counts), int(keep_comp.sum()), mesh.num_faces, out.num_faces)


# ===================================================================== hướng "lên"


def estimate_up_vector(centers: np.ndarray, ups: np.ndarray) -> tuple[np.ndarray, str]:
    """Ước lượng trục đứng từ vị trí và hướng "lên" của camera.

    Ảnh chụp hiện vật thường cầm máy thẳng → trung bình hướng lên của ảnh ≈ trục đứng.
    Khi các camera xếp thành vòng quanh hiện vật, pháp tuyến mặt phẳng chứa chúng chính
    xác hơn; dùng nó nếu vòng camera đủ "phẳng" và cùng phía với hướng lên trung bình.
    """
    ups = np.asarray(ups, dtype=np.float64)
    if not len(ups):
        return np.array([0.0, 1.0, 0.0]), "default"
    avg = ups.sum(axis=0)
    norm = np.linalg.norm(avg)
    avg = avg / norm if norm > 1e-9 else np.array([0.0, -1.0, 0.0])
    centers = np.asarray(centers, dtype=np.float64)
    if len(centers) >= 6:
        c = centers - centers.mean(axis=0)
        _, s, vt = np.linalg.svd(c, full_matrices=False)
        normal = vt[2]
        planar = s[2] < 0.5 * s[1] if s[1] > 0 else False
        if np.dot(normal, avg) < 0:
            normal = -normal
        if planar and np.dot(normal, avg) > np.cos(np.radians(45)):
            return normal / np.linalg.norm(normal), "camera-ring"
    return avg, "camera-up"


def rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Ma trận xoay đưa vector đơn vị a về b."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 0.0, 1.0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def _rot_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


@dataclass
class Normalization:
    matrix: np.ndarray  # 4×4, áp dụng cho tọa độ gốc của mô hình
    scale: float
    units: str  # "m" hoặc "không xác định"
    size: tuple[float, float, float]  # (rộng X, cao Y, sâu Z) sau chuẩn hóa
    up_method: str

    def to_dict(self) -> dict:
        return {
            "matrix": self.matrix.tolist(),
            "scale": self.scale,
            "units": self.units,
            "size": list(self.size),
            "up_method": self.up_method,
        }


def compute_normalization(
    vertices: np.ndarray,
    up: np.ndarray | None,
    real_size_m: float = 0.0,
    axis: str = "height",
    up_method: str = "",
) -> Normalization:
    """Xoay trục đứng → +Y, xoay quanh Y để cạnh ngang dài nhất theo X, đặt tâm đáy tại gốc, co giãn.

    Không có kích thước thật: cạnh dài nhất = 1 đơn vị (không xác định).
    """
    V = np.asarray(vertices, dtype=np.float64)
    R = rotation_between(up, [0.0, 1.0, 0.0]) if up is not None else np.eye(3)
    P = V @ R.T
    # Hướng ngang chính (PCA trên mặt phẳng XZ)
    xz = P[:, [0, 2]] - P[:, [0, 2]].mean(axis=0)
    if len(xz) >= 3:
        cov = xz.T @ xz
        w, vec = np.linalg.eigh(cov)
        main = vec[:, np.argmax(w)]
        theta = np.arctan2(main[1], main[0])
        Ry = _rot_y(theta)  # đưa hướng chính về +X
        R = Ry @ R
        P = V @ R.T
    lo = P.min(axis=0)
    hi = P.max(axis=0)
    ext = hi - lo
    center = np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])
    axis_index = {"width": 0, "height": 1, "depth": 2}
    if real_size_m > 0:
        ref = ext.max() if axis == "longest" else ext[axis_index.get(axis, 1)]
        scale = real_size_m / ref if ref > 0 else 1.0
        units = "m"
    else:
        scale = 1.0 / ext.max() if ext.max() > 0 else 1.0
        units = "không xác định"
    M = np.eye(4)
    M[:3, :3] = scale * R
    M[:3, 3] = -scale * center
    size = tuple(float(x) for x in ext * scale)
    return Normalization(M, float(scale), units, size, up_method)  # type: ignore[arg-type]


Y_UP_TO_Z_UP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


# ===================================================================== cắt theo mặt nạ


def mask_votes(
    vertices: np.ndarray,
    views: list[tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    """Đếm số ảnh thấy đỉnh nằm trong vùng hiện vật (fg) / vùng nền (bg).

    ``views``: danh sách (R, t, (fx, fy, cx, cy), mask bool H×W) của camera đã khử méo.
    """
    V = np.asarray(vertices, dtype=np.float64)
    fg = np.zeros(len(V), np.int32)
    bg = np.zeros(len(V), np.int32)
    for R, t, (fx, fy, cx, cy), mask in views:
        Xc = V @ R.T + t
        z = Xc[:, 2]
        front = z > 1e-9
        with np.errstate(divide="ignore", invalid="ignore"):
            # Quy ước COLMAP: tâm điểm ảnh (i, j) ở (j + 0.5, i + 0.5) → chỉ số = floor.
            u = np.floor(fx * Xc[:, 0] / z + cx)
            v = np.floor(fy * Xc[:, 1] / z + cy)
            u = np.where(front, u, -1).astype(np.int64)
            v = np.where(front, v, -1).astype(np.int64)
        h, w = mask.shape
        inside = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        idx = np.nonzero(inside)[0]
        hit = mask[v[idx], u[idx]]
        fg[idx[hit]] += 1
        bg[idx[~hit]] += 1
    return fg, bg


def carve_by_masks(mesh: Mesh, views: list, min_bg_ratio: float = 0.3, min_bg_views: int = 2) -> tuple[Mesh, int]:
    """Bỏ các mặt có đỉnh rơi vào vùng nền ở đủ nhiều ảnh (kiểu "visual hull")."""
    if not views or mesh.num_faces == 0:
        return mesh, 0
    fg, bg = mask_votes(mesh.vertices, views)
    total = fg + bg
    bad_vertex = (bg >= min_bg_views) & (bg >= min_bg_ratio * np.maximum(total, 1))
    bad_face = bad_vertex[mesh.faces].any(axis=1)
    if bad_face.all():
        return mesh, 0  # mặt nạ có vấn đề — không cắt gì
    return select_faces(mesh, ~bad_face), int(bad_face.sum())
