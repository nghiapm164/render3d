"""Suy ra tiến độ (0..1) từ log của COLMAP 4.2 và OpenMVS 2.4.

COLMAP ghi tiến độ ra stderr (đọc qua đường ống). OpenMVS chỉ ghi thanh tiến độ ra console riêng;
Render3D đọc file log của nó, nơi chỉ có các mốc hoàn tất → tiến độ OpenMVS tính theo mốc.
"""

from __future__ import annotations

import math
import re

_PROCESSED = re.compile(r"Processed file \[(\d+)/(\d+)\]")
# exhaustive: "Processing block [i/n, j/n]"; danh sách cặp ảnh: "Processing block [i/n]"
_MATCH_BLOCK = re.compile(r"Processing block \[(\d+)/(\d+)(?:,\s*(\d+)/(\d+))?\]")
_MATCH_IMAGE = re.compile(r"Processing image \[(\d+)/(\d+)\]")  # sequential
_ELAPSED = re.compile(r"\bin \d+(?:\.\d+)?s\s*$")
_REGISTER = re.compile(r"Registering image #(\d+) \((?:num_reg_frames=)?(\d+)\)")
_UNDISTORT = re.compile(r"Undistorting image \[(\d+)/(\d+)\]")
_REFINE_ITER = re.compile(r"(\d+)\. f: ")

# global_mapper chỉ in tiêu đề từng pha.
_GLOBAL_PHASES = [
    ("Running rotation averaging", 0.05),
    ("Running track establishment", 0.25),
    ("Running global positioning", 0.35),
    ("Running iterative bundle adjustment", 0.60),
    ("Running iterative retriangulation", 0.80),
]

# Mốc trong file log OpenMVS (mức chi tiết mặc định 2): (chuỗi, tiến độ). Chuỗi cụ thể đứng trước.
_OPENMVS_MILESTONES = {
    "densify": [
        ("fused and filtered", 0.98),
    ],
    "mesh": [
        ("Delaunay tetrahedralization completed", 0.40),
        ("Delaunay tetrahedras weighting completed", 0.70),
        ("graph-cut completed", 0.85),
        ("Cleaned mesh", 0.95),
        ("Mesh reconstruction completed", 0.98),
    ],
    "refine": [
        ("Mesh refinement completed", 0.98),
    ],
    "texture": [
        ("Assigning the best view to each face completed", 0.60),
        ("Generating texture atlas and image completed", 0.95),
        ("Mesh texturing completed", 0.98),
    ],
}


def refine_iterations(scales: int, gradient_step: float = 45.05) -> int:
    """Tổng số vòng lặp RefineMesh (SceneRefine.cpp: iters = max(floor(bước)/(thang+1), 8))."""
    base = int(math.floor(gradient_step)) if gradient_step > 1 else 75
    return sum(max(base // (s + 1), 8) for s in range(max(1, int(scales))))


class ProgressTracker:
    """Theo dõi tiến độ trong một lần gọi công cụ.

    ``num_images``: số ảnh (COLMAP) hoặc số ảnh đã định vị (DensifyPointCloud).
    ``total``: tổng số bước nếu biết trước (RefineMesh: tổng số vòng lặp).
    """

    def __init__(self, kind: str, num_images: int = 0, block_size: int = 50, total: int = 0) -> None:
        self.kind = kind
        self.num_images = max(0, num_images)
        self.total = max(0, total)
        self.fraction = 0.0
        self.failures: list[str] = []  # dòng báo lỗi đáng chú ý (ví dụ GPU) mà công cụ vẫn thoát mã 0
        self._blocks_done = 0
        self._structured = False
        self._count = 0
        self._last_iter = 0
        nb = math.ceil(self.num_images / block_size) if self.num_images else 1
        self._expected_blocks = max(1, nb * nb)

    def _set(self, value: float) -> float | None:
        value = min(0.99, max(0.0, value))
        if value > self.fraction + 1e-4:
            self.fraction = value
            return value
        return None

    def feed(self, line: str) -> float | None:
        k = self.kind
        if k == "features":
            m = _PROCESSED.search(line)
            if m:
                return self._set(int(m.group(1)) / max(1, int(m.group(2))))
        elif k == "matching":
            if "Failed to create feature matcher" in line or "Feature matching failed" in line \
                    or "Not enough GPU memory" in line:
                self.failures.append(line)
            m = _MATCH_BLOCK.search(line)
            if m:
                self._structured = True
                i, n = int(m.group(1)), int(m.group(2))
                if m.group(3) is not None:  # khối được in lúc bắt đầu xử lý
                    j, n2 = int(m.group(3)), int(m.group(4))
                    return self._set(((i - 1) * n2 + (j - 1)) / max(1, n * n2))
                return self._set((i - 1) / max(1, n))
            m = _MATCH_IMAGE.search(line)
            if m:
                self._structured = True
                return self._set((int(m.group(1)) - 1) / max(1, int(m.group(2))))
            if not self._structured and _ELAPSED.search(line):
                self._blocks_done += 1
                return self._set(self._blocks_done / self._expected_blocks)
        elif k == "sparse":
            m = _REGISTER.search(line)
            if m and self.num_images:
                return self._set(int(m.group(2)) / self.num_images)
            for key, frac in _GLOBAL_PHASES:
                if key in line:
                    return self._set(frac)
        elif k == "undistort":
            m = _UNDISTORT.search(line)
            if m:
                return self._set(int(m.group(1)) / max(1, int(m.group(2))))
        elif k in _OPENMVS_MILESTONES:
            for key, frac in _OPENMVS_MILESTONES[k]:
                if key in line:
                    return self._set(frac)
            if k == "densify" and "Depth-map for image" in line:
                # 1 lượt quang trắc + 2 lượt nhất quán hình học (mặc định) cho mỗi ảnh
                self._count += 1
                return self._set(min(0.9, 0.9 * self._count / max(1, 3 * self.num_images)))
            if k == "refine":
                m = _REFINE_ITER.search(line)
                if m:
                    self._count += 1
                    total = self.total or refine_iterations(2)
                    return self._set(min(0.95, 0.95 * self._count / total))
        return None
