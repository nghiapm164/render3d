"""Chế độ chất lượng và toàn bộ tùy chọn của một lần dựng."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

PRESET_LABELS = {
    "fast": "Nhanh (xem thử)",
    "balanced": "Cân bằng",
    "high": "Chất lượng cao",
}

EXPORT_FORMATS = {
    "glb": "GLB (1 file, xem trên web/Windows)",
    "obj": "OBJ + MTL + texture",
    "ply": "PLY (màu theo đỉnh)",
    "stl": "STL (in 3D, không màu)",
}

SIZE_AXES = {
    "height": "Chiều cao",
    "width": "Chiều rộng",
    "depth": "Chiều sâu",
    "longest": "Cạnh dài nhất",
}


@dataclass
class PipelineOptions:
    preset: str = "balanced"

    # Bước 0 — chuẩn bị ảnh (0 = giữ nguyên kích thước gốc)
    prepare_max_image_size: int = 3200

    # Bước 1 — tách nền
    use_masks: bool = False
    mask_model: str = "isnet-general-use"

    # Bước 2–4 — COLMAP
    camera_model: str = "SIMPLE_RADIAL"
    feature_max_image_size: int = 2400
    sift_max_num_features: int = 8192
    matcher: str = "auto"  # auto | exhaustive | sequential
    guided_matching: bool = False
    mapper: str = "incremental"  # incremental | global

    # Bước 5 — khử méo
    undistort_max_image_size: int = 2400

    # Bước 7 — đám mây điểm dày
    densify_resolution_level: int = 1
    densify_max_resolution: int = 2560
    densify_min_resolution: int = 640
    densify_number_views: int = 0  # 0 = mặc định OpenMVS

    # Bước 8 — dựng lưới
    mesh_target_faces: int = 500_000
    mesh_remove_spurious: float = 20.0
    mesh_close_holes: int = 30
    mesh_smooth: int = 2

    # Bước 9 — tinh chỉnh lưới
    refine: bool = False
    refine_resolution_level: int = 1
    refine_scales: int = 2

    # Bước 10 — làm sạch
    keep_largest_component: bool = True
    min_component_ratio: float = 0.10

    # Bước 11 — texture
    texture_resolution_level: int = 0
    texture_max_size: int = 8192

    # Bước 12 — chuẩn hóa & xuất
    auto_orient: bool = True
    real_size_cm: float = 0.0  # 0 = không biết kích thước thật
    real_size_axis: str = "height"
    exports: list[str] = field(default_factory=lambda: ["glb", "obj"])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "PipelineOptions":
        opts = cls()
        if not data:
            return opts
        valid = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key in valid:
                setattr(opts, key, value)
        opts.validate()
        return opts

    def validate(self) -> None:
        if self.preset not in PRESET_LABELS:
            self.preset = "balanced"
        self.exports = [e for e in self.exports if e in EXPORT_FORMATS] or ["glb"]
        if self.real_size_axis not in SIZE_AXES:
            self.real_size_axis = "height"
        if self.matcher not in ("auto", "exhaustive", "sequential"):
            self.matcher = "auto"
        if self.mapper not in ("incremental", "global"):
            self.mapper = "incremental"
        self.real_size_cm = max(0.0, float(self.real_size_cm or 0.0))


_PRESET_VALUES: dict[str, dict[str, Any]] = {
    "fast": dict(
        prepare_max_image_size=2000,
        feature_max_image_size=1600,
        sift_max_num_features=8192,
        undistort_max_image_size=1600,
        densify_resolution_level=1,
        densify_max_resolution=1600,
        densify_number_views=4,
        mesh_target_faces=150_000,
        refine=False,
        texture_resolution_level=0,
        texture_max_size=4096,
        guided_matching=False,
    ),
    "balanced": dict(
        prepare_max_image_size=3200,
        feature_max_image_size=2400,
        sift_max_num_features=8192,
        undistort_max_image_size=2400,
        densify_resolution_level=1,
        densify_max_resolution=2560,
        densify_number_views=0,
        mesh_target_faces=500_000,
        refine=False,
        texture_resolution_level=0,
        texture_max_size=8192,
        guided_matching=False,
    ),
    "high": dict(
        prepare_max_image_size=0,
        feature_max_image_size=3200,
        sift_max_num_features=16384,
        undistort_max_image_size=3200,
        densify_resolution_level=0,
        densify_max_resolution=3200,
        densify_number_views=8,
        mesh_target_faces=1_500_000,
        refine=True,
        refine_resolution_level=1,
        texture_resolution_level=0,
        texture_max_size=8192,
        guided_matching=True,
    ),
}


def preset_options(preset: str, **overrides: Any) -> PipelineOptions:
    """Tạo tùy chọn theo chế độ, có thể ghi đè từng thông số."""
    opts = PipelineOptions(preset=preset if preset in _PRESET_VALUES else "balanced")
    for key, value in _PRESET_VALUES[opts.preset].items():
        setattr(opts, key, value)
    valid = {f.name for f in fields(PipelineOptions)}
    for key, value in overrides.items():
        if key in valid:
            setattr(opts, key, value)
    opts.validate()
    return opts


def apply_preset(opts: PipelineOptions, preset: str) -> PipelineOptions:
    """Đổi chế độ nhưng giữ các lựa chọn của người dùng không thuộc chế độ (tách nền, kích thước, xuất)."""
    keep = {
        "use_masks": opts.use_masks,
        "mask_model": opts.mask_model,
        "real_size_cm": opts.real_size_cm,
        "real_size_axis": opts.real_size_axis,
        "exports": list(opts.exports),
        "auto_orient": opts.auto_orient,
        "keep_largest_component": opts.keep_largest_component,
        "camera_model": opts.camera_model,
        "matcher": opts.matcher,
        "mapper": opts.mapper,
    }
    return preset_options(preset, **keep)
