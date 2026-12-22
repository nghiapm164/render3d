"""Kiểm thử đầu-cuối với COLMAP/OpenMVS thật trên bộ ảnh mẫu Middlebury (testdata/).

Mặc định bỏ qua. Chạy (CPU):  $env:RENDER3D_REAL_TOOLS = "1"; python -m pytest tests/test_real_tools.py -s
Máy có GPU NVIDIA:            thêm $env:RENDER3D_COMPUTE = "auto" (hoặc "gpu")
Cần đã cài công cụ: python -m render3d tools install   (máy chỉ có CPU: thêm --variant cpu)
"""

import os
import time
from pathlib import Path

import numpy as np
import pytest

from render3d.core.images import list_images
from render3d.core.pipeline import Pipeline, PipelineListener
from render3d.core.presets import preset_options
from render3d.core.project import Project
from render3d.core.tools import ToolManager

ROOT = Path(__file__).resolve().parents[1]
pytestmark = [
    pytest.mark.real_tools,
    pytest.mark.skipif(os.environ.get("RENDER3D_REAL_TOOLS") != "1", reason="đặt RENDER3D_REAL_TOOLS=1 để chạy"),
]


class PrintListener(PipelineListener):
    def __init__(self) -> None:
        self.t0 = time.monotonic()

    def step_started(self, step_id, title):
        print(f"\n[{time.monotonic() - self.t0:7.1f}s] ▶ {title}", flush=True)

    def step_finished(self, step_id, status, seconds, message):
        print(f"[{time.monotonic() - self.t0:7.1f}s]   {status}: {message} ({seconds:.1f}s)", flush=True)

    def warning(self, text):
        print(f"   ⚠ {text}", flush=True)


@pytest.mark.parametrize("dataset", ["templeRing"])
def test_real_pipeline(dataset, settings, monkeypatch):
    import trimesh

    from render3d.core import gpu as gpu_mod

    images = list_images(ROOT / "testdata" / dataset / "images")
    assert len(images) >= 40
    compute = os.environ.get("RENDER3D_COMPUTE", "cpu")
    gpu = None
    if compute != "cpu":
        monkeypatch.delenv("RENDER3D_FORCE_NO_GPU", raising=False)  # conftest tắt dò GPU cho test thường
        gpu = gpu_mod.best_gpu()
    tools = ToolManager(ROOT / "tools").resolve(compute, gpu)
    print("\nCông cụ:", tools.describe(), *tools.notes, sep="\n  ")
    settings.cpu_threads = 0
    opts = preset_options(
        "fast",
        feature_max_image_size=1000,
        undistort_max_image_size=800,
        densify_max_resolution=800,
        densify_min_resolution=320,
        mesh_target_faces=80_000,
        texture_max_size=2048,
        exports=["glb", "obj", "ply", "stl"],
        real_size_cm=20,
    )
    p = Project.create(settings.projects_dir, f"Mẫu {dataset}", images, opts)
    assert Pipeline(p, tools, settings, PrintListener()).run()
    p = p.reload()
    sparse = p.stats["sparse"]
    print("\nSparse:", sparse, "\nModel:", p.stats["model"], "\nDense:", p.stats.get("dense_points"))
    assert sparse["registered_images"] >= 0.8 * len(images)
    assert sparse["mean_reprojection_error_px"] < 2.0
    assert p.stats["model"]["faces"] > 5_000
    scene = trimesh.load(p.primary_model())
    lo, hi = scene.bounds
    assert hi[1] - lo[1] == pytest.approx(0.20, rel=1e-3)  # chiều cao 20 cm như đã nhập
    assert abs(lo[1]) < 1e-4
    # có texture thật (không phải một màu)
    tex = next(iter(scene.geometry.values())).visual.material.baseColorTexture
    arr = np.asarray(tex.convert("RGB"), dtype=np.float32)
    assert arr.std() > 10
    print("Output:", p.output_dir)
