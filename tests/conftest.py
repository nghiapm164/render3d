from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from render3d.core.settings import AppSettings  # noqa: E402
from render3d.core.tools import OPENMVS_APPS, ToolSet  # noqa: E402

FAKE_TOOL = ROOT / "tests" / "fake_tools" / "fake_tool.py"


@pytest.fixture(autouse=True)
def _isolate_env(tmp_path, monkeypatch):
    """Không đụng vào cài đặt thật của người dùng; tắt dò GPU."""
    monkeypatch.setenv("RENDER3D_SETTINGS", str(tmp_path / "settings.json"))
    monkeypatch.setenv("RENDER3D_FORCE_NO_GPU", "1")
    for var in ("FAKE_CUDA_FAIL", "FAKE_COLMAP_GPU_FAIL", "FAKE_COLMAP_GPU_MATCH_FAIL", "FAKE_PRIOR_FOCAL",
                "FAKE_SLOW", "FAKE_FAIL_STEP", "FAKE_ARGS_LOG"):
        monkeypatch.delenv(var, raising=False)


def make_photo(path: Path, size=(400, 300), seed=0, make="TestCam", model="X1", focal=35.0, orientation=None,
               blur=False) -> Path:
    rng = np.random.default_rng(seed)
    w, h = size
    base = rng.integers(0, 255, size=(h // 10 + 1, w // 10 + 1, 3), dtype=np.uint8)
    img = Image.fromarray(base).resize((w, h), Image.Resampling.NEAREST)
    detail = rng.integers(0, 60, size=(h, w, 3), dtype=np.int16)
    arr = np.clip(np.asarray(img, dtype=np.int16) + detail - 30, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    if blur:
        from PIL import ImageFilter

        img = img.filter(ImageFilter.GaussianBlur(6))
    exif = Image.Exif()
    if make:
        exif[0x010F] = make
        exif[0x0110] = model
    if orientation:
        exif[0x0112] = orientation
    if focal:
        exif.get_ifd(0x8769)[0x920A] = focal
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, "JPEG", quality=92, exif=exif.tobytes())
    return path


@pytest.fixture
def photo_dir(tmp_path) -> Path:
    d = tmp_path / "anh goc"
    for i in range(10):
        make_photo(d / f"IMG_{i + 1}.jpg", seed=i)
    return d


@pytest.fixture
def settings(tmp_path) -> AppSettings:
    s = AppSettings.load(tmp_path / "settings.json")
    s.workspace_dir = str(tmp_path / "ws")
    s.cpu_threads = 2
    s.save()
    return s


def fake_toolset(openmvs_cuda: bool = False, colmap_gpu: bool = False, separate_cpu: bool = True) -> ToolSet:
    py = sys.executable
    colmap = [py, str(FAKE_TOOL), "colmap"]
    mvs = {app: [py, str(FAKE_TOOL), app] for app in OPENMVS_APPS}
    return ToolSet(
        colmap=colmap,
        openmvs=mvs,
        colmap_build="cuda" if colmap_gpu else "cpu",
        colmap_use_gpu=colmap_gpu,
        openmvs_build="cuda" if openmvs_cuda else "cpu",
        openmvs_use_cuda=openmvs_cuda,
        openmvs_cpu=({app: list(v) for app, v in mvs.items()} if openmvs_cuda and separate_cpu else None),
    )


@pytest.fixture
def args_log(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "fake_args.jsonl"
    monkeypatch.setenv("FAKE_ARGS_LOG", str(path))
    return path


def read_args_log(path: Path) -> list[list[str]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tool_names(calls: list[list[str]]) -> list[str]:
    return [c[1] if c[0] == "colmap" else c[0] for c in calls]


class RecordingListener:
    def __init__(self):
        self.events: list[tuple] = []
        self.warnings: list[str] = []
        self.logs: list[str] = []
        self.on_start = None

    def step_started(self, step_id, title):
        self.events.append(("start", step_id))
        if self.on_start:
            self.on_start(step_id)

    def step_progress(self, step_id, fraction, message):
        self.events.append(("progress", step_id, fraction))

    def step_finished(self, step_id, status, seconds, message):
        self.events.append(("finish", step_id, status))

    def log(self, text):
        self.logs.append(text)

    def warning(self, text):
        self.warnings.append(text)


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
