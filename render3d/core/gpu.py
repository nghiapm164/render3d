"""Phát hiện GPU NVIDIA qua nvidia-smi."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

# COLMAP 4.2.1 bản CUDA: CUDA 13.2, kiến trúc 75..120 (Turing → Blackwell), driver ≥ 580.
COLMAP_CUDA_MIN_COMPUTE = 7.5
COLMAP_CUDA_MIN_DRIVER = 580


@dataclass
class GpuInfo:
    name: str
    memory_mb: int
    driver: str
    compute_cap: str

    @property
    def compute(self) -> float:
        try:
            return float(self.compute_cap)
        except ValueError:
            return 0.0

    @property
    def driver_major(self) -> int:
        try:
            return int(self.driver.split(".")[0])
        except (ValueError, IndexError):
            return 0

    def colmap_cuda_ok(self) -> bool:
        return self.compute >= COLMAP_CUDA_MIN_COMPUTE and self.driver_major >= COLMAP_CUDA_MIN_DRIVER

    def colmap_cuda_problem(self) -> str:
        if self.compute and self.compute < COLMAP_CUDA_MIN_COMPUTE:
            return f"GPU {self.name} (compute {self.compute_cap}) cũ hơn Turing, bản CUDA của COLMAP không hỗ trợ."
        if self.driver_major and self.driver_major < COLMAP_CUDA_MIN_DRIVER:
            return f"Driver NVIDIA {self.driver} quá cũ; cần ≥ {COLMAP_CUDA_MIN_DRIVER} cho CUDA 13."
        return ""

    def label(self) -> str:
        gb = self.memory_mb / 1024
        return f"{self.name} ({gb:.0f} GB, driver {self.driver})"


def _find_nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe:
        return exe
    candidates = [
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def parse_nvidia_smi(output: str) -> list[GpuInfo]:
    gpus: list[GpuInfo] = []
    for line in output.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4 or not parts[0]:
            continue
        try:
            mem = int(float(parts[1]))
        except ValueError:
            mem = 0
        gpus.append(GpuInfo(name=parts[0], memory_mb=mem, driver=parts[2], compute_cap=parts[3]))
    return gpus


_cache: list[GpuInfo] | None = None


def detect_nvidia_gpus(refresh: bool = False) -> list[GpuInfo]:
    """Danh sách GPU NVIDIA (rỗng nếu không có driver/nvidia-smi)."""
    global _cache
    if _cache is not None and not refresh:
        return _cache
    if os.environ.get("RENDER3D_FORCE_NO_GPU"):
        _cache = []
        return _cache
    exe = _find_nvidia_smi()
    if not exe:
        _cache = []
        return _cache
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=flags,
        )
        _cache = parse_nvidia_smi(out.stdout) if out.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        _cache = []
    return _cache


def best_gpu(gpus: list[GpuInfo] | None = None) -> GpuInfo | None:
    gpus = detect_nvidia_gpus() if gpus is None else gpus
    if not gpus:
        return None
    return max(gpus, key=lambda g: (g.colmap_cuda_ok(), g.memory_mb))
