"""Dự án = một hiện vật: thư mục ASCII trong thư mục làm việc + project.json."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from .images import PreparedImage
from .presets import PipelineOptions

PROJECT_FILE = "project.json"
STEP_IDS = [
    "prepare", "masks", "features", "matching", "sparse", "undistort", "convert",
    "densify", "mesh", "refine", "cleanup", "texture", "export",
]
STATUS_LABELS = {
    "new": "Mới",
    "queued": "Chờ xử lý",
    "running": "Đang dựng",
    "done": "Hoàn tất",
    "failed": "Lỗi",
    "cancelled": "Đã dừng",
}

_save_lock = threading.Lock()


def slugify(name: str, max_len: int = 40) -> str:
    """'Trống đồng Ngọc Lũ' → 'trong-dong-ngoc-lu' (chỉ ASCII, dùng làm tên thư mục)."""
    text = name.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return (text[:max_len].rstrip("-")) or "hien-vat"


def safe_filename(name: str, max_len: int = 80) -> str:
    """Tên file hợp lệ trên Windows (giữ tiếng Việt)."""
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip().rstrip(".")
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
    if text.upper() in reserved:
        text = "_" + text
    return text[:max_len] or "hien_vat"


@dataclass
class StepState:
    status: str = "pending"  # pending | running | done | skipped | failed | cancelled
    seconds: float = 0.0
    message: str = ""
    fingerprint: str = ""
    finished_at: str = ""
    info: dict = field(default_factory=dict)


@dataclass
class Project:
    root: Path
    name: str
    slug: str
    created_at: str
    sources: list[str] = field(default_factory=list)
    options: PipelineOptions = field(default_factory=PipelineOptions)
    steps: dict[str, StepState] = field(default_factory=lambda: {s: StepState() for s in STEP_IDS})
    images: list[PreparedImage] = field(default_factory=list)
    status: str = "new"
    message: str = ""
    warnings: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    outputs: dict[str, list[str]] = field(default_factory=dict)
    notes: str = ""
    version: int = 1

    # ------------------------------------------------------------ paths
    @property
    def project_file(self) -> Path:
        return self.root / PROJECT_FILE

    @property
    def images_dir(self) -> Path:
        return self.root / "images"

    @property
    def masks_dir(self) -> Path:
        return self.root / "masks"

    @property
    def sfm_dir(self) -> Path:
        return self.root / "sfm"

    @property
    def database_path(self) -> Path:
        return self.sfm_dir / "database.db"

    @property
    def sparse_root(self) -> Path:
        return self.sfm_dir / "sparse"

    @property
    def dense_dir(self) -> Path:
        return self.root / "dense"

    @property
    def mvs_dir(self) -> Path:
        return self.root / "mvs"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    @property
    def id(self) -> str:
        return self.root.name

    @property
    def output_basename(self) -> str:
        return safe_filename(self.name)

    # ------------------------------------------------------------ create / load / save
    @classmethod
    def create(
        cls,
        projects_dir: Path,
        name: str,
        sources: Iterable[Path],
        options: PipelineOptions | None = None,
    ) -> "Project":
        projects_dir = Path(projects_dir)
        projects_dir.mkdir(parents=True, exist_ok=True)
        base = slugify(name)
        root = projects_dir / base
        n = 2
        while root.exists():
            root = projects_dir / f"{base}-{n:02d}"
            n += 1
        root.mkdir(parents=True)
        proj = cls(
            root=root,
            name=name.strip() or base,
            slug=root.name,
            created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            sources=[str(Path(s).resolve()) for s in sources],
            options=options or PipelineOptions(),
        )
        proj.save()
        return proj

    @classmethod
    def load(cls, root: Path) -> "Project":
        root = Path(root)
        data = json.loads((root / PROJECT_FILE).read_text(encoding="utf-8"))
        steps = {s: StepState() for s in STEP_IDS}
        for key, val in (data.get("steps") or {}).items():
            if key in steps and isinstance(val, dict):
                st = StepState()
                for k, v in val.items():
                    if hasattr(st, k):
                        setattr(st, k, v)
                steps[key] = st
        return cls(
            root=root,
            name=data.get("name", root.name),
            slug=data.get("slug", root.name),
            created_at=data.get("created_at", ""),
            sources=list(data.get("sources", [])),
            options=PipelineOptions.from_dict(data.get("options")),
            steps=steps,
            images=[PreparedImage.from_dict(d) for d in data.get("images", [])],
            status=data.get("status", "new"),
            message=data.get("message", ""),
            warnings=list(data.get("warnings", [])),
            stats=dict(data.get("stats", {})),
            outputs=dict(data.get("outputs", {})),
            notes=data.get("notes", ""),
            version=int(data.get("version", 1)),
        )

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "name": self.name,
            "slug": self.slug,
            "created_at": self.created_at,
            "sources": self.sources,
            "options": self.options.to_dict(),
            "steps": {k: asdict(v) for k, v in self.steps.items()},
            "images": [im.to_dict() for im in self.images],
            "status": self.status,
            "message": self.message,
            "warnings": self.warnings,
            "stats": self.stats,
            "outputs": self.outputs,
            "notes": self.notes,
        }

    def save(self) -> None:
        with _save_lock:
            tmp = self.project_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
            for attempt in range(5):
                try:
                    os.replace(tmp, self.project_file)
                    break
                except PermissionError:  # file đang được đọc (antivirus, giao diện)
                    time.sleep(0.1 * (attempt + 1))

    def reload(self) -> "Project":
        return Project.load(self.root)

    # ------------------------------------------------------------ state helpers
    def reset_from(self, step_id: str) -> None:
        """Đánh dấu bước này và mọi bước sau cần chạy lại."""
        idx = STEP_IDS.index(step_id)
        for sid in STEP_IDS[idx:]:
            st = self.steps[sid]
            if st.status in ("done", "skipped", "failed", "running", "cancelled"):
                self.steps[sid] = StepState()

    def first_pending_step(self) -> str | None:
        for sid in STEP_IDS:
            if self.steps[sid].status not in ("done", "skipped"):
                return sid
        return None

    def is_complete(self) -> bool:
        return all(self.steps[s].status in ("done", "skipped") for s in STEP_IDS)

    def output_files(self) -> list[Path]:
        files: list[Path] = []
        for rels in self.outputs.values():
            for rel in rels:
                p = self.root / rel
                if p.is_file():
                    files.append(p)
        return files

    def primary_model(self) -> Path | None:
        for fmt in ("glb", "obj", "ply", "stl"):
            for rel in self.outputs.get(fmt, []):
                p = self.root / rel
                if p.is_file() and p.suffix.lower() == f".{fmt}":
                    return p
        return None

    def disk_usage_bytes(self) -> int:
        total = 0
        for dirpath, _, filenames in os.walk(self.root):
            for f in filenames:
                try:
                    total += os.path.getsize(os.path.join(dirpath, f))
                except OSError:
                    pass
        return total


def list_projects(projects_dir: Path) -> list[Project]:
    projects: list[Project] = []
    root = Path(projects_dir)
    if not root.is_dir():
        return projects
    for d in sorted(root.iterdir()):
        if d.is_dir() and (d / PROJECT_FILE).is_file():
            try:
                projects.append(Project.load(d))
            except Exception:
                continue
    projects.sort(key=lambda p: p.created_at, reverse=True)
    return projects


def estimate_disk_bytes(num_images: int, megapixels: float, options: PipelineOptions) -> int:
    """Ước tính dung lượng cần (byte) cho một dự án — thô, dùng để cảnh báo."""
    prep_side = options.prepare_max_image_size or 6000
    prep_mp = min(megapixels, (prep_side ** 2) * 0.75 / 1e6)
    per_img_prepare = prep_mp * 0.35e6  # JPEG q95 ≈ 0.35 MB/MP
    undist_mp = min(prep_mp, (options.undistort_max_image_size ** 2) * 0.75 / 1e6)
    per_img_dense = undist_mp * 0.35e6 + (undist_mp / (4 ** options.densify_resolution_level)) * 1e6 * 12
    mesh = options.mesh_target_faces * 60
    texture = (options.texture_max_size ** 2) * 1.5
    total = num_images * (per_img_prepare + per_img_dense) + mesh * 4 + texture * 3 + 200e6
    return int(total)
