"""Cài đặt ứng dụng, lưu ở %APPDATA%\\Render3D\\settings.json."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .. import paths


@dataclass
class AppSettings:
    workspace_dir: str = ""
    tools_dir: str = ""  # rỗng = thư mục tools cạnh ứng dụng
    compute: str = "auto"  # auto | gpu | cpu
    cpu_threads: int = 0  # 0 = dùng hết
    keep_intermediate: bool = False  # False = xóa bản đồ độ sâu sau khi xong
    default_preset: str = "balanced"
    default_exports: list[str] = field(default_factory=lambda: ["glb", "obj"])
    mask_model: str = "isnet-general-use"
    opengl: str = "auto"  # auto | hardware | software
    openmvs_cuda_failed: bool = False  # đã từng lỗi CUDA OpenMVS → dùng CPU
    last_import_dir: str = ""
    window_geometry: str = ""

    _path: Path | None = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------------ IO
    @classmethod
    def default_path(cls) -> Path:
        override = os.environ.get("RENDER3D_SETTINGS")
        if override:
            return Path(override)
        return paths.user_config_dir() / "settings.json"

    @classmethod
    def load(cls, path: Path | None = None) -> "AppSettings":
        path = Path(path) if path else cls.default_path()
        settings = cls()
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            valid = {f.name for f in fields(cls) if not f.name.startswith("_")}
            for key, value in data.items():
                if key in valid:
                    setattr(settings, key, value)
        settings._path = path
        if not settings.workspace_dir:
            settings.workspace_dir = str(paths.default_workspace_dir())
        return settings

    def save(self) -> None:
        path = self._path or self.default_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: v for k, v in asdict(self).items() if not k.startswith("_")}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)

    # -------------------------------------------------------------- helpers
    @property
    def workspace(self) -> Path:
        return Path(self.workspace_dir) if self.workspace_dir else paths.default_workspace_dir()

    @property
    def projects_dir(self) -> Path:
        return self.workspace / "projects"

    @property
    def tools_path(self) -> Path:
        return Path(self.tools_dir) if self.tools_dir else paths.default_tools_dir()

    def threads(self) -> int:
        n = int(self.cpu_threads or 0)
        return n if n > 0 else (os.cpu_count() or 4)

    def validate_workspace(self) -> str | None:
        """Trả về thông báo lỗi (tiếng Việt) nếu thư mục làm việc không dùng được."""
        ws = self.workspace
        if not paths.is_ascii_path(ws):
            return (
                "Thư mục làm việc phải là đường dẫn không dấu (ví dụ D:\\Render3D_Data) "
                "vì COLMAP/OpenMVS không xử lý được đường dẫn tiếng Việt."
            )
        if " " in str(ws):
            return "Thư mục làm việc không được chứa dấu cách (ví dụ D:\\Render3D_Data)."
        try:
            ws.mkdir(parents=True, exist_ok=True)
            probe = ws / ".write_test"
            probe.write_text("ok", encoding="ascii")
            probe.unlink()
        except OSError as exc:
            return f"Không ghi được vào thư mục làm việc {ws}: {exc}"
        return None

    def to_public_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if not k.startswith("_")}
