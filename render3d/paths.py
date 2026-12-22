"""Đường dẫn của ứng dụng: thư mục cài đặt, công cụ, cấu hình người dùng, thư mục làm việc."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def is_frozen() -> bool:
    """True khi chạy từ bản đóng gói PyInstaller."""
    return bool(getattr(sys, "frozen", False))


def app_root() -> Path:
    """Thư mục chứa ứng dụng (thư mục của .exe khi đóng gói, gốc repo khi phát triển)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def package_dir() -> Path:
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return Path(base) / "render3d"
    return Path(__file__).resolve().parent


def resources_dir() -> Path:
    return package_dir() / "resources"


def _writable(folder: Path) -> bool:
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".render3d_write_test"
        probe.write_text("x", encoding="ascii")
        probe.unlink()
        return True
    except OSError:
        return False


def default_tools_dir() -> Path:
    """tools\\ cạnh .exe (bản portable); nếu thư mục ứng dụng không ghi được (Program Files) → %APPDATA%."""
    local = app_root() / "tools"
    if local.is_dir() or _writable(app_root()):
        return local
    return user_config_dir() / "tools"


def user_config_dir() -> Path:
    base = os.environ.get("APPDATA")
    root = Path(base) if base else Path.home() / "AppData" / "Roaming"
    return root / "Render3D"


def models_dir() -> Path:
    """Nơi lưu mô hình AI tách nền (tải khi dùng lần đầu)."""
    local = app_root() / "models"
    if local.is_dir():
        return local
    return user_config_dir() / "models"


def is_ascii_path(path: os.PathLike | str) -> bool:
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _fixed_drives() -> list[Path]:
    """Các ổ đĩa cố định (bỏ qua ổ CD, USB, ổ mạng) trên Windows."""
    if os.name != "nt":
        return [Path.home()]
    import ctypes
    import string

    drives: list[Path] = []
    bitmask = ctypes.windll.kernel32.GetLogicalDrives()
    for i, letter in enumerate(string.ascii_uppercase):
        if not bitmask & (1 << i):
            continue
        root = f"{letter}:\\"
        if ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(root)) == 3:  # DRIVE_FIXED
            drives.append(Path(root))
    return drives


def default_workspace_dir() -> Path:
    """Chọn ổ cố định còn trống nhiều nhất, ưu tiên ổ dữ liệu khác C: khi đủ lớn."""
    best: tuple[int, Path] | None = None
    for drive in _fixed_drives():
        try:
            free = shutil.disk_usage(drive).free
        except OSError:
            continue
        # Ưu tiên nhẹ cho ổ không phải ổ hệ thống.
        score = free * (2 if drive.drive.upper() not in ("C:", "") else 1)
        if best is None or score > best[0]:
            best = (score, drive)
    root = best[1] if best else Path("C:\\")
    return root / "Render3D_Data"


def free_space_bytes(path: os.PathLike | str) -> int:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return 0
