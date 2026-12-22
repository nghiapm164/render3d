"""Microsoft Visual C++ Runtime cho COLMAP / OpenMVS.

COLMAP và OpenMVS (bản Windows chính thức) được biên dịch bằng MSVC và cần bộ
"Visual C++ Redistributable (x64)". Máy chủ Windows mới cài thường *chưa có* bộ này,
khi đó COLMAP/OpenMVS không khởi động được (mã thoát 0xC0000135).

Chiến lược:

1. Có sẵn trong hệ thống và đủ mới → dùng luôn (xóa bản sao đi kèm nếu trước đó đã chép).
2. Hệ thống thiếu hoặc cũ hơn bản Render3D mang theo → chép DLL đi kèm vào cạnh exe
   (triển khai "app-local" được Microsoft hỗ trợ; DLL cạnh exe được nạp trước System32).
3. Luôn có thể cài bản Redistributable mới nhất của Microsoft: :func:`install_redist`.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REDIST_URL = "https://aka.ms/vc14/vc_redist.x64.exe"  # liên kết cố định của Microsoft, luôn trỏ tới bản mới nhất
REDIST_FILE = "vc_redist.x64.exe"
# concrt140: opencv_core4.dll của OpenMVS nạp tĩnh → bắt buộc như các DLL còn lại.
REQUIRED = ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "vcruntime140.dll", "vcruntime140_1.dll",
            "vcomp140.dll", "concrt140.dll")
OPTIONAL = ("msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll")
# Phiên bản của bộ runtime tính theo hai DLL quyết định ABI (vcomp140 của vài gói Python rất cũ).
ABI_DLLS = ("msvcp140.dll", "vcruntime140.dll")
MIN_BUNDLE = (14, 40, 0, 0)  # công cụ dựng bằng MSVC 14.4x+ cần msvcp140 ≥ 14.40 (đổi ABI std::mutex)
ALL_DLLS = REQUIRED + OPTIONAL
MARKER = ".render3d_vcrt"  # danh sách DLL do Render3D chép vào (để gỡ khi hệ thống đã đủ mới)

Version = tuple  # (major, minor, build, revision)

# Mã thoát NTSTATUS hay gặp khi chương trình không khởi động được / bị dừng đột ngột.
_EXIT_HINTS = {
    0xC0000135: "Thiếu thư viện DLL (thường là Microsoft Visual C++ Redistributable x64).",
    0xC0000139: "Thư viện DLL không khớp phiên bản (thường do Visual C++ Redistributable quá cũ).",
    0xC000007B: "Thư viện DLL sai kiến trúc hoặc hỏng (lẫn bản 32-bit).",
    0xC0000142: "Thư viện DLL khởi tạo thất bại.",
    0xC0000005: "Chương trình bị lỗi truy cập bộ nhớ (có thể do thiếu RAM/VRAM, driver GPU, "
                "hoặc Visual C++ Redistributable quá cũ).",
    0xC0000409: "Chương trình tự dừng do lỗi nội bộ.",
    0xC0000017: "Hết bộ nhớ (RAM).",
    0xC000012D: "Hết bộ nhớ ảo — tăng pagefile hoặc giảm độ phân giải xử lý.",
    0xC00000FD: "Tràn ngăn xếp.",
    0xC000013A: "Chương trình bị dừng (Ctrl+C / đóng cửa sổ).",
}
_DLL_CODES = {0xC0000135, 0xC0000139, 0xC000007B, 0xC0000142}


# ------------------------------------------------------------------ đọc phiên bản
class _FixedFileInfo(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in (
        "dwSignature", "dwStrucVersion", "dwFileVersionMS", "dwFileVersionLS", "dwProductVersionMS",
        "dwProductVersionLS", "dwFileFlagsMask", "dwFileFlags", "dwFileOS", "dwFileType", "dwFileSubtype",
        "dwFileDateMS", "dwFileDateLS")]


def file_version(path: Path) -> Version | None:
    """Phiên bản tệp (FileVersion) của DLL/EXE, ví dụ (14, 50, 35719, 0)."""
    if os.name != "nt":
        return None
    try:
        ver = ctypes.WinDLL("version")
        size = ver.GetFileVersionInfoSizeW(str(path), None)
        if not size:
            return None
        buf = ctypes.create_string_buffer(size)
        if not ver.GetFileVersionInfoW(str(path), 0, size, buf):
            return None
        ptr, length = ctypes.c_void_p(), ctypes.c_uint()
        if not ver.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(length)) or not ptr.value:
            return None
        info = ctypes.cast(ptr, ctypes.POINTER(_FixedFileInfo)).contents
        ms, ls = info.dwFileVersionMS, info.dwFileVersionLS
        return (ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF)
    except (OSError, AttributeError, ValueError):
        return None


def linker_version(exe: Path) -> tuple[int, int] | None:
    """Phiên bản trình liên kết MSVC ghi trong PE header (≈ phiên bản bộ công cụ, ví dụ (14, 51))."""
    try:
        with open(exe, "rb") as fh:
            head = fh.read(4096)
        pe = struct.unpack_from("<I", head, 0x3C)[0]
        if head[pe:pe + 4] != b"PE\0\0":
            return None
        opt = pe + 24
        return head[opt + 2], head[opt + 3]
    except (OSError, struct.error, IndexError):
        return None


def fmt_version(v) -> str:
    return ".".join(str(x) for x in v) if v else "—"


# ------------------------------------------------------------------ nguồn DLL
def system_dir() -> Path:
    return Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"


def system_runtime_version() -> Version | None:
    """Phiên bản VC++ runtime trong System32 (theo msvcp140/vcruntime140); None nếu thiếu DLL bắt buộc."""
    if os.environ.get("RENDER3D_FORCE_NO_VCRT"):  # kiểm thử
        return None
    sysdir = system_dir()
    if not all((sysdir / name).is_file() for name in REQUIRED):
        return None
    return min(file_version(sysdir / name) or (0, 0, 0, 0) for name in ABI_DLLS)


def bundled_sources() -> list[Path]:
    """Các thư mục chứa VC++ runtime đi kèm Render3D (bản đóng gói: _internal/vcrt)."""
    dirs: list[Path] = []
    extra = os.environ.get("RENDER3D_VCRT_SOURCE")
    if extra:
        dirs.append(Path(extra))
    base = getattr(sys, "_MEIPASS", None)
    if base:
        dirs += [Path(base) / "vcrt", Path(base) / "PySide6", Path(base)]
    else:
        try:
            import PySide6

            dirs.append(Path(PySide6.__file__).resolve().parent)
        except Exception:  # noqa: BLE001
            pass
        dirs.append(Path(sys.base_prefix))
    return [d for d in dirs if d.is_dir()]


def bundled_runtime(sources: list[Path] | None = None) -> dict[str, tuple[Path, Version]]:
    """Bộ DLL đi kèm: lấy trọn từ nguồn đầu tiên có đủ DLL bắt buộc (không trộn phiên bản giữa các
    nguồn); không nguồn nào đủ thì lấy bản mới nhất của từng DLL (để báo thiếu)."""
    sources = bundled_sources() if sources is None else sources
    for src in sources:
        if all((src / name).is_file() for name in REQUIRED):
            return {name: (src / name, file_version(src / name) or (0, 0, 0, 0))
                    for name in ALL_DLLS if (src / name).is_file()}
    best: dict[str, tuple[Path, Version]] = {}
    for src in sources:
        for name in ALL_DLLS:
            path = src / name
            if not path.is_file():
                continue
            ver = file_version(path) or (0, 0, 0, 0)
            if name not in best or ver > best[name][1]:
                best[name] = (path, ver)
    return best


def _min_required(found: dict[str, tuple[Path, Version]]) -> Version | None:
    """Phiên bản của bộ DLL (theo msvcp140/vcruntime140); None nếu thiếu DLL bắt buộc."""
    if not all(n in found for n in REQUIRED):
        return None
    return min(found[n][1] for n in ABI_DLLS)


def _read_marker(folder: Path) -> set[str]:
    try:
        return set((folder / MARKER).read_text(encoding="utf-8").split())
    except OSError:
        return set()


def _write_marker(folder: Path, names: set[str]) -> None:
    marker = folder / MARKER
    try:
        if names:
            marker.write_text("\n".join(sorted(names)) + "\n", encoding="utf-8")
        elif marker.exists():
            marker.unlink()
    except OSError:
        pass


def remove_app_local(folder: Path) -> None:
    folder = Path(folder)
    copied = _read_marker(folder)
    left = set()
    for name in copied:
        try:
            (folder / name).unlink(missing_ok=True)
        except OSError:  # đang được dùng
            left.add(name)
    _write_marker(folder, left)


def ensure_app_local(folder: Path) -> bool:
    """Bảo đảm exe trong ``folder`` nạp được VC++ runtime đủ mới. Trả về True nếu đủ DLL."""
    folder = Path(folder)
    if os.name != "nt" or not folder.is_dir():
        return True
    sys_ver = system_runtime_version()
    bundled = bundled_runtime()
    ours = _min_required(bundled)
    if sys_ver is not None and (ours is None or sys_ver >= ours):
        remove_app_local(folder)  # hệ thống đã đủ mới → không che khuất bản của hệ thống
        return True
    if ours is None:
        return sys_ver is not None or all((folder / n).is_file() for n in REQUIRED)
    copied = _read_marker(folder)
    for name, (src, ver) in bundled.items():
        dst = folder / name
        if dst.exists() and name not in copied:
            continue  # DLL do chính công cụ mang theo → giữ nguyên
        if dst.exists() and (file_version(dst) or (0, 0, 0, 0)) >= ver:
            continue
        copied.add(name)
        _write_marker(folder, copied)  # ghi nhận trước khi chép: lỡ dừng giữa chừng vẫn gỡ được
        try:
            shutil.copy2(src, dst)
        except OSError:
            if not dst.exists():
                copied.discard(name)
    _write_marker(folder, copied)
    return all((folder / n).is_file() for n in REQUIRED)


# ------------------------------------------------------------------ trạng thái
@dataclass
class RuntimeStatus:
    system: Version | None  # None = chưa cài
    bundled: Version | None
    required: tuple[int, int] | None  # phiên bản bộ công cụ cao nhất của các exe

    @property
    def installed(self) -> bool:
        return self.system is not None

    @property
    def outdated(self) -> bool:
        return self.system is not None and self.required is not None and tuple(self.system[:2]) < self.required

    @property
    def needs_action(self) -> bool:
        return not self.installed or self.outdated

    def text(self) -> str:
        if not self.installed:
            extra = (f" Đang dùng bản đi kèm {fmt_version(self.bundled)}." if self.bundled else "")
            return "Visual C++ Runtime: chưa cài trên máy." + extra + " Nên cài bản mới nhất của Microsoft."
        line = f"Visual C++ Runtime: {fmt_version(self.system)}"
        if self.outdated:
            line += (f" — cũ hơn bản công cụ cần ({self.required[0]}.{self.required[1]}); nên cập nhật "
                     "nếu COLMAP/OpenMVS không chạy.")
        else:
            line += " ✔"
        return line


def runtime_status(exes: list[Path]) -> RuntimeStatus:
    req = [v for v in (linker_version(e) for e in exes if Path(e).is_file()) if v and v[0] == 14]
    return RuntimeStatus(system_runtime_version(), _min_required(bundled_runtime()), max(req) if req else None)


def exit_code_hint(rc: int) -> str:
    """Giải thích mã thoát kiểu NTSTATUS (Windows) bằng tiếng Việt; rỗng nếu không nhận ra."""
    code = rc & 0xFFFFFFFF
    text = _EXIT_HINTS.get(code, "")
    if code in _DLL_CODES:
        text += (" Cài Microsoft Visual C++ Redistributable (x64) mới nhất: Công cụ → Cài/Cập nhật Visual C++ "
                 f"Runtime…, hoặc tải tại {REDIST_URL}")
    return text


# ------------------------------------------------------------------ cài Redistributable
ProgressFn = Callable[[float, str], None]

# 0: thành công · 3010: cần khởi động lại · 1638: đã có bản mới hơn · 1641: đã khởi động lại
REDIST_OK_CODES = {0: "", 3010: "Cần khởi động lại máy để hoàn tất.", 1641: "", 1638: "Máy đã có bản mới hơn."}


def bundled_installer() -> Path | None:
    """Bộ cài vc_redist.x64.exe đóng gói sẵn (build.ps1 -WithTools) cho máy chủ không có Internet."""
    from ..paths import app_root

    for cand in (app_root() / "redist" / REDIST_FILE, app_root() / REDIST_FILE):
        if cand.is_file():
            return cand
    return None


_MS_SUBJECT = re.compile(r"(^|,\s*)O=Microsoft Corporation(,|$)")


def powershell_exe() -> Path:
    return Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"


def verify_signature(path: Path) -> tuple[bool | None, str]:
    """Kiểm tra chữ ký số Authenticode của Microsoft (PowerShell có sẵn trong Windows).

    Trả về (True, …) hợp lệ · (False, …) không hợp lệ · (None, …) không kiểm tra được.
    """
    # Mở rộng chuỗi "$(…)" chạy được cả ở Constrained Language Mode (không gọi phương thức).
    script = ('$s = Get-AuthenticodeSignature -LiteralPath $env:R3D_FILE; '
              'Write-Output "$($s.Status)|$($s.SignerCertificate.Subject)"')
    env = dict(os.environ, R3D_FILE=str(path))
    try:
        res = subprocess.run([str(powershell_exe()), "-NoProfile", "-NonInteractive", "-Command", script],
                             capture_output=True, text=True, timeout=120, env=env,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)
    out = (res.stdout or "").strip().splitlines()
    if not out or "|" not in out[-1]:
        return None, ((res.stderr or "").strip() or f"PowerShell không trả kết quả (mã {res.returncode})")[:500]
    status, _, subject = out[-1].partition("|")
    ok = status.strip() == "Valid" and bool(_MS_SUBJECT.search(subject.strip()))
    return ok, f"{status} {subject}".strip()


ERROR_CANCELLED = 1223  # người dùng bấm "No" ở hộp thoại UAC


def run_installer_elevated(installer: Path, parameters: str = "/install /quiet /norestart") -> int:
    """Chạy bộ cài với quyền quản trị (ShellExecuteEx "runas" → hộp thoại UAC), chờ xong, trả về mã thoát."""
    from ctypes import wintypes

    class ShellExecuteInfo(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("fMask", ctypes.c_ulong), ("hwnd", wintypes.HWND),
                    ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
                    ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE),
                    ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
                    ("dwHotKey", wintypes.DWORD), ("hIconOrMonitor", wintypes.HANDLE),
                    ("hProcess", wintypes.HANDLE)]

    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    info = ShellExecuteInfo()
    info.cbSize = ctypes.sizeof(info)
    info.fMask = 0x00000040 | 0x00000100  # SEE_MASK_NOCLOSEPROCESS | SEE_MASK_NOASYNC
    info.lpVerb = "runas"
    info.lpFile = str(installer)
    info.lpParameters = parameters
    info.lpDirectory = str(Path(installer).parent)
    info.nShow = 1  # SW_SHOWNORMAL
    if not shell32.ShellExecuteExW(ctypes.byref(info)):
        err = ctypes.get_last_error()
        if err == ERROR_CANCELLED:
            return ERROR_CANCELLED
        raise OSError(err, ctypes.FormatError(err))
    if not info.hProcess:
        return 0
    try:
        kernel32.WaitForSingleObject(info.hProcess, 0xFFFFFFFF)
        code = wintypes.DWORD()
        kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
        return int(code.value)
    finally:
        kernel32.CloseHandle(info.hProcess)


_INSTALL_LOCK = threading.Lock()


def offline_hint() -> str:
    from ..paths import app_root

    return (f"Trên máy có Internet tải {REDIST_URL}, chép vc_redist.x64.exe vào {app_root() / 'redist'} rồi bấm "
            "lại (hoặc chạy trực tiếp file đó với quyền quản trị).")


def install_redist(progress: ProgressFn | None = None, cancel: threading.Event | None = None,
                   installer: Path | None = None) -> str:
    """Tải (hoặc dùng bản đóng gói sẵn) và cài Visual C++ Redistributable x64. Trả về thông báo kết quả."""
    from .errors import CancelledError, Render3DError
    from .tools import download_file

    if not _INSTALL_LOCK.acquire(blocking=False):
        raise Render3DError("Đang cài Visual C++ Runtime — chờ lần cài trước chạy xong.")
    progress = progress or (lambda f, m: None)
    tmp: Path | None = None

    def check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            raise CancelledError()

    try:
        installer = installer or bundled_installer()
        if installer is None:
            tmp = Path(tempfile.mkdtemp(prefix="render3d_vcredist_"))
            installer = tmp / REDIST_FILE
            progress(0.0, "Đang tải Visual C++ Redistributable từ Microsoft…")
            download_file(REDIST_URL, installer, None, progress, cancel, weight=0.7, manual_hint=offline_hint())
        check_cancel()
        progress(0.72, "Đang kiểm tra chữ ký số của Microsoft…")
        ok, detail = verify_signature(installer)
        manual = ("Tải thủ công tại " + REDIST_URL + " rồi chạy với quyền quản trị." if tmp is not None
                  else "Chạy thủ công " + str(installer) + " với quyền quản trị.")
        if ok is None:
            raise Render3DError("Không kiểm tra được chữ ký số của bộ cài (PowerShell không chạy được).",
                                hint=manual, detail=detail)
        if not ok:
            raise Render3DError("Bộ cài Visual C++ không có chữ ký hợp lệ của Microsoft — đã hủy.",
                                hint=manual, detail=detail)
        check_cancel()
        progress(0.75, "Đang cài (chấp nhận hộp thoại quyền quản trị nếu được hỏi)…")
        try:
            rc = run_installer_elevated(installer)
        except OSError as exc:
            raise Render3DError("Không chạy được bộ cài Visual C++ Redistributable.",
                                hint="Chạy thủ công " + str(installer), detail=str(exc)) from exc
        if rc == ERROR_CANCELLED:
            raise Render3DError("Đã hủy cài đặt (không cấp quyền quản trị).",
                                hint="Cần tài khoản quản trị trên máy chủ để cài Visual C++ Redistributable.")
        ver = system_runtime_version()
        if rc not in REDIST_OK_CODES or ver is None:
            raise Render3DError(f"Cài Visual C++ Redistributable thất bại (mã {rc}).",
                                hint="Chạy thủ công " + str(installer) + " hoặc tải tại " + REDIST_URL)
        progress(1.0, "Hoàn tất")
        return ("Visual C++ Runtime hiện tại: " + fmt_version(ver) + ". " + REDIST_OK_CODES[rc]).strip()
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        _INSTALL_LOCK.release()
