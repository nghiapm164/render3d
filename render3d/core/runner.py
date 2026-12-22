"""Chạy công cụ ngoài: đọc log trực tiếp, ghi file log, hủy an toàn (kết thúc cả cây tiến trình).

Lưu ý về OpenMVS: mọi ứng dụng OpenMVS mở console riêng rồi chuyển stdout/stderr sang đó ngay khi
khởi động, nên đường ống của Render3D báo hết dữ liệu gần như ngay lập tức. Log thật nằm trong file
``<Ứng dụng>-<thời điểm>.log`` ở thư mục làm việc (-w). Vì vậy runner:

* vẫn chờ tiến trình kết thúc sau khi đường ống đóng, đồng thời kiểm tra lệnh hủy;
* có thể đọc dần một file log do chính công cụ tạo ra (tham số ``tail_glob``).
"""

from __future__ import annotations

import codecs
import collections
import ctypes
import functools
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

from .errors import LAUNCH_FAILED, CancelledError

LineFn = Callable[[str], None]

__all__ = ["LAUNCH_FAILED", "ProcessRunner", "dll_directory", "kill_process_tree"]

_POLL = 0.2
_DLLDIR_LOCK = threading.Lock()


def kill_process_tree(pid: int) -> None:
    try:
        import psutil

        try:
            parent = psutil.Process(pid)
        except psutil.NoSuchProcess:
            return
        children = parent.children(recursive=True)
        for proc in children + [parent]:
            try:
                proc.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(children + [parent], timeout=5)
    except ImportError:  # pragma: no cover
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        else:
            os.kill(pid, 9)


# ---------------------------------------------------------------- thư mục DLL (bản đóng gói)
@functools.lru_cache(maxsize=1)
def _kernel32():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetDllDirectoryW.argtypes = [ctypes.c_uint32, ctypes.c_wchar_p]
    k32.GetDllDirectoryW.restype = ctypes.c_uint32
    k32.SetDllDirectoryW.argtypes = [ctypes.c_wchar_p]
    k32.SetDllDirectoryW.restype = ctypes.c_int
    return k32


def dll_directory() -> str:
    """Thư mục đặt bằng SetDllDirectoryW cho tiến trình này ('' nếu không có).

    Tiến trình con kế thừa giá trị này: bộ nạp của PyInstaller đặt nó là ``_internal``.
    """
    if os.name != "nt":
        return ""
    buf = ctypes.create_unicode_buffer(32768)
    return buf.value if _kernel32().GetDllDirectoryW(len(buf), buf) else ""


def _popen(args: list[str], **kwargs) -> subprocess.Popen:
    """``subprocess.Popen``; trong bản đóng gói thì tạm bỏ thư mục DLL mà PyInstaller đặt.

    Nếu không bỏ, COLMAP/OpenMVS kế thừa ``SetDllDirectoryW(_internal)`` và nạp
    msvcp140/vcruntime140 trong ``_internal`` thay cho bản ở thư mục công cụ hoặc System32.
    """
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return subprocess.Popen(args, **kwargs)
    k32 = _kernel32()
    with _DLLDIR_LOCK:  # CreateProcess chụp giá trị lúc tạo tiến trình → khôi phục ngay sau đó
        old = dll_directory()
        k32.SetDllDirectoryW(None)
        try:
            return subprocess.Popen(args, **kwargs)
        finally:
            if old:
                k32.SetDllDirectoryW(old)


# ---------------------------------------------------------------- đọc file log của công cụ
class _FileTail:
    """Đọc dần file log mới mà công cụ tạo trong ``folder`` (tên khớp ``pattern``)."""

    def __init__(self, folder: Path, pattern: str) -> None:
        self.folder = Path(folder)
        self.pattern = pattern
        self.before = self._scan()
        self.path: Path | None = None
        self._fh = None
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buf = ""

    def _scan(self) -> set[Path]:
        try:
            return set(self.folder.glob(self.pattern))
        except OSError:
            return set()

    @staticmethod
    def _mtime(path: Path) -> int:
        try:
            return path.stat().st_mtime_ns
        except OSError:
            return 0

    def poll(self, final: bool = False) -> list[str]:
        if self._fh is None:
            new = self._scan() - self.before
            if not new:
                return []
            path = max(new, key=lambda p: (self._mtime(p), p.name))
            try:
                self._fh = open(path, "rb")  # công cụ mở file với FILE_SHARE_READ → đọc song song được
            except OSError:
                return []
            self.path = path
        try:
            data = self._fh.read()
        except OSError:
            data = b""
        if data:
            self._buf += self._decoder.decode(data)
        if final:
            self._buf += self._decoder.decode(b"", final=True)
        parts = self._buf.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        self._buf = "" if final else parts.pop()
        return parts

    def close(self, remove: bool = False) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None
        if remove and self.path is not None:
            try:  # nội dung đã được chép vào log của Render3D
                self.path.unlink()
            except OSError:
                pass


class ProcessRunner:
    """Chạy một lệnh, chuyển từng dòng log ra callback, cho phép hủy giữa chừng."""

    def __init__(self, cancel_event: threading.Event | None = None) -> None:
        self.cancel_event = cancel_event or threading.Event()
        self.tail: collections.deque[str] = collections.deque(maxlen=60)

    def run(
        self,
        args: Sequence[str | os.PathLike],
        *,
        cwd: Path,
        log_file: Path,
        on_line: LineFn | None = None,
        env: dict[str, str] | None = None,
        tail_glob: tuple[Path, str] | None = None,
    ) -> int:
        """Chạy và trả về mã kết thúc (``LAUNCH_FAILED`` nếu không khởi động được).

        ``tail_glob=(thư mục, mẫu tên)``: đọc thêm file log mới (khớp mẫu) mà công cụ tự ghi.
        """
        args = [str(a) for a in args]
        if self.cancel_event.is_set():
            raise CancelledError()
        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        Path(cwd).mkdir(parents=True, exist_ok=True)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        self.tail.clear()
        file_tail = _FileTail(*tail_glob) if tail_glob else None
        with open(log_file, "a", encoding="utf-8", errors="replace") as log:
            log.write(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] $ {subprocess.list2cmdline(args)}\n")
            log.flush()
            try:
                proc = _popen(
                    args,
                    cwd=str(cwd),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    env=env,
                    creationflags=creationflags,
                )
            except OSError as exc:
                log.write(f"[không khởi động được: {exc}]\n")
                self.tail.append(str(exc))
                return LAUNCH_FAILED
            last_flush = time.monotonic()

            def emit(raw: str) -> None:
                nonlocal last_flush
                text = raw.rstrip()
                if not text:
                    return
                log.write(text + "\n")
                self.tail.append(text)
                now = time.monotonic()
                if now - last_flush > 1.0:
                    log.flush()
                    last_flush = now
                if on_line is not None:
                    try:
                        on_line(text)
                    except Exception:  # callback lỗi không được làm hỏng tiến trình
                        pass

            def drain_file(final: bool = False) -> None:
                if file_tail is not None:
                    for text in file_tail.poll(final=final):
                        emit(text)

            lines: queue.Queue[str | None] = queue.Queue()
            reader = threading.Thread(target=_pump, args=(proc.stdout, lines), daemon=True)
            reader.start()
            pipe_open = True
            next_tail = 0.0
            try:
                while True:
                    if pipe_open:
                        try:
                            line = lines.get(timeout=_POLL)
                        except queue.Empty:
                            line = ""
                        if line is None:
                            pipe_open = False
                        elif line:
                            emit(line)
                    else:
                        # Đường ống đã đóng (OpenMVS chuyển output sang console riêng) nhưng tiến
                        # trình có thể còn chạy rất lâu → chờ từng nhịp để vẫn nhận lệnh hủy.
                        try:
                            proc.wait(timeout=_POLL)
                        except subprocess.TimeoutExpired:
                            pass
                    if self.cancel_event.is_set():
                        kill_process_tree(proc.pid)
                        try:
                            proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            pass
                        drain_file(final=True)
                        log.write("[đã hủy]\n")
                        raise CancelledError()
                    if file_tail is not None and time.monotonic() >= next_tail:
                        drain_file()
                        next_tail = time.monotonic() + _POLL
                    if not pipe_open and proc.poll() is not None:
                        break
                rc = proc.wait()
                drain_file(final=True)
            finally:
                if file_tail is not None:
                    file_tail.close(remove=True)
            reader.join(timeout=2)
            log.write(f"[mã kết thúc {rc}]\n")
            return rc

    def tail_text(self, n: int = 25) -> str:
        return "\n".join(list(self.tail)[-n:])


def _pump(stream, out: "queue.Queue[str | None]") -> None:
    """Đọc stdout dạng byte, tách dòng theo cả \\n và \\r (thanh tiến độ của OpenMVS)."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    try:
        while True:
            chunk = stream.read1(65536) if hasattr(stream, "read1") else stream.read(4096)
            if not chunk:
                break
            buf += decoder.decode(chunk)
            buf = buf.replace("\r\n", "\n")
            parts = buf.replace("\r", "\n").split("\n")
            buf = parts.pop()
            for part in parts:
                out.put(part)
        buf += decoder.decode(b"", final=True)
        if buf:
            out.put(buf)
    finally:
        out.put(None)
