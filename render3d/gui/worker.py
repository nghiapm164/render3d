"""Chạy dự án ở luồng nền + tiện ích chạy hàm nền trả kết quả về luồng giao diện."""

from __future__ import annotations

import collections
import ctypes
import functools
import queue
import threading
import traceback
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import QObject, QTimer, Signal

from ..core import gpu as gpu_mod
from ..core.errors import CancelledError, Render3DError
from ..core.pipeline import PipelineListener, run_project
from ..core.project import Project
from ..core.settings import AppSettings
from ..core.tools import ToolManager

# ====================================================================== chạy hàm nền


class _Bridge(QObject):
    call = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.call.connect(lambda fn: fn())


_bridge: _Bridge | None = None


def init_bridge() -> None:
    """Gọi một lần ở luồng giao diện sau khi tạo QApplication."""
    global _bridge
    if _bridge is None:
        _bridge = _Bridge()


def call_in_gui(fn: Callable[[], Any]) -> None:
    assert _bridge is not None, "init_bridge() chưa được gọi"
    _bridge.call.emit(fn)


def run_async(fn: Callable[[], Any], on_done: Callable[[Any], None] | None = None,
              on_error: Callable[[Exception], None] | None = None) -> threading.Thread:
    """Chạy ``fn`` ở luồng nền; ``on_done``/``on_error`` được gọi ở luồng giao diện."""

    def work() -> None:
        try:
            result = fn()
        except Exception as exc:  # noqa: BLE001
            if on_error is not None:
                # Gắn giá trị ngay: Python xóa biến ``exc`` khi rời khối except, trước khi hàm chạy ở luồng GUI.
                call_in_gui(functools.partial(on_error, exc))
            else:
                traceback.print_exc()
            return
        if on_done is not None:
            call_in_gui(functools.partial(on_done, result))

    t = threading.Thread(target=work, daemon=True)
    t.start()
    return t


def _keep_awake(on: bool) -> None:
    """Không cho Windows ngủ khi đang dựng (máy chủ RDP, máy trạm)."""
    try:
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass


# ====================================================================== hàng đợi dựng


class _QueueListener(PipelineListener):
    def __init__(self, root: str, events: "queue.Queue[tuple]") -> None:
        self.root = root
        self.events = events

    def step_started(self, step_id, title):
        self.events.put(("step_started", self.root, step_id, title))

    def step_progress(self, step_id, fraction, message):
        self.events.put(("step_progress", self.root, step_id, fraction, message))

    def step_finished(self, step_id, status, seconds, message):
        self.events.put(("step_finished", self.root, step_id, status, seconds, message))

    def log(self, text):
        self.events.put(("log", self.root, text))

    def warning(self, text):
        self.events.put(("warning", self.root, text))


class JobQueue(QObject):
    """Hàng đợi dựng tuần tự (mỗi lần một hiện vật — công cụ đã dùng hết CPU/GPU)."""

    project_started = Signal(str)
    step_started = Signal(str, str, str)
    step_progress = Signal(str, str, float, str)
    step_finished = Signal(str, str, str, float, str)
    log_lines = Signal(str, list)
    warning = Signal(str, str)
    project_finished = Signal(str, str, str)  # thư mục, trạng thái, thông báo
    queue_changed = Signal()

    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._queue: collections.deque[str] = collections.deque()
        self._lock = threading.Lock()
        self._events: queue.Queue[tuple] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._cancel = threading.Event()
        self._running = False  # luồng nền đang chạy (đọc/ghi dưới self._lock)
        self.current: str | None = None
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._drain)
        self._timer.start(120)

    # ------------------------------------------------------------------ API
    def enqueue(self, roots: list[Path]) -> None:
        with self._lock:
            for r in roots:
                key = str(Path(r))
                if key != self.current and key not in self._queue:
                    self._queue.append(key)
                    try:
                        p = Project.load(Path(key))
                        if p.status not in ("running",):
                            p.status = "queued"
                            p.save()
                    except Exception:  # noqa: BLE001
                        pass
            start = bool(self._queue) and not self._running
            if start:
                self._running = True
        self.queue_changed.emit()
        if start:
            self._thread = threading.Thread(target=self._loop, name="render3d-jobs", daemon=True)
            self._thread.start()

    def remove(self, root: Path) -> bool:
        key = str(Path(root))
        with self._lock:
            if key in self._queue:
                self._queue.remove(key)
                self._reset_status(key)
                ok = True
            else:
                ok = False
        if ok:
            self.queue_changed.emit()
        return ok

    def cancel_current(self) -> None:
        if self.current:
            self._cancel.set()

    def cancel_all(self) -> None:
        with self._lock:
            for key in self._queue:
                self._reset_status(key)
            self._queue.clear()
        self.cancel_current()
        self.queue_changed.emit()

    def is_busy(self) -> bool:
        return self.current is not None or bool(self._queue)

    def queued(self) -> list[str]:
        with self._lock:
            return list(self._queue)

    def state_of(self, root: Path) -> str:
        key = str(Path(root))
        if key == self.current:
            return "running"
        with self._lock:
            return "queued" if key in self._queue else ""

    def wait(self, timeout: float = 15.0) -> None:
        t = self._thread
        if t is not None:
            t.join(timeout)

    @staticmethod
    def _reset_status(key: str) -> None:
        try:
            p = Project.load(Path(key))
            if p.status == "queued":
                p.status = "done" if p.is_complete() else ("new" if p.first_pending_step() == "prepare" else "cancelled")
                p.save()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ luồng nền
    def _loop(self) -> None:
        _keep_awake(True)
        normal_exit = False
        try:
            while True:
                with self._lock:
                    if not self._queue:
                        self.current = None
                        self._running = False
                        normal_exit = True
                        break
                    key = self._queue.popleft()
                    self.current = key
                    self._cancel.clear()
                self._events.put(("project_started", key))
                status, message = self._run_one(key)
                self._events.put(("project_finished", key, status, message))
                with self._lock:
                    self.current = None
        finally:
            if not normal_exit:  # lỗi bất ngờ: cho phép lần enqueue sau tạo luồng mới
                with self._lock:
                    self._running = False
                    self.current = None
            _keep_awake(False)
            self._events.put(("queue_changed",))

    def _run_one(self, key: str) -> tuple[str, str]:
        listener = _QueueListener(key, self._events)
        try:
            project = Project.load(Path(key))
        except Exception as exc:  # noqa: BLE001
            return "failed", f"Không mở được dự án: {exc}"
        try:
            s = self.settings
            gpu = gpu_mod.best_gpu() if s.compute != "cpu" else None
            tools = ToolManager(s.tools_path).resolve(s.compute, gpu, s.openmvs_cuda_failed)
            run_project(project, tools, s, listener, self._cancel)
            return "done", project.message
        except CancelledError:
            return "cancelled", "Đã dừng — bấm Dựng 3D để chạy tiếp."
        except Render3DError as exc:
            if project.status not in ("failed", "cancelled"):
                project.status = "failed"
                project.message = exc.user_text()
                try:
                    project.save()
                except OSError:
                    pass
            return "failed", exc.user_text()
        except Exception as exc:  # noqa: BLE001
            listener.log(traceback.format_exc())
            return "failed", f"Lỗi không mong đợi: {exc}"

    # ------------------------------------------------------------------ chuyển sự kiện về giao diện
    def _drain(self) -> None:
        logs: dict[str, list[str]] = {}
        progress: dict[tuple[str, str], tuple[float, str]] = {}
        budget = 5000
        while budget > 0:
            try:
                ev = self._events.get_nowait()
            except queue.Empty:
                break
            budget -= 1
            kind = ev[0]
            if kind == "log":
                logs.setdefault(ev[1], []).append(ev[2])
                continue
            if kind == "step_progress":
                progress[(ev[1], ev[2])] = (ev[3], ev[4])
                continue
            # sự kiện khác: đẩy log/tiến độ đang gom trước để giữ thứ tự
            self._flush(logs, progress)
            logs, progress = {}, {}
            if kind == "project_started":
                self.project_started.emit(ev[1])
                self.queue_changed.emit()
            elif kind == "step_started":
                self.step_started.emit(ev[1], ev[2], ev[3])
            elif kind == "step_finished":
                self.step_finished.emit(ev[1], ev[2], ev[3], float(ev[4]), ev[5])
            elif kind == "warning":
                self.warning.emit(ev[1], ev[2])
            elif kind == "project_finished":
                self.project_finished.emit(ev[1], ev[2], ev[3])
                self.queue_changed.emit()
            elif kind == "queue_changed":
                self.queue_changed.emit()
        self._flush(logs, progress)

    def _flush(self, logs: dict[str, list[str]], progress: dict) -> None:
        for root, lines in logs.items():
            self.log_lines.emit(root, lines)
        for (root, step), (frac, msg) in progress.items():
            self.step_progress.emit(root, step, float(frac), msg)
