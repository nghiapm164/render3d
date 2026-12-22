"""Khởi động giao diện Render3D."""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback

from .. import APP_NAME, APP_TITLE, __version__, paths
from ..core.settings import AppSettings


def _crash_log(text: str) -> str:
    path = paths.user_config_dir() / "crash.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} Render3D {__version__}\n{text}\n")
    except OSError:
        pass
    return str(path)


def _is_remote_session() -> bool:
    try:
        import ctypes

        return bool(ctypes.windll.user32.GetSystemMetrics(0x1000))  # SM_REMOTESESSION
    except Exception:  # noqa: BLE001
        return False


def _selftest_dir(argv: list[str]):
    from pathlib import Path

    i = argv.index("--selftest")
    return Path(argv[i + 1]) if i + 1 < len(argv) else Path("selftest")


def _start_selftest_guard(argv: list[str]) -> None:
    """Tự kiểm tra (build.ps1): không bao giờ treo vì một hộp thoại — hết giờ hoặc lỗi thì thoát ngay."""
    out = _selftest_dir(argv)
    out.mkdir(parents=True, exist_ok=True)

    def watchdog() -> None:
        time.sleep(120)
        try:
            (out / "selftest_timeout.txt").write_text("selftest timed out", encoding="utf-8")
        finally:
            os._exit(4)

    def hook(exc_type, exc, tb) -> None:
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            (out / "selftest_crash.txt").write_text(text, encoding="utf-8")
            _crash_log(text)
        finally:
            os._exit(5)

    threading.Thread(target=watchdog, daemon=True).start()
    sys.excepthook = hook


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv if argv is None else argv)
    selftest = "--selftest" in argv
    if selftest:
        _start_selftest_guard(argv)  # trước mọi thứ có thể mở hộp thoại (QApplication, import lỗi…)
    settings = AppSettings.load()
    gl_mode = settings.opengl
    if "--software-gl" in argv or os.environ.get("RENDER3D_SOFTWARE_GL"):
        gl_mode = "software"
    if "--no-3d" in argv or "--safe-mode" in argv:
        gl_mode = "off"

    from PySide6.QtCore import QCoreApplication, QLockFile, Qt
    from PySide6.QtGui import QSurfaceFormat

    # Thuộc tính OpenGL phải đặt TRƯỚC khi tạo QApplication.
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    if gl_mode == "software":
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseSoftwareOpenGL)
    elif gl_mode == "hardware":
        QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4 if gl_mode != "software" else 0)
    QSurfaceFormat.setDefaultFormat(fmt)

    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_TITLE)
    app.setApplicationVersion(__version__)
    app.setOrganizationName(APP_NAME)

    from .common import app_icon, apply_style
    from .worker import init_bridge

    init_bridge()
    apply_style(app)
    app.setWindowIcon(app_icon())

    lock_path = paths.user_config_dir() / "render3d.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(lock_path))
    lock.setStaleLockTime(0)
    if "--selftest" not in argv and not lock.tryLock(100):
        QMessageBox.information(None, APP_TITLE, "Render3D đang chạy ở một cửa sổ khác.")
        return 0

    def excepthook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        log = _crash_log(text)
        try:
            box = QMessageBox(QMessageBox.Icon.Critical, APP_TITLE,
                              f"Đã xảy ra lỗi không mong đợi:\n{exc}\n\nChi tiết lưu tại:\n{log}")
            box.setDetailedText(text)
            box.exec()
        except Exception:  # noqa: BLE001
            pass

    if not selftest:
        sys.excepthook = excepthook

    from .main_window import MainWindow

    if selftest:  # kiểm tra bản đóng gói: dựng cửa sổ ẩn, chụp ảnh, ghi thông tin OpenGL rồi thoát
        return _selftest(app, settings, gl_mode, argv)

    win = MainWindow(settings, gl_mode)
    win.show()
    if _is_remote_session() and gl_mode == "auto":
        win.statusBar().showMessage("Đang dùng Remote Desktop — nếu khung xem 3D bị đen, chọn «OpenGL phần mềm» "
                                    "trong Cài đặt → Hiển thị.", 12000)
    rc = app.exec()
    lock.unlock()
    return rc


def _selftest(app, settings: AppSettings, gl_mode: str, argv: list[str]) -> int:
    import json
    from pathlib import Path

    from PySide6.QtCore import Qt

    from .main_window import MainWindow
    from .viewer import ModelViewer, prepare_view_data
    from ..core import meshio

    out = _selftest_dir(argv)
    out.mkdir(parents=True, exist_ok=True)
    win = MainWindow(settings, gl_mode, startup_checks=False)
    win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    win.resize(1280, 800)
    win.show()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.5:
        app.processEvents()
        time.sleep(0.02)
    win.grab().save(str(out / "main_window.png"))
    report: dict = {"gl_mode": gl_mode, "version": __version__}
    from ..core import runner, tools, vcrt

    bundled = vcrt.bundled_runtime()
    report["vc_runtime"] = {
        "system": vcrt.fmt_version(vcrt.system_runtime_version()),
        "bundled": {name: [str(path.parent), vcrt.fmt_version(ver)] for name, (path, ver) in sorted(bundled.items())},
        "bundled_complete": all(n in bundled for n in vcrt.REQUIRED),
        "bundled_version": vcrt.fmt_version(vcrt._min_required(bundled)),
        # bộ nạp PyInstaller đặt thư mục DLL = _internal; runner bỏ nó khi chạy COLMAP/OpenMVS
        "dll_directory": runner.dll_directory(),
    }
    report["tls"] = tools.tls_mode()
    if gl_mode != "off":
        v = ModelViewer()
        v.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        v.resize(480, 360)
        v.show()
        app.processEvents()
        n = 24
        import numpy as np

        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        verts = np.r_[np.c_[np.cos(ang), np.zeros(n), np.sin(ang)], [[0, 1.5, 0]], [[0, 0, 0]]]
        faces = np.r_[[[i, (i + 1) % n, n] for i in range(n)], [[(i + 1) % n, i, n + 1] for i in range(n)]]
        v.set_view_data(prepare_view_data(meshio.Mesh(verts, faces)))
        img = v.grabFramebuffer()
        img.save(str(out / "viewer.png"))
        c = img.pixelColor(img.width() // 2, img.height() // 2)
        report.update(gl_ok=v._ok, gl_info=v.gl_info, gl_failure=v.failure,
                      center_pixel=[c.red(), c.green(), c.blue()])
        v.close()
    (out / "selftest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    win.close()
    return 0 if report.get("gl_ok", True) else 3


if __name__ == "__main__":
    sys.exit(main())
