"""Kiểm thử khói giao diện (Qt offscreen): tạo cửa sổ, chạy một dự án qua hàng đợi bằng công cụ giả lập."""

import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication  # noqa: E402

from render3d.core.images import list_images  # noqa: E402
from render3d.core.presets import preset_options  # noqa: E402
from render3d.core.project import Project  # noqa: E402
from tests.conftest import fake_toolset  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    from render3d.gui.worker import init_bridge

    init_bridge()
    yield app


def _wait(app, cond, timeout=120.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_main_window_runs_project(qapp, settings, photo_dir, monkeypatch):
    from render3d.gui import main_window as mw
    from render3d.gui import worker

    class StubManager:
        def __init__(self, *_a, **_k):
            pass

        def resolve(self, *_a, **_k):
            return fake_toolset()

        def installed_variants(self, tool):
            return ["cpu"]

        def status(self):
            return {"colmap": {"cpu": True, "cuda": False}, "openmvs": {"cpu": True, "cuda": False}}

    monkeypatch.setattr(worker, "ToolManager", StubManager)
    monkeypatch.setattr(mw, "ToolManager", StubManager)
    monkeypatch.setattr(mw, "ask", lambda *a, **k: False)  # không bật hộp thoại hỏi
    errors = []
    monkeypatch.setattr(mw, "show_error", lambda *a, **k: errors.append(a))

    p = Project.create(settings.projects_dir, "Tượng gỗ", list_images(photo_dir), preset_options("fast"))
    win = mw.MainWindow(settings, gl_mode="off")
    win.show()
    qapp.processEvents()
    assert win.list.count() == 1
    assert win.project is not None and win.project.name == "Tượng gỗ"
    assert win.photos.grid.count() == 10
    # ảnh thu nhỏ được tạo ở luồng nền
    assert _wait(qapp, lambda: all(not win.photos.grid.item(i).icon().isNull() for i in range(10)), 30)

    finished = []
    win.jobs.project_finished.connect(lambda root, status, msg: finished.append(status))
    win.build_current()
    assert win.jobs.is_busy()
    assert not win.photos.b_build.isEnabled()  # đang dựng → khóa chỉnh sửa
    assert _wait(qapp, lambda: finished, 180), "dựng không xong"
    assert finished == ["done"]
    qapp.processEvents()
    assert not errors, errors
    p = p.reload()
    assert p.status == "done"
    assert win.tabs.currentWidget() is win.model  # tự chuyển sang thẻ Mô hình 3D
    assert win.results.files.rowCount() >= 3
    rows = [win.process.rows[s].text(1) for s in win.process.rows]
    assert all(("Xong" in r) or ("Bỏ qua" in r) for r in rows), rows
    assert "Hoàn tất" in win.list.item(0).text()
    assert win.process.log.toPlainText()  # đã nhận nhật ký

    # đổi định dạng xuất → chỉ chạy lại bước xuất
    opts = p.options
    opts.exports = ["glb", "stl"]
    win._options_changed(opts)
    win.build_current()
    assert _wait(qapp, lambda: len(finished) == 2, 120)
    p = p.reload()
    assert set(p.outputs) == {"glb", "stl", "report"}
    win.close()


def test_dialogs_construct(qapp, settings):
    from render3d.gui.dialogs import (AboutDialog, AdvancedOptionsDialog, BatchImportDialog, ExportDialog,
                                      GuideDialog, NewProjectDialog, SettingsDialog, ToolsDialog)

    opts = preset_options("high", use_masks=True)
    adv = AdvancedOptionsDialog(opts)
    back = adv.options()
    assert back.refine and back.use_masks and back.mesh_target_faces == opts.mesh_target_faces
    exp = ExportDialog(opts)
    exp.size_cm.setValue(12)
    assert exp.options().real_size_cm == 12
    for dlg in (NewProjectDialog(settings), BatchImportDialog(settings), SettingsDialog(settings),
                ToolsDialog(settings), GuideDialog(), AboutDialog("test")):
        dlg.show()
        qapp.processEvents()
        dlg.close()


def test_results_tab_tolerates_vanishing_files(qapp, settings, photo_dir, monkeypatch):
    """Lần xuất lại xóa/ghi lại file trong khi giao diện đang liệt kê → không được văng lỗi."""
    from render3d.gui.main_window import ModelTab, ResultsTab

    p = Project.create(settings.projects_dir, "Bình gốm", list_images(photo_dir), preset_options("fast"))
    p.output_dir.mkdir(parents=True, exist_ok=True)
    real = p.output_dir / "Binh_gom.glb"
    real.write_bytes(b"glTF")
    gone = p.output_dir / "Binh_gom.jpg"  # đã bị xóa sau khi output_files() kiểm tra
    monkeypatch.setattr(Project, "output_files", lambda self: [real, gone])
    tab = ResultsTab()
    tab.show_project(p, editable=True)
    qapp.processEvents()
    assert tab.files.rowCount() == 1 and tab.files.item(0, 0).text() == "Binh_gom.glb"

    mt = ModelTab("off")
    mt._wanted = (gone, "", None)
    mt._apply()  # file biến mất giữa chừng → hiện thông báo thay vì lỗi
    mt._wanted = (real, "", None)
    mt._apply()


def test_run_async_delivers_errors_to_gui_thread(qapp):
    from render3d.core.errors import CancelledError
    from render3d.gui.worker import run_async

    errs, done = [], []
    run_async(lambda: 1 / 0, done.append, errs.append)
    assert _wait(qapp, lambda: errs, 10) and isinstance(errs[0], ZeroDivisionError)

    def cancelled():
        raise CancelledError()

    run_async(cancelled, done.append, errs.append)
    assert _wait(qapp, lambda: len(errs) == 2, 10) and isinstance(errs[1], CancelledError)
    run_async(lambda: 42, done.append, errs.append)
    assert _wait(qapp, lambda: done, 10) and done == [42]
