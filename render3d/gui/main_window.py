"""Cửa sổ chính của Render3D."""

from __future__ import annotations

import collections
import hashlib
import html
import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QImage, QKeySequence, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QButtonGroup, QComboBox, QFileDialog, QGroupBox,
                               QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListView, QListWidget,
                               QListWidgetItem, QMainWindow, QMenu, QPlainTextEdit, QProgressBar, QPushButton,
                               QSplitter, QStackedWidget, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser,
                               QToolButton, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from .. import APP_TITLE, paths
from ..core import gpu as gpu_mod
from ..core.images import SUPPORTED_EXTS, _register_heif, list_images
from ..core.pipeline import STEPS, overall_fraction
from ..core.presets import PipelineOptions
from ..core.project import STATUS_LABELS, Project, StepState, estimate_disk_bytes, list_projects
from ..core.quality import analyze_set
from ..core.report import fmt_bytes, fmt_duration, summary_rows
from ..core.settings import AppSettings
from ..core.tools import ToolManager
from .common import (STATUS_COLORS, STATUS_SYMBOLS, STEP_STATUS_VI, app_icon, ask, hint_label, info, open_path,
                     reveal_in_explorer, show_error, status_badge)
from .dialogs import (AboutDialog, AdvancedOptionsDialog, BatchImportDialog, BuildOptionsPanel, ExportDialog,
                      GuideDialog, NewProjectDialog, SettingsDialog, ToolsDialog)
from .worker import JobQueue, call_in_gui, run_async

THUMB = 150


# ====================================================================== ảnh thu nhỏ


def _pil_to_qimage(img: Image.Image) -> QImage:
    img = img.convert("RGB")
    return QImage(img.tobytes(), img.width, img.height, 3 * img.width, QImage.Format.Format_RGB888).copy()


def _thumbnail(src: Path, cache_dir: Path, size: int = THUMB) -> Image.Image:
    st = src.stat()
    key = hashlib.sha1(f"{src}|{st.st_mtime_ns}|{st.st_size}|{size}".encode("utf-8")).hexdigest()[:16]
    cached = cache_dir / f"{key}.jpg"
    if cached.is_file():
        try:
            return Image.open(cached).convert("RGB")
        except OSError:
            pass
    if src.suffix.lower() in (".heic", ".heif"):
        _register_heif()
    img = Image.open(src)
    img.draft("RGB", (size * 2, size * 2))
    img = ImageOps.exif_transpose(img) or img
    img = img.convert("RGB")
    img.thumbnail((size, size), Image.Resampling.BILINEAR)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        img.save(cached, "JPEG", quality=85)
    except OSError:
        pass
    return img


def _flag_overlay(img: Image.Image) -> Image.Image:
    img = img.copy()
    d = ImageDraw.Draw(img)
    w, _ = img.size
    d.rectangle([0, 0, img.size[0] - 1, img.size[1] - 1], outline=(230, 140, 0), width=4)
    d.polygon([(w - 30, 4), (w - 6, 4), (w - 18, 26)], fill=(230, 140, 0))
    d.text((w - 21, 6), "!", fill=(255, 255, 255))
    return img


# ====================================================================== thẻ Ảnh


class PhotosTab(QWidget):
    options_changed = Signal(object)  # PipelineOptions
    build_clicked = Signal()
    sources_changed = Signal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.project: Project | None = None
        self._gen = 0
        self._issues: dict[str, list[str]] = {}
        self._editable = True
        lay = QHBoxLayout(self)
        left = QVBoxLayout()
        bar = QHBoxLayout()
        self.info = QLabel("")
        self.b_add = QPushButton("Thêm ảnh…")
        self.b_remove = QPushButton("Bỏ ảnh đã chọn")
        self.b_check = QPushButton("Kiểm tra chất lượng")
        self.b_open = QPushButton("Thư mục ảnh gốc")
        bar.addWidget(self.info, 1)
        for b in (self.b_add, self.b_remove, self.b_check, self.b_open):
            bar.addWidget(b)
        left.addLayout(bar)
        self.grid = QListWidget()
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setIconSize(QSize(THUMB, THUMB))
        self.grid.setGridSize(QSize(THUMB + 18, THUMB + 34))
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setUniformItemSizes(True)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setWordWrap(False)
        self.grid.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        left.addWidget(self.grid, 1)
        lay.addLayout(left, 1)

        side = QVBoxLayout()
        box = QGroupBox("Thiết lập dựng")
        bl = QVBoxLayout(box)
        self.panel = BuildOptionsPanel(compact=True)
        bl.addWidget(self.panel)
        self.b_adv = QPushButton("Tùy chọn nâng cao…")
        bl.addWidget(self.b_adv)
        self.estimate = hint_label("")
        bl.addWidget(self.estimate)
        side.addWidget(box)
        side.addStretch(1)
        self.b_build = QPushButton("▶  Dựng 3D")
        self.b_build.setObjectName("primary")
        self.b_build.setMinimumHeight(44)
        side.addWidget(self.b_build)
        self.build_hint = hint_label("")
        side.addWidget(self.build_hint)
        wrap = QWidget()
        wrap.setLayout(side)
        wrap.setFixedWidth(390)
        lay.addWidget(wrap)

        self.b_add.clicked.connect(self._add)
        self.b_remove.clicked.connect(self._remove)
        self.b_check.clicked.connect(self._check)
        self.b_open.clicked.connect(self._open_sources)
        self.b_adv.clicked.connect(self._advanced)
        self.b_build.clicked.connect(self.build_clicked.emit)
        self.panel.changed.connect(lambda: self.options_changed.emit(self.panel.options()))
        self.grid.itemDoubleClicked.connect(lambda it: open_path(Path(it.data(Qt.ItemDataRole.UserRole))))

    # ------------------------------------------------------------------
    def set_project(self, project: Project | None, editable: bool, reload_thumbs: bool = True) -> None:
        changed = self.project is None or project is None or project.root != self.project.root
        self.project = project
        self._editable = editable
        for w in (self.b_add, self.b_remove, self.panel, self.b_adv):
            w.setEnabled(editable and project is not None)
        self.b_check.setEnabled(project is not None)
        self.b_open.setEnabled(project is not None)
        self.b_build.setEnabled(project is not None and editable and len(project.sources) >= 3)
        if project is None:
            self.grid.clear()
            self.info.setText("")
            return
        self.panel.set_options(project.options)
        self._update_info()
        if changed or reload_thumbs:
            self._load_issues()
            self._load_thumbs()

    def set_build_hint(self, text: str) -> None:
        self.build_hint.setText(text)

    def _update_info(self) -> None:
        p = self.project
        if p is None:
            return
        n = len(p.sources)
        flagged = sum(1 for v in self._issues.values() if v)
        txt = f"{n} ảnh"
        if flagged:
            txt += f" · ⚠ {flagged} ảnh cần xem lại"
        if n < 20:
            txt += " · nên có ≥ 20 ảnh"
        self.info.setText(txt)
        mp = (p.stats.get("photos") or {}).get("megapixels", 20.0)
        est = estimate_disk_bytes(n, mp, p.options)
        self.estimate.setText(f"Dung lượng tạm ước tính: {fmt_bytes(est)}")

    def _load_issues(self) -> None:
        self._issues = {}
        p = self.project
        if p is None:
            return
        rep = p.logs_dir / "photo_report.json"
        if rep.is_file():
            try:
                data = json.loads(rep.read_text(encoding="utf-8"))
                for ph in data.get("photos", []):
                    self._issues[ph.get("name", "")] = list(ph.get("issues", []))
            except (OSError, ValueError):
                pass

    def _load_thumbs(self) -> None:
        self._gen += 1
        gen = self._gen
        self.grid.clear()
        p = self.project
        if p is None:
            return
        sources = [Path(s) for s in p.sources]
        cache = p.root / "thumbs"
        items: dict[int, QListWidgetItem] = {}
        for i, src in enumerate(sources):
            it = QListWidgetItem(src.name)
            it.setData(Qt.ItemDataRole.UserRole, str(src))
            issues = self._issues.get(src.name, [])
            tip = str(src) + ("\n⚠ " + "\n⚠ ".join(issues) if issues else "")
            it.setToolTip(tip)
            it.setSizeHint(QSize(THUMB + 14, THUMB + 30))
            self.grid.addItem(it)
            items[i] = it
        issues_map = dict(self._issues)

        def work():
            batch = []
            for i, src in enumerate(sources):
                if gen != self._gen:
                    return
                try:
                    img = _thumbnail(src, cache)
                    if issues_map.get(src.name):
                        img = _flag_overlay(img)
                    batch.append((i, _pil_to_qimage(img)))
                except Exception:  # noqa: BLE001
                    continue
                if len(batch) >= 8:
                    b, batch = batch, []
                    call_in_gui(lambda b=b: self._apply_thumbs(gen, items, b))
            if batch:
                call_in_gui(lambda: self._apply_thumbs(gen, items, batch))

        run_async(work)

    def _apply_thumbs(self, gen: int, items: dict, batch: list) -> None:
        if gen != self._gen:
            return
        for i, qimg in batch:
            it = items.get(i)
            if it is not None:
                it.setIcon(QPixmap.fromImage(qimg))

    # ------------------------------------------------------------------ hành động
    def _add(self) -> None:
        p = self.project
        if p is None:
            return
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTS))
        names, _ = QFileDialog.getOpenFileNames(self, "Thêm ảnh", str(Path(p.sources[0]).parent) if p.sources else "",
                                                f"Ảnh ({exts});;Tất cả (*.*)")
        if not names:
            return
        new = list(p.sources)
        known = set(new)
        for n in names:
            s = str(Path(n).resolve())
            if s not in known:
                new.append(s)
                known.add(s)
        self.sources_changed.emit(new)

    def _remove(self) -> None:
        p = self.project
        sel = self.grid.selectedItems()
        if p is None or not sel:
            return
        drop = {it.data(Qt.ItemDataRole.UserRole) for it in sel}
        if not ask(self, "Bỏ ảnh", f"Bỏ {len(drop)} ảnh khỏi dự án? (File ảnh gốc không bị xóa)", "Bỏ ảnh"):
            return
        self.sources_changed.emit([s for s in p.sources if s not in drop])

    def _open_sources(self) -> None:
        if self.project and self.project.sources:
            reveal_in_explorer(Path(self.project.sources[0]))

    def _check(self) -> None:
        p = self.project
        if p is None:
            return
        self.b_check.setEnabled(False)
        self.info.setText("Đang kiểm tra chất lượng ảnh…")
        root = p.root
        sources = [Path(s) for s in p.sources]

        def prog(f, m):
            call_in_gui(lambda: self.info.setText(f"Đang kiểm tra… {int(f * 100)} %"))

        def work():
            rep = analyze_set(sources, progress=prog)
            logs = root / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            (logs / "photo_report.json").write_text(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
            return rep

        def done(rep):
            self.b_check.setEnabled(True)
            if self.project is None or self.project.root != root:
                return
            self._load_issues()
            self._update_info()
            self._load_thumbs()
            lines = [f"• {w}" for w in rep.warnings]
            flagged = [ph for ph in rep.photos if ph.issues]
            lines += [f"• {ph.name}: {'; '.join(ph.issues)}" for ph in flagged[:25]]
            if len(flagged) > 25:
                lines.append(f"… và {len(flagged) - 25} ảnh khác")
            if rep.duplicates:
                lines.append(f"• {len(rep.duplicates)} cặp ảnh gần như trùng nhau")
            info(self, "Kết quả kiểm tra ảnh", "\n".join(lines) if lines else "Không phát hiện vấn đề. ✔")

        def fail(exc):
            self.b_check.setEnabled(True)
            show_error(self, "Lỗi", f"Không kiểm tra được ảnh: {exc}")

        run_async(work, done, fail)

    def _advanced(self) -> None:
        p = self.project
        if p is None:
            return
        dlg = AdvancedOptionsDialog(self.panel.options(), self)
        if dlg.exec():
            opts = dlg.options()
            self.panel.set_options(opts)
            self.options_changed.emit(opts)


# ====================================================================== thẻ Xử lý


class ProcessTab(QWidget):
    stop_clicked = Signal()
    rerun_from = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.overall = QProgressBar()
        self.overall.setRange(0, 1000)
        self.overall.setFormat("%p %")
        self.status = QLabel("")
        self.status.setObjectName("subtitle")
        top.addWidget(self.overall, 2)
        top.addWidget(self.status, 3)
        lay.addLayout(top)
        self.step_bar = QProgressBar()
        self.step_bar.setRange(0, 1000)
        self.step_bar.setTextVisible(False)
        self.step_bar.setMaximumHeight(8)
        lay.addWidget(self.step_bar)
        split = QSplitter(Qt.Orientation.Vertical)
        upper = QWidget()
        ul = QHBoxLayout(upper)
        ul.setContentsMargins(0, 0, 0, 0)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Bước", "Trạng thái", "Thời gian", "Kết quả"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.rows: dict[str, QTreeWidgetItem] = {}
        for i, s in enumerate(STEPS):
            it = QTreeWidgetItem([f"{i + 1:2d}. {s.title}", "", "", ""])
            self.tree.addTopLevelItem(it)
            self.rows[s.id] = it
        ul.addWidget(self.tree, 3)
        wbox = QVBoxLayout()
        wbox.addWidget(QLabel("Cảnh báo:"))
        self.warnings = QListWidget()
        self.warnings.setWordWrap(True)
        wbox.addWidget(self.warnings)
        wrap = QWidget()
        wrap.setLayout(wbox)
        ul.addWidget(wrap, 2)
        split.addWidget(upper)
        self.log = QPlainTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(4000)
        self.log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        split.addWidget(self.log)
        split.setSizes([330, 260])
        lay.addWidget(split, 1)
        bottom = QHBoxLayout()
        self.b_stop = QPushButton("■  Dừng")
        self.b_stop.setObjectName("danger")
        self.rerun_combo = QComboBox()
        for s in STEPS:
            self.rerun_combo.addItem(s.title, s.id)
        self.b_rerun = QPushButton("Chạy lại từ bước này")
        self.b_logs = QPushButton("Thư mục nhật ký")
        bottom.addWidget(self.b_stop)
        bottom.addStretch(1)
        bottom.addWidget(QLabel("Chạy lại từ:"))
        bottom.addWidget(self.rerun_combo)
        bottom.addWidget(self.b_rerun)
        bottom.addWidget(self.b_logs)
        lay.addLayout(bottom)
        self.b_stop.clicked.connect(self.stop_clicked.emit)
        self.b_rerun.clicked.connect(lambda: self.rerun_from.emit(self.rerun_combo.currentData()))
        self.logs_dir: Path | None = None
        self.b_logs.clicked.connect(lambda: self.logs_dir and open_path(self.logs_dir))

    def show_project(self, p: Project | None, state: str, buffered: list[str] | None) -> None:
        self.logs_dir = p.logs_dir if p else None
        self.b_stop.setEnabled(state in ("running", "queued"))
        self.b_rerun.setEnabled(p is not None and state == "")
        self.b_logs.setEnabled(p is not None)
        self.warnings.clear()
        self.log.clear()
        if p is None:
            for it in self.rows.values():
                for c in (1, 2, 3):
                    it.setText(c, "")
            self.overall.setValue(0)
            self.status.setText("")
            return
        for sid, it in self.rows.items():
            self.set_step(sid, p.steps[sid].status, p.steps[sid].seconds, p.steps[sid].message)
        for w in p.warnings:
            self.add_warning(w)
        self.overall.setValue(int(overall_fraction(p) * 1000))
        self.step_bar.setValue(0)
        self.status.setText(p.message or STATUS_LABELS.get(p.status, p.status))
        if buffered:
            self.log.setPlainText("\n".join(buffered))
        else:
            self.log.setPlainText(self._tail_logs(p))
        self.log.moveCursor(self.log.textCursor().MoveOperation.End)

    @staticmethod
    def _tail_logs(p: Project, n: int = 300) -> str:
        if not p.logs_dir.is_dir():
            return ""
        def mtime(f: Path) -> float:
            try:
                return f.stat().st_mtime
            except OSError:
                return 0.0

        logs = sorted(p.logs_dir.glob("*.log"), key=mtime)
        if not logs:
            return ""
        last = logs[-1]
        try:
            lines = last.read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
        except OSError:
            return ""
        return f"— Nhật ký gần nhất: {last.name} —\n" + "\n".join(lines)

    def set_step(self, sid: str, status: str, seconds: float, message: str) -> None:
        it = self.rows.get(sid)
        if it is None:
            return
        sym = STATUS_SYMBOLS.get(status, "")
        it.setText(1, f"{sym} {STEP_STATUS_VI.get(status, status)}")
        it.setForeground(1, QColorCache.get(STATUS_COLORS.get(status, "#555")))
        it.setText(2, fmt_duration(seconds) if seconds and status not in ("pending", "running") else "")
        it.setText(3, message or "")
        it.setToolTip(3, message or "")
        if status == "running":
            self.tree.scrollToItem(it)

    def add_warning(self, text: str) -> None:
        for i in range(self.warnings.count()):
            if self.warnings.item(i).text() == text:
                return
        self.warnings.addItem(QListWidgetItem("⚠ " + text))

    def append_log(self, lines: list[str]) -> None:
        bar = self.log.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        self.log.appendPlainText("\n".join(lines))
        if at_end:
            bar.setValue(bar.maximum())


class QColorCache:
    _cache: dict = {}

    @classmethod
    def get(cls, color: str):
        from PySide6.QtGui import QBrush, QColor

        if color not in cls._cache:
            cls._cache[color] = QBrush(QColor(color))
        return cls._cache[color]


# ====================================================================== thẻ Mô hình 3D


class ModelTab(QWidget):
    def __init__(self, gl_mode: str, parent=None) -> None:
        super().__init__(parent)
        self.gl_mode = gl_mode
        self.gl_failed = gl_mode == "off"
        self.viewer = None
        self.loader = None
        self._loaded_key: str | None = None
        self._wanted: tuple[Path | None, str, Path | None] = (None, "", None)
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.mode_group = QButtonGroup(self)
        self.mode_buttons = {}
        for key, label in (("texture", "Texture"), ("shaded", "Đất sét"), ("wire", "Khung lưới"),
                           ("points", "Điểm")):
            b = QToolButton()
            b.setText(label)
            b.setCheckable(True)
            self.mode_group.addButton(b)
            self.mode_buttons[key] = b
            bar.addWidget(b)
            b.clicked.connect(lambda _=False, k=key: self.viewer and self.viewer.set_mode(k))
        self.mode_buttons["texture"].setChecked(True)
        self.b_grid = QToolButton()
        self.b_grid.setText("Lưới nền")
        self.b_grid.setCheckable(True)
        self.b_grid.setChecked(True)
        self.b_grid.toggled.connect(lambda on: self.viewer and self.viewer.set_grid(on))
        self.b_reset = QToolButton()
        self.b_reset.setText("Góc nhìn ban đầu")
        self.b_reset.clicked.connect(lambda: self.viewer and self.viewer.reset_view())
        self.b_shot = QToolButton()
        self.b_shot.setText("Chụp ảnh…")
        self.b_shot.clicked.connect(self._screenshot)
        self.b_open = QToolButton()
        self.b_open.setText("Mở file 3D khác…")
        self.b_open.clicked.connect(self._open_other)
        bar.addSpacing(12)
        for b in (self.b_grid, self.b_reset, self.b_shot, self.b_open):
            bar.addWidget(b)
        bar.addStretch(1)
        bar.addWidget(hint_label("Chuột trái: xoay · phải/giữa: kéo · lăn: phóng to · nháy đúp: đặt lại", False))
        lay.addLayout(bar)
        self.stack = QStackedWidget()
        self.placeholder = QLabel("Chưa có mô hình — bấm «Dựng 3D» ở thẻ Ảnh.")
        self.placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder.setWordWrap(True)
        self.placeholder.setStyleSheet("background:#eef1f5; border-radius:6px; color:#5f6b7a; font-size:11pt;")
        self.stack.addWidget(self.placeholder)
        lay.addWidget(self.stack, 1)
        self.info = QLabel("")
        self.info.setObjectName("subtitle")
        lay.addWidget(self.info)
        self._preview_pix: QPixmap | None = None

    # ------------------------------------------------------------------
    def _ensure_viewer(self) -> bool:
        if self.gl_failed:
            return False
        if self.viewer is None:
            from .viewer import MeshLoader, ModelViewer

            self.viewer = ModelViewer()
            self.viewer.gl_failed.connect(self._on_gl_failed)
            self.viewer.info_changed.connect(self.info.setText)
            self.stack.addWidget(self.viewer)
            self.loader = MeshLoader()
            self.loader.loaded.connect(self._on_loaded)
        return True

    def set_model(self, model: Path | None, units: str = "", preview: Path | None = None) -> None:
        self._wanted = (model, units, preview)
        if self.isVisible():
            self._apply()

    def showEvent(self, e) -> None:  # noqa: N802
        super().showEvent(e)
        self._apply()

    def _apply(self) -> None:
        model, units, preview = self._wanted
        try:
            mtime = model.stat().st_mtime_ns if model else 0
        except OSError:  # file đang được ghi lại
            mtime = 0
        key = f"{model}|{mtime}"
        if key == self._loaded_key:
            return
        self._loaded_key = key
        if model is None or not model.exists():
            self._show_placeholder("Chưa có mô hình — bấm «Dựng 3D» ở thẻ Ảnh.", None)
            if self.viewer:
                self.viewer.clear()
            return
        if not self._ensure_viewer():
            self._show_placeholder(self._gl_message(), preview)
            return
        self._show_placeholder(f"Đang tải mô hình {model.name}…", None)
        self.loader.load(model, units, key=key)

    def _on_loaded(self, data, error: str, key: str = "") -> None:
        if key != self._loaded_key:  # kết quả của lần tải cũ (đã chuyển sang dự án khác)
            return
        if error:
            self._show_placeholder(error, self._wanted[2])
            return
        if self.viewer is None or self.gl_failed:
            return
        self.viewer.set_view_data(data)
        self.stack.setCurrentWidget(self.viewer)
        for k, b in self.mode_buttons.items():
            if b.isChecked():
                self.viewer.set_mode(k)
        self.viewer.setFocus()

    def _on_gl_failed(self, msg: str) -> None:
        self.gl_failed = True
        self._show_placeholder(self._gl_message(msg), self._wanted[2])

    def _gl_message(self, detail: str = "") -> str:
        if self.gl_mode == "off":
            return "Khung xem 3D đang tắt (Cài đặt → Hiển thị). Ảnh xem trước:"
        return ("Không khởi tạo được OpenGL để xem 3D" + (f" ({detail})" if detail else "") +
                ".\nVào Cài đặt → Hiển thị → chọn «OpenGL phần mềm», rồi khởi động lại. Ảnh xem trước:")

    def _show_placeholder(self, text: str, preview: Path | None) -> None:
        if preview is not None and preview.is_file():
            pix = QPixmap(str(preview))
            self.placeholder.setPixmap(pix.scaled(720, 720, Qt.AspectRatioMode.KeepAspectRatio,
                                                  Qt.TransformationMode.SmoothTransformation))
            self.placeholder.setToolTip(text)
            self.info.setText(text)
        else:
            self.placeholder.setPixmap(QPixmap())
            self.placeholder.setText(text)
        self.stack.setCurrentWidget(self.placeholder)

    def _screenshot(self) -> None:
        if self.viewer is None or self.stack.currentWidget() is not self.viewer:
            return
        model = self._wanted[0]
        default = str((model.parent / f"{model.stem}_anh.png") if model else Path.home() / "render3d.png")
        name, _ = QFileDialog.getSaveFileName(self, "Lưu ảnh chụp", default, "PNG (*.png);;JPEG (*.jpg)")
        if name:
            self.viewer.screenshot(Path(name))

    def _open_other(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Mở file 3D", str(Path.home()),
                                              "Mô hình 3D (*.glb *.obj *.ply *.stl)")
        if name:
            self.set_model(Path(name), "", None)


# ====================================================================== thẻ Kết quả


class ResultsTab(QWidget):
    export_clicked = Signal()
    clean_clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.project: Project | None = None
        lay = QHBoxLayout(self)
        left = QVBoxLayout()
        self.summary = QTextBrowser()
        self.summary.setOpenLinks(False)
        left.addWidget(self.summary, 1)
        lay.addLayout(left, 3)
        right = QVBoxLayout()
        right.addWidget(QLabel("File kết quả (nháy đúp để mở):"))
        self.files = QTableWidget(0, 2)
        self.files.setHorizontalHeaderLabels(["Tên file", "Dung lượng"])
        self.files.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.files.verticalHeader().setVisible(False)
        self.files.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.files.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        right.addWidget(self.files, 1)
        grid = QHBoxLayout()
        self.b_folder = QPushButton("Mở thư mục kết quả")
        self.b_report = QPushButton("Mở báo cáo")
        grid.addWidget(self.b_folder)
        grid.addWidget(self.b_report)
        right.addLayout(grid)
        grid2 = QHBoxLayout()
        self.b_export = QPushButton("Xuất lại / đổi kích thước…")
        self.b_copy = QPushButton("Sao chép kết quả tới…")
        grid2.addWidget(self.b_export)
        grid2.addWidget(self.b_copy)
        right.addLayout(grid2)
        self.disk = hint_label("")
        right.addWidget(self.disk)
        self.b_clean = QPushButton("Dọn file trung gian (giữ kết quả)")
        right.addWidget(self.b_clean)
        lay.addLayout(right, 2)
        self.b_folder.clicked.connect(lambda: self.project and open_path(self.project.output_dir))
        self.b_report.clicked.connect(lambda: self.project and open_path(self.project.output_dir / "report.html"))
        self.b_export.clicked.connect(self.export_clicked.emit)
        self.b_copy.clicked.connect(self._copy)
        self.b_clean.clicked.connect(self.clean_clicked.emit)
        self.files.cellDoubleClicked.connect(self._open_file)

    def show_project(self, p: Project | None, editable: bool) -> None:
        self.project = p
        self.files.setRowCount(0)
        has_out = bool(p and p.output_files())
        for b in (self.b_folder, self.b_report, self.b_copy):
            b.setEnabled(has_out)
        self.b_export.setEnabled(bool(p and editable and p.steps["texture"].status == "done"))
        self.b_clean.setEnabled(bool(p and editable and p.status == "done"))
        if p is None:
            self.summary.setHtml("")
            self.disk.setText("")
            return
        rows = "".join(f"<tr><td style='padding:3px 12px 3px 0;color:#5f6b7a'>{html.escape(a)}</td>"
                       f"<td><b>{html.escape(b)}</b></td></tr>" for a, b in summary_rows(p))
        warn = "".join(f"<li>{html.escape(w)}</li>" for w in p.warnings)
        preview = p.output_dir / "preview.png"
        img = f"<p><img src='{preview.as_uri()}' width='360'></p>" if preview.is_file() else ""
        status = p.message or STATUS_LABELS.get(p.status, p.status)
        self.summary.setHtml(
            f"<h2 style='margin:0'>{html.escape(p.name)}</h2><p style='color:#5f6b7a'>{html.escape(status)}</p>"
            f"<table>{rows}</table>{img}"
            + (f"<h3>Cảnh báo</h3><ul>{warn}</ul>" if warn else ""))
        for f in p.output_files():
            try:
                size = f.stat().st_size
            except OSError:  # vừa bị xóa/ghi lại bởi lần xuất đang chạy → bỏ qua, lần làm mới sau sẽ có
                continue
            r = self.files.rowCount()
            self.files.insertRow(r)
            it = QTableWidgetItem(f.name)
            it.setData(Qt.ItemDataRole.UserRole, str(f))
            self.files.setItem(r, 0, it)
            self.files.setItem(r, 1, QTableWidgetItem(fmt_bytes(size)))
        self.disk.setText("Đang tính dung lượng dự án…")
        root = p.root
        run_async(p.disk_usage_bytes,
                  lambda n: self.project and self.project.root == root and
                  self.disk.setText(f"Dung lượng dự án: {fmt_bytes(n)} (gồm ảnh đã chuẩn hóa và file trung gian)"))

    def _open_file(self, row: int, _col: int) -> None:
        it = self.files.item(row, 0)
        if it is not None:
            open_path(Path(it.data(Qt.ItemDataRole.UserRole)))

    def _copy(self) -> None:
        p = self.project
        if p is None:
            return
        d = QFileDialog.getExistingDirectory(self, "Chọn nơi lưu kết quả", str(Path.home()))
        if not d:
            return
        target = Path(d) / p.output_basename
        n = 1
        while target.exists():
            n += 1
            target = Path(d) / f"{p.output_basename} ({n})"

        def done(_):
            info(self, "Đã sao chép", f"Đã sao chép kết quả tới:\n{target}")
            open_path(target)

        run_async(lambda: shutil.copytree(p.output_dir, target), done,
                  lambda e: show_error(self, "Lỗi", f"Không sao chép được: {e}"))


# ====================================================================== cửa sổ chính


class MainWindow(QMainWindow):
    def __init__(self, settings: AppSettings, gl_mode: str = "auto", startup_checks: bool = True) -> None:
        super().__init__()
        self.settings = settings
        self.gl_mode = gl_mode
        self.jobs = JobQueue(settings, self)
        self.project: Project | None = None
        self._log_buffers: dict[str, collections.deque] = {}
        self._run_started: dict[str, float] = {}
        self._progress: dict[str, tuple[str, float]] = {}
        self.setWindowTitle(APP_TITLE)
        self.setWindowIcon(app_icon())
        self.resize(1360, 860)
        self.setAcceptDrops(True)
        self._build_ui()
        self._connect_jobs()
        if settings.window_geometry:
            try:
                self.restoreGeometry(bytes.fromhex(settings.window_geometry))
            except ValueError:
                pass
        self.refresh_projects()
        self._clock = QTimer(self)
        self._clock.timeout.connect(self._tick)
        self._clock.start(1000)
        if startup_checks:  # tắt khi tự kiểm tra (--selftest) để không có hộp thoại chặn
            QTimer.singleShot(300, self._startup_checks)

    # ------------------------------------------------------------------ dựng giao diện
    def _build_ui(self) -> None:
        tb = self.addToolBar("Chính")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)

        def act(text, slot, shortcut=None, tip=""):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setToolTip(tip)
            tb.addAction(a)
            return a

        act("＋ Hiện vật mới", self.new_project, "Ctrl+N", "Tạo dự án từ thư mục ảnh (Ctrl+N)")
        act("Nhập hàng loạt", self.batch_import, None, "Mỗi thư mục con là một hiện vật")
        tb.addSeparator()
        self.a_build = act("▶ Dựng 3D", self.build_current, "F5")
        self.a_stop = act("■ Dừng", self.stop_current, None, "Dừng hiện vật đang dựng (có thể chạy tiếp sau)")
        self.a_stop_all = act("Dừng tất cả", self.stop_all, None, "Dừng và xóa hàng đợi")
        tb.addSeparator()
        act("Cài đặt", self.open_settings)
        act("Công cụ", self.open_tools)
        act("Hướng dẫn chụp ảnh", lambda: GuideDialog(self).exec())
        act("Giới thiệu", lambda: AboutDialog(self._gl_info(), self).exec())

        split = QSplitter()
        # --- danh sách dự án
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(6, 6, 0, 6)
        head = QLabel("Hiện vật")
        head.setObjectName("title")
        ll.addWidget(head)
        self.search = QComboBox()
        self.search.addItems(["Tất cả", "Đang dựng / chờ", "Hoàn tất", "Lỗi / đã dừng", "Chưa dựng"])
        self.search.currentIndexChanged.connect(lambda _: self.refresh_projects())
        ll.addWidget(self.search)
        self.list = QListWidget()
        self.list.setObjectName("projectList")
        self.list.setIconSize(QSize(56, 56))
        self.list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list.customContextMenuRequested.connect(self._list_menu)
        self.list.currentItemChanged.connect(self._on_select)
        ll.addWidget(self.list, 1)
        row = QHBoxLayout()
        b_new = QPushButton("＋ Mới")
        b_new.clicked.connect(self.new_project)
        b_del = QPushButton("Xóa")
        b_del.clicked.connect(self.delete_project)
        row.addWidget(b_new)
        row.addWidget(b_del)
        ll.addLayout(row)
        split.addWidget(left)
        # --- chi tiết
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(6, 6, 6, 6)
        hrow = QHBoxLayout()
        self.title = QLabel("Chưa chọn hiện vật")
        self.title.setObjectName("title")
        self.b_rename = QToolButton()
        self.b_rename.setText("Đổi tên")
        self.b_rename.clicked.connect(self.rename_project)
        self.state_label = QLabel("")
        self.state_label.setObjectName("subtitle")
        hrow.addWidget(self.title)
        hrow.addWidget(self.b_rename)
        hrow.addStretch(1)
        hrow.addWidget(self.state_label)
        rl.addLayout(hrow)
        self.tabs = QTabWidget()
        self.photos = PhotosTab()
        self.process = ProcessTab()
        self.model = ModelTab(self.gl_mode)
        self.results = ResultsTab()
        self.tabs.addTab(self.photos, "Ảnh")
        self.tabs.addTab(self.process, "Xử lý")
        self.tabs.addTab(self.model, "Mô hình 3D")
        self.tabs.addTab(self.results, "Kết quả")
        rl.addWidget(self.tabs, 1)
        split.addWidget(right)
        split.setSizes([300, 1060])
        split.setStretchFactor(1, 1)
        self.setCentralWidget(split)

        self.photos.options_changed.connect(self._options_changed)
        self.photos.sources_changed.connect(self._sources_changed)
        self.photos.build_clicked.connect(self.build_current)
        self.process.stop_clicked.connect(self.stop_selected)
        self.process.rerun_from.connect(self.rerun_from)
        self.results.export_clicked.connect(self.reexport)
        self.results.clean_clicked.connect(self.clean_intermediate)

        sb = self.statusBar()
        self.sb_gpu = QLabel("GPU: …")
        self.sb_tools = QLabel("")
        self.sb_disk = QLabel("")
        self.sb_queue = QLabel("")
        for w in (self.sb_queue, self.sb_tools, self.sb_gpu, self.sb_disk):
            sb.addPermanentWidget(w)

    def _connect_jobs(self) -> None:
        j = self.jobs
        j.project_started.connect(self._job_started)
        j.step_started.connect(self._job_step_started)
        j.step_progress.connect(self._job_step_progress)
        j.step_finished.connect(self._job_step_finished)
        j.log_lines.connect(self._job_log)
        j.warning.connect(self._job_warning)
        j.project_finished.connect(self._job_finished)
        j.queue_changed.connect(self._update_queue_label)

    # ------------------------------------------------------------------ danh sách dự án
    def refresh_projects(self, select: Path | None = None) -> None:
        current = select or (self.project.root if self.project else None)
        projects = list_projects(self.settings.projects_dir)
        flt = self.search.currentIndex()
        self.list.blockSignals(True)
        self.list.clear()
        chosen = None
        for p in projects:
            state = self.jobs.state_of(p.root)
            status = state or p.status
            if flt == 1 and status not in ("running", "queued"):
                continue
            if flt == 2 and status != "done":
                continue
            if flt == 3 and status not in ("failed", "cancelled"):
                continue
            if flt == 4 and status not in ("new",):
                continue
            it = QListWidgetItem()
            it.setData(Qt.ItemDataRole.UserRole, str(p.root))
            self._decorate_item(it, p, status)
            self.list.addItem(it)
            if current and p.root == Path(current):
                chosen = it
        self.list.blockSignals(False)
        if chosen is not None:
            self.list.setCurrentItem(chosen)
        elif self.list.count() and self.project is None:
            self.list.setCurrentRow(0)
        elif self.list.count() == 0:
            self._show_project(None)
        self._load_list_icons()
        self._update_queue_label()

    def _decorate_item(self, it: QListWidgetItem, p: Project, status: str) -> None:
        label = STATUS_LABELS.get(status, status)
        extra = ""
        if status == "running" and str(p.root) in self._progress:
            extra = f" · {int(self._progress[str(p.root)][1] * 100)} %"
        elif status == "done" and p.stats.get("total_seconds"):
            extra = f" · {fmt_duration(p.stats['total_seconds'])}"
        it.setText(f"{p.name}\n{STATUS_SYMBOLS.get(status, '')} {label}{extra} · {len(p.sources)} ảnh")
        it.setToolTip(f"{p.name}\n{p.root}\n{p.message}")
        if it.icon().isNull():
            it.setIcon(status_badge(status, 40))

    def _load_list_icons(self) -> None:
        jobs = []
        for i in range(self.list.count()):
            it = self.list.item(i)
            root = Path(it.data(Qt.ItemDataRole.UserRole))
            jobs.append(str(root))

        def work():
            out = []
            for key in jobs:
                root = Path(key)
                src = root / "output" / "preview.png"
                if not src.is_file():
                    imgs = sorted((root / "images").glob("*.jpg"))[:1] or sorted((root / "images").glob("*/*.jpg"))[:1]
                    src = imgs[0] if imgs else None
                if src is None:
                    try:
                        p = Project.load(root)
                        src = Path(p.sources[0]) if p.sources else None
                    except Exception:  # noqa: BLE001
                        src = None
                if src is None or not src.is_file():
                    continue
                try:
                    out.append((key, _pil_to_qimage(_thumbnail(src, root / "thumbs", 112))))
                except Exception:  # noqa: BLE001
                    continue
            return out

        def done(results):
            icons = dict(results)
            for i in range(self.list.count()):
                it = self.list.item(i)
                q = icons.get(it.data(Qt.ItemDataRole.UserRole))
                if q is not None:
                    it.setIcon(QPixmap.fromImage(q))

        run_async(work, done)

    def _item_for(self, root: str) -> QListWidgetItem | None:
        for i in range(self.list.count()):
            it = self.list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == root:
                return it
        return None

    def _refresh_item(self, root: str) -> None:
        it = self._item_for(root)
        if it is None:
            return
        try:
            p = Project.load(Path(root))
        except Exception:  # noqa: BLE001
            return
        self._decorate_item(it, p, self.jobs.state_of(p.root) or p.status)

    def _on_select(self, cur: QListWidgetItem | None, _prev=None) -> None:
        if cur is None:
            self._show_project(None)
            return
        try:
            p = Project.load(Path(cur.data(Qt.ItemDataRole.UserRole)))
        except Exception as exc:  # noqa: BLE001
            show_error(self, "Lỗi", f"Không mở được dự án: {exc}")
            return
        self._show_project(p)

    def _editable(self, p: Project | None) -> bool:
        return p is not None and self.jobs.state_of(p.root) == ""

    def _show_project(self, p: Project | None, reload_thumbs: bool = True) -> None:
        self.project = p
        editable = self._editable(p)
        state = self.jobs.state_of(p.root) if p else ""
        self.title.setText(p.name if p else "Chưa chọn hiện vật")
        self.b_rename.setEnabled(editable)
        status = state or (p.status if p else "")
        self.state_label.setText(STATUS_LABELS.get(status, "") if p else "")
        self.photos.set_project(p, editable, reload_thumbs)
        self._update_build_hint()
        buf = list(self._log_buffers.get(str(p.root), [])) if p and state == "running" else None
        self.process.show_project(p, state, buf)
        if p and state == "running" and str(p.root) in self._progress:
            sid, frac = self._progress[str(p.root)]
            self.process.overall.setValue(int(overall_fraction(p, sid, frac) * 1000))
        if p is not None:
            units = (p.stats.get("model") or {}).get("units", "")
            self.model.set_model(p.primary_model(), units, p.output_dir / "preview.png")
        else:
            self.model.set_model(None)
        self.results.show_project(p, editable)
        self._update_actions()

    def _update_build_hint(self) -> None:
        p = self.project
        if p is None:
            self.photos.set_build_hint("")
            return
        state = self.jobs.state_of(p.root)
        if state == "running":
            text = "Đang dựng — xem tiến độ ở thẻ Xử lý."
        elif state == "queued":
            text = "Đang chờ trong hàng đợi."
        elif p.is_complete():
            text = "Đã dựng xong. Đổi thiết lập rồi bấm Dựng 3D để dựng lại (chỉ chạy lại các bước bị ảnh hưởng)."
        elif p.first_pending_step() != "prepare" and p.status in ("failed", "cancelled"):
            text = "Bấm Dựng 3D để chạy tiếp từ bước dở dang."
        else:
            text = "Có thể đóng cửa sổ Remote Desktop (Disconnect) khi đang dựng; đừng Sign out."
        self.photos.set_build_hint(text)

    def _update_actions(self) -> None:
        p = self.project
        self.a_build.setEnabled(bool(p and self._editable(p) and len(p.sources) >= 3))
        self.a_stop.setEnabled(self.jobs.current is not None)
        self.a_stop_all.setEnabled(self.jobs.is_busy())

    # ------------------------------------------------------------------ chỉnh sửa dự án
    def _options_changed(self, opts: PipelineOptions) -> None:
        p = self.project
        if p is None or not self._editable(p):
            return
        p.options = opts
        p.save()
        self.photos._update_info()

    def _sources_changed(self, sources: list) -> None:
        p = self.project
        if p is None or not self._editable(p):
            return
        p.sources = list(sources)
        p.save()
        self._refresh_item(str(p.root))
        self._show_project(p)

    def rename_project(self) -> None:
        p = self.project
        if p is None or not self._editable(p):
            return
        name, ok = QInputDialog.getText(self, "Đổi tên hiện vật", "Tên mới:", text=p.name)
        name = name.strip()
        if not ok or not name or name == p.name:
            return
        p.name = name
        had_output = bool(p.outputs)
        if had_output:
            p.steps["export"] = StepState()
            p.status = "cancelled"
        p.save()
        self._refresh_item(str(p.root))
        self._show_project(p, reload_thumbs=False)
        if had_output and ask(self, "Đổi tên", "Xuất lại file kết quả với tên mới ngay bây giờ?", "Xuất lại", "Để sau"):
            self.jobs.enqueue([p.root])

    def delete_project(self) -> None:
        p = self.project
        if p is None:
            return
        if not self._editable(p):
            info(self, "Đang dựng", "Không xóa được dự án đang dựng hoặc đang chờ. Hãy dừng trước.")
            return
        if not ask(self, "Xóa hiện vật",
                   f"Xóa dự án «{p.name}» cùng toàn bộ kết quả trong thư mục làm việc?\n{p.root}\n\n"
                   "Ảnh gốc của bạn không bị xóa.", "Xóa", "Hủy"):
            return
        root = p.root
        self.project = None
        run_async(lambda: shutil.rmtree(root, ignore_errors=True), lambda _: self.refresh_projects())

    def duplicate_project(self) -> None:
        p = self.project
        if p is None:
            return
        name, ok = QInputDialog.getText(self, "Nhân bản", "Tên dự án mới (dùng cùng bộ ảnh):", text=f"{p.name} (2)")
        if not ok or not name.strip():
            return
        newp = Project.create(self.settings.projects_dir, name.strip(), [Path(s) for s in p.sources],
                              replace(p.options))
        self.refresh_projects(select=newp.root)

    def _list_menu(self, pos) -> None:
        it = self.list.itemAt(pos)
        if it is None:
            return
        self.list.setCurrentItem(it)
        m = QMenu(self)
        m.addAction("Mở thư mục dự án", lambda: self.project and open_path(self.project.root))
        m.addAction("Đổi tên…", self.rename_project)
        m.addAction("Nhân bản (thử thiết lập khác)…", self.duplicate_project)
        m.addSeparator()
        m.addAction("Dựng 3D", self.build_current)
        if self.project and self.jobs.state_of(self.project.root) == "queued":
            m.addAction("Bỏ khỏi hàng đợi", lambda: self.jobs.remove(self.project.root) and self.refresh_projects())
        m.addSeparator()
        m.addAction("Xóa…", self.delete_project)
        m.exec(self.list.mapToGlobal(pos))

    # ------------------------------------------------------------------ tạo dự án
    def new_project(self, files: list[Path] | None = None) -> None:
        if not self._check_workspace():
            return
        dlg = NewProjectDialog(self.settings, self, files=files if isinstance(files, list) else None)
        if not dlg.exec():
            return
        self.settings.save()
        name, files, opts, run_now = dlg.result_values()
        p = Project.create(self.settings.projects_dir, name, files, opts)
        self.refresh_projects(select=p.root)
        if run_now:
            self.build_current()

    def batch_import(self) -> None:
        if not self._check_workspace():
            return
        dlg = BatchImportDialog(self.settings, self)
        if not dlg.exec():
            return
        self.settings.save()
        opts = dlg.panel.options()
        created = [Project.create(self.settings.projects_dir, name, files, replace(opts))
                   for name, files in dlg.selected()]
        if not created:
            return
        self.refresh_projects(select=created[0].root)
        if dlg.run_now and self._check_tools():
            self.jobs.enqueue([p.root for p in created])
            self.refresh_projects(select=created[0].root)

    def dragEnterEvent(self, e) -> None:  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:  # noqa: N802
        paths_ = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        files: list[Path] = []
        for p in paths_:
            if p.is_dir():
                files += list_images(p) or list_images(p, recursive=True)
            elif p.suffix.lower() in SUPPORTED_EXTS:
                files.append(p)
        if files:
            self.new_project(files)

    # ------------------------------------------------------------------ chạy
    def _check_workspace(self) -> bool:
        problem = self.settings.validate_workspace()
        if problem:
            show_error(self, "Thư mục làm việc", problem + "\nHãy chọn lại trong Cài đặt.")
            self.open_settings()
            return self.settings.validate_workspace() is None
        return True

    def _check_tools(self) -> bool:
        tm = ToolManager(self.settings.tools_path)
        if tm.installed_variants("colmap") and tm.installed_variants("openmvs"):
            return True
        if ask(self, "Thiếu công cụ", "Chưa cài COLMAP/OpenMVS — công cụ dựng 3D. Tải về ngay?", "Mở trình tải",
               "Hủy"):
            self.open_tools()
        return bool(tm.installed_variants("colmap") and tm.installed_variants("openmvs"))

    def build_current(self) -> None:
        p = self.project
        if p is None or not self._editable(p):
            return
        if len(p.sources) < 3:
            show_error(self, "Thiếu ảnh", "Cần ít nhất 3 ảnh (khuyến nghị ≥ 20 ảnh chụp vòng quanh).")
            return
        if not self._check_workspace() or not self._check_tools():
            return
        mp = (p.stats.get("photos") or {}).get("megapixels", 20.0)
        need = estimate_disk_bytes(len(p.sources), mp, p.options)
        free = paths.free_space_bytes(self.settings.workspace)
        if free and free < need and not ask(
                self, "Ít dung lượng trống",
                f"Ổ làm việc còn {fmt_bytes(free)}, ước tính cần {fmt_bytes(need)}. Vẫn dựng?", "Vẫn dựng", "Hủy"):
            return
        self.jobs.enqueue([p.root])
        self._refresh_item(str(p.root))
        self._show_project(Project.load(p.root), reload_thumbs=False)
        self.tabs.setCurrentWidget(self.process)

    def rerun_from(self, step_id: str) -> None:
        p = self.project
        if p is None or not self._editable(p):
            return
        idx = [s.id for s in STEPS].index(step_id)
        if not ask(self, "Chạy lại", f"Chạy lại từ bước «{STEPS[idx].title}» trở đi?", "Chạy lại"):
            return
        p.reset_from(step_id)
        p.status = "cancelled"
        p.save()
        self.build_current()

    def reexport(self) -> None:
        p = self.project
        if p is None or not self._editable(p):
            return
        dlg = ExportDialog(p.options, self)
        if not dlg.exec():
            return
        p.options = dlg.options()
        p.steps["export"] = StepState()
        p.status = "cancelled"
        p.save()
        self.jobs.enqueue([p.root])
        self._show_project(Project.load(p.root), reload_thumbs=False)

    def clean_intermediate(self) -> None:
        p = self.project
        if p is None or not self._editable(p):
            return
        if not ask(self, "Dọn file trung gian",
                   "Xóa ảnh đã khử méo, đám mây điểm dày và các file trung gian khác?\n"
                   "Kết quả (thư mục output) được giữ nguyên. Nếu sau này đổi thiết lập, một số bước sẽ phải "
                   "chạy lại từ đầu.", "Dọn", "Hủy"):
            return
        root = p.root

        def work():
            for sub in ("dense", "mvs", "thumbs", "sfm/mask_images"):
                shutil.rmtree(root / sub, ignore_errors=True)
            return Project.load(root).disk_usage_bytes()

        run_async(work, lambda n: (info(self, "Đã dọn", f"Dung lượng dự án còn {fmt_bytes(n)}."),
                                   self._show_project(Project.load(root), reload_thumbs=False)))

    def stop_selected(self) -> None:
        p = self.project
        if p is None:
            return
        state = self.jobs.state_of(p.root)
        if state == "running":
            self.stop_current()
        elif state == "queued":
            self.jobs.remove(p.root)
            self.refresh_projects()

    def stop_current(self) -> None:
        if self.jobs.current:
            self.jobs.cancel_current()
            self.statusBar().showMessage("Đang dừng…", 5000)

    def stop_all(self) -> None:
        if self.jobs.is_busy() and ask(self, "Dừng tất cả", "Dừng hiện vật đang dựng và xóa hàng đợi?", "Dừng tất cả"):
            self.jobs.cancel_all()
            self.refresh_projects()

    # ------------------------------------------------------------------ sự kiện hàng đợi
    def _job_started(self, root: str) -> None:
        self._run_started[root] = time.monotonic()
        self._log_buffers[root] = collections.deque(maxlen=4000)
        self._progress[root] = ("prepare", 0.0)
        self._refresh_item(root)
        if self.project and str(self.project.root) == root:
            self._show_project(Project.load(Path(root)), reload_thumbs=False)

    def _job_step_started(self, root: str, sid: str, title: str) -> None:
        self._progress[root] = (sid, 0.0)
        if self.project and str(self.project.root) == root:
            self.process.set_step(sid, "running", 0, "")
            self.process.step_bar.setValue(0)

    def _job_step_progress(self, root: str, sid: str, frac: float, msg: str) -> None:
        self._progress[root] = (sid, frac)
        if self.project and str(self.project.root) == root:
            self.process.step_bar.setValue(int(frac * 1000))
            if msg:
                self.process.rows[sid].setText(3, msg)

    def _job_step_finished(self, root: str, sid: str, status: str, secs: float, msg: str) -> None:
        self._progress[root] = (sid, 1.0)
        if self.project and str(self.project.root) == root:
            self.process.set_step(sid, status, secs, msg)
            try:
                p = Project.load(Path(root))
                self.process.overall.setValue(int(overall_fraction(p) * 1000))
            except Exception:  # noqa: BLE001
                pass
        self._refresh_item(root)

    def _job_log(self, root: str, lines: list) -> None:
        buf = self._log_buffers.setdefault(root, collections.deque(maxlen=4000))
        buf.extend(lines)
        if self.project and str(self.project.root) == root:
            self.process.append_log(lines)

    def _job_warning(self, root: str, text: str) -> None:
        if self.project and str(self.project.root) == root:
            self.process.add_warning(text)

    def _job_finished(self, root: str, status: str, message: str) -> None:
        self._progress.pop(root, None)
        self._run_started.pop(root, None)
        self._refresh_item(root)
        self.setWindowTitle(APP_TITLE)
        try:
            name = Project.load(Path(root)).name
        except Exception:  # noqa: BLE001
            name = Path(root).name
        label = {"done": "✔ Hoàn tất", "failed": "✘ Lỗi", "cancelled": "■ Đã dừng"}.get(status, status)
        self.statusBar().showMessage(f"{label}: {name} — {message}", 15000)
        QApplication.alert(self, 0)
        if self.project and str(self.project.root) == root:
            p = Project.load(Path(root))
            self._show_project(p, reload_thumbs=False)
            if status == "done":
                self.tabs.setCurrentWidget(self.model)
            elif status == "failed":
                show_error(self, "Dựng 3D không thành công", message)
        self._update_actions()

    def _update_queue_label(self) -> None:
        q = self.jobs.queued()
        cur = self.jobs.current
        if cur:
            try:
                name = Project.load(Path(cur)).name
            except Exception:  # noqa: BLE001
                name = Path(cur).name
            txt = f"Đang dựng: {name}"
            if q:
                txt += f" · chờ: {len(q)}"
        else:
            txt = f"Hàng đợi: {len(q)}" if q else "Rảnh"
        self.sb_queue.setText(txt)
        self._update_actions()

    def _tick(self) -> None:
        cur = self.jobs.current
        if not cur or cur not in self._progress:
            return
        sid, frac = self._progress[cur]
        try:
            p = self.project if self.project and str(self.project.root) == cur else None
            if p is None:
                return
            pf = Project.load(Path(cur))
            total = overall_fraction(pf, sid, frac)
        except Exception:  # noqa: BLE001
            return
        elapsed = time.monotonic() - self._run_started.get(cur, time.monotonic())
        title = next((s.title for s in STEPS if s.id == sid), sid)
        idx = [s.id for s in STEPS].index(sid) + 1 if sid in [s.id for s in STEPS] else 0
        txt = f"Bước {idx}/{len(STEPS)}: {title} — {int(frac * 100)} % · đã chạy {fmt_duration(elapsed)}"
        if total > 0.05:
            remain = elapsed * (1 - total) / total
            txt += f" · còn khoảng {fmt_duration(remain)}"
        self.process.status.setText(txt)
        self.process.overall.setValue(int(total * 1000))
        self.setWindowTitle(f"[{int(total * 100)} %] {APP_TITLE}")
        self._refresh_item(cur)

    # ------------------------------------------------------------------ khởi động / hộp thoại
    def _gl_info(self) -> str:
        v = self.model.viewer
        return v.gl_info if v is not None else ""

    def _startup_checks(self) -> None:
        # dự án bị ngắt giữa chừng (mất điện, tắt ứng dụng) → đánh dấu đã dừng
        stale = []
        for p in list_projects(self.settings.projects_dir):
            if p.status in ("running", "queued"):
                p.status = "cancelled"
                p.message = "Bị ngắt giữa chừng — bấm Dựng 3D để chạy tiếp."
                p.save()
                stale.append(p)
        if stale:
            self.refresh_projects()
        problem = self.settings.validate_workspace()
        if problem:
            show_error(self, "Thư mục làm việc", problem + "\nHãy chọn thư mục làm việc (đường dẫn không dấu).")
            self.open_settings()
        tm = ToolManager(self.settings.tools_path)
        if not (tm.installed_variants("colmap") and tm.installed_variants("openmvs")):
            if ask(self, "Chào mừng", "Render3D cần tải công cụ dựng 3D COLMAP và OpenMVS (khoảng 150–580 MB). "
                                      "Mở trình tải công cụ?", "Mở trình tải", "Để sau"):
                self.open_tools()
        if stale and ask(self, "Chạy tiếp?",
                         f"{len(stale)} hiện vật đang dựng dở lần trước. Chạy tiếp ngay?", "Chạy tiếp", "Để sau"):
            self.jobs.enqueue([p.root for p in stale])
            self.refresh_projects()
        self._refresh_status_bar()

    def _refresh_status_bar(self) -> None:
        tm = ToolManager(self.settings.tools_path)
        st = tm.status()
        colmap = "+".join(v for v, ok in st["colmap"].items() if ok) or "thiếu"
        mvs = "+".join(v for v, ok in st["openmvs"].items() if ok) or "thiếu"
        self.sb_tools.setText(f"COLMAP: {colmap} · OpenMVS: {mvs}")
        free = paths.free_space_bytes(self.settings.workspace)
        self.sb_disk.setText(f"Ổ làm việc trống: {fmt_bytes(free)}")

        def show(gpu):
            if gpu is None:
                self.sb_gpu.setText("GPU: không có (CPU)")
            else:
                self.sb_gpu.setText(f"GPU: {gpu.label()}")
                self.sb_gpu.setToolTip("" if gpu.colmap_cuda_ok() else gpu.colmap_cuda_problem())

        if self.settings.compute == "cpu":
            self.sb_gpu.setText("Thiết bị: chỉ CPU")
        else:
            run_async(gpu_mod.best_gpu, show)

    def open_settings(self) -> None:
        old_ws = self.settings.workspace_dir
        old_gl = self.settings.opengl
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            if self.settings.workspace_dir != old_ws:
                self.project = None
                self.refresh_projects()
            if self.settings.opengl != old_gl:
                info(self, "Khởi động lại", "Thay đổi chế độ hiển thị 3D có hiệu lực sau khi khởi động lại Render3D.")
            self._refresh_status_bar()

    def open_tools(self) -> None:
        ToolsDialog(self.settings, self).exec()
        self._refresh_status_bar()

    def closeEvent(self, e) -> None:  # noqa: N802
        if self.jobs.is_busy():
            if not ask(self, "Đang dựng", "Đang dựng 3D. Dừng lại và thoát?\n(Lần sau có thể chạy tiếp từ bước dở dang.)",
                       "Dừng và thoát", "Không thoát"):
                e.ignore()
                return
            self.jobs.cancel_all()
            self.statusBar().showMessage("Đang dừng công cụ…")
            QApplication.processEvents()
            self.jobs.wait(20)
        self.settings.window_geometry = bytes(self.saveGeometry().data()).hex()
        try:
            self.settings.save()
        except OSError:
            pass
        super().closeEvent(e)
