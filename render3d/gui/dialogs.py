"""Các hộp thoại: tạo dự án, nhập hàng loạt, tùy chọn, cài đặt, công cụ, hướng dẫn chụp."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QLineEdit, QProgressBar, QPushButton, QScrollArea,
                               QSpinBox, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser,
                               QVBoxLayout, QWidget)

from .. import APP_TITLE, __version__, paths
from ..core import gpu as gpu_mod, vcrt
from ..core.errors import CancelledError
from ..core.images import list_images
from ..core.masks import MODELS as MASK_MODELS
from ..core.presets import EXPORT_FORMATS, PRESET_LABELS, SIZE_AXES, PipelineOptions, apply_preset, preset_options
from ..core.project import estimate_disk_bytes, slugify
from ..core.report import fmt_bytes
from ..core.settings import AppSettings
from ..core.tools import MANIFEST, ToolManager
from .common import ask, hint_label, info, open_path, show_error
from .worker import call_in_gui, run_async

PRESET_HELP = {
    "fast": "Ảnh thu nhỏ, khoảng 150 nghìn mặt, texture 4K. Để kiểm tra nhanh bộ ảnh.",
    "balanced": "Mặc định: khoảng 500 nghìn mặt, texture 8K. Phù hợp đa số hiện vật.",
    "high": "Giữ độ phân giải ảnh gốc, khoảng 1,5 triệu mặt, có tinh chỉnh lưới. Lâu hơn nhiều, cần nhiều RAM.",
}


# ====================================================================== khối tùy chọn dựng


class BuildOptionsPanel(QWidget):
    """Chế độ chất lượng, tách nền, kích thước thật, định dạng xuất."""

    changed = Signal()

    def __init__(self, parent=None, compact: bool = False) -> None:
        super().__init__(parent)
        self._options = PipelineOptions()
        self._loading = False
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.preset = QComboBox()
        for key, label in PRESET_LABELS.items():
            self.preset.addItem(label, key)
        self.preset_help = hint_label("")
        form.addRow("Chất lượng:", self.preset)
        form.addRow("", self.preset_help)

        self.masks = QCheckBox("Tách nền tự động")
        self.masks.setToolTip("Nên bật khi chụp hiện vật trên bàn xoay hoặc nền trơn: loại bỏ bàn, nền, "
                              "giúp mô hình sạch hơn. Lần đầu sẽ tải mô hình AI (~180 MB).")
        form.addRow("Nền ảnh:", self.masks)

        size_row = QHBoxLayout()
        self.size_cm = QDoubleSpinBox()
        self.size_cm.setRange(0, 100000)
        self.size_cm.setDecimals(1)
        self.size_cm.setSuffix(" cm")
        self.size_cm.setSpecialValueText("không biết")
        self.size_cm.setToolTip("Kích thước thật để mô hình có đúng tỉ lệ (đơn vị mét trong GLB/OBJ, mm trong STL).")
        self.size_axis = QComboBox()
        for key, label in SIZE_AXES.items():
            self.size_axis.addItem(label, key)
        size_row.addWidget(self.size_cm, 1)
        size_row.addWidget(self.size_axis, 1)
        form.addRow("Kích thước thật:", size_row)

        fmt_row = QGridLayout()
        self.formats: dict[str, QCheckBox] = {}
        for i, (key, label) in enumerate(EXPORT_FORMATS.items()):
            cb = QCheckBox(key.upper())
            cb.setToolTip(label)
            self.formats[key] = cb
            fmt_row.addWidget(cb, i // 2 if compact else 0, i % 2 if compact else i)
        form.addRow("Xuất file:", fmt_row)

        self.preset.currentIndexChanged.connect(self._on_preset)
        self.masks.toggled.connect(self._emit)
        self.size_cm.valueChanged.connect(self._emit)
        self.size_axis.currentIndexChanged.connect(self._emit)
        for cb in self.formats.values():
            cb.toggled.connect(self._emit)
        self.set_options(self._options)

    def set_options(self, opts: PipelineOptions) -> None:
        self._loading = True
        self._options = replace(opts)
        self.preset.setCurrentIndex(max(0, self.preset.findData(opts.preset)))
        self.preset_help.setText(PRESET_HELP.get(opts.preset, ""))
        self.masks.setChecked(opts.use_masks)
        self.size_cm.setValue(opts.real_size_cm)
        self.size_axis.setCurrentIndex(max(0, self.size_axis.findData(opts.real_size_axis)))
        for key, cb in self.formats.items():
            cb.setChecked(key in opts.exports)
        self._loading = False

    def options(self) -> PipelineOptions:
        opts = replace(self._options)
        preset = self.preset.currentData()
        if preset != opts.preset:
            opts = apply_preset(opts, preset)
        opts.use_masks = self.masks.isChecked()
        opts.real_size_cm = float(self.size_cm.value())
        opts.real_size_axis = self.size_axis.currentData()
        opts.exports = [k for k, cb in self.formats.items() if cb.isChecked()] or ["glb"]
        opts.validate()
        return opts

    def _on_preset(self) -> None:
        self.preset_help.setText(PRESET_HELP.get(self.preset.currentData(), ""))
        self._emit()

    def _emit(self) -> None:
        if not self._loading:
            self.changed.emit()


# ====================================================================== tùy chọn nâng cao

_ADV_FIELDS = [
    ("Ảnh", [
        ("prepare_max_image_size", "Thu nhỏ ảnh đầu vào (px, 0 = giữ gốc)", "int", (0, 20000, 100), ""),
        ("mask_model", "Mô hình tách nền", "choice", {k: m.label for k, m in MASK_MODELS.items()}, ""),
        ("camera_model", "Mô hình máy ảnh", "choice",
         {"SIMPLE_RADIAL": "SIMPLE_RADIAL (mặc định)", "RADIAL": "RADIAL", "OPENCV": "OPENCV (ống kính méo nhiều)",
          "PINHOLE": "PINHOLE (ảnh đã khử méo)"}, ""),
    ]),
    ("Định vị camera (COLMAP)", [
        ("feature_max_image_size", "Kích thước ảnh khi trích đặc trưng (px)", "int", (400, 10000, 100), ""),
        ("sift_max_num_features", "Số điểm đặc trưng tối đa/ảnh", "int", (1000, 65536, 1024), ""),
        ("matcher", "Cách so khớp", "choice",
         {"auto": "Tự động", "exhaustive": "Vét cạn (≤ 300 ảnh)", "sequential": "Tuần tự (ảnh theo thứ tự chụp)"}, ""),
        ("guided_matching", "So khớp có dẫn hướng (chậm hơn, chính xác hơn)", "bool", None, ""),
        ("mapper", "Thuật toán dựng thưa", "choice",
         {"incremental": "Tăng dần (ổn định)", "global": "Toàn cục (nhanh với nhiều ảnh)"}, ""),
    ]),
    ("Đám mây điểm dày (OpenMVS)", [
        ("undistort_max_image_size", "Kích thước ảnh khử méo (px)", "int", (400, 10000, 100), ""),
        ("densify_resolution_level", "Mức giảm độ phân giải (0 = đầy đủ)", "int", (0, 4, 1), ""),
        ("densify_max_resolution", "Độ phân giải tối đa (px)", "int", (320, 10000, 64), ""),
        ("densify_min_resolution", "Độ phân giải tối thiểu (px)", "int", (160, 5000, 32), ""),
        ("densify_number_views", "Số ảnh lân cận (0 = mặc định)", "int", (0, 32, 1), ""),
    ]),
    ("Lưới bề mặt", [
        ("mesh_target_faces", "Số mặt mục tiêu (0 = không giảm)", "int", (0, 20_000_000, 50_000), ""),
        ("mesh_remove_spurious", "Loại mặt lỗi (hệ số)", "float", (0, 100, 1), ""),
        ("mesh_close_holes", "Vá lỗ (số cạnh tối đa)", "int", (0, 1000, 5), ""),
        ("mesh_smooth", "Số lần làm mượt", "int", (0, 20, 1), ""),
        ("refine", "Tinh chỉnh lưới (chậm, chi tiết hơn)", "bool", None, ""),
        ("refine_resolution_level", "Mức giảm độ phân giải khi tinh chỉnh", "int", (0, 4, 1), ""),
        ("refine_scales", "Số tầng tinh chỉnh", "int", (1, 6, 1), ""),
        ("keep_largest_component", "Chỉ giữ phần chính (bỏ mảnh rời)", "bool", None, ""),
        ("min_component_ratio", "Giữ mảnh rời lớn hơn (tỉ lệ phần chính)", "float", (0, 1, 0.05), ""),
    ]),
    ("Texture & xuất", [
        ("texture_resolution_level", "Mức giảm độ phân giải ảnh khi dán texture", "int", (0, 4, 1), ""),
        ("texture_max_size", "Kích thước texture tối đa (px)", "choice",
         {1024: "1024", 2048: "2048", 4096: "4096 (4K)", 8192: "8192 (8K)", 16384: "16384 (16K)"}, ""),
        ("auto_orient", "Tự xoay mô hình đứng thẳng và đặt lên mặt phẳng", "bool", None, ""),
    ]),
]


class AdvancedOptionsDialog(QDialog):
    def __init__(self, options: PipelineOptions, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Tùy chọn nâng cao")
        self.resize(620, 640)
        self._opts = replace(options)
        self._widgets: dict[str, tuple[str, QWidget]] = {}
        outer = QVBoxLayout(self)
        outer.addWidget(hint_label("Chỉ nên thay đổi khi đã quen. Thay đổi một tùy chọn chỉ làm chạy lại "
                                   "các bước từ bước bị ảnh hưởng trở đi."))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        for group_title, fields in _ADV_FIELDS:
            box = QGroupBox(group_title)
            form = QFormLayout(box)
            for key, label, kind, extra, tip in fields:
                w = self._make(kind, extra)
                if tip:
                    w.setToolTip(tip)
                self._widgets[key] = (kind, w)
                if kind == "bool":
                    w.setText(label)
                    form.addRow("", w)
                else:
                    form.addRow(label + ":", w)
            lay.addWidget(box)
        lay.addStretch(1)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        reset = buttons.addButton("Khôi phục theo chế độ chất lượng", QDialogButtonBox.ButtonRole.ResetRole)
        reset.clicked.connect(self._reset)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)
        self._load(self._opts)

    @staticmethod
    def _make(kind: str, extra) -> QWidget:
        if kind == "int":
            w = QSpinBox()
            lo, hi, step = extra
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setGroupSeparatorShown(True)
            return w
        if kind == "float":
            w = QDoubleSpinBox()
            lo, hi, step = extra
            w.setRange(lo, hi)
            w.setSingleStep(step)
            w.setDecimals(2)
            return w
        if kind == "bool":
            return QCheckBox()
        w = QComboBox()
        for value, label in extra.items():
            w.addItem(label, value)
        return w

    def _load(self, opts: PipelineOptions) -> None:
        for key, (kind, w) in self._widgets.items():
            value = getattr(opts, key)
            if kind in ("int", "float"):
                w.setValue(value)
            elif kind == "bool":
                w.setChecked(bool(value))
            else:
                idx = w.findData(value)
                if idx < 0:
                    w.addItem(str(value), value)
                    idx = w.count() - 1
                w.setCurrentIndex(idx)

    def _reset(self) -> None:
        base = preset_options(self._opts.preset)
        self._load(base)

    def options(self) -> PipelineOptions:
        opts = replace(self._opts)
        for key, (kind, w) in self._widgets.items():
            if kind == "int":
                setattr(opts, key, int(w.value()))
            elif kind == "float":
                setattr(opts, key, float(w.value()))
            elif kind == "bool":
                setattr(opts, key, w.isChecked())
            else:
                setattr(opts, key, w.currentData())
        opts.validate()
        return opts


# ====================================================================== tạo dự án


class NewProjectDialog(QDialog):
    def __init__(self, settings: AppSettings, parent=None, files: list[Path] | None = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Hiện vật mới")
        self.resize(560, 460)
        self.files: list[Path] = []
        self.run_now = False
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit()
        self.name.setPlaceholderText("Ví dụ: Bình gốm men lam thế kỷ 15")
        form.addRow("Tên hiện vật:", self.name)
        src_row = QHBoxLayout()
        b_folder = QPushButton("Chọn thư mục ảnh…")
        b_files = QPushButton("Chọn từng ảnh…")
        src_row.addWidget(b_folder)
        src_row.addWidget(b_files)
        src_row.addStretch(1)
        form.addRow("Ảnh chụp:", src_row)
        self.src_info = QLabel("Chưa chọn ảnh")
        self.src_info.setWordWrap(True)
        form.addRow("", self.src_info)
        lay.addLayout(form)
        box = QGroupBox("Thiết lập dựng")
        bl = QVBoxLayout(box)
        self.panel = BuildOptionsPanel(compact=True)
        opts = preset_options(settings.default_preset, exports=list(settings.default_exports),
                              mask_model=settings.mask_model)
        self.panel.set_options(opts)
        bl.addWidget(self.panel)
        lay.addWidget(box)
        self.estimate = hint_label("")
        lay.addWidget(self.estimate)
        lay.addStretch(1)
        buttons = QDialogButtonBox()
        self.b_create = buttons.addButton("Tạo", QDialogButtonBox.ButtonRole.AcceptRole)
        self.b_run = buttons.addButton("Tạo và dựng ngay", QDialogButtonBox.ButtonRole.AcceptRole)
        self.b_run.setObjectName("primary")
        buttons.addButton("Hủy", QDialogButtonBox.ButtonRole.RejectRole)
        self.b_create.clicked.connect(lambda: self._finish(False))
        self.b_run.clicked.connect(lambda: self._finish(True))
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        b_folder.clicked.connect(self._pick_folder)
        b_files.clicked.connect(self._pick_files)
        self.panel.changed.connect(self._update)
        if files:
            self._set_files(files, files[0].parent.name)
        self._update()

    def _start_dir(self) -> str:
        return self.settings.last_import_dir or str(Path.home())

    def _pick_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục ảnh của hiện vật", self._start_dir())
        if not d:
            return
        folder = Path(d)
        self.settings.last_import_dir = str(folder.parent)
        files = list_images(folder)
        if not files:
            subs = [s for s in folder.iterdir() if s.is_dir() and list_images(s)]
            if subs:
                info(self, "Thư mục có nhiều hiện vật",
                     f"Thư mục này không có ảnh trực tiếp nhưng có {len(subs)} thư mục con chứa ảnh.\n"
                     "Hãy dùng chức năng «Nhập hàng loạt» (mỗi thư mục con là một hiện vật).")
                return
            files = list_images(folder, recursive=True)
        self._set_files(files, folder.name)

    def _pick_files(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(
            self, "Chọn ảnh", self._start_dir(),
            "Ảnh (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp *.heic *.heif);;Tất cả (*.*)")
        if names:
            files = [Path(n) for n in names]
            self.settings.last_import_dir = str(files[0].parent)
            self._set_files(files, files[0].parent.name)

    def _set_files(self, files: list[Path], default_name: str) -> None:
        self.files = files
        if not self.name.text().strip():
            self.name.setText(default_name)
        self._update()

    def _update(self) -> None:
        n = len(self.files)
        if not n:
            self.src_info.setText("Chưa chọn ảnh")
            self.estimate.setText("")
        else:
            total = sum(f.stat().st_size for f in self.files if f.exists())
            msg = f"{n} ảnh · {fmt_bytes(total)}"
            if n < 20:
                msg += "  —  ⚠ nên có ít nhất 20 ảnh chụp vòng quanh, chồng lấn 60–70 %"
            self.src_info.setText(msg)
            est = estimate_disk_bytes(n, 20.0, self.panel.options())
            free = paths.free_space_bytes(self.settings.workspace)
            self.estimate.setText(f"Dung lượng tạm cần khoảng {fmt_bytes(est)} (ổ làm việc còn trống {fmt_bytes(free)}).")
        ok = n >= 3
        self.b_create.setEnabled(ok)
        self.b_run.setEnabled(ok)

    def _finish(self, run_now: bool) -> None:
        if not self.name.text().strip():
            self.name.setText(self.files[0].parent.name if self.files else "Hiện vật")
        self.run_now = run_now
        self.accept()

    def result_values(self) -> tuple[str, list[Path], PipelineOptions, bool]:
        return self.name.text().strip(), self.files, self.panel.options(), self.run_now


class BatchImportDialog(QDialog):
    """Mỗi thư mục con của thư mục được chọn là một hiện vật."""

    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Nhập hàng loạt hiện vật")
        self.resize(760, 620)
        self.run_now = True
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        self.folder = QLineEdit()
        self.folder.setReadOnly(True)
        self.folder.setPlaceholderText("Thư mục chứa các thư mục con, mỗi thư mục con là ảnh của một hiện vật")
        b = QPushButton("Chọn thư mục…")
        b.clicked.connect(self._pick)
        row.addWidget(self.folder, 1)
        row.addWidget(b)
        lay.addLayout(row)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Tên hiện vật (sửa được)", "Số ảnh", "Ghi chú"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        lay.addWidget(self.table, 1)
        box = QGroupBox("Thiết lập dựng (áp dụng cho tất cả)")
        bl = QVBoxLayout(box)
        self.panel = BuildOptionsPanel(compact=True)
        self.panel.set_options(preset_options(settings.default_preset, exports=list(settings.default_exports),
                                              mask_model=settings.mask_model))
        bl.addWidget(self.panel)
        lay.addWidget(box)
        self.summary = hint_label("")
        lay.addWidget(self.summary)
        buttons = QDialogButtonBox()
        self.b_add = buttons.addButton("Tạo dự án", QDialogButtonBox.ButtonRole.AcceptRole)
        self.b_run = buttons.addButton("Tạo và đưa vào hàng đợi dựng", QDialogButtonBox.ButtonRole.AcceptRole)
        self.b_run.setObjectName("primary")
        buttons.addButton("Hủy", QDialogButtonBox.ButtonRole.RejectRole)
        self.b_add.clicked.connect(lambda: self._finish(False))
        self.b_run.clicked.connect(lambda: self._finish(True))
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self._rows: list[tuple[Path, list[Path]]] = []
        self.table.itemChanged.connect(lambda _: self._update())
        self._update()

    def _pick(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục chứa các hiện vật",
                                             self.settings.last_import_dir or str(Path.home()))
        if not d:
            return
        parent = Path(d)
        self.settings.last_import_dir = str(parent)
        self.folder.setText(str(parent))
        rows = []
        for sub in sorted((s for s in parent.iterdir() if s.is_dir()), key=lambda p: p.name.lower()):
            files = list_images(sub, recursive=True)
            if files:
                rows.append((sub, files))
        self._rows = rows
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        for i, (sub, files) in enumerate(rows):
            item = QTableWidgetItem(sub.name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEditable)
            item.setCheckState(Qt.CheckState.Checked if len(files) >= 3 else Qt.CheckState.Unchecked)
            self.table.setItem(i, 0, item)
            cnt = QTableWidgetItem(str(len(files)))
            cnt.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(i, 1, cnt)
            note = "OK" if len(files) >= 20 else ("Ít ảnh — kết quả có thể thiếu" if len(files) >= 3 else "Quá ít ảnh")
            n_item = QTableWidgetItem(note)
            n_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.table.setItem(i, 2, n_item)
        self.table.blockSignals(False)
        if not rows:
            info(self, "Không có ảnh", "Không thấy thư mục con nào chứa ảnh.")
        self._update()

    def selected(self) -> list[tuple[str, list[Path]]]:
        out = []
        for i, (sub, files) in enumerate(self._rows):
            item = self.table.item(i, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked and len(files) >= 3:
                out.append((item.text().strip() or sub.name, files))
        return out

    def _update(self) -> None:
        sel = self.selected()
        n_img = sum(len(f) for _, f in sel)
        self.summary.setText(f"Đã chọn {len(sel)} hiện vật, tổng {n_img} ảnh." if sel else "Chưa chọn hiện vật nào.")
        self.b_add.setEnabled(bool(sel))
        self.b_run.setEnabled(bool(sel))

    def _finish(self, run_now: bool) -> None:
        self.run_now = run_now
        self.accept()


# ====================================================================== xuất lại


class ExportDialog(QDialog):
    def __init__(self, options: PipelineOptions, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Xuất lại mô hình")
        self._opts = replace(options)
        lay = QVBoxLayout(self)
        lay.addWidget(hint_label("Chỉ chạy lại bước «Chuẩn hóa & xuất file» — vài giây đến vài phút."))
        form = QFormLayout()
        self.size_cm = QDoubleSpinBox()
        self.size_cm.setRange(0, 100000)
        self.size_cm.setDecimals(1)
        self.size_cm.setSuffix(" cm")
        self.size_cm.setSpecialValueText("không biết")
        self.size_cm.setValue(options.real_size_cm)
        self.axis = QComboBox()
        for key, label in SIZE_AXES.items():
            self.axis.addItem(label, key)
        self.axis.setCurrentIndex(max(0, self.axis.findData(options.real_size_axis)))
        row = QHBoxLayout()
        row.addWidget(self.size_cm)
        row.addWidget(self.axis)
        form.addRow("Kích thước thật:", row)
        self.orient = QCheckBox("Tự xoay đứng thẳng, đặt đáy lên mặt phẳng")
        self.orient.setChecked(options.auto_orient)
        form.addRow("", self.orient)
        fl = QVBoxLayout()
        self.formats: dict[str, QCheckBox] = {}
        for key, label in EXPORT_FORMATS.items():
            cb = QCheckBox(f"{key.upper()} — {label}")
            cb.setChecked(key in options.exports)
            self.formats[key] = cb
            fl.addWidget(cb)
        form.addRow("Định dạng:", fl)
        lay.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Xuất")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Hủy")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def options(self) -> PipelineOptions:
        o = replace(self._opts)
        o.real_size_cm = float(self.size_cm.value())
        o.real_size_axis = self.axis.currentData()
        o.auto_orient = self.orient.isChecked()
        o.exports = [k for k, cb in self.formats.items() if cb.isChecked()] or ["glb"]
        o.validate()
        return o


# ====================================================================== cài đặt


class SettingsDialog(QDialog):
    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Cài đặt")
        self.resize(640, 520)
        lay = QVBoxLayout(self)
        tabs = QTabWidget()
        # --- chung
        general = QWidget()
        form = QFormLayout(general)
        ws_row = QHBoxLayout()
        self.workspace = QLineEdit(settings.workspace_dir)
        b_ws = QPushButton("Chọn…")
        b_ws.clicked.connect(self._pick_ws)
        ws_row.addWidget(self.workspace, 1)
        ws_row.addWidget(b_ws)
        form.addRow("Thư mục làm việc:", ws_row)
        self.ws_info = hint_label("")
        form.addRow("", self.ws_info)
        self.preset = QComboBox()
        for k, v in PRESET_LABELS.items():
            self.preset.addItem(v, k)
        self.preset.setCurrentIndex(max(0, self.preset.findData(settings.default_preset)))
        form.addRow("Chất lượng mặc định:", self.preset)
        frow = QHBoxLayout()
        self.formats: dict[str, QCheckBox] = {}
        for key in EXPORT_FORMATS:
            cb = QCheckBox(key.upper())
            cb.setChecked(key in settings.default_exports)
            self.formats[key] = cb
            frow.addWidget(cb)
        frow.addStretch(1)
        form.addRow("Định dạng mặc định:", frow)
        self.keep = QCheckBox("Giữ file trung gian (bản đồ độ sâu…) — tốn nhiều dung lượng")
        self.keep.setChecked(settings.keep_intermediate)
        form.addRow("", self.keep)
        tabs.addTab(general, "Chung")
        # --- xử lý
        proc = QWidget()
        pf = QFormLayout(proc)
        self.compute = QComboBox()
        for k, v in (("auto", "Tự động (dùng GPU NVIDIA nếu có)"), ("gpu", "Ưu tiên GPU"), ("cpu", "Chỉ CPU")):
            self.compute.addItem(v, k)
        self.compute.setCurrentIndex(max(0, self.compute.findData(settings.compute)))
        pf.addRow("Thiết bị xử lý:", self.compute)
        self.threads = QSpinBox()
        self.threads.setRange(0, 256)
        self.threads.setSpecialValueText("tất cả")
        self.threads.setValue(settings.cpu_threads)
        pf.addRow("Số luồng CPU:", self.threads)
        tools_row = QHBoxLayout()
        self.tools_dir = QLineEdit(settings.tools_dir)
        self.tools_dir.setPlaceholderText(str(paths.default_tools_dir()))
        b_tools = QPushButton("Chọn…")
        b_tools.clicked.connect(self._pick_tools)
        tools_row.addWidget(self.tools_dir, 1)
        tools_row.addWidget(b_tools)
        pf.addRow("Thư mục công cụ:", tools_row)
        self.cuda_reset = QCheckBox("Thử lại OpenMVS bản CUDA (đã từng lỗi trên máy này)")
        self.cuda_reset.setVisible(settings.openmvs_cuda_failed)
        pf.addRow("", self.cuda_reset)
        self.gpu_label = hint_label("Đang dò GPU…")
        pf.addRow("GPU:", self.gpu_label)
        tabs.addTab(proc, "Xử lý")
        # --- hiển thị
        disp = QWidget()
        df = QFormLayout(disp)
        self.opengl = QComboBox()
        for k, v in (("auto", "Tự động"), ("hardware", "OpenGL phần cứng (GPU)"),
                     ("software", "OpenGL phần mềm (dùng khi RDP lỗi hiển thị)"),
                     ("off", "Tắt xem 3D (chỉ ảnh xem trước)")):
            self.opengl.addItem(v, k)
        self.opengl.setCurrentIndex(max(0, self.opengl.findData(settings.opengl)))
        df.addRow("Khung xem 3D:", self.opengl)
        df.addRow("", hint_label("Thay đổi có hiệu lực sau khi khởi động lại Render3D. Nếu khung xem 3D bị đen "
                                 "khi điều khiển từ xa (Remote Desktop), chọn «OpenGL phần mềm»."))
        tabs.addTab(disp, "Hiển thị")
        lay.addWidget(tabs, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Lưu")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Hủy")
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.workspace.textChanged.connect(self._check_ws)
        self._check_ws()
        run_async(gpu_mod.detect_nvidia_gpus, self._show_gpus)

    def _show_gpus(self, gpus) -> None:
        if not gpus:
            self.gpu_label.setText("Không có GPU NVIDIA — xử lý bằng CPU.")
            return
        lines = []
        for g in gpus:
            ok = "COLMAP dùng được CUDA" if g.colmap_cuda_ok() else g.colmap_cuda_problem()
            lines.append(f"{g.label()} — {ok}")
        self.gpu_label.setText("\n".join(lines))

    def _pick_ws(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục làm việc", self.workspace.text())
        if d:
            self.workspace.setText(str(Path(d)))

    def _pick_tools(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Chọn thư mục công cụ", self.tools_dir.text())
        if d:
            self.tools_dir.setText(str(Path(d)))

    def _check_ws(self) -> None:
        probe = AppSettings(workspace_dir=self.workspace.text().strip())
        problem = probe.validate_workspace()
        if problem:
            self.ws_info.setText("⚠ " + problem)
            self.ws_info.setStyleSheet("color: #b3261e;")
        else:
            free = paths.free_space_bytes(probe.workspace)
            self.ws_info.setText(f"Còn trống {fmt_bytes(free)}. Dự án được lưu trong thư mục con «projects».")
            self.ws_info.setStyleSheet("")

    def _save(self) -> None:
        probe = AppSettings(workspace_dir=self.workspace.text().strip())
        problem = probe.validate_workspace()
        if problem:
            show_error(self, "Thư mục làm việc không hợp lệ", problem)
            return
        s = self.settings
        s.workspace_dir = self.workspace.text().strip()
        s.default_preset = self.preset.currentData()
        s.default_exports = [k for k, cb in self.formats.items() if cb.isChecked()] or ["glb"]
        s.keep_intermediate = self.keep.isChecked()
        s.compute = self.compute.currentData()
        s.cpu_threads = int(self.threads.value())
        s.tools_dir = self.tools_dir.text().strip()
        if self.cuda_reset.isChecked():
            s.openmvs_cuda_failed = False
        s.opengl = self.opengl.currentData()
        s.save()
        self.accept()


# ====================================================================== công cụ


class ToolsDialog(QDialog):
    """Trạng thái và tải COLMAP / OpenMVS."""

    def __init__(self, settings: AppSettings, parent=None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Công cụ dựng 3D (COLMAP, OpenMVS)")
        self.resize(720, 420)
        self._cancel = threading.Event()
        self._busy = False
        self._vc_busy = False
        self.gpu = None
        lay = QVBoxLayout(self)
        lay.addWidget(hint_label(
            "Render3D dùng COLMAP (định vị camera) và OpenMVS (dựng bề mặt, texture). Bản CUDA chạy nhanh hơn "
            "nhiều trên GPU NVIDIA (cần driver ≥ 580 cho COLMAP CUDA 13). Bản CPU luôn được giữ làm dự phòng."))
        self.gpu_label = QLabel("Đang dò GPU…")
        lay.addWidget(self.gpu_label)
        self.table = QTableWidget(4, 4)
        self.table.setHorizontalHeaderLabels(["Công cụ", "Phiên bản", "Dung lượng tải", "Trạng thái"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        lay.addWidget(self.table)
        vc_row = QHBoxLayout()
        self.vc_label = QLabel("")
        self.vc_label.setWordWrap(True)
        self.b_vc = QPushButton("Cài Visual C++ Runtime…")
        self.b_vc.setToolTip("Cài/cập nhật Microsoft Visual C++ Redistributable (x64) — COLMAP và OpenMVS cần bộ "
                             "thư viện này. Cần quyền quản trị.")
        vc_row.addWidget(self.vc_label, 1)
        vc_row.addWidget(self.b_vc)
        lay.addLayout(vc_row)
        self.rows = [("colmap", "cpu"), ("colmap", "cuda"), ("openmvs", "cpu"), ("openmvs", "cuda")]
        row = QHBoxLayout()
        self.b_rec = QPushButton("Tải bản khuyến nghị")
        self.b_rec.setObjectName("primary")
        self.b_sel = QPushButton("Tải bản đã chọn")
        self.b_file = QPushButton("Cài từ file đã tải…")
        self.b_open = QPushButton("Mở thư mục công cụ")
        row.addWidget(self.b_rec)
        row.addWidget(self.b_sel)
        row.addWidget(self.b_file)
        row.addStretch(1)
        row.addWidget(self.b_open)
        lay.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setVisible(False)
        self.status = QLabel("")
        lay.addWidget(self.progress)
        lay.addWidget(self.status)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Đóng")
        buttons.rejected.connect(self.reject)
        self.b_cancel = buttons.addButton("Dừng tải", QDialogButtonBox.ButtonRole.ActionRole)
        self.b_cancel.setVisible(False)
        self.b_cancel.clicked.connect(self._cancel.set)
        lay.addWidget(buttons)
        self.b_rec.clicked.connect(self._install_recommended)
        self.b_sel.clicked.connect(self._install_selected)
        self.b_file.clicked.connect(self._install_from_file)
        self.b_open.clicked.connect(lambda: open_path(self._manager().tools_dir))
        self.b_vc.clicked.connect(self._install_vcredist)
        self._refresh()
        run_async(gpu_mod.best_gpu, self._got_gpu)

    def _manager(self) -> ToolManager:
        return ToolManager(self.settings.tools_path)

    def _got_gpu(self, gpu) -> None:
        self.gpu = gpu
        if gpu is None:
            self.gpu_label.setText("GPU: không có GPU NVIDIA → khuyến nghị bản CPU.")
        else:
            extra = "" if gpu.colmap_cuda_ok() else f" ({gpu.colmap_cuda_problem()})"
            self.gpu_label.setText(f"GPU: {gpu.label()}{extra}")
        self._refresh()

    def _refresh(self) -> None:
        tm = self._manager()
        rec = tm.recommended_variants(self.gpu)
        for i, (tool, variant) in enumerate(self.rows):
            spec = MANIFEST[tool]["variants"][variant]
            name = f"{'COLMAP' if tool == 'colmap' else 'OpenMVS'} — {'CUDA (GPU)' if variant == 'cuda' else 'CPU'}"
            if rec[tool] == variant or variant == "cpu":
                name += "  ★" if rec[tool] == variant else ""
            self.table.setItem(i, 0, QTableWidgetItem(name))
            self.table.setItem(i, 1, QTableWidgetItem(MANIFEST[tool]["version"]))
            self.table.setItem(i, 2, QTableWidgetItem(fmt_bytes(spec["size"])))
            ok = tm.is_installed(tool, variant)
            self.table.setItem(i, 3, QTableWidgetItem("✔ Đã cài" if ok else "Chưa cài"))
        self.table.resizeColumnsToContents()
        st = tm.runtime_status()
        self.vc_label.setText(st.text())
        self.vc_label.setStyleSheet("color:#b45309;" if st.needs_action else "")
        self.b_vc.setText("Cập nhật Visual C++ Runtime…" if st.installed else "Cài Visual C++ Runtime…")

    def _plan_recommended(self) -> list[tuple[str, str]]:
        tm = self._manager()
        rec = tm.recommended_variants(self.gpu)
        plan = []
        for tool in ("colmap", "openmvs"):
            for v in dict.fromkeys([rec[tool], "cpu"]):
                if not tm.is_installed(tool, v):
                    plan.append((tool, v))
        return plan

    def _install_recommended(self) -> None:
        plan = self._plan_recommended()
        if not plan:
            info(self, "Công cụ", "Đã cài đủ các bản khuyến nghị.")
            return
        self._run_install(plan)

    def _install_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            info(self, "Công cụ", "Chọn một dòng trong bảng trước.")
            return
        self._run_install([self.rows[r] for r in rows])

    def _install_from_file(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if len(rows) != 1:
            info(self, "Công cụ", "Chọn đúng một dòng (công cụ cần cài) rồi chọn file .zip/.7z đã tải sẵn.")
            return
        tool, variant = self.rows[rows[0]]
        spec = MANIFEST[tool]["variants"][variant]
        name, _ = QFileDialog.getOpenFileName(self, f"Chọn file {Path(spec['url']).name}", str(Path.home()),
                                              "Gói nén (*.zip *.7z)")
        if name:
            self._run_install([(tool, variant)], Path(name))

    def _install_vcredist(self) -> None:
        src = vcrt.bundled_installer()
        where = f"bộ cài đi kèm ({src.name})" if src else "trang của Microsoft (khoảng 25 MB)"
        if not ask(self, "Visual C++ Runtime",
                   f"Cài Microsoft Visual C++ Redistributable (x64) bản mới nhất từ {where}?\n\n"
                   "Windows sẽ hỏi quyền quản trị (UAC). Việc cài không ảnh hưởng dự án đang có.",
                   "Cài đặt", "Hủy"):
            return
        self._cancel.clear()
        self._set_busy(True)
        self._vc_busy = True
        self.b_cancel.setVisible(src is None)  # chỉ dừng được lúc đang tải

        def prog(f, m):
            call_in_gui(lambda: (self.progress.setValue(int(f * 1000)), self.status.setText(m),
                                 self.b_cancel.setEnabled(f < 0.7)))

        def done(msg):
            self._set_busy(False)
            self.status.setText(msg)
            self._refresh()
            info(self, "Visual C++ Runtime", msg)

        def fail(exc):
            self._set_busy(False)
            self._refresh()
            if isinstance(exc, CancelledError):
                self.status.setText("Đã dừng tải.")
                return
            text = exc.user_text() if hasattr(exc, "user_text") else str(exc)
            self.status.setText("Lỗi: " + text)
            show_error(self, "Không cài được Visual C++ Runtime", text, getattr(exc, "detail", ""))

        run_async(lambda: vcrt.install_redist(progress=prog, cancel=self._cancel), done, fail)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if not busy:
            self._vc_busy = False
        for b in (self.b_rec, self.b_sel, self.b_file, self.b_vc):
            b.setEnabled(not busy)
        self.progress.setVisible(busy)
        self.b_cancel.setVisible(busy)
        self.b_cancel.setEnabled(True)

    def _run_install(self, plan: list[tuple[str, str]], archive: Path | None = None) -> None:
        self._cancel.clear()
        self._set_busy(True)
        tm = self._manager()

        def work():
            for k, (tool, variant) in enumerate(plan):
                label = f"[{k + 1}/{len(plan)}] {tool} {variant}"

                def prog(f, m, label=label, k=k):
                    total = (k + f) / len(plan)
                    call_in_gui(lambda: (self.progress.setValue(int(total * 1000)),
                                         self.status.setText(f"{label}: {m}")))

                tm.install(tool, variant, progress=prog, cancel=self._cancel, archive_path=archive)
            return len(plan)

        def done(n):
            self._set_busy(False)
            self.status.setText(f"Đã cài {n} công cụ.")
            self._refresh()

        def fail(exc):
            self._set_busy(False)
            self._refresh()
            if isinstance(exc, CancelledError):
                self.status.setText("Đã dừng tải.")
                return
            text = exc.user_text() if hasattr(exc, "user_text") else str(exc)
            self.status.setText("Lỗi: " + text)
            show_error(self, "Không cài được công cụ", text, getattr(exc, "detail", ""))

        run_async(work, done, fail)

    def reject(self) -> None:
        if self._vc_busy:
            info(self, "Visual C++ Runtime", "Đang cài Visual C++ Runtime — chờ bộ cài chạy xong rồi đóng.")
            return
        if self._busy and not ask(self, "Đang tải", "Đang tải công cụ. Dừng tải và đóng?", "Dừng và đóng", "Tiếp tục"):
            return
        self._cancel.set()
        super().reject()


# ====================================================================== hướng dẫn


CAPTURE_GUIDE_HTML = """
<h2>Hướng dẫn chụp ảnh hiện vật để dựng 3D</h2>
<h3>1. Chuẩn bị</h3>
<ul>
<li>Ánh sáng <b>đều, dịu, không bóng gắt</b>: chụp trong bóng râm, trời nhiều mây hoặc dùng hộp tản sáng.
    Tắt đèn flash gắn trên máy.</li>
<li>Hiện vật <b>đứng yên</b>; không chạm, không xê dịch trong suốt quá trình chụp.</li>
<li>Nền có <b>chi tiết</b> (báo, vải hoa văn) giúp định vị camera tốt hơn nền trơn. Nếu dùng bàn xoay/nền trơn,
    hãy bật <b>Tách nền tự động</b>.</li>
<li>Đặt cạnh hiện vật một <b>thước đo</b> để biết kích thước thật (nhập vào ô «Kích thước thật»).</li>
</ul>
<h3>2. Cách chụp</h3>
<ul>
<li>Chụp <b>vòng quanh</b> hiện vật, mỗi ảnh cách nhau khoảng <b>10–15°</b> (24–36 ảnh một vòng).</li>
<li>Chụp <b>2–3 vòng ở các độ cao khác nhau</b> (ngang tầm, chếch 30°, chếch 60° từ trên xuống).
    Thêm vài ảnh đỉnh và cận cảnh chi tiết.</li>
<li>Các ảnh liên tiếp phải <b>chồng lấn 60–70 %</b>. Hiện vật chiếm phần lớn khung hình.</li>
<li>Giữ <b>nét toàn bộ hiện vật</b>: khẩu độ f/8–f/11, ISO thấp, dùng chân máy nếu thiếu sáng.</li>
<li>Không thay đổi zoom giữa chừng (tốt nhất dùng ống kính một tiêu cự cố định).</li>
<li>Muốn chụp mặt đáy: chụp xong một lượt, lật hiện vật rồi chụp thêm một lượt
    <i>(mỗi lượt nên dựng thành một dự án riêng nếu nền thay đổi)</i>.</li>
</ul>
<h3>3. Bề mặt khó</h3>
<ul>
<li>Bề mặt <b>bóng loáng, trong suốt, phản chiếu</b> (kim loại đánh bóng, thủy tinh, men bóng) khó dựng:
    dùng ánh sáng thật dịu, tránh phản chiếu, có thể dùng kính lọc phân cực.</li>
<li>Bề mặt <b>trơn một màu</b> thiếu chi tiết để so khớp: tăng số ảnh và độ chồng lấn.</li>
</ul>
<h3>4. Kiểm tra trước khi dựng</h3>
<ul>
<li>Bấm <b>Kiểm tra chất lượng</b> ở thẻ Ảnh để phát hiện ảnh mờ, tối, cháy sáng, trùng lặp.</li>
<li>Dựng thử ở chế độ <b>Nhanh</b>; nếu mô hình đầy đủ mới dựng lại ở chế độ Cân bằng/Chất lượng cao.</li>
</ul>
"""


class GuideDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Hướng dẫn chụp ảnh")
        self.resize(700, 640)
        lay = QVBoxLayout(self)
        tb = QTextBrowser()
        tb.setHtml(CAPTURE_GUIDE_HTML)
        lay.addWidget(tb)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Đóng")
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)


class AboutDialog(QDialog):
    def __init__(self, gl_info: str = "", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Giới thiệu")
        self.resize(560, 420)
        lay = QVBoxLayout(self)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(True)
        tb.setHtml(f"""
<h2>{APP_TITLE}</h2><p>Phiên bản {__version__}</p>
<p>Dựng mô hình 3D có texture từ ảnh chụp vòng quanh hiện vật (photogrammetry).</p>
<h3>Thành phần mã nguồn mở</h3>
<ul>
<li><b>COLMAP</b> {MANIFEST['colmap']['version']} — giấy phép BSD — https://colmap.github.io</li>
<li><b>OpenMVS</b> {MANIFEST['openmvs']['version']} — giấy phép AGPL-3.0, chạy như chương trình riêng —
    https://github.com/cdcseacave/openMVS</li>
<li><b>Qt for Python (PySide6)</b> — LGPL-3.0</li>
<li><b>ONNX Runtime</b> (MIT), mô hình tách nền <b>ISNet/U²-Net</b> (Apache-2.0) qua bản phát hành rembg (MIT)</li>
<li><b>NumPy</b>, <b>Pillow</b>, <b>pillow-heif</b>, <b>psutil</b>, <b>py7zr</b></li>
</ul>
<p>Hiển thị: {gl_info or 'chưa khởi tạo'}</p>
<p>Thư mục cài đặt người dùng: {paths.user_config_dir()}</p>
""")
        lay.addWidget(tb)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("Đóng")
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)


def unique_project_name(name: str) -> str:
    return name.strip() or "Hiện vật"


__all__ = [
    "BuildOptionsPanel", "AdvancedOptionsDialog", "NewProjectDialog", "BatchImportDialog", "ExportDialog",
    "SettingsDialog", "ToolsDialog", "GuideDialog", "AboutDialog", "slugify",
]
