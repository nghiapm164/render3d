"""Giao diện dùng chung: giao diện màu, biểu tượng trạng thái, mở file/thư mục."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QMessageBox, QWidget

from .. import paths

ACCENT = "#1c4fa0"
ACCENT_HOVER = "#2862c4"

STATUS_COLORS = {
    "done": "#1f8a4c",
    "skipped": "#8a8f98",
    "running": "#1c4fa0",
    "queued": "#b07d12",
    "failed": "#c0392b",
    "cancelled": "#b06a12",
    "pending": "#9aa0a6",
    "new": "#6b7280",
}

STATUS_SYMBOLS = {
    "done": "✔",
    "skipped": "–",
    "running": "▶",
    "queued": "⏳",
    "failed": "✘",
    "cancelled": "■",
    "pending": "○",
    "new": "○",
}

STEP_STATUS_VI = {
    "pending": "Chờ",
    "running": "Đang chạy",
    "done": "Xong",
    "skipped": "Bỏ qua",
    "failed": "Lỗi",
    "cancelled": "Đã dừng",
}

STYLESHEET = f"""
QMainWindow, QDialog {{ background: #f4f6f9; }}
QToolBar {{ background: #ffffff; border-bottom: 1px solid #d9dee6; spacing: 4px; padding: 4px; }}
QToolBar QToolButton {{ padding: 5px 9px; border-radius: 5px; }}
QToolBar QToolButton:hover {{ background: #e8eef8; }}
QTabWidget::pane {{ border: 1px solid #d9dee6; background: #ffffff; border-radius: 6px; top: -1px; }}
QTabBar::tab {{ padding: 7px 16px; margin-right: 2px; background: #e9edf3; border: 1px solid #d9dee6;
               border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ background: #ffffff; font-weight: bold; }}
QListWidget#projectList {{ background: #ffffff; border: 1px solid #d9dee6; border-radius: 6px; }}
QListWidget#projectList::item {{ padding: 6px; border-bottom: 1px solid #eef1f5; }}
QListWidget#projectList::item:selected {{ background: #dbe7fb; color: #111; }}
QPushButton {{ padding: 5px 12px; border-radius: 5px; border: 1px solid #c5ccd8; background: #ffffff; }}
QPushButton:hover {{ background: #eef3fb; }}
QPushButton:disabled {{ color: #9aa0a6; background: #f1f3f6; }}
QPushButton#primary {{ background: {ACCENT}; color: white; border: none; font-weight: bold; padding: 9px 18px; }}
QPushButton#primary:hover {{ background: {ACCENT_HOVER}; }}
QPushButton#primary:disabled {{ background: #9fb3d6; }}
QPushButton#danger {{ color: #b3261e; }}
QGroupBox {{ font-weight: bold; border: 1px solid #d9dee6; border-radius: 6px; margin-top: 10px; padding-top: 6px;
             background: #ffffff; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 8px; padding: 0 4px; }}
QLabel#title {{ font-size: 16pt; font-weight: bold; color: #1b2430; }}
QLabel#subtitle {{ color: #5f6b7a; }}
QLabel#hint {{ color: #5f6b7a; font-size: 9pt; }}
QLabel#warn {{ color: #9a5b00; }}
QPlainTextEdit#log {{ font-family: Consolas, 'Courier New', monospace; font-size: 9pt; background: #0f1720;
                      color: #d7dde6; border-radius: 6px; }}
QProgressBar {{ border: 1px solid #c5ccd8; border-radius: 5px; text-align: center; background: #ffffff; height: 18px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 4px; }}
QTreeWidget, QTableWidget {{ background: #ffffff; border: 1px solid #d9dee6; border-radius: 6px; }}
"""


def apply_style(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#f4f6f9"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#f6f8fb"))
    pal.setColor(QPalette.ColorRole.Button, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#1b2430"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#1b2430"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#ffffe8"))
    app.setPalette(pal)
    font = QFont("Segoe UI", 10)  # Segoe UI hiển thị tốt tiếng Việt
    app.setFont(font)
    app.setStyleSheet(STYLESHEET)


def app_icon() -> QIcon:
    for name in ("render3d.ico", "render3d.png"):
        p = paths.resources_dir() / name
        if p.is_file():
            return QIcon(str(p))
    return QIcon()


def status_badge(status: str, size: int = 14) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(STATUS_COLORS.get(status, "#9aa0a6")))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(1, 1, size - 2, size - 2)
    p.end()
    return QIcon(pix)


def open_path(path: Path) -> None:
    """Mở file/thư mục bằng ứng dụng mặc định của Windows."""
    path = Path(path)
    if not path.exists():
        return
    try:
        os.startfile(str(path))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        subprocess.Popen(["explorer", str(path)])


def reveal_in_explorer(path: Path) -> None:
    path = Path(path)
    if path.is_file():
        subprocess.Popen(["explorer", "/select,", str(path)])
    else:
        open_path(path)


def hline() -> QFrame:
    f = QFrame()
    f.setFrameShape(QFrame.Shape.HLine)
    f.setStyleSheet("color: #d9dee6;")
    return f


def hint_label(text: str, wrap: bool = True) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("hint")
    lab.setWordWrap(wrap)
    return lab


def show_error(parent: QWidget | None, title: str, text: str, detail: str = "") -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Critical)
    box.setWindowTitle(title)
    box.setText(text)
    if detail:
        box.setDetailedText(detail)
    box.exec()


def ask(parent: QWidget | None, title: str, text: str, yes: str = "Đồng ý", no: str = "Hủy") -> bool:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Question)
    box.setWindowTitle(title)
    box.setText(text)
    b_yes = box.addButton(yes, QMessageBox.ButtonRole.AcceptRole)
    box.addButton(no, QMessageBox.ButtonRole.RejectRole)
    box.exec()
    return box.clickedButton() is b_yes


def info(parent: QWidget | None, title: str, text: str) -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information)
    box.setWindowTitle(title)
    box.setText(text)
    box.exec()
