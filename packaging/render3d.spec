# -*- mode: python ; coding: utf-8 -*-
# Đóng gói Render3D: một thư mục gồm Render3D.exe (giao diện) và render3d-cli.exe (dòng lệnh).
# Chạy: pyinstaller packaging/render3d.spec --noconfirm   (hoặc scripts/build.ps1)
import sys
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
ICON = str(ROOT / "render3d" / "resources" / "render3d.ico")
sys.path.insert(0, str(ROOT))
from render3d.core import vcrt as _vcrt  # noqa: E402


def vc_runtime_datas():
    """VC++ runtime của máy build (chỉ lấy từ System32, đủ bộ, cùng một phiên bản) → _internal/vcrt:
    dự phòng cho máy chủ chưa cài hoặc cài bản Redistributable cũ."""
    best = _vcrt.bundled_runtime([_vcrt.system_dir()])
    missing = [n for n in _vcrt.REQUIRED if n not in best]
    if missing:
        raise SystemExit(f"VC++ runtime incomplete on build machine: {missing} - install the latest "
                         "vc_redist.x64 (https://aka.ms/vc14/vc_redist.x64.exe) and rebuild")
    for name in _vcrt.ABI_DLLS:
        if best[name][1] < _vcrt.MIN_BUNDLE:
            raise SystemExit(f"VC++ runtime on build machine too old: {name} {_vcrt.fmt_version(best[name][1])} "
                             "< 14.40 - install the latest vc_redist.x64 and rebuild")
    ours = _vcrt._min_required(best)
    tools_dir = ROOT / "tools"
    need = [v for v in (_vcrt.linker_version(e) for e in list(tools_dir.glob("colmap/*/bin/colmap.exe"))
                        + list(tools_dir.glob("openmvs/*/DensifyPointCloud.exe"))) if v and v[0] == 14]
    if need and tuple(ours[:2]) < max(need):
        print(f"WARNING: bundled VC++ runtime {_vcrt.fmt_version(ours)} is older than the tools' toolset "
              f"{max(need)[0]}.{max(need)[1]} - servers should install the latest Redistributable")
    for name, (path, ver) in sorted(best.items()):
        print(f"vcrt: {name} {_vcrt.fmt_version(ver)} <- {path.parent}")
    return [(str(path), "vcrt") for name, (path, ver) in sorted(best.items())]


EXCLUDES = [
    "tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest", "trimesh", "OpenGL",
    "PySide6.QtNetwork", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtSql", "PySide6.QtTest",
    "PySide6.QtDBus", "PySide6.QtConcurrent", "PySide6.QtXml", "PySide6.QtPrintSupport",
]
DATAS = [(str(ROOT / "render3d" / "resources"), "render3d/resources")] + vc_runtime_datas()
HIDDEN = ["pillow_heif", "py7zr", "psutil", "truststore", "certifi"]


def analysis(script):
    return Analysis(
        [str(ROOT / "packaging" / script)],
        pathex=[str(ROOT)],
        datas=DATAS,
        hiddenimports=HIDDEN,
        excludes=EXCLUDES,
        noarchive=False,
    )


a_gui = analysis("entry_gui.py")
a_cli = analysis("entry_cli.py")


def _drop_translations(toc):
    # Qt không có bản dịch tiếng Việt; hộp thoại chọn tệp dùng hộp thoại gốc của Windows → bỏ 7 MB.
    return [e for e in toc if not e[0].replace("\\", "/").startswith("PySide6/translations/")]


a_gui.datas = _drop_translations(a_gui.datas)
a_cli.datas = _drop_translations(a_cli.datas)

pyz_gui = PYZ(a_gui.pure)
pyz_cli = PYZ(a_cli.pure)

exe_gui = EXE(
    pyz_gui, a_gui.scripts, [], exclude_binaries=True, name="Render3D", icon=ICON,
    console=False, upx=False, version=str(ROOT / "packaging" / "version_info.txt"),
)
exe_cli = EXE(
    pyz_cli, a_cli.scripts, [], exclude_binaries=True, name="render3d-cli", icon=ICON,
    console=True, upx=False, version=str(ROOT / "packaging" / "version_info.txt"),
)

coll = COLLECT(
    exe_gui, a_gui.binaries, a_gui.datas,
    exe_cli, a_cli.binaries, a_cli.datas,
    strip=False, upx=False, name="Render3D",
)
