"""Giao diện dòng lệnh: render3d-cli (chạy hàng loạt, kiểm tra ảnh, quản lý công cụ)."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

from . import APP_TITLE, __version__
from .core import gpu as gpu_mod
from .core.errors import CancelledError, Render3DError
from .core.images import list_images
from .core.pipeline import STEP_TITLES, PipelineListener, run_project
from .core.presets import EXPORT_FORMATS, PRESET_LABELS, SIZE_AXES, preset_options
from .core.project import Project, list_projects
from .core.quality import analyze_set
from .core.report import fmt_bytes, fmt_duration
from .core.settings import AppSettings
from .core.tools import MANIFEST, ToolManager


class ConsoleListener(PipelineListener):
    def __init__(self, verbose: bool = False) -> None:
        self.verbose = verbose
        self._last = 0.0

    def step_started(self, step_id, title):
        print(f"\n▶ {title}", flush=True)

    def step_progress(self, step_id, fraction, message):
        now = time.monotonic()
        if now - self._last > 2.0 or fraction >= 0.999:
            self._last = now
            extra = f" — {message}" if message else ""
            print(f"   {fraction * 100:5.1f} %{extra}", flush=True)

    def step_finished(self, step_id, status, seconds, message):
        icon = {"done": "✔", "skipped": "–", "failed": "✘", "cancelled": "■"}.get(status, "·")
        dur = f" ({fmt_duration(seconds)})" if seconds else ""
        print(f" {icon} {STEP_TITLES.get(step_id, step_id)}: {message}{dur}", flush=True)

    def log(self, text):
        if self.verbose:
            print(f"   | {text}", flush=True)

    def warning(self, text):
        print(f" ⚠ {text}", flush=True)


def _setup_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _settings(args) -> AppSettings:
    s = AppSettings.load()
    if getattr(args, "workspace", None):
        s.workspace_dir = str(Path(args.workspace).resolve())
    if getattr(args, "compute", None):
        s.compute = args.compute
    if getattr(args, "threads", None):
        s.cpu_threads = args.threads
    if getattr(args, "keep_intermediate", False):
        s.keep_intermediate = True
    if getattr(args, "tools_dir", None):
        s.tools_dir = str(Path(args.tools_dir).resolve())
    return s


def _toolset(settings: AppSettings):
    gpu = gpu_mod.best_gpu() if settings.compute != "cpu" else None
    return ToolManager(settings.tools_path).resolve(settings.compute, gpu, settings.openmvs_cuda_failed)


def _options(args):
    exports = [e.strip().lower() for e in (args.export or "glb,obj").split(",") if e.strip()]
    bad = [e for e in exports if e not in EXPORT_FORMATS]
    if bad:
        raise SystemExit(f"Định dạng không hỗ trợ: {', '.join(bad)} (chọn trong {', '.join(EXPORT_FORMATS)})")
    return preset_options(
        args.preset,
        use_masks=bool(args.masks),
        real_size_cm=float(args.size_cm or 0),
        real_size_axis=args.size_axis,
        exports=exports,
    )


def _run_with_cancel(project: Project, settings: AppSettings, verbose: bool) -> bool:
    cancel = threading.Event()

    def handler(signum, frame):
        print("\n■ Đang dừng… (bấm Ctrl+C lần nữa để thoát ngay)", flush=True)
        if cancel.is_set():
            raise KeyboardInterrupt
        cancel.set()

    old = signal.signal(signal.SIGINT, handler)
    try:
        tools = _toolset(settings)
        print(f"Thiết bị: {tools.describe()}")
        return run_project(project, tools, settings, ConsoleListener(verbose), cancel)
    except CancelledError:
        print("■ Đã dừng. Chạy lại lệnh 'resume' để tiếp tục.")
        return False
    except Render3DError as exc:
        print(f"✘ {exc.user_text()}")
        if verbose and exc.detail:
            print(exc.detail)
        return False
    finally:
        signal.signal(signal.SIGINT, old)


def cmd_run(args) -> int:
    settings = _settings(args)
    problem = settings.validate_workspace()
    if problem:
        print(f"✘ {problem}")
        return 2
    photos = Path(args.photos)
    files = list_images(photos, recursive=args.recursive) if photos.is_dir() else []
    if not files:
        print(f"✘ Không tìm thấy ảnh trong {photos}")
        return 2
    name = args.name or photos.resolve().name
    project = Project.create(settings.projects_dir, name, files, _options(args))
    print(f"Dự án: {project.name} → {project.root}  ({len(files)} ảnh)")
    ok = _run_with_cancel(project, settings, args.verbose)
    _print_outputs(project.reload())
    return 0 if ok else 1


def cmd_batch(args) -> int:
    settings = _settings(args)
    problem = settings.validate_workspace()
    if problem:
        print(f"✘ {problem}")
        return 2
    parent = Path(args.parent)
    folders = [d for d in sorted(parent.iterdir()) if d.is_dir()] if parent.is_dir() else []
    jobs = [(d, list_images(d, recursive=args.recursive)) for d in folders]
    jobs = [(d, f) for d, f in jobs if len(f) >= 3]
    if not jobs:
        print(f"✘ Không có thư mục con nào chứa ≥ 3 ảnh trong {parent}")
        return 2
    print(f"Tìm thấy {len(jobs)} hiện vật.")
    results = []
    for i, (folder, files) in enumerate(jobs, 1):
        project = Project.create(settings.projects_dir, folder.name, files, _options(args))
        print(f"\n===== [{i}/{len(jobs)}] {project.name} ({len(files)} ảnh) =====")
        ok = _run_with_cancel(project, settings, args.verbose)
        results.append((project.name, ok, project.root))
        if not ok and project.reload().status == "cancelled":
            break
    print("\n===== Tổng kết =====")
    for name, ok, root in results:
        print(f" {'✔' if ok else '✘'} {name} — {root}")
    return 0 if all(ok for _, ok, _ in results) else 1


def cmd_resume(args) -> int:
    settings = _settings(args)
    root = Path(args.project)
    if not (root / "project.json").is_file():
        candidate = settings.projects_dir / args.project
        if (candidate / "project.json").is_file():
            root = candidate
        else:
            print(f"✘ Không tìm thấy dự án {args.project}")
            return 2
    project = Project.load(root)
    ok = _run_with_cancel(project, settings, args.verbose)
    _print_outputs(project.reload())
    return 0 if ok else 1


def cmd_check(args) -> int:
    files = list_images(Path(args.photos), recursive=args.recursive)
    if not files:
        print("✘ Không có ảnh.")
        return 2
    rep = analyze_set(files)
    for ph in rep.photos:
        flag = " ⚠ " + "; ".join(ph.issues) if ph.issues else ""
        print(f" {ph.name:40s} {ph.width}×{ph.height}  nét={ph.sharpness:8.1f}  sáng={ph.brightness:5.1f}{flag}")
    for w in rep.warnings:
        print(f" ⚠ {w}")
    print(f"Tổng: {len(rep.photos)} ảnh, {rep.flagged} ảnh cần xem lại.")
    if args.json:
        Path(args.json).write_text(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def cmd_tools(args) -> int:
    settings = _settings(args)
    tm = ToolManager(settings.tools_path)
    if args.action == "status":
        print(f"Thư mục công cụ: {tm.tools_dir}")
        for tool, variants in tm.status().items():
            for v, ok in variants.items():
                print(f" {tool:8s} {v:5s} {MANIFEST[tool]['version']:7s} {'✔ đã cài' if ok else '– chưa cài'}")
        gpu = gpu_mod.best_gpu()
        print(f"GPU: {gpu.label() if gpu else 'không có GPU NVIDIA'}")
        rec = tm.recommended_variants(gpu)
        print(f"Khuyến nghị: COLMAP {rec['colmap']}, OpenMVS {rec['openmvs']}")
        print(tm.runtime_status().text())
        return 0
    if args.action == "vcredist":
        from .core import vcrt

        print(" ↓ Cài Microsoft Visual C++ Redistributable (x64) — hãy chấp nhận hộp thoại quyền quản trị …")
        last = [0.0]

        def prog_vc(f, m, last=last):
            if time.monotonic() - last[0] > 1.0 or f >= 1.0:
                last[0] = time.monotonic()
                print(f"   {f * 100:5.1f} % {m}", flush=True)

        print(" ✔ " + vcrt.install_redist(progress=prog_vc))
        return 0
    if args.archive:
        if args.tool == "all" or args.variant == "auto":
            print("✘ Cài từ file cần chỉ rõ --tool colmap|openmvs và --variant cpu|cuda.")
            return 2
        archive = Path(args.archive)
        print(f" ↓ Cài {args.tool} {args.variant} từ {archive} …")
        tm.install(args.tool, args.variant, archive_path=archive)
        print(f" ✔ {args.tool} {args.variant} đã cài vào {tm.variant_dir(args.tool, args.variant)}")
        return 0
    gpu = gpu_mod.best_gpu()
    rec = tm.recommended_variants(gpu)
    tools = ["colmap", "openmvs"] if args.tool == "all" else [args.tool]
    for tool in tools:
        variants = [rec[tool]] if args.variant == "auto" else [args.variant]
        if args.variant == "auto" and rec[tool] == "cuda":
            variants.append("cpu")  # bản CPU làm dự phòng
        for v in variants:
            if tm.is_installed(tool, v) and not args.force:
                print(f" ✔ {tool} {v} đã có")
                continue
            print(f" ↓ Tải {tool} {v} {MANIFEST[tool]['version']} …")
            last = [0.0]

            def prog(f, m, last=last):
                if time.monotonic() - last[0] > 1.0 or f >= 1.0:
                    last[0] = time.monotonic()
                    print(f"   {f * 100:5.1f} % {m}", flush=True)

            tm.install(tool, v, progress=prog)
            print(f" ✔ {tool} {v} đã cài vào {tm.variant_dir(tool, v)}")
    return 0


def cmd_info(args) -> int:
    settings = _settings(args)
    print(f"{APP_TITLE} {__version__}")
    print(f"Thư mục làm việc: {settings.workspace}")
    print(f"Thư mục công cụ:  {settings.tools_path}")
    gpus = gpu_mod.detect_nvidia_gpus()
    if gpus:
        for g in gpus:
            print(f"GPU: {g.label()} · compute {g.compute_cap} · CUDA COLMAP: {'được' if g.colmap_cuda_ok() else 'không'}")
    else:
        print("GPU: không có GPU NVIDIA (chạy CPU)")
    print(f"Luồng CPU: {settings.threads()}")
    try:
        print("Thiết bị sẽ dùng: " + _toolset(settings).describe())
    except Render3DError as exc:
        print(f"Công cụ: {exc.user_text()}")
    return 0


def cmd_list(args) -> int:
    settings = _settings(args)
    projects = list_projects(settings.projects_dir)
    if not projects:
        print("Chưa có dự án nào.")
    for p in projects:
        print(f" {p.status:9s} {p.name:40s} {len(p.images) or len(p.sources):4d} ảnh  {p.root}")
    return 0


def _print_outputs(project: Project) -> None:
    files = project.output_files()
    if files:
        print("\nKết quả:")
        for f in files:
            print(f"   {f}  ({fmt_bytes(f.stat().st_size)})")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="render3d-cli", description=f"{APP_TITLE} {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    def common(p):
        p.add_argument("--workspace", help="Thư mục làm việc (đường dẫn không dấu)")
        p.add_argument("--tools-dir", help="Thư mục công cụ COLMAP/OpenMVS")
        p.add_argument("--compute", choices=["auto", "gpu", "cpu"], help="Thiết bị xử lý")
        p.add_argument("--threads", type=int, help="Số luồng CPU (mặc định: tất cả)")
        p.add_argument("-v", "--verbose", action="store_true", help="In nhật ký chi tiết của công cụ")

    def recon(p):
        p.add_argument("--preset", choices=list(PRESET_LABELS), default="balanced", help="Chế độ chất lượng")
        p.add_argument("--masks", action="store_true", help="Tách nền (bàn xoay, nền trơn)")
        p.add_argument("--size-cm", type=float, default=0, help="Kích thước thật (cm)")
        p.add_argument("--size-axis", choices=list(SIZE_AXES), default="height")
        p.add_argument("--export", default="glb,obj", help="Định dạng xuất, ví dụ glb,obj,ply,stl")
        p.add_argument("--keep-intermediate", action="store_true", help="Giữ file trung gian")
        p.add_argument("-r", "--recursive", action="store_true", help="Tìm ảnh cả trong thư mục con")

    p = sub.add_parser("run", help="Dựng 1 hiện vật từ thư mục ảnh")
    p.add_argument("photos")
    p.add_argument("--name", help="Tên hiện vật (mặc định: tên thư mục)")
    common(p)
    recon(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("batch", help="Dựng hàng loạt: mỗi thư mục con = 1 hiện vật")
    p.add_argument("parent")
    common(p)
    recon(p)
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("resume", help="Chạy tiếp một dự án")
    p.add_argument("project", help="Thư mục dự án hoặc tên thư mục trong workspace")
    common(p)
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("check", help="Kiểm tra chất lượng ảnh")
    p.add_argument("photos")
    p.add_argument("-r", "--recursive", action="store_true")
    p.add_argument("--json", help="Ghi báo cáo JSON")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("tools", help="Trạng thái / tải công cụ COLMAP, OpenMVS; cài Visual C++ Runtime")
    p.add_argument("action", choices=["status", "install", "vcredist"])
    p.add_argument("--tool", choices=["all", "colmap", "openmvs"], default="all")
    p.add_argument("--variant", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--force", action="store_true")
    p.add_argument("--archive", help="Cài từ file .zip/.7z đã tải sẵn (cần --tool colmap|openmvs và --variant cpu|cuda)")
    p.add_argument("--tools-dir")
    p.add_argument("--workspace")
    p.add_argument("-v", "--verbose", action="store_true", help="In chi tiết lỗi")
    p.set_defaults(func=cmd_tools)

    p = sub.add_parser("info", help="Thông tin máy, GPU, công cụ")
    common(p)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("list", help="Liệt kê dự án")
    common(p)
    p.set_defaults(func=cmd_list)
    return ap


def main(argv: list[str] | None = None) -> int:
    _setup_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "cmd", None):
        parser.print_help()
        return 0
    verbose = bool(getattr(args, "verbose", False))
    try:
        return int(args.func(args) or 0)
    except Render3DError as exc:
        print(f"✘ {exc.user_text()}")
        if exc.detail and (verbose or args.cmd == "tools"):
            print(exc.detail)
        return 1
    except KeyboardInterrupt:
        print("\nĐã thoát.")
        return 130
    except OSError as exc:
        print(f"✘ Lỗi hệ thống: {exc}")
        if verbose:
            traceback.print_exc()
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"✘ Lỗi không mong đợi: {exc!r} (chạy lại với -v để xem chi tiết)")
        if verbose:
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
