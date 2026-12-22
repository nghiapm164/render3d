import io
import os
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest

from render3d.core import gpu as gpu_mod
from render3d.core.errors import CancelledError, ToolsMissingError
from render3d.core.logparse import ProgressTracker
from render3d.core.presets import PipelineOptions, apply_preset, preset_options
from render3d.core.project import Project, list_projects, safe_filename, slugify
from render3d.core.runner import ProcessRunner
from render3d.core.settings import AppSettings
from render3d.core.tools import MANIFEST, OPENMVS_APPS, ToolManager, extract_archive, sha256_file


# ------------------------------------------------------------------ presets / project
def test_presets():
    fast = preset_options("fast")
    high = preset_options("high")
    assert fast.mesh_target_faces < high.mesh_target_faces
    assert high.refine and not fast.refine
    custom = preset_options("balanced", use_masks=True, real_size_cm=12.5, exports=["glb", "stl"])
    moved = apply_preset(custom, "high")
    assert moved.use_masks and moved.real_size_cm == 12.5 and moved.exports == ["glb", "stl"]
    assert moved.refine
    back = PipelineOptions.from_dict({**custom.to_dict(), "unknown": 1})
    assert back == custom
    bad = PipelineOptions(preset="xyz", exports=["fbx"])
    bad.validate()  # sửa về giá trị hợp lệ thay vì báo lỗi
    assert bad.exports == ["glb"] and bad.preset == "balanced"


def test_slug_and_filename():
    assert slugify("Trống đồng Ngọc Lũ") == "trong-dong-ngoc-lu"
    assert slugify("Đĩa men lam #3") == "dia-men-lam-3"
    assert slugify("???") == "hien-vat"
    assert safe_filename('Bình "gốm": thế kỷ 15?') == "Bình _gốm__ thế kỷ 15_"
    assert safe_filename("CON") == "_CON"


def test_project_create_save_load(tmp_path):
    p = Project.create(tmp_path, "Trống đồng", [tmp_path / "a.jpg"], preset_options("fast"))
    assert p.root.name == "trong-dong"
    p2 = Project.create(tmp_path, "Trống đồng", [])
    assert p2.root.name == "trong-dong-02"
    p.steps["prepare"].status = "done"
    p.warnings.append("cảnh báo")
    p.save()
    back = Project.load(p.root)
    assert back.name == "Trống đồng" and back.options.preset == "fast"
    assert back.steps["prepare"].status == "done" and back.warnings == ["cảnh báo"]
    back.reset_from("prepare")
    assert back.first_pending_step() == "prepare"
    assert {x.name for x in list_projects(tmp_path)} == {"Trống đồng"}


def test_settings_roundtrip(tmp_path):
    s = AppSettings.load(tmp_path / "s.json")
    s.workspace_dir = str(tmp_path / "ws")
    s.compute = "cpu"
    s.save()
    back = AppSettings.load(tmp_path / "s.json")
    assert back.compute == "cpu" and back.workspace == tmp_path / "ws"
    assert back.validate_workspace() is None
    back.workspace_dir = str(tmp_path / "thư mục")
    assert back.validate_workspace()  # có dấu → báo lỗi


# ------------------------------------------------------------------ GPU / tools
def test_parse_nvidia_smi():
    out = "NVIDIA GeForce RTX 5060 Ti, 16311, 581.57, 12.0\nTesla T4, 15360, 535.10, 7.5\n"
    gpus = gpu_mod.parse_nvidia_smi(out)
    assert gpus[0].name.endswith("5060 Ti") and gpus[0].memory_mb == 16311
    assert gpus[0].colmap_cuda_ok()
    assert not gpus[1].colmap_cuda_ok()  # driver quá cũ cho CUDA 13
    assert "580" in gpus[1].colmap_cuda_problem()
    assert gpu_mod.best_gpu(gpus) is gpus[0]


def _install_fake(tools: Path, tool: str, variant: str):
    base = tools / tool / variant
    if tool == "colmap":
        (base / "bin").mkdir(parents=True)
        (base / "bin" / "colmap.exe").write_bytes(b"x")
    else:
        base.mkdir(parents=True)
        for app in OPENMVS_APPS:
            (base / f"{app}.exe").write_bytes(b"x")


def test_resolve_tools(tmp_path):
    tm = ToolManager(tmp_path)
    with pytest.raises(ToolsMissingError):
        tm.resolve("auto", None)
    _install_fake(tmp_path, "colmap", "cpu")
    _install_fake(tmp_path, "openmvs", "cpu")
    ts = tm.resolve("auto", None)
    assert not ts.colmap_use_gpu and ts.openmvs_device_args() == []
    gpu = gpu_mod.GpuInfo("RTX 5060 Ti", 16000, "581.57", "12.0")
    ts = tm.resolve("auto", gpu)
    assert not ts.colmap_use_gpu and any("CUDA" in n for n in ts.notes)
    _install_fake(tmp_path, "colmap", "cuda")
    _install_fake(tmp_path, "openmvs", "cuda")
    ts = tm.resolve("auto", gpu)
    assert ts.colmap_use_gpu and ts.colmap_build == "cuda"
    assert ts.openmvs_use_cuda and ts.openmvs_device_args() == ["--cuda-device", "-1"]
    assert ts.openmvs_device_args(force_cpu=True) == ["--cuda-device", "-2"]
    assert ts.openmvs_cpu and "cpu" in ts.openmvs_cpu["DensifyPointCloud"][0]
    ts = tm.resolve("cpu", gpu)
    assert not ts.colmap_use_gpu and not ts.openmvs_use_cuda and ts.colmap_build == "cpu"
    ts = tm.resolve("auto", gpu, openmvs_cuda_failed=True)
    assert ts.colmap_use_gpu and not ts.openmvs_use_cuda and ts.openmvs_build == "cpu"
    old = gpu_mod.GpuInfo("Old", 8000, "560.1", "8.6")
    ts = tm.resolve("auto", old)
    assert not ts.colmap_use_gpu


def test_manifest_complete():
    for tool, data in MANIFEST.items():
        for variant in ("cpu", "cuda"):
            v = data["variants"][variant]
            assert v["url"].startswith("https://github.com/")
            assert len(v["sha256"]) == 64 and v["size"] > 1_000_000


def test_extract_zip_with_strip_and_traversal_guard(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("vc17/x64/Release/DensifyPointCloud.exe", b"exe")
        zf.writestr("vc17/x64/Release/sub/a.dll", b"dll")
        zf.writestr("README.txt", b"ignored")
    arc = tmp_path / "a.zip"
    arc.write_bytes(buf.getvalue())
    extract_archive(arc, "zip", tmp_path / "out", strip="vc17/x64/Release/")
    assert (tmp_path / "out" / "DensifyPointCloud.exe").read_bytes() == b"exe"
    assert (tmp_path / "out" / "sub" / "a.dll").is_file()
    assert not (tmp_path / "out" / "README.txt").exists()
    bad = io.BytesIO()
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("../evil.txt", b"x")
    (tmp_path / "b.zip").write_bytes(bad.getvalue())
    with pytest.raises(Exception):
        extract_archive(tmp_path / "b.zip", "zip", tmp_path / "out2")
    assert not (tmp_path / "evil.txt").exists()
    assert len(sha256_file(arc)) == 64


# ------------------------------------------------------------------ runner / log parsing
def test_runner_streams_lines_and_cancels(tmp_path):
    code = "import sys,time\nfor i in range(3):\n    print('Processed file [%d/3]' % (i+1), flush=True)\n" \
           "sys.stdout.write('a\\rb\\n'); sys.stdout.flush()\nprint('tiếng Việt', flush=True)\n"
    lines = []
    r = ProcessRunner()
    rc = r.run([sys.executable, "-X", "utf8", "-c", code], cwd=tmp_path, log_file=tmp_path / "log.txt", on_line=lines.append)
    assert rc == 0
    assert "Processed file [3/3]" in lines and "tiếng Việt" in lines and "a" in lines and "b" in lines
    assert "tiếng Việt" in (tmp_path / "log.txt").read_text(encoding="utf-8")

    cancel = threading.Event()
    r2 = ProcessRunner(cancel)
    threading.Timer(0.8, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(CancelledError):
        r2.run([sys.executable, "-c", "import time\nwhile True: time.sleep(0.1)"], cwd=tmp_path,
               log_file=tmp_path / "log2.txt")
    assert time.monotonic() - t0 < 10


def test_runner_missing_exe(tmp_path):
    rc = ProcessRunner().run([str(tmp_path / "missing.exe")], cwd=tmp_path, log_file=tmp_path / "l.txt")
    assert rc != 0


def test_progress_tracker():
    t = ProgressTracker("features", 10)
    assert t.feed("Processed file [5/10]") == pytest.approx(0.5)
    s = ProgressTracker("sparse", 20)
    assert s.feed("Registering image #3 (num_reg_frames=10)") == pytest.approx(0.5)
    assert s.feed("Registering image #3 (12)") == pytest.approx(0.6)
    d = ProgressTracker("densify", num_images=4)
    v1 = d.feed("Depth-map for image   0 img_0001: 400x300 (1ms)")
    assert v1 is not None and 0 < v1 < 1
    assert d.feed("random text") is None
    assert d.feed("Estimated depth-maps 10 (50.00%, 1s)") is None  # thanh tiến độ chỉ có ở console riêng
    assert t.feed("Processed file [10/10]") <= 0.99


# ---------------------------------------------------------------- Visual C++ runtime
def test_versions_and_exit_codes():
    import sys

    from render3d.core import vcrt
    from render3d.core.errors import ToolFailedError

    v = vcrt.file_version(vcrt.system_dir() / "kernel32.dll")
    assert v is not None and len(v) == 4 and v[0] >= 6
    lv = vcrt.linker_version(Path(sys.executable))
    assert lv is not None and lv[0] == 14
    assert vcrt.linker_version(Path(__file__)) is None
    # NTSTATUS: dạng không dấu (Windows) và có dấu đều nhận ra
    assert "Visual C++" in vcrt.exit_code_hint(3221225781)
    assert "Visual C++" in vcrt.exit_code_hint(-1073741515)
    assert "bộ nhớ" in vcrt.exit_code_hint(0xC0000005)
    assert vcrt.exit_code_hint(1) == ""
    assert "0xC0000135" in ToolFailedError("COLMAP mapper", 3221225781, "").message
    assert "(mã 2)" in ToolFailedError("COLMAP mapper", 2, "").message


def test_runtime_status_text():
    from render3d.core.vcrt import RuntimeStatus

    st = RuntimeStatus(None, (14, 44, 1, 0), (14, 51))
    assert st.needs_action and "chưa cài" in st.text() and "14.44.1.0" in st.text()
    st = RuntimeStatus((14, 50, 35719, 0), None, (14, 51))
    assert st.outdated and st.needs_action and "nên cập nhật" in st.text()
    st = RuntimeStatus((14, 51, 1, 0), None, (14, 51))
    assert not st.needs_action and "✔" in st.text()


def test_app_local_runtime_copy_and_cleanup(tmp_path, monkeypatch):
    import shutil

    from render3d.core import vcrt

    sysdir = vcrt.system_dir()
    if not all((sysdir / n).is_file() for n in vcrt.REQUIRED):
        pytest.skip("máy kiểm thử chưa có VC++ runtime")
    src = tmp_path / "bundle"
    src.mkdir()
    for name in vcrt.REQUIRED:
        shutil.copy2(sysdir / name, src / name)
    monkeypatch.setattr(vcrt, "bundled_sources", lambda: [src])
    tool_dir = tmp_path / "colmap" / "bin"
    tool_dir.mkdir(parents=True)
    (tool_dir / "vcomp140.dll").write_bytes(b"shipped-by-tool")  # DLL công cụ tự mang theo: không được đụng tới

    monkeypatch.setenv("RENDER3D_FORCE_NO_VCRT", "1")  # giả lập máy chưa cài Redistributable
    assert vcrt.ensure_app_local(tool_dir)
    copied = set((tool_dir / vcrt.MARKER).read_text(encoding="utf-8").split())
    assert copied == set(vcrt.REQUIRED) - {"vcomp140.dll"}
    assert (tool_dir / "vcomp140.dll").read_bytes() == b"shipped-by-tool"
    assert vcrt.file_version(tool_dir / "msvcp140.dll") == vcrt.file_version(sysdir / "msvcp140.dll")
    assert vcrt.ensure_app_local(tool_dir)  # lần 2: không chép lại, vẫn đủ

    monkeypatch.delenv("RENDER3D_FORCE_NO_VCRT")  # đã cài Redistributable (cùng hoặc mới hơn) → gỡ bản sao
    assert vcrt.ensure_app_local(tool_dir)
    assert not (tool_dir / "msvcp140.dll").exists() and not (tool_dir / vcrt.MARKER).exists()
    assert (tool_dir / "vcomp140.dll").read_bytes() == b"shipped-by-tool"


def test_resolve_notes_missing_runtime(tmp_path, monkeypatch):
    from render3d.core import vcrt

    _install_fake(tmp_path / "tools", "colmap", "cpu")
    _install_fake(tmp_path / "tools", "openmvs", "cpu")
    monkeypatch.setenv("RENDER3D_FORCE_NO_VCRT", "1")
    monkeypatch.setattr(vcrt, "bundled_sources", lambda: [])
    ts = ToolManager(tmp_path / "tools").resolve("cpu", None)
    assert any("Visual C++" in n for n in ts.notes)
    monkeypatch.delenv("RENDER3D_FORCE_NO_VCRT")
    if vcrt.system_runtime_version() is not None:
        ts = ToolManager(tmp_path / "tools").resolve("cpu", None)
        assert not any("Visual C++" in n for n in ts.notes)


def test_bundled_sources_cover_runtime():
    from render3d.core import vcrt

    best = vcrt.bundled_runtime()
    assert all(n in best for n in vcrt.REQUIRED), sorted(best)


# ---------------------------------------------------------------- tải qua mạng
def _serve(tmp_path, payload: bytes, drop_after: int | None = None):
    """Máy chủ HTTP cục bộ (127.0.0.1) để thử tải mà không cần Internet."""
    import http.server
    import threading

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/missing":
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload[:drop_after] if drop_after else payload)
            if drop_after:
                self.connection.close()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_download_local_server(tmp_path):
    from render3d.core.errors import Render3DError
    from render3d.core.tools import download_file

    payload = bytes(range(256)) * 4096  # 1 MB
    srv, base = _serve(tmp_path, payload)
    try:
        seen = []
        download_file(base + "/file.bin", tmp_path / "a.bin", len(payload), lambda f, m: seen.append(f))
        assert (tmp_path / "a.bin").read_bytes() == payload
        with pytest.raises(Render3DError) as ei:
            download_file(base + "/missing", tmp_path / "b.bin")
        assert "HTTP 404" in ei.value.message and not (tmp_path / "b.bin.part").exists()
    finally:
        srv.shutdown()
    srv, base = _serve(tmp_path, payload, drop_after=1000)  # mất kết nối giữa chừng
    try:
        with pytest.raises(Render3DError) as ei:
            download_file(base + "/file.bin", tmp_path / "c.bin", len(payload))
        assert not (tmp_path / "c.bin").exists() and not (tmp_path / "c.bin.part").exists()
    finally:
        srv.shutdown()


def test_https_verification_fallback(monkeypatch):
    import socket
    import ssl
    import urllib.error
    import urllib.request

    from render3d.core import tools as tools_mod
    from render3d.core.errors import Render3DError

    ctxs = tools_mod.ssl_contexts()
    assert len(ctxs) == 2 and type(ctxs[0]).__module__.startswith("truststore")  # Windows trước, OpenSSL+certifi sau
    assert all(c.verify_mode == ssl.CERT_REQUIRED and c.check_hostname for c in ctxs)

    calls = []

    def fake_urlopen(url, context, timeout, tracker):
        calls.append(context)
        if len(calls) == 1:  # cách 1 lỗi chứng chỉ → phải thử cách 2
            raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "unable to get issuer certificate"))
        return "response"

    monkeypatch.setattr(tools_mod, "_open_with", fake_urlopen)
    assert tools_mod.open_url("https://example.invalid/x") == "response" and len(calls) == 2

    def always_bad(url, context, timeout, tracker):
        raise urllib.error.URLError(ssl.SSLCertVerificationError(1, "bad"))

    monkeypatch.setattr(tools_mod, "_open_with", always_bad)
    with pytest.raises(Render3DError) as ei:
        tools_mod.open_url("https://github.com/x")
    assert "chứng chỉ HTTPS của github.com" in ei.value.message and "ngày giờ" in ei.value.hint

    def no_dns(url, context, timeout, tracker):
        tracker.last = "https://release-assets.githubusercontent.com/a.zip"  # lỗi ở đích chuyển hướng
        raise urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed"))

    monkeypatch.setattr(tools_mod, "_open_with", no_dns)
    with pytest.raises(Render3DError) as ei:
        tools_mod.open_url("https://github.com/x", manual_hint="Chép file vào X.")
    msg = ei.value.message
    assert "Không kết nối được Internet" in msg
    assert "release-assets.githubusercontent.com (chuyển hướng từ github.com)" in msg
    assert ei.value.hint.endswith("Chép file vào X.") and "Cài từ file" not in ei.value.hint


def test_download_truncated_without_expected_size(tmp_path):
    from render3d.core.errors import Render3DError
    from render3d.core.tools import download_file

    payload = bytes(range(256)) * 4096
    srv, base = _serve(tmp_path, payload, drop_after=1000)  # Content-Length 1 MB nhưng chỉ gửi 1000 byte
    try:
        with pytest.raises(Render3DError) as ei:
            download_file(f"{base}/x.bin", tmp_path / "x.bin", None)
        assert "không trọn vẹn" in ei.value.message
        assert not (tmp_path / "x.bin").exists() and not (tmp_path / "x.bin.part").exists()
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- runner / tiến độ
def test_runner_cancel_after_tool_closes_pipe(tmp_path):
    """OpenMVS đóng stdout/stderr ngay khi chạy → runner vẫn phải dừng được công cụ."""
    import threading
    import time

    from render3d.core.errors import CancelledError
    from render3d.core.runner import ProcessRunner

    code = "import os, time; fd = os.open(os.devnull, os.O_WRONLY); os.dup2(fd, 1); os.dup2(fd, 2); time.sleep(60)"
    cancel = threading.Event()
    threading.Timer(1.0, cancel.set).start()
    t0 = time.monotonic()
    with pytest.raises(CancelledError):
        ProcessRunner(cancel).run([sys.executable, "-c", code], cwd=tmp_path, log_file=tmp_path / "x.log")
    assert time.monotonic() - t0 < 15
    assert "[đã hủy]" in (tmp_path / "x.log").read_text(encoding="utf-8")


def test_runner_reads_tool_log_file(tmp_path):
    from render3d.core.runner import ProcessRunner

    code = (
        "import os, sys, time\n"
        "fd = os.open(os.devnull, os.O_WRONLY); os.dup2(fd, 1); os.dup2(fd, 2)\n"
        "f = open(os.path.join(sys.argv[1], 'App-2612221230AB12CD.log'), 'w')\n"
        "for i in range(5):\n"
        "    f.write('line %d\\n' % i); f.flush(); time.sleep(0.15)\n"
        "f.write('last line without newline')\n"
        "f.close()\n"
    )
    (tmp_path / "App-old.log").write_text("old\n", encoding="utf-8")
    lines: list[str] = []
    runner = ProcessRunner()
    rc = runner.run([sys.executable, "-c", code, str(tmp_path)], cwd=tmp_path, log_file=tmp_path / "r.log",
                    on_line=lines.append, tail_glob=(tmp_path, "App-*.log"))
    assert rc == 0
    assert lines == [f"line {i}" for i in range(5)] + ["last line without newline"]
    assert not (tmp_path / "App-2612221230AB12CD.log").exists() and (tmp_path / "App-old.log").exists()
    assert "line 3" in (tmp_path / "r.log").read_text(encoding="utf-8")
    assert "last line" in runner.tail_text()


@pytest.mark.skipif(os.name != "nt", reason="Windows")
def test_runner_clears_inherited_dll_directory(tmp_path, monkeypatch):
    """Bản đóng gói: COLMAP/OpenMVS không được kế thừa SetDllDirectoryW(_internal) của PyInstaller."""
    from render3d.core import runner

    k32 = runner._kernel32()
    old = runner.dll_directory()
    d = tmp_path / "dlldir"
    d.mkdir()
    code = ("import ctypes; b = ctypes.create_unicode_buffer(4096); "
            "ctypes.windll.kernel32.GetDllDirectoryW(4096, b); print('DLLDIR=' + b.value)")
    k32.SetDllDirectoryW(str(d))
    try:
        out: list[str] = []
        r = runner.ProcessRunner()
        r.run([sys.executable, "-c", code], cwd=tmp_path, log_file=tmp_path / "a.log", on_line=out.append)
        assert out == [f"DLLDIR={d}"]  # cơ chế kế thừa có thật
        out.clear()
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        r.run([sys.executable, "-c", code], cwd=tmp_path, log_file=tmp_path / "b.log", on_line=out.append)
        assert out == ["DLLDIR="]
        assert runner.dll_directory() == str(d)  # tiến trình cha được khôi phục
    finally:
        k32.SetDllDirectoryW(old or None)


def test_launch_failure_message(tmp_path):
    from render3d.core.errors import LAUNCH_FAILED, ToolFailedError
    from render3d.core.runner import ProcessRunner

    rc = ProcessRunner().run([str(tmp_path / "khong_co.exe")], cwd=tmp_path, log_file=tmp_path / "l.log")
    assert rc == LAUNCH_FAILED
    err = ToolFailedError("COLMAP mapper", rc, "")
    assert "Không khởi động được" in err.message and "0xFFFF" not in err.message
    assert "Tải bản khuyến nghị" in err.hint


def test_progress_patterns_colmap42_openmvs24():
    from render3d.core.logparse import ProgressTracker, refine_iterations

    t = ProgressTracker("matching", 400)
    assert t.feed("I1222 12:00:00 Processing image [201/400]") == pytest.approx(0.5)
    assert t.feed("I1222 in 0.500s") is None  # đã có dòng tiến độ thật → bỏ cách đếm thời gian
    t = ProgressTracker("matching", 200)
    assert t.feed("Processing block [2/4, 1/4]") == pytest.approx(4 / 16)
    t = ProgressTracker("matching")
    assert t.feed("Processing block [3/5]") == pytest.approx(0.4)
    assert not t.failures
    t.feed("E1222 Failed to create feature matcher.")
    assert t.failures
    t = ProgressTracker("sparse", 50)
    assert t.feed("Running global positioning") == pytest.approx(0.35)
    assert t.feed("Registering image #3 (num_reg_frames=25)") == pytest.approx(0.5)
    t = ProgressTracker("densify", num_images=10)
    for _ in range(15):
        t.feed("12:00:00 [App     ] Depth-map for image   1 img_0001: 400x300 (1ms)")
    assert t.fraction == pytest.approx(0.45)
    assert t.feed("Depth-maps fused and filtered: 10 depth-maps, 1 depths, 1 points (85%), 1 hits") == pytest.approx(0.98)
    t = ProgressTracker("mesh")
    assert t.feed("Delaunay tetrahedras weighting completed: 1 cells, 2 faces") == pytest.approx(0.7)
    assert t.feed("Delaunay tetrahedras graph-cut completed (1 flow): 1 vertices") == pytest.approx(0.85)
    assert refine_iterations(2) == 45 + 22 and refine_iterations(1) == 45
    t = ProgressTracker("refine", total=refine_iterations(2))
    assert t.feed("12:00:00 [App     ] \t 1. f: 0.01000 (1.0e-05)\tg: 0.01") is not None
    t = ProgressTracker("texture")
    assert t.feed("Assigning the best view to each face completed: 10 faces, 1 patches") == pytest.approx(0.6)


def test_write_sequential_pairs(tmp_path):
    from render3d.core.pipeline import write_sequential_pairs

    names = [f"g0{1 + i % 2}/img_{i:04d}.jpg" for i in range(100)]
    n = write_sequential_pairs(names, tmp_path / "pairs.txt")
    lines = (tmp_path / "pairs.txt").read_text(encoding="utf-8").split("\n")[:-1]
    assert len(lines) == n == len(set(lines))
    pairs = {tuple(line.split(" ")) for line in lines}
    assert (names[0], names[1]) in pairs and (names[10], names[30]) in pairs  # 20 ảnh kế tiếp
    assert (names[0], names[64]) in pairs  # cách 2^6
    assert (names[0], names[99]) in pairs and (names[5], names[90]) in pairs  # nối vòng cuối → đầu
    assert (names[0], names[50]) not in pairs


def test_camera_groups_use_35mm_focal(tmp_path):
    from render3d.core.images import PreparedImage, assign_groups

    a = PreparedImage("a.jpg", "a", 400, 300, 400, 300, "Cam", "X", 4.2, 26)
    b = PreparedImage("b.jpg", "b", 400, 300, 400, 300, "Cam", "X", 4.2, 52)  # zoom số
    c = PreparedImage("c.jpg", "c", 400, 300, 400, 300, "Cam", "X", 4.2, 26)
    assert assign_groups([a, b, c]) == 2 and a.group == c.group != b.group


def test_vc_runtime_decisions(tmp_path, monkeypatch):
    import shutil

    from render3d.core import vcrt

    assert "concrt140.dll" in vcrt.REQUIRED  # opencv_core4.dll của OpenMVS nạp tĩnh
    sysdir = vcrt.system_dir()
    if not all((sysdir / n).is_file() for n in vcrt.REQUIRED):
        pytest.skip("máy kiểm thử chưa có VC++ runtime")
    src = tmp_path / "bundle"
    src.mkdir()
    for name in vcrt.REQUIRED:
        shutil.copy2(sysdir / name, src / name)
    ours = vcrt._min_required(vcrt.bundled_runtime([src, Path(sys.base_prefix)]))
    assert ours == min(vcrt.file_version(sysdir / n) for n in vcrt.ABI_DLLS)
    monkeypatch.setattr(vcrt, "bundled_sources", lambda: [src])
    tool_dir = tmp_path / "tool"
    tool_dir.mkdir()
    monkeypatch.setattr(vcrt, "system_runtime_version", lambda: (14, 29, 0, 0))  # hệ thống cũ hơn → chép
    assert vcrt.ensure_app_local(tool_dir)
    assert set(vcrt.REQUIRED) <= set((tool_dir / vcrt.MARKER).read_text(encoding="utf-8").split())
    (tool_dir / "msvcp140.dll").write_bytes(b"old copy")  # bản sao cũ của Render3D → được thay
    assert vcrt.ensure_app_local(tool_dir)
    assert vcrt.file_version(tool_dir / "msvcp140.dll") == vcrt.file_version(sysdir / "msvcp140.dll")
    monkeypatch.setattr(vcrt, "system_runtime_version", lambda: (14, 99, 0, 0))  # hệ thống mới hơn → gỡ
    assert vcrt.ensure_app_local(tool_dir)
    assert not (tool_dir / "msvcp140.dll").exists() and not (tool_dir / vcrt.MARKER).exists()


def test_tool_runtime_imports_are_required(tmp_path):
    """Mọi DLL VC++ runtime mà COLMAP/OpenMVS đã cài nạp tĩnh phải nằm trong vcrt.REQUIRED."""
    pefile = pytest.importorskip("pefile")
    from render3d.core import vcrt

    tools = Path(__file__).resolve().parents[1] / "tools"
    pes = [f for f in tools.rglob("*") if f.suffix.lower() in (".exe", ".dll") and "_download" not in f.parts]
    if not pes:
        pytest.skip("chưa cài công cụ")
    runtime = ("msvcp140", "vcruntime140", "vcomp140", "concrt140")
    found: set[str] = set()
    for f in pes:
        try:
            pe = pefile.PE(str(f), fast_load=True)
            pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
        except Exception:  # noqa: BLE001
            continue
        for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", []):
            name = entry.dll.decode("ascii", "replace").lower()
            if name.startswith(runtime):
                found.add(name)
        pe.close()
    assert found and found <= set(vcrt.REQUIRED) | set(vcrt.OPTIONAL), sorted(found - set(vcrt.REQUIRED))
