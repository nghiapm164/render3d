"""Quản lý công cụ ngoài: COLMAP và OpenMVS (bản CPU / CUDA).

Bố cục thư mục công cụ::

    tools/
      colmap/cpu/bin/colmap.exe      (bản không CUDA)
      colmap/cuda/bin/colmap.exe     (bản CUDA 13.2, kiến trúc 75..120)
      openmvs/cpu/DensifyPointCloud.exe ...
      openmvs/cuda/DensifyPointCloud.exe ...
      installed.json

Phiên bản và SHA256 được ghim theo dữ liệu chính thức của GitHub Releases.
"""

from __future__ import annotations

import errno
import fnmatch
import hashlib
import http.client
import json
import os
import shutil
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .errors import CancelledError, Render3DError, ToolsMissingError
from . import vcrt
from .gpu import GpuInfo

OPENMVS_APPS = ("InterfaceCOLMAP", "DensifyPointCloud", "ReconstructMesh", "RefineMesh", "TextureMesh")

MANIFEST: dict[str, dict] = {
    "colmap": {
        "version": "4.2.1",
        "exe": "bin/colmap.exe",
        "variants": {
            "cpu": {
                "url": "https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-nocuda.zip",
                "sha256": "c493d88cb4a43f21afba42cb55bf786e5434a0420e73db0ba1454c5d8b3686ae",
                "size": 127731595,
                "archive": "zip",
                "strip": "",
            },
            "cuda": {
                "url": "https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip",
                "sha256": "e9c5cbd84c2ea986d2e970a2473fc2d2e6b34a2cdcf5d3df2765c319a63af881",
                "size": 414666626,
                "archive": "zip",
                "strip": "",
            },
        },
        "prune": ["bin/*_test.exe", "RUN_TESTS.bat", "bin/gtest*.dll", "bin/gmock*.dll"],
    },
    "openmvs": {
        "version": "2.4.0",
        "exe": "DensifyPointCloud.exe",
        "variants": {
            "cpu": {
                "url": "https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_Windows_x64.zip",
                "sha256": "0c31660c15c9ebc4c106873cf67564d9570d404aef7a6403451da1b6178b2167",
                "size": 22363227,
                "archive": "zip",
                "strip": "vc17/x64/Release/",
            },
            "cuda": {
                "url": "https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_Windows_x64_CUDA.7z",
                "sha256": "6aac6b14ef478e501d2514cd1d74ed20e659b53b3bc2835d45a473ddfb921621",
                "size": 11334115,
                "archive": "7z",
                "strip": "",
            },
        },
        "prune": ["*.lib", "*.exp", "Tests.exe"],
    },
}

ProgressFn = Callable[[float, str], None]


@dataclass
class ToolSet:
    """Các lệnh đã chọn cho một lần chạy.

    Mỗi công cụ là một *tiền tố lệnh* (list) để kiểm thử có thể thay bằng
    ``[python, fake_tool.py]``. ``*_build`` cho biết bản biên dịch (cpu/cuda) —
    quan trọng vì tùy chọn ``--cuda-device`` chỉ tồn tại trong bản CUDA của OpenMVS.
    """

    colmap: list[str]
    openmvs: dict[str, list[str]]
    colmap_build: str = "cpu"
    colmap_use_gpu: bool = False
    openmvs_build: str = "cpu"
    openmvs_use_cuda: bool = False
    openmvs_cpu: dict[str, list[str]] | None = None  # bản CPU riêng (dự phòng khi CUDA lỗi)
    gpu: GpuInfo | None = None
    notes: list[str] = field(default_factory=list)

    def openmvs_device_args(self, force_cpu: bool = False) -> list[str]:
        """Tham số chọn thiết bị cho OpenMVS (rỗng với bản CPU vì không có tùy chọn này)."""
        if self.openmvs_build != "cuda":
            return []
        use_cuda = self.openmvs_use_cuda and not force_cpu
        return ["--cuda-device", "-1" if use_cuda else "-2"]

    def describe(self) -> str:
        gpu = self.gpu.label() if self.gpu else "không dùng GPU NVIDIA"
        return (
            f"COLMAP: {'GPU (CUDA)' if self.colmap_use_gpu else 'CPU'} · "
            f"OpenMVS: {'GPU (CUDA)' if self.openmvs_use_cuda else 'CPU'} · {gpu}"
        )


class ToolManager:
    def __init__(self, tools_dir: Path) -> None:
        self.tools_dir = Path(tools_dir)

    # --------------------------------------------------------------- query
    def variant_dir(self, tool: str, variant: str) -> Path:
        return self.tools_dir / tool / variant

    def is_installed(self, tool: str, variant: str) -> bool:
        base = self.variant_dir(tool, variant)
        if tool == "colmap":
            return (base / MANIFEST["colmap"]["exe"]).is_file()
        return all((base / f"{app}.exe").is_file() for app in OPENMVS_APPS)

    def installed_variants(self, tool: str) -> list[str]:
        return [v for v in ("cuda", "cpu") if self.is_installed(tool, v)]

    def exe_dir(self, tool: str, variant: str) -> Path:
        return self.colmap_exe(variant).parent if tool == "colmap" else self.variant_dir("openmvs", variant)

    def colmap_exe(self, variant: str) -> Path:
        return self.variant_dir("colmap", variant) / MANIFEST["colmap"]["exe"]

    def openmvs_exe(self, variant: str, app: str) -> Path:
        return self.variant_dir("openmvs", variant) / f"{app}.exe"

    def installed_exes(self) -> list[Path]:
        exes = [self.colmap_exe(v) for v in self.installed_variants("colmap")]
        exes += [self.openmvs_exe(v, "DensifyPointCloud") for v in self.installed_variants("openmvs")]
        return exes

    def runtime_status(self) -> "vcrt.RuntimeStatus":
        return vcrt.runtime_status(self.installed_exes())

    def status(self) -> dict[str, dict[str, bool]]:
        return {tool: {v: self.is_installed(tool, v) for v in ("cpu", "cuda")} for tool in MANIFEST}

    def recommended_variants(self, gpu: GpuInfo | None) -> dict[str, str]:
        if gpu is not None and gpu.colmap_cuda_ok():
            return {"colmap": "cuda", "openmvs": "cuda"}
        return {"colmap": "cpu", "openmvs": "cpu"}

    def resolve(
        self,
        compute: str = "auto",
        gpu: GpuInfo | None = None,
        openmvs_cuda_failed: bool = False,
    ) -> ToolSet:
        """Chọn bản công cụ phù hợp phần cứng. ``compute``: auto | gpu | cpu."""
        notes: list[str] = []
        hint = "Mở Công cụ → Tải bản khuyến nghị (hoặc chạy: render3d-cli tools install)."
        gpu_allowed = compute != "cpu" and gpu is not None
        if compute == "gpu" and gpu is None:
            notes.append("Đã chọn chạy GPU nhưng không tìm thấy GPU NVIDIA → dùng CPU.")

        # ---- COLMAP
        have_cpu = self.is_installed("colmap", "cpu")
        have_cuda = self.is_installed("colmap", "cuda")
        if not (have_cpu or have_cuda):
            raise ToolsMissingError("Chưa có COLMAP.", hint=hint)
        colmap_gpu = False
        if gpu_allowed:
            if not have_cuda:
                notes.append("Có GPU NVIDIA nhưng chưa cài COLMAP bản CUDA → COLMAP chạy CPU.")
            elif not gpu.colmap_cuda_ok():
                notes.append(gpu.colmap_cuda_problem() + " → COLMAP chạy CPU.")
            else:
                colmap_gpu = True
        # Bản CUDA vẫn chạy được bằng CPU (use_gpu=0) nếu không có bản CPU.
        colmap_build = "cuda" if colmap_gpu or not have_cpu else "cpu"

        # ---- OpenMVS
        have_mcpu = self.is_installed("openmvs", "cpu")
        have_mcuda = self.is_installed("openmvs", "cuda")
        if not (have_mcpu or have_mcuda):
            raise ToolsMissingError("Chưa có OpenMVS.", hint=hint)
        mvs_cuda = gpu_allowed and have_mcuda and not openmvs_cuda_failed
        if gpu_allowed and have_mcuda and openmvs_cuda_failed:
            notes.append("OpenMVS bản CUDA từng lỗi trên máy này → dùng CPU (có thể đặt lại trong Cài đặt).")
        if gpu_allowed and not have_mcuda:
            notes.append("Chưa cài OpenMVS bản CUDA → OpenMVS chạy CPU.")
        mvs_build = "cuda" if mvs_cuda or not have_mcpu else "cpu"

        openmvs = {app: [str(self.openmvs_exe(mvs_build, app))] for app in OPENMVS_APPS}
        openmvs_cpu = None
        if mvs_build == "cuda" and have_mcpu:
            openmvs_cpu = {app: [str(self.openmvs_exe("cpu", app))] for app in OPENMVS_APPS}
        dirs = {self.exe_dir("colmap", colmap_build), self.exe_dir("openmvs", mvs_build)}
        if openmvs_cpu:
            dirs.add(self.exe_dir("openmvs", "cpu"))
        ok = [vcrt.ensure_app_local(d) for d in sorted(dirs)]  # chép cho mọi thư mục, không dừng ở cái đầu
        if not all(ok):
            sys_ver = vcrt.system_runtime_version()
            if sys_ver is None:
                notes.append("Máy chưa có Microsoft Visual C++ Redistributable (x64) — COLMAP/OpenMVS sẽ không "
                             "chạy. Cài trong Công cụ → Cài/Cập nhật Visual C++ Runtime…, hoặc tải tại "
                             + vcrt.REDIST_URL)
            else:
                notes.append("Không chép được Visual C++ Runtime đi kèm vào thư mục công cụ; máy đang có bản "
                             + vcrt.fmt_version(sys_ver) + " — nên cập nhật trong Công cụ → Cài/Cập nhật "
                             "Visual C++ Runtime….")
        return ToolSet(
            colmap=[str(self.colmap_exe(colmap_build))],
            openmvs=openmvs,
            colmap_build=colmap_build,
            colmap_use_gpu=colmap_gpu,
            openmvs_build=mvs_build,
            openmvs_use_cuda=mvs_cuda,
            openmvs_cpu=openmvs_cpu,
            gpu=gpu if gpu_allowed else None,
            notes=notes,
        )

    # ------------------------------------------------------------- install
    def install(
        self,
        tool: str,
        variant: str,
        progress: ProgressFn | None = None,
        cancel: threading.Event | None = None,
        archive_path: Path | None = None,
    ) -> Path:
        """Tải (hoặc dùng ``archive_path`` có sẵn), kiểm tra SHA256, giải nén vào tools/<tool>/<variant>."""
        spec = MANIFEST[tool]["variants"][variant]
        progress = progress or (lambda f, m: None)
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = self.tools_dir / "_download"
        tmp_dir.mkdir(exist_ok=True)
        archive = Path(archive_path) if archive_path else tmp_dir / Path(spec["url"]).name
        try:
            if not archive_path:
                download_file(spec["url"], archive, spec.get("size"), progress, cancel, weight=0.8)
            progress(0.82, "Đang kiểm tra SHA256…")
            digest = sha256_file(archive)
            if digest.lower() != spec["sha256"].lower():
                raise Render3DError(
                    f"File tải về bị sai mã kiểm tra ({archive.name}).",
                    hint="Thử tải lại; kiểm tra kết nối mạng hoặc proxy.",
                    detail=f"SHA256 {digest} ≠ {spec['sha256']}",
                )
            target = self.variant_dir(tool, variant)
            staging = target.with_name(target.name + "_new")
            if staging.exists():
                shutil.rmtree(staging)
            progress(0.85, "Đang giải nén…")
            extract_archive(archive, spec["archive"], staging, spec.get("strip", ""))
            prune(staging, MANIFEST[tool].get("prune", []))
            if target.exists():
                shutil.rmtree(target)
            staging.rename(target)
            self._write_installed(tool, variant, digest)
            vcrt.ensure_app_local(self.exe_dir(tool, variant))
            progress(1.0, "Hoàn tất")
            return target
        finally:
            if not archive_path and archive.exists():
                try:
                    archive.unlink()
                except OSError:
                    pass
            try:
                tmp_dir.rmdir()
            except OSError:
                pass

    def _write_installed(self, tool: str, variant: str, digest: str) -> None:
        path = self.tools_dir / "installed.json"
        data: dict = {}
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                data = {}
        data.setdefault(tool, {})[variant] = {
            "version": MANIFEST[tool]["version"],
            "sha256": digest,
            "installed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ------------------------------------------------------------------ helpers
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def ssl_contexts() -> list[ssl.SSLContext]:
    """Các cách xác thực HTTPS, thử lần lượt.

    1. Kho chứng chỉ của Windows qua API gốc (``truststore``): giống trình duyệt — Windows tự tải root CA /
       chứng chỉ trung gian còn thiếu. Python/OpenSSL thuần chỉ thấy các root *đã có sẵn* trong kho; máy chủ
       Windows mới cài thường thiếu → lỗi CERTIFICATE_VERIFY_FAILED ngắt quãng (tùy chuỗi chứng chỉ máy chủ gửi).
    2. OpenSSL + kho Windows + bộ root CA của Mozilla (``certifi``).
    """
    contexts: list[ssl.SSLContext] = []
    if not os.environ.get("RENDER3D_NO_TRUSTSTORE"):
        try:
            import truststore

            contexts.append(truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
        except Exception:  # noqa: BLE001
            pass
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        pass
    contexts.append(ctx)
    return contexts


TOOLS_MANUAL_HINT = "Có thể tải thủ công trên máy khác rồi dùng «Cài từ file đã tải…»."


def tls_mode() -> str:
    """Cách xác thực HTTPS đang dùng (ghi vào báo cáo tự kiểm tra / chi tiết lỗi)."""
    names = [type(c).__module__.split(".")[0] for c in ssl_contexts()]
    return "truststore + OpenSSL/certifi" if "truststore" in names else "chỉ OpenSSL"


def _network_error(url: str, exc: BaseException, origin: str | None = None,
                   manual_hint: str | None = None) -> Render3DError:
    """``url``: địa chỉ thực sự lỗi (có thể là đích chuyển hướng); ``origin``: địa chỉ ban đầu."""
    host = urllib.parse.urlsplit(url).hostname or url
    origin_host = urllib.parse.urlsplit(origin).hostname if origin else None
    where = host if not origin_host or origin_host == host else f"{host} (chuyển hướng từ {origin_host})"
    urls = url if not origin or origin == url else f"{origin} → {url}"
    manual = TOOLS_MANUAL_HINT if manual_hint is None else manual_hint
    reason = getattr(exc, "reason", exc)
    if isinstance(exc, urllib.error.HTTPError):
        return Render3DError(f"Máy chủ {where} trả về lỗi HTTP {exc.code} khi tải.",
                             hint=("Thử lại sau. " + manual).strip(), detail=f"{urls}\n{exc}")
    if isinstance(reason, ssl.SSLCertVerificationError):
        return Render3DError(f"Không xác thực được chứng chỉ HTTPS của {where}.",
                             hint=("Kiểm tra ngày giờ của máy (sai giờ làm chứng chỉ không hợp lệ) và proxy/tường "
                                   "lửa. " + manual).strip(), detail=f"{urls}\n{reason}\nTLS: {tls_mode()}")
    if isinstance(reason, socket.gaierror):
        return Render3DError(f"Không kết nối được Internet (không tìm thấy {where}).",
                             hint=("Kiểm tra mạng / DNS / proxy / danh sách tên miền được phép của máy chủ. "
                                   + manual).strip(), detail=f"{urls}\n{reason}")
    if isinstance(reason, (TimeoutError, socket.timeout)):
        return Render3DError(f"Hết thời gian chờ khi kết nối {where}.",
                             hint=("Mạng chậm hoặc bị chặn — thử lại. " + manual).strip(), detail=f"{urls}\n{reason}")
    return Render3DError(f"Lỗi mạng khi tải từ {where}.", hint=("Thử lại. " + manual).strip(),
                         detail=f"{urls}\n{exc!r}")


class _RedirectTracker(urllib.request.HTTPRedirectHandler):
    """Ghi lại đích chuyển hướng (github.com → release-assets…, aka.ms → download.visualstudio…)
    để báo lỗi đúng máy chủ bị chặn."""

    def __init__(self) -> None:
        super().__init__()
        self.last: str | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.last = newurl
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_with(url: str, ctx: ssl.SSLContext, timeout: float, tracker: _RedirectTracker):
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx), tracker)
    return opener.open(urllib.request.Request(url, headers={"User-Agent": "Render3D/1.0"}), timeout=timeout)


def open_url(url: str, timeout: float = 60, manual_hint: str | None = None):
    """Mở URL (theo chuyển hướng) với xác thực HTTPS chặt chẽ; lỗi mạng → Render3DError tiếng Việt."""
    last: BaseException | None = None
    last_failed = url
    for ctx in ssl_contexts():
        tracker = _RedirectTracker()
        try:
            return _open_with(url, ctx, timeout, tracker)
        except urllib.error.URLError as exc:
            failed = getattr(exc, "url", None) or tracker.last or url
            if isinstance(getattr(exc, "reason", None), ssl.SSLCertVerificationError):
                last, last_failed = exc, failed  # thử cách xác thực tiếp theo
                continue
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
            raise _network_error(failed, exc, origin=url, manual_hint=manual_hint) from exc
        except (OSError, ssl.SSLError, http.client.HTTPException) as exc:
            raise _network_error(tracker.last or url, exc, origin=url, manual_hint=manual_hint) from exc
    raise _network_error(last_failed, last or OSError("no SSL context"), origin=url, manual_hint=manual_hint)


def download_file(
    url: str,
    dest: Path,
    expected_size: int | None = None,
    progress: ProgressFn | None = None,
    cancel: threading.Event | None = None,
    weight: float = 1.0,
    manual_hint: str | None = None,
) -> None:
    progress = progress or (lambda f, m: None)
    tmp = dest.with_suffix(dest.suffix + ".part")
    announced = 0
    try:
        with open_url(url, manual_hint=manual_hint) as resp, open(tmp, "wb") as out:
            try:
                announced = max(0, int(resp.headers.get("Content-Length") or 0))
            except ValueError:
                announced = 0
            total = expected_size or announced
            done = 0
            last = 0.0
            while True:
                if cancel is not None and cancel.is_set():
                    raise CancelledError()
                block = resp.read(1 << 20)
                if not block:
                    break
                out.write(block)
                done += len(block)
                now = time.monotonic()
                if now - last > 0.2:
                    last = now
                    if total:
                        progress(weight * min(1.0, done / total), f"Đang tải {done / 1e6:.0f}/{total / 1e6:.0f} MB")
                    else:
                        progress(0.0, f"Đang tải {done / 1e6:.0f} MB")
    except (OSError, http.client.HTTPException) as exc:
        tmp.unlink(missing_ok=True)
        if getattr(exc, "winerror", None) in (5, 112) or getattr(exc, "errno", None) in (errno.ENOSPC, errno.EACCES):
            raise Render3DError(f"Không ghi được file tải về vào {dest.parent}.",
                                hint="Kiểm tra dung lượng ổ đĩa còn trống và quyền ghi thư mục.",
                                detail=repr(exc)) from exc
        raise Render3DError("Mất kết nối khi đang tải.", hint="Thử tải lại.", detail=f"{url}\n{exc!r}") from exc
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    # http.client không báo lỗi khi kết nối đóng sớm → tự so với kích thước mong đợi / Content-Length.
    expected = expected_size or announced
    size = tmp.stat().st_size
    if expected and size != expected:
        tmp.unlink(missing_ok=True)
        raise Render3DError(f"Tải về không trọn vẹn ({size} / {expected} byte) — kết nối bị ngắt giữa chừng.",
                            hint="Thử tải lại.", detail=url)
    os.replace(tmp, dest)


def extract_archive(archive: Path, kind: str, dest: Path, strip: str = "") -> None:
    dest.mkdir(parents=True, exist_ok=True)
    strip = strip.replace("\\", "/")
    if kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                name = info.filename.replace("\\", "/")
                if strip:
                    if not name.startswith(strip):
                        continue
                    name = name[len(strip):]
                if not name or name.endswith("/"):
                    continue
                target = _safe_join(dest, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
    elif kind == "7z":
        try:
            import py7zr
        except ImportError as exc:  # pragma: no cover - phụ thuộc môi trường
            raise Render3DError("Thiếu thư viện py7zr để giải nén gói .7z.") from exc
        tmp = dest.with_name(dest.name + "_7z")
        if tmp.exists():
            shutil.rmtree(tmp)
        with py7zr.SevenZipFile(archive, mode="r") as zf:
            zf.extractall(path=tmp)
        src_root = tmp / strip if strip else tmp
        for item in src_root.rglob("*"):
            if item.is_file():
                rel = item.relative_to(src_root).as_posix()
                target = _safe_join(dest, rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(item), target)
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        raise ValueError(f"Unknown archive type {kind}")


def _safe_join(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if not str(target).startswith(str(root.resolve())):
        raise Render3DError(f"Đường dẫn không hợp lệ trong gói nén: {rel}")
    return target


def prune(root: Path, patterns: list[str]) -> None:
    for path in list(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if any(fnmatch.fnmatch(rel, pat) for pat in patterns):
            path.unlink()
