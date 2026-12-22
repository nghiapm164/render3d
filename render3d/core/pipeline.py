"""Điều phối toàn bộ quy trình dựng mô hình 3D cho một hiện vật.

Mỗi bước có *dấu vân tay* (fingerprint) gồm các tùy chọn liên quan + dấu vân tay bước trước.
Bước đã xong với cùng dấu vân tay và còn đủ file đầu ra sẽ được bỏ qua → chạy tiếp được sau
khi dừng/mất kết nối, và đổi tùy chọn chỉ chạy lại từ bước bị ảnh hưởng.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import threading
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .. import paths
from . import colmap_model, masks as masks_mod, meshio, meshops, quality, vcrt
from .errors import CancelledError, ReconstructionError, Render3DError, ToolFailedError
from .images import assign_groups, prepare_images
from .logparse import ProgressTracker, refine_iterations
from .preview import save_preview
from .project import STEP_IDS, Project, StepState
from .report import fmt_duration, write_report
from .runner import ProcessRunner
from .settings import AppSettings
from .tools import ToolSet


@dataclass(frozen=True)
class StepDef:
    id: str
    title: str
    weight: float
    option_keys: tuple[str, ...] = ()
    version: int = 1


STEPS: list[StepDef] = [
    StepDef("prepare", "Chuẩn bị & kiểm tra ảnh", 3, ("prepare_max_image_size",)),
    StepDef("masks", "Tách nền (mặt nạ)", 4, ("use_masks", "mask_model")),
    StepDef("features", "Trích xuất đặc trưng", 8, ("feature_max_image_size", "sift_max_num_features", "camera_model")),
    StepDef("matching", "So khớp ảnh", 10, ("matcher", "guided_matching")),
    StepDef("sparse", "Định vị camera (dựng thưa)", 10, ("mapper",)),
    StepDef("undistort", "Khử méo ảnh", 3, ("undistort_max_image_size",)),
    StepDef("convert", "Chuyển sang OpenMVS", 1),
    StepDef("densify", "Đám mây điểm dày", 30, ("densify_resolution_level", "densify_max_resolution",
                                                 "densify_min_resolution", "densify_number_views")),
    StepDef("mesh", "Dựng lưới bề mặt", 10, ("mesh_target_faces", "mesh_remove_spurious", "mesh_close_holes",
                                             "mesh_smooth")),
    StepDef("refine", "Tinh chỉnh lưới", 8, ("refine", "refine_resolution_level", "refine_scales")),
    StepDef("cleanup", "Làm sạch lưới", 1, ("keep_largest_component", "min_component_ratio")),
    StepDef("texture", "Dán texture", 8, ("texture_resolution_level", "texture_max_size")),
    StepDef("export", "Chuẩn hóa & xuất file", 3, ("auto_orient", "real_size_cm", "real_size_axis", "exports")),
]
STEP_BY_ID = {s.id: s for s in STEPS}
STEP_TITLES = {s.id: s.title for s in STEPS}
assert [s.id for s in STEPS] == STEP_IDS


class PipelineListener:
    """Nhận sự kiện tiến độ (giao diện và CLI cài đặt lại các hàm này)."""

    def step_started(self, step_id: str, title: str) -> None: ...

    def step_progress(self, step_id: str, fraction: float, message: str) -> None: ...

    def step_finished(self, step_id: str, status: str, seconds: float, message: str) -> None: ...

    def log(self, text: str) -> None: ...

    def warning(self, text: str) -> None: ...


def overall_fraction(project: Project, current: str | None = None, current_fraction: float = 0.0) -> float:
    total = sum(s.weight for s in STEPS)
    done = 0.0
    for s in STEPS:
        st = project.steps[s.id].status
        if st in ("done", "skipped"):
            done += s.weight
        elif s.id == current:
            done += s.weight * current_fraction
    return done / total


def _sha(data) -> str:
    return hashlib.sha1(json.dumps(data, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


class Pipeline:
    def __init__(
        self,
        project: Project,
        tools: ToolSet,
        settings: AppSettings,
        listener: PipelineListener | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self.p = project
        self.tools = tools
        self.settings = settings
        self.listener = listener or PipelineListener()
        self.cancel = cancel_event or threading.Event()
        self.runner = ProcessRunner(self.cancel)
        self.threads = settings.threads()
        self._openmvs_force_cpu = False
        self._colmap_force_cpu = False
        self._current: str | None = None

    # ================================================================ fingerprints
    def fingerprints(self) -> dict[str, str]:
        opts = self.p.options.to_dict()
        prev = _sha(sorted(self.p.sources))
        fps: dict[str, str] = {}
        for step in STEPS:
            data = {k: opts.get(k) for k in step.option_keys}
            data["_v"] = step.version
            data["_prev"] = prev
            fps[step.id] = prev = _sha(data)
        return fps

    # ================================================================ run
    def run(self) -> bool:
        p = self.p
        if not paths.is_ascii_path(p.root):
            raise Render3DError(
                "Thư mục dự án có ký tự có dấu — COLMAP/OpenMVS không xử lý được.",
                hint="Đặt thư mục làm việc là đường dẫn không dấu (Cài đặt).",
            )
        fps = self.fingerprints()
        start_index = self._first_step_to_run(fps)
        p.status = "running"
        p.message = ""
        if start_index == 0:
            p.warnings = []
        p.save()
        self.listener.log(f"=== {p.name} — {self.tools.describe()}")
        for note in self.tools.notes:
            self._warn(note)
        if start_index >= len(STEPS):
            p.status = "done"
            p.message = "Đã hoàn tất trước đó (không có gì thay đổi)."
            p.save()
            for s in STEPS:
                self.listener.step_finished(s.id, p.steps[s.id].status, p.steps[s.id].seconds, "đã có")
            return True
        for s in STEPS[:start_index]:
            st = p.steps[s.id]
            self.listener.step_finished(s.id, st.status, st.seconds, st.message or "đã có từ lần trước")
        p.reset_from(STEPS[start_index].id)
        p.save()
        t0 = time.monotonic()
        try:
            for step in STEPS[start_index:]:
                self._run_step(step, fps[step.id])
            p.status = "done"
            p.stats["total_seconds"] = round(sum(p.steps[s].seconds for s in STEP_IDS), 1)
            p.message = f"Hoàn tất sau {fmt_duration(time.monotonic() - t0)}."
            p.save()
            try:  # cập nhật báo cáo với trạng thái cuối
                write_report(p, STEP_TITLES)
            except Exception:
                pass
            self.listener.log(f"=== Hoàn tất: {p.name}")
            return True
        except CancelledError:
            p.status = "cancelled"
            p.message = "Đã dừng — bấm Dựng 3D để chạy tiếp từ bước dở dang."
            p.save()
            raise
        except Render3DError as exc:
            p.status = "failed"
            p.message = exc.message + (f" Gợi ý: {exc.hint}" if exc.hint else "")
            p.save()
            self.listener.log(f"LỖI: {exc.user_text()}")
            if exc.detail:
                self.listener.log(exc.detail)
            raise
        except Exception as exc:  # lỗi lập trình / môi trường
            p.status = "failed"
            p.message = f"Lỗi không mong đợi: {exc}"
            p.save()
            self.listener.log(traceback.format_exc())
            raise Render3DError(f"Lỗi không mong đợi: {exc}", detail=traceback.format_exc()) from exc

    def _first_step_to_run(self, fps: dict[str, str]) -> int:
        p = self.p
        first = len(STEPS)
        for i, s in enumerate(STEPS):
            st = p.steps[s.id]
            if st.status not in ("done", "skipped") or st.fingerprint != fps[s.id]:
                first = i
                break
        if first == len(STEPS):
            if self._outputs_ok("export"):
                return first
            first = len(STEPS) - 1
        # Lùi lại nếu thiếu dữ liệu đầu vào (ví dụ đã xóa file trung gian).
        while first > 0 and not self._inputs_ok(STEPS[first].id):
            first -= 1
        return first

    def _run_step(self, step: StepDef, fingerprint: str) -> None:
        p = self.p
        if self.cancel.is_set():
            raise CancelledError()
        st = StepState(status="running")
        p.steps[step.id] = st
        p.save()
        self._current = step.id
        self.listener.step_started(step.id, step.title)
        t0 = time.monotonic()
        try:
            status, message, info = getattr(self, f"_step_{step.id}")()
        except CancelledError:
            st.status = "cancelled"
            st.seconds = time.monotonic() - t0
            p.save()
            self.listener.step_finished(step.id, "cancelled", st.seconds, "Đã dừng")
            raise
        except Exception as exc:
            st.status = "failed"
            st.seconds = time.monotonic() - t0
            st.message = exc.message if isinstance(exc, Render3DError) else str(exc)
            p.save()
            self.listener.step_finished(step.id, "failed", st.seconds, st.message)
            raise
        st.status = status
        st.message = message
        st.info = info or {}
        st.fingerprint = fingerprint
        st.seconds = time.monotonic() - t0
        st.finished_at = time.strftime("%Y-%m-%d %H:%M:%S")
        p.save()
        self.listener.step_finished(step.id, status, st.seconds, message)

    # ================================================================ helpers
    def _progress(self, fraction: float, message: str = "") -> None:
        if self._current:
            self.listener.step_progress(self._current, max(0.0, min(1.0, fraction)), message)

    def _warn(self, text: str) -> None:
        if text not in self.p.warnings:
            self.p.warnings.append(text)
        self.listener.warning(text)

    def _check_cancel(self) -> None:
        if self.cancel.is_set():
            raise CancelledError()

    def _log_path(self, step_id: str) -> Path:
        return self.p.logs_dir / f"{STEP_IDS.index(step_id) + 1:02d}_{step_id}.log"

    def _tool_env(self, args: list) -> dict[str, str] | None:
        """COLMAP cần biết thư mục plugin Qt và DLL (giống COLMAP.bat)."""
        exe = Path(str(args[0]))
        if exe.name.lower() != "colmap.exe":
            return None
        env = dict(os.environ)
        env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
        plugins = exe.parent.parent / "plugins"
        if plugins.is_dir():
            env["QT_PLUGIN_PATH"] = str(plugins)
        return env

    def _run_tool(self, step_id: str, args: list, cwd: Path, tracker: ProgressTracker | None = None,
                  tail_glob: tuple[Path, str] | None = None) -> int:
        def on_line(line: str) -> None:
            self.listener.log(line)
            if tracker is not None:
                frac = tracker.feed(line)
                if frac is not None:
                    self._progress(frac)

        return self.runner.run(args, cwd=cwd, log_file=self._log_path(step_id), on_line=on_line,
                               env=self._tool_env(args), tail_glob=tail_glob)

    def _fail(self, tool: str, rc: int, hint: str = "") -> None:
        crash = vcrt.exit_code_hint(rc)
        if crash:
            hint = f"{crash} {hint}".strip()
        raise ToolFailedError(tool, rc, self.runner.tail_text(), hint=hint)

    @staticmethod
    def _rmtree(path: Path) -> None:
        if path.exists():
            shutil.rmtree(path, ignore_errors=True)

    def _image_names(self) -> list[str]:
        return [im.name for im in self.p.images]

    @property
    def _use_masks(self) -> bool:
        return bool(self.p.options.use_masks)

    def _sparse_model_path(self) -> Path:
        rel = self.p.steps["sparse"].info.get("model_path", "")
        return self.p.root / rel if rel else self.p.sparse_root / "0"

    def _mesh_input(self) -> Path:
        refine = self.p.mvs_dir / "scene_refine.ply"
        if self.p.options.refine and refine.is_file():
            return refine
        return self.p.mvs_dir / "scene_mesh.ply"

    # ---------------------------------------------------------------- input/output checks
    def _outputs_ok(self, step_id: str) -> bool:
        p, mvs = self.p, self.p.mvs_dir
        o = p.options
        if step_id == "prepare":
            return bool(p.images) and all((p.images_dir / im.name).is_file() for im in p.images)
        if step_id == "masks":
            return (not o.use_masks) or all((p.masks_dir / f"{n}.png").is_file() for n in self._image_names())
        if step_id in ("features", "matching"):
            return p.database_path.is_file()
        if step_id == "sparse":
            return (self._sparse_model_path() / "images.bin").is_file()
        if step_id == "undistort":
            ok = (p.dense_dir / "sparse").is_dir() and (p.dense_dir / "images").is_dir()
            return ok and ((not o.use_masks) or (p.dense_dir / "masks").is_dir())
        if step_id == "convert":
            return (mvs / "scene.mvs").is_file()
        if step_id == "densify":
            return (mvs / "scene_dense.mvs").is_file()
        if step_id == "mesh":
            return (mvs / "scene_mesh.ply").is_file()
        if step_id == "refine":
            return (not o.refine) or (mvs / "scene_refine.ply").is_file()
        if step_id == "cleanup":
            return (mvs / "scene_clean.ply").is_file()
        if step_id == "texture":
            return (mvs / "scene_texture.obj").is_file()
        if step_id == "export":
            files = [p.root / rel for rels in p.outputs.values() for rel in rels]
            return bool(files) and all(f.is_file() for f in files)
        return False

    def _inputs_ok(self, step_id: str) -> bool:
        ok = self._outputs_ok
        req = {
            "prepare": [],
            "masks": ["prepare"],
            "features": ["prepare", "masks"],
            "matching": ["features"],
            "sparse": ["prepare", "matching"],
            "undistort": ["prepare", "sparse", "masks"],
            "convert": ["undistort"],
            "densify": ["convert", "undistort"],
            "mesh": ["densify"],
            "refine": ["densify", "mesh"],
            "cleanup": ["mesh", "refine"],
            "texture": ["densify", "cleanup", "undistort"],
            "export": ["texture", "sparse"],
        }[step_id]
        return all(ok(s) for s in req)

    # ================================================================ steps
    def _step_prepare(self):
        p, o = self.p, self.p.options
        sources = [Path(s) for s in p.sources]
        existing = [s for s in sources if s.is_file()]
        if len(existing) < len(sources):
            self._warn(f"Không tìm thấy {len(sources) - len(existing)} ảnh gốc (đã bị xóa/di chuyển?).")
        if len(existing) < 3:
            raise ReconstructionError("Cần ít nhất 3 ảnh để dựng (khuyến nghị ≥ 20 ảnh chụp vòng quanh).")
        self._rmtree(p.images_dir)
        prepared, errors = prepare_images(
            existing, p.images_dir, o.prepare_max_image_size,
            progress=lambda f, m: self._progress(0.75 * f, m), cancel=self.cancel,
        )
        for err in errors[:10]:
            self._warn(f"Bỏ qua ảnh lỗi: {err}")
        p.images = prepared
        groups = len({im.group for im in prepared})
        p.save()
        report = quality.analyze_set(
            [p.images_dir / im.name for im in prepared],
            names=[Path(im.source).name for im in prepared],
            progress=lambda f, m: self._progress(0.75 + 0.25 * f, m),
        )
        p.logs_dir.mkdir(parents=True, exist_ok=True)
        (p.logs_dir / "photo_report.json").write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        for w in report.warnings:
            self._warn(w)
        msg = f"{len(prepared)} ảnh"
        if groups > 1:
            msg += f", {groups} nhóm máy ảnh/tiêu cự"
        if report.flagged:
            msg += f", {report.flagged} ảnh cần xem lại"
        mp = np.mean([im.orig_width * im.orig_height for im in prepared]) / 1e6
        p.stats["photos"] = {"count": len(prepared), "groups": groups, "megapixels": round(float(mp), 1),
                             "flagged": report.flagged, "skipped": len(errors)}
        return "done", msg, {"count": len(prepared), "groups": groups, "flagged": report.flagged}

    def _step_masks(self):
        p, o = self.p, self.p.options
        if not o.use_masks:
            return "skipped", "Không bật tách nền", {}
        self.listener.log(f"Mô hình tách nền: {masks_mod.MODELS[o.mask_model].label}")
        masks_mod.ensure_model(o.mask_model, progress=lambda f, m: self._progress(0.1 * f, m), cancel=self.cancel)
        self._rmtree(p.masks_dir)
        warns = masks_mod.generate_masks(
            p.images_dir, self._image_names(), p.masks_dir, o.mask_model, threads=self.threads,
            progress=lambda f, m: self._progress(0.1 + 0.9 * f, m), cancel=self.cancel,
        )
        for w in warns[:10]:
            self._warn(w)
        return "done", f"{len(p.images)} mặt nạ", {"warnings": len(warns)}

    def _colmap(self, *args) -> list[str]:
        # --log_target stderr: không để glog ghi thêm file log vào %TEMP% (mặc định stderr_and_file).
        return [*self.tools.colmap, *[str(a) for a in args], "--log_target", "stderr"]

    @property
    def _colmap_gpu(self) -> bool:
        return self.tools.colmap_use_gpu and not self._colmap_force_cpu

    def _step_features(self):
        p, o = self.p, self.p.options
        p.sfm_dir.mkdir(parents=True, exist_ok=True)
        groups = len({im.group for im in p.images})

        def build(use_gpu: bool) -> list[str]:
            args = self._colmap(
                "feature_extractor",
                "--database_path", p.database_path,
                "--image_path", p.images_dir,
                "--ImageReader.camera_model", o.camera_model,
                "--FeatureExtraction.use_gpu", int(use_gpu),
                "--FeatureExtraction.num_threads", self.threads,
                "--FeatureExtraction.max_image_size", o.feature_max_image_size,
                "--SiftExtraction.max_num_features", o.sift_max_num_features,
            )
            args += (["--ImageReader.single_camera", "1"] if groups == 1
                     else ["--ImageReader.single_camera_per_folder", "1"])
            if self._use_masks:
                args += ["--ImageReader.mask_path", str(p.masks_dir)]
            return args

        def clear_db() -> None:
            for suffix in ("", "-wal", "-shm"):
                Path(str(p.database_path) + suffix).unlink(missing_ok=True)

        def extracted() -> int:
            s = database_stats(p.database_path)
            return min(s.get("images", 0), s.get("images_with_keypoints", s.get("images", 0)))

        clear_db()
        use_gpu = self._colmap_gpu
        rc = self._run_tool("features", build(use_gpu), p.sfm_dir, ProgressTracker("features", len(p.images)))
        if use_gpu and (rc != 0 or extracted() < len(p.images)):
            # COLMAP 4.2 thoát mã 0 khi GPU lỗi với từng ảnh (ảnh bị bỏ qua) → so số ảnh đã trích.
            reason = f"mã {rc}" if rc != 0 else f"chỉ được {extracted()}/{len(p.images)} ảnh"
            self._warn(f"Trích đặc trưng bằng GPU lỗi ({reason}) → chạy lại bằng CPU.")
            self._colmap_force_cpu = True
            clear_db()
            rc = self._run_tool("features", build(False), p.sfm_dir, ProgressTracker("features", len(p.images)))
        if rc != 0:
            self._fail("COLMAP feature_extractor", rc)
        stats = database_stats(p.database_path)
        if extracted() < len(p.images):
            self._warn(f"COLMAP chỉ đọc được {extracted()}/{len(p.images)} ảnh.")
        few = stats.get("images_few_keypoints", 0)
        if few:
            self._warn(f"{few} ảnh có rất ít điểm đặc trưng (ảnh mờ, bề mặt trơn hoặc quá tối).")
        msg = f"{stats.get('images', '?')} ảnh, trung bình {stats.get('mean_keypoints', 0):.0f} điểm đặc trưng/ảnh"
        return "done", msg, stats

    def _clear_matches(self) -> None:
        """Xóa kết quả so khớp cũ: COLMAP bỏ qua mọi cặp ảnh đã có kết quả trong database."""
        try:
            con = sqlite3.connect(self.p.database_path)
        except sqlite3.Error:
            return
        try:
            for table in ("matches", "two_view_geometries"):
                try:
                    con.execute(f"DELETE FROM {table}")
                except sqlite3.Error:
                    pass
            con.commit()
        except sqlite3.Error:
            pass
        finally:
            con.close()

    def _step_matching(self):
        p, o = self.p, self.p.options
        n = len(p.images)
        matcher = o.matcher if o.matcher != "auto" else ("exhaustive" if n <= 300 else "sequential")
        # Tùy chọn so khớp đổi (ví dụ bật guided matching) → phải xóa kết quả cũ, nếu không COLMAP
        # bỏ qua mọi cặp đã có. Cùng tùy chọn (chạy tiếp sau khi dừng) → giữ để không làm lại.
        marker = p.sfm_dir / "matching.fp"
        fp = self.fingerprints()["matching"]
        try:
            old_fp = marker.read_text(encoding="utf-8").strip()
        except OSError:
            old_fp = ""
        if old_fp != fp:
            self._clear_matches()
            marker.write_text(fp, encoding="utf-8")
        pairs_file = p.sfm_dir / "pairs.txt"
        if matcher == "sequential":
            # sequential_matcher của COLMAP 4.2 xếp ảnh theo tên (g01/…, g02/… khi có nhiều nhóm máy
            # ảnh) và chỉ ghép ở khoảng cách 2^k → tự lập danh sách cặp theo thứ tự chụp.
            num_pairs = write_sequential_pairs(self._image_names(), pairs_file)
            self.listener.log(f"Danh sách so khớp tuần tự: {num_pairs} cặp ảnh")

        def build(use_gpu: bool) -> list[str]:
            common = ["--database_path", str(p.database_path),
                      "--FeatureMatching.use_gpu", str(int(use_gpu)),
                      "--FeatureMatching.num_threads", str(self.threads)]
            if o.guided_matching:
                common += ["--FeatureMatching.guided_matching", "1"]
            if matcher == "exhaustive":
                return self._colmap("exhaustive_matcher", *common)
            return self._colmap("matches_importer", *common,
                                "--match_list_path", str(pairs_file), "--match_type", "pairs")

        tool_name = "COLMAP exhaustive_matcher" if matcher == "exhaustive" else "COLMAP matches_importer"
        use_gpu = self._colmap_gpu
        tracker = ProgressTracker("matching", n)
        rc = self._run_tool("matching", build(use_gpu), p.sfm_dir, tracker)
        if use_gpu:
            # COLMAP 4.2 vẫn thoát mã 0 khi không khởi tạo được bộ so khớp GPU hoặc từng cặp lỗi GPU.
            found = database_stats(p.database_path).get("verified_pairs", 0)
            if rc != 0 or tracker.failures or found == 0:
                reason = (f"mã {rc}" if rc != 0 else "báo lỗi GPU" if tracker.failures
                          else "không ra cặp ảnh nào")
                self._warn(f"So khớp bằng GPU lỗi ({reason}) → chạy lại bằng CPU.")
                self._colmap_force_cpu = True
                self._clear_matches()
                rc = self._run_tool("matching", build(False), p.sfm_dir, ProgressTracker("matching", n))
        if rc != 0:
            self._fail(tool_name, rc)
        pairs = database_stats(p.database_path).get("verified_pairs", -1)
        if pairs == 0:
            raise ReconstructionError(
                "Không tìm được cặp ảnh nào khớp nhau.",
                hint="Ảnh phải chồng lấn nhau (60–70 %), cùng một hiện vật, đủ nét và có vân bề mặt.",
            )
        label = "vét cạn" if matcher == "exhaustive" else "tuần tự"
        return "done", f"So khớp {label}: {pairs if pairs >= 0 else '?'} cặp ảnh hợp lệ", {"matcher": matcher,
                                                                                        "verified_pairs": pairs}

    def _step_sparse(self):
        p, o = self.p, self.p.options
        self._rmtree(p.sparse_root)
        p.sparse_root.mkdir(parents=True, exist_ok=True)
        mapper = o.mapper
        if mapper == "global":
            cams, with_prior = camera_focal_priors(p.database_path)
            if cams and with_prior < 0.5 * cams:
                # global_mapper cần tiêu cự ước lượng từ EXIF (COLMAP chỉ ghi cảnh báo tiếng Anh).
                self._warn("Ảnh thiếu thông tin tiêu cự (EXIF) → dùng bộ dựng tuần tự thay cho bộ dựng "
                           "toàn cục để kết quả ổn định hơn.")
                mapper = "incremental"
        if mapper == "global":
            args = self._colmap("global_mapper", "--database_path", p.database_path, "--image_path", p.images_dir,
                                "--output_path", p.sparse_root, "--GlobalMapper.num_threads", self.threads)
        else:
            args = self._colmap("mapper", "--database_path", p.database_path, "--image_path", p.images_dir,
                                "--output_path", p.sparse_root, "--Mapper.num_threads", self.threads)
        rc = self._run_tool("sparse", args, p.sfm_dir, ProgressTracker("sparse", len(p.images)))
        models = colmap_model.find_models(p.sparse_root)
        no_model = ReconstructionError(
            "Không định vị được camera nào.",
            hint="Kiểm tra ảnh có chồng lấn, đủ nét; chụp thêm ảnh xen giữa các góc.",
        )
        if rc != 0:
            # COLMAP 4.2 thoát mã 1 khi không dựng được mô hình nào ("Failed to create … sparse model").
            if not models and "Failed to create" in self.runner.tail_text(60):
                raise no_model
            self._fail("COLMAP global_mapper" if mapper == "global" else "COLMAP mapper", rc)
        if not models:
            raise no_model
        best = models[0]
        model = colmap_model.read_model(best)
        total = len(p.images)
        reg = model.num_images
        if reg < 3:
            raise ReconstructionError(f"Chỉ định vị được {reg}/{total} ảnh — không đủ để dựng.",
                                      hint="Chụp thêm ảnh chồng lấn nhiều hơn quanh hiện vật.")
        if reg < 0.7 * total:
            self._warn(f"Chỉ định vị được {reg}/{total} ảnh — mô hình có thể thiếu một số mặt. "
                       "Nên chụp thêm ảnh xen giữa các góc.")
        if len(models) > 1:
            self._warn(f"Ảnh bị chia thành {len(models)} nhóm rời nhau; dùng nhóm lớn nhất ({reg} ảnh).")
        err = model.mean_reprojection_error()
        if err > 1.5:
            self._warn(f"Sai số chiếu lại khá cao ({err:.2f} px) — có thể do ảnh mờ hoặc vật thể di chuyển.")
        p.stats["sparse"] = model.stats()
        info = {"model_path": best.relative_to(p.root).as_posix(), "models": len(models), **model.stats()}
        return "done", f"Định vị {reg}/{total} ảnh · {model.num_points} điểm · sai số {err:.2f} px", info

    def _step_undistort(self):
        p, o = self.p, self.p.options
        self._rmtree(p.dense_dir)
        model_path = self._sparse_model_path()
        args = self._colmap("image_undistorter", "--image_path", p.images_dir, "--input_path", model_path,
                            "--output_path", p.dense_dir, "--output_type", "COLMAP",
                            "--max_image_size", o.undistort_max_image_size)
        rc = self._run_tool("undistort", args, p.sfm_dir, ProgressTracker("undistort"))
        if rc != 0:
            self._fail("COLMAP image_undistorter", rc)
        if self._use_masks:
            self._undistort_masks(model_path)
        n = sum(1 for f in (p.dense_dir / "images").rglob("*") if f.is_file())
        return "done", f"{n} ảnh đã khử méo", {"images": n}

    def _undistort_masks(self, model_path: Path) -> None:
        """Khử méo mặt nạ bằng chính image_undistorter (đặt tên mặt nạ trùng tên ảnh) → mặt nạ OpenMVS."""
        p, o = self.p, self.p.options
        src = p.sfm_dir / "mask_images"
        tmp = p.root / "dense_masks_tmp"
        self._rmtree(src)
        self._rmtree(tmp)
        for name in self._image_names():
            m = Image.open(p.masks_dir / f"{name}.png").convert("L")
            target = src / name
            target.parent.mkdir(parents=True, exist_ok=True)
            m.convert("RGB").save(target, "JPEG", quality=100)
        args = self._colmap("image_undistorter", "--image_path", src, "--input_path", model_path,
                            "--output_path", tmp, "--output_type", "COLMAP",
                            "--max_image_size", o.undistort_max_image_size)
        rc = self._run_tool("undistort", args, p.sfm_dir)
        if rc != 0:
            self._fail("COLMAP image_undistorter (mặt nạ)", rc)
        out_dir = p.dense_dir / "masks"
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in (tmp / "images").rglob("*"):
            if f.is_file():
                arr = np.asarray(Image.open(f).convert("L")) >= 128
                Image.fromarray((arr * 255).astype(np.uint8), "L").save(out_dir / f"{f.stem}.mask.png")
        self._rmtree(src)
        self._rmtree(tmp)

    # ---------------------------------------------------------------- OpenMVS
    def _openmvs_attempts(self, app: str) -> list[tuple[list[str], list[str], str]]:
        t = self.tools
        if t.openmvs_build == "cuda" and t.openmvs_use_cuda and not self._openmvs_force_cpu:
            attempts = [(t.openmvs[app], ["--cuda-device", "-1"], "GPU")]
            if t.openmvs_cpu:
                attempts.append((t.openmvs_cpu[app], [], "CPU"))
            else:
                attempts.append((t.openmvs[app], ["--cuda-device", "-2"], "CPU"))
            return attempts
        if t.openmvs_cpu:
            return [(t.openmvs_cpu[app], [], "CPU")]
        return [(t.openmvs[app], t.openmvs_device_args(force_cpu=True), "CPU")]

    def _openmvs_tracker(self, step_id: str) -> ProgressTracker:
        if step_id == "densify":
            reg = self.p.steps["sparse"].info.get("registered_images") or len(self.p.images)
            return ProgressTracker(step_id, num_images=int(reg))
        if step_id == "refine":
            return ProgressTracker(step_id, total=refine_iterations(self.p.options.refine_scales))
        return ProgressTracker(step_id)

    def _run_openmvs(self, step_id: str, app: str, args: list, expected: Path, cpu_only: bool = False) -> None:
        """Chạy một ứng dụng OpenMVS; bản CUDA lỗi thì thử lại bằng CPU (chỉ DensifyPointCloud dùng GPU
        thật — ReconstructMesh/RefineMesh/TextureMesh chạy với ``cpu_only``)."""
        attempts = self._openmvs_attempts(app)
        if cpu_only:
            attempts = [a for a in attempts if a[2] == "CPU"][-1:]
        rc = 0
        for i, (prefix, device, label) in enumerate(attempts):
            expected.unlink(missing_ok=True)
            if i > 0 and app == "DensifyPointCloud":
                # lần GPU lỗi có thể để lại bản đồ độ sâu ghi dở
                for f in self.p.mvs_dir.glob("depth*.dmap"):
                    f.unlink(missing_ok=True)
            # OpenMVS không ghi log ra stdout mà ra file <App>-<thời điểm>.log trong -w → đọc file đó.
            rc = self._run_tool(step_id, [*prefix, *[str(a) for a in args], *device], self.p.mvs_dir,
                                self._openmvs_tracker(step_id), tail_glob=(self.p.mvs_dir, f"{app}-*.log"))
            if rc == 0 and expected.is_file():
                if label == "CPU" and i > 0:
                    self._openmvs_force_cpu = True
                    if app == "DensifyPointCloud":
                        self.settings.openmvs_cuda_failed = True
                        try:
                            self.settings.save()
                        except OSError:
                            pass
                    self._warn("OpenMVS bản CUDA không chạy được trên GPU này → đã chuyển sang CPU "
                               "(ghi nhớ cho lần sau).")
                return
            if i < len(attempts) - 1:
                self._warn(f"{app} chạy bằng {label} lỗi (mã {rc}) → thử lại bằng CPU.")
        if rc == 0:
            raise ToolFailedError(app, rc, self.runner.tail_text(),
                                  hint=f"{app} không tạo ra {expected.name}. Xem nhật ký.")
        self._fail(app, rc)

    def _step_convert(self):
        p = self.p
        p.mvs_dir.mkdir(parents=True, exist_ok=True)
        out = p.mvs_dir / "scene.mvs"
        out.unlink(missing_ok=True)
        args = [*self.tools.openmvs["InterfaceCOLMAP"], "-i", str(p.dense_dir), "-o", str(out),
                "--image-folder", str(p.dense_dir / "images") + os.sep, "-w", str(p.mvs_dir)]
        rc = self._run_tool("convert", args, p.mvs_dir, tail_glob=(p.mvs_dir, "InterfaceCOLMAP-*.log"))
        if rc != 0 or not out.is_file():
            self._fail("InterfaceCOLMAP", rc)
        return "done", "Đã tạo scene.mvs", {}

    def _prepare_depth_maps(self) -> None:
        """DensifyPointCloud bỏ qua ảnh đã có mvs/depthNNNN.dmap → xóa bản đồ cũ khi đầu vào/tùy chọn đổi.

        Cùng đầu vào (chạy tiếp sau khi dừng) thì giữ lại, chỉ bỏ file mới nhất (có thể đang ghi dở).
        """
        p = self.p
        key_file = p.mvs_dir / "densify.key"
        try:
            key = f"{self.fingerprints()['densify']}|{(p.mvs_dir / 'scene.mvs').stat().st_mtime_ns}"
        except OSError:
            key = ""
        try:
            old = key_file.read_text(encoding="utf-8").strip()
        except OSError:
            old = None
        maps = list(p.mvs_dir.glob("depth*.dmap"))
        if maps and key and old == key:
            def mtime(f: Path) -> int:
                try:
                    return f.stat().st_mtime_ns
                except OSError:
                    return 0

            max(maps, key=mtime).unlink(missing_ok=True)
            self.listener.log(f"Dùng lại {len(maps) - 1} bản đồ độ sâu của lần chạy trước (cùng tùy chọn).")
        else:
            for f in maps:
                f.unlink(missing_ok=True)
        try:
            key_file.write_text(key, encoding="utf-8")
        except OSError:
            pass

    def _step_densify(self):
        p, o = self.p, self.p.options
        out_mvs = p.mvs_dir / "scene_dense.mvs"
        self._prepare_depth_maps()
        args = ["-i", p.mvs_dir / "scene.mvs", "-o", out_mvs, "-w", p.mvs_dir,
                "--resolution-level", o.densify_resolution_level,
                "--max-resolution", o.densify_max_resolution,
                "--min-resolution", o.densify_min_resolution,
                "--max-threads", self.threads]
        if o.densify_number_views > 0:
            args += ["--number-views", o.densify_number_views]
        if self._use_masks and (p.dense_dir / "masks").is_dir():
            args += ["--mask-path", str(p.dense_dir / "masks") + os.sep, "--ignore-mask-label", "0"]
        if not self.settings.keep_intermediate:
            args += ["--remove-dmaps", "1"]
        self._run_openmvs("densify", "DensifyPointCloud", args, out_mvs)
        ply = p.mvs_dir / "scene_dense.ply"
        points = meshio.ply_element_counts(ply).get("vertex", 0) if ply.is_file() else 0
        p.stats["dense_points"] = points
        if ply.is_file() and points < 1000:
            raise ReconstructionError(f"Đám mây điểm dày quá thưa ({points} điểm).",
                                      hint="Ảnh có thể thiếu vân bề mặt hoặc quá ít ảnh định vị được.")
        return "done", f"{points:,} điểm".replace(",", "."), {"points": points}

    def _step_mesh(self):
        p, o = self.p, self.p.options
        out = p.mvs_dir / "scene_mesh.ply"
        args = ["-i", p.mvs_dir / "scene_dense.mvs", "-o", p.mvs_dir / "scene_mesh.mvs", "-w", p.mvs_dir,
                "--export-type", "ply", "--max-threads", self.threads,
                "--remove-spurious", o.mesh_remove_spurious, "--close-holes", o.mesh_close_holes,
                "--smooth", o.mesh_smooth]
        if o.mesh_target_faces > 0:
            args += ["--target-face-num", o.mesh_target_faces]
        # --cuda-device không chọn đường tính toán trong ReconstructMesh → chạy CPU, không thử lại.
        self._run_openmvs("mesh", "ReconstructMesh", args, out, cpu_only=True)
        faces = meshio.ply_element_counts(out).get("face", 0)
        if faces < 100:
            raise ReconstructionError(f"Lưới dựng được quá ít mặt ({faces}).")
        return "done", f"{faces:,} mặt".replace(",", "."), {"faces": faces}

    def _step_refine(self):
        p, o = self.p, self.p.options
        if not o.refine:
            return "skipped", "Không bật tinh chỉnh", {}
        out = p.mvs_dir / "scene_refine.ply"
        args = ["-i", p.mvs_dir / "scene_dense.mvs", "-m", p.mvs_dir / "scene_mesh.ply",
                "-o", p.mvs_dir / "scene_refine.mvs", "-w", p.mvs_dir, "--export-type", "ply",
                "--resolution-level", o.refine_resolution_level, "--scales", o.refine_scales,
                "--max-threads", self.threads]
        # OpenMVS mặc định tinh chỉnh bằng CPU (bản GPU còn thử nghiệm) → giữ CPU.
        self._run_openmvs("refine", "RefineMesh", args, out, cpu_only=True)
        faces = meshio.ply_element_counts(out).get("face", 0)
        return "done", f"{faces:,} mặt".replace(",", "."), {"faces": faces}

    def _step_cleanup(self):
        p, o = self.p, self.p.options
        src = self._mesh_input()
        mesh = meshio.read_ply(src)
        before = mesh.num_faces
        info: dict = {"source": src.name, "faces_before": before}
        self._progress(0.2, "Phân tích thành phần liên thông")
        if o.keep_largest_component and mesh.num_faces:
            mesh, cs = meshops.keep_main_components(mesh, o.min_component_ratio)
            info.update(components=cs.components, kept_components=cs.kept_components)
        self._check_cancel()
        if self._use_masks and (p.dense_dir / "masks").is_dir() and mesh.num_faces:
            self._progress(0.5, "Cắt theo mặt nạ")
            views = load_undistorted_views(p.dense_dir)
            if views:
                mesh, removed = meshops.carve_by_masks(mesh, views)
                info["mask_removed_faces"] = removed
                if o.keep_largest_component and removed:
                    mesh, _ = meshops.keep_main_components(mesh, o.min_component_ratio)
        if mesh.num_faces == 0:
            raise ReconstructionError("Lưới rỗng sau khi làm sạch.")
        meshio.write_ply(p.mvs_dir / "scene_clean.ply", replace(mesh, normals=None))
        info["faces_after"] = mesh.num_faces
        removed_pct = 100.0 * (before - mesh.num_faces) / max(1, before)
        return "done", f"Giữ {mesh.num_faces:,} mặt (bỏ {removed_pct:.1f} %)".replace(",", "."), info

    def _step_texture(self):
        p, o = self.p, self.p.options
        out = p.mvs_dir / "scene_texture.obj"
        args = ["-i", p.mvs_dir / "scene_dense.mvs", "-m", p.mvs_dir / "scene_clean.ply",
                "-o", p.mvs_dir / "scene_texture.mvs", "-w", p.mvs_dir, "--export-type", "obj",
                "--resolution-level", o.texture_resolution_level, "--max-texture-size", o.texture_max_size,
                "--max-threads", self.threads]
        if self._use_masks and (p.dense_dir / "masks").is_dir():
            args += ["--ignore-mask-label", "0"]
        # TextureMesh không có đường tính toán CUDA → chạy CPU, không thử lại.
        self._run_openmvs("texture", "TextureMesh", args, out, cpu_only=True)
        textures = sorted(f.name for f in p.mvs_dir.glob("scene_texture*") if f.suffix.lower() in (".jpg", ".png"))
        return "done", f"{len(textures)} tấm texture", {"textures": textures}

    def _step_export(self):
        p, o = self.p, self.p.options
        self._progress(0.05, "Đọc mô hình có texture")
        mesh = meshio.read_obj(p.mvs_dir / "scene_texture.obj")
        if mesh.num_faces == 0:
            raise ReconstructionError("Mô hình có texture bị rỗng.")
        up, method = None, "giữ nguyên"
        if o.auto_orient:
            try:
                model = colmap_model.read_model(self._sparse_model_path())
                up, method = meshops.estimate_up_vector(model.camera_centers(), model.camera_ups())
            except Exception as exc:
                self._warn(f"Không ước lượng được hướng đứng: {exc}")
        norm = meshops.compute_normalization(mesh.vertices, up, o.real_size_cm / 100.0, o.real_size_axis, method)
        mesh = mesh.transformed(norm.matrix)
        self._check_cancel()
        out = p.output_dir
        self._rmtree(out)
        out.mkdir(parents=True, exist_ok=True)
        base = p.output_basename
        outputs: dict[str, list[str]] = {}

        def rel(path: Path) -> str:
            return path.relative_to(p.root).as_posix()

        steps = len(o.exports) + 2
        k = 0
        if "glb" in o.exports:
            self._progress(0.1 + 0.8 * k / steps, "Ghi GLB")
            path = out / f"{base}.glb"
            meshio.write_glb(path, mesh, extras={"name": p.name, "units": norm.units, "generator": "Render3D"})
            outputs["glb"] = [rel(path)]
            k += 1
        if "obj" in o.exports:
            self._progress(0.1 + 0.8 * k / steps, "Ghi OBJ")
            files = meshio.write_obj(out / f"{base}.obj", mesh)
            outputs["obj"] = [rel(f) for f in files]
            k += 1
        if "ply" in o.exports:
            self._progress(0.1 + 0.8 * k / steps, "Ghi PLY")
            colored = replace(mesh, vertex_colors=meshio.sample_texture_colors(mesh), uvs=None, face_uvs=None,
                              face_material=None, materials=[])
            meshio.write_ply(out / f"{base}.ply", colored)
            outputs["ply"] = [rel(out / f"{base}.ply")]
            k += 1
        if "stl" in o.exports:
            self._progress(0.1 + 0.8 * k / steps, "Ghi STL")
            # STL: trục Z hướng lên, đơn vị mm (không có kích thước thật → cạnh dài nhất 100 mm).
            mm = 1000.0 if norm.units == "m" else 100.0
            S = np.diag([mm, mm, mm, 1.0]) @ meshops.Y_UP_TO_Z_UP
            meshio.write_stl(out / f"{base}.stl", mesh.transformed(S))
            outputs["stl"] = [rel(out / f"{base}.stl")]
            k += 1
        self._progress(0.9, "Tạo ảnh xem trước")
        save_preview(mesh, out / "preview.png", size=768)
        p.outputs = outputs
        p.stats["model"] = {
            "vertices": mesh.num_vertices,
            "faces": mesh.num_faces,
            "textures": sum(1 for m in mesh.materials if m.texture),
            "size": list(norm.size),
            "units": norm.units,
            "up_method": norm.up_method,
        }
        p.stats["compute"] = self.tools.describe()
        p.stats["normalization"] = norm.to_dict()
        p.save()
        write_report(p, STEP_TITLES)
        outputs["report"] = [rel(out / "report.html"), rel(out / "report.json"), rel(out / "preview.png")]
        p.outputs = outputs
        if not self.settings.keep_intermediate:
            self._cleanup_intermediate()
        size_txt = ("{:.1f} × {:.1f} × {:.1f} cm".format(*(s * 100 for s in norm.size)) if norm.units == "m"
                    else "tỉ lệ tương đối")
        return "done", f"{', '.join(f.upper() for f in o.exports)} · {mesh.num_faces:,} mặt · {size_txt}".replace(",", "."), {
            "formats": list(o.exports)}

    def _cleanup_intermediate(self) -> None:
        """Xóa file trung gian lớn có thể tạo lại (bản đồ độ sâu, cấu hình stereo)."""
        for f in self.p.mvs_dir.glob("*.dmap"):
            f.unlink(missing_ok=True)
        self._rmtree(self.p.dense_dir / "stereo")


# ==================================================================== tiện ích


def write_sequential_pairs(names: list[str], path: Path, overlap: int = 20, loop: bool = True) -> int:
    """Ghi danh sách cặp ảnh cho so khớp tuần tự (theo thứ tự chụp) — định dạng ``tên1 tên2``/dòng.

    Mỗi ảnh ghép với ``overlap`` ảnh kế tiếp và với các ảnh cách 2^k; ``loop`` nối cuối với đầu
    (chụp vòng quanh hiện vật thì ảnh cuối gần ảnh đầu). Trả về số cặp.
    """
    n = len(names)
    offsets = sorted(set(range(1, overlap + 1)) | {2 ** k for k in range(max(1, n.bit_length()))})
    seen: set[tuple[int, int]] = set()
    lines: list[str] = []
    for i in range(n):
        for d in offsets:
            j = i + d
            if j >= n:
                if not (loop and d <= overlap):
                    continue
                j %= n
            a, b = (i, j) if i < j else (j, i)
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            lines.append(f"{names[a]} {names[b]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def camera_focal_priors(db_path: Path) -> tuple[int, int]:
    """(số camera, số camera có tiêu cự ước lượng từ EXIF) trong database COLMAP."""
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return 0, 0
    try:
        n, k = con.execute("SELECT COUNT(*), SUM(prior_focal_length) FROM cameras").fetchone()
        return int(n or 0), int(k or 0)
    except sqlite3.Error:
        return 0, 0
    finally:
        con.close()


def database_stats(db_path: Path) -> dict:
    """Thống kê nhanh từ database COLMAP (không lỗi nếu lược đồ khác phiên bản)."""
    stats: dict = {}
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    except sqlite3.Error:
        return stats
    try:
        cur = con.cursor()
        try:
            stats["images"] = cur.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        except sqlite3.Error:
            pass
        try:
            rows = [r[0] for r in cur.execute("SELECT rows FROM keypoints").fetchall()]
            stats["images_with_keypoints"] = len(rows)
            if rows:
                stats["mean_keypoints"] = float(np.mean(rows))
                stats["images_few_keypoints"] = int(sum(1 for r in rows if r < 300))
        except sqlite3.Error:
            pass
        try:
            stats["verified_pairs"] = cur.execute(
                "SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0").fetchone()[0]
        except sqlite3.Error:
            pass
    finally:
        con.close()
    return stats


def load_undistorted_views(dense_dir: Path, max_views: int = 60, mask_scale: int = 4) -> list:
    """Camera đã khử méo (PINHOLE) + mặt nạ OpenMVS, thu nhỏ để cắt lưới nhanh."""
    model = colmap_model.read_model(dense_dir / "sparse")
    views = []
    images = list(model.images.values())
    if len(images) > max_views:
        idx = np.linspace(0, len(images) - 1, max_views).round().astype(int)
        images = [images[i] for i in idx]
    for im in images:
        mpath = dense_dir / "masks" / f"{Path(im.name).stem}.mask.png"
        if not mpath.is_file():
            continue
        m = Image.open(mpath).convert("L")
        w, h = m.size
        m = m.resize((max(1, w // mask_scale), max(1, h // mask_scale)), Image.Resampling.NEAREST)
        cam = model.cameras[im.camera_id]
        fx, fy, cx, cy = cam.intrinsics()
        sx = m.size[0] / cam.width
        sy = m.size[1] / cam.height
        views.append((im.rotation(), im.tvec, (fx * sx, fy * sy, cx * sx, cy * sy), np.asarray(m) >= 128))
    return views


def run_project(
    project: Project,
    tools: ToolSet,
    settings: AppSettings,
    listener: PipelineListener | None = None,
    cancel: threading.Event | None = None,
) -> bool:
    return Pipeline(project, tools, settings, listener, cancel).run()


__all__ = [
    "Pipeline", "PipelineListener", "STEPS", "STEP_TITLES", "STEP_BY_ID", "overall_fraction",
    "run_project", "database_stats", "assign_groups",
]

LogFn = Callable[[str], None]
