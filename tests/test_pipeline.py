"""Kiểm thử điều phối bằng công cụ giả lập (tests/fake_tools/fake_tool.py)."""

import threading

import numpy as np
import pytest
import trimesh
from PIL import Image

from render3d import cli
from render3d.core import masks as masks_mod
from render3d.core.errors import CancelledError, ReconstructionError, ToolFailedError
from render3d.core.images import list_images
from render3d.core.pipeline import STEPS, Pipeline, database_stats, overall_fraction
from render3d.core.presets import preset_options
from render3d.core.project import Project
from tests.conftest import RecordingListener, fake_toolset, make_photo, read_args_log, tool_names


def new_project(settings, photo_dir, name="Bình gốm hoa lam", **opts):
    options = preset_options("balanced", **opts)
    return Project.create(settings.projects_dir, name, list_images(photo_dir), options)


def run(project, settings, tools=None, listener=None, cancel=None):
    return Pipeline(project, tools or fake_toolset(), settings, listener, cancel).run()


def test_full_run_produces_models(settings, photo_dir, args_log):
    p = new_project(settings, photo_dir, exports=["glb", "obj", "ply", "stl"], real_size_cm=24)
    listener = RecordingListener()
    assert run(p, settings, listener=listener)
    p = p.reload()
    assert p.status == "done"
    st = {k: v.status for k, v in p.steps.items()}
    assert st["masks"] == "skipped" and st["refine"] == "skipped"
    assert all(v in ("done", "skipped") for v in st.values())
    assert overall_fraction(p) == pytest.approx(1.0)

    out = p.output_dir
    for ext in ("glb", "obj", "ply", "stl"):
        assert (out / f"Bình gốm hoa lam.{ext}").is_file(), ext
    assert (out / "Binh_gom_hoa_lam.mtl").is_file() and (out / "Binh_gom_hoa_lam.jpg").is_file()
    assert (out / "preview.png").is_file() and (out / "report.html").is_file()
    assert p.primary_model().suffix == ".glb"

    # GLB hợp lệ, đã chuẩn hóa: trục đứng +Y, đáy y=0, cao 24 cm (vật cao theo trục Z ban đầu)
    scene = trimesh.load(out / "Bình gốm hoa lam.glb")
    lo, hi = scene.bounds
    assert lo[1] == pytest.approx(0.0, abs=1e-4)
    assert hi[1] - lo[1] == pytest.approx(0.24, rel=1e-3)
    assert (hi - lo)[1] > (hi - lo)[0] and (hi - lo)[1] > (hi - lo)[2]
    # STL: Z hướng lên, đơn vị mm
    stl = trimesh.load(out / "Bình gốm hoa lam.stl")
    assert stl.bounds[1][2] - stl.bounds[0][2] == pytest.approx(240, rel=1e-3)

    # mảnh rác bị loại khi làm sạch
    assert p.steps["cleanup"].info["kept_components"] == 1
    assert p.stats["model"]["units"] == "m"
    assert any("20" in w for w in p.warnings)  # chỉ có 10 ảnh

    calls = read_args_log(args_log)
    names = tool_names(calls)
    assert names == ["feature_extractor", "exhaustive_matcher", "mapper", "image_undistorter", "InterfaceCOLMAP",
                     "DensifyPointCloud", "ReconstructMesh", "TextureMesh"]
    fe = calls[0]
    assert fe[fe.index("--ImageReader.single_camera") + 1] == "1"
    assert fe[fe.index("--FeatureExtraction.use_gpu") + 1] == "0"
    dens = calls[5]
    assert "--remove-dmaps" in dens and "--cuda-device" not in dens  # bản CPU không có tùy chọn này
    tex = calls[7]
    assert tex[tex.index("--export-type") + 1] == "obj"
    started = [e[1] for e in listener.events if e[0] == "start"]
    assert started == [s.id for s in STEPS]
    assert (p.logs_dir / "08_densify.log").is_file()


def test_resume_and_partial_rerun(settings, photo_dir, args_log):
    p = new_project(settings, photo_dir)
    assert run(p, settings)
    n_first = len(read_args_log(args_log))

    # chạy lại không đổi gì → không gọi công cụ nào
    p = p.reload()
    assert run(p, settings)
    assert len(read_args_log(args_log)) == n_first

    # đổi kích thước texture → chỉ chạy lại texture + xuất file
    p = p.reload()
    p.options.texture_max_size = 2048
    p.save()
    assert run(p, settings)
    calls = read_args_log(args_log)[n_first:]
    assert tool_names(calls) == ["TextureMesh"]
    assert p.reload().steps["prepare"].status == "done"

    # đổi định dạng xuất và xóa file texture → lùi về bước texture
    p = p.reload()
    p.options.exports = ["glb"]
    p.save()
    (p.mvs_dir / "scene_texture.obj").unlink()
    n2 = len(read_args_log(args_log))
    assert run(p, settings)
    assert tool_names(read_args_log(args_log)[n2:]) == ["TextureMesh"]
    assert set(p.reload().outputs) == {"glb", "report"}

    # bật tinh chỉnh lưới → chạy lại từ refine
    p = p.reload()
    p.options.refine = True
    p.save()
    n3 = len(read_args_log(args_log))
    assert run(p, settings)
    assert tool_names(read_args_log(args_log)[n3:]) == ["RefineMesh", "TextureMesh"]
    assert p.reload().steps["cleanup"].info["source"] == "scene_refine.ply"


def test_cancel_then_resume(settings, photo_dir, args_log, monkeypatch):
    monkeypatch.setenv("FAKE_SLOW", "20")
    p = new_project(settings, photo_dir)
    cancel = threading.Event()
    listener = RecordingListener()
    listener.on_start = lambda sid: sid == "densify" and threading.Timer(1.5, cancel.set).start()
    with pytest.raises(CancelledError):
        run(p, settings, listener=listener, cancel=cancel)
    p = p.reload()
    assert p.status == "cancelled"
    assert p.steps["densify"].status == "cancelled"
    assert p.steps["convert"].status == "done"
    n = len(read_args_log(args_log))

    monkeypatch.setenv("FAKE_SLOW", "0")
    assert run(p, settings)
    names = tool_names(read_args_log(args_log)[n:])
    assert names[0] == "DensifyPointCloud" and "feature_extractor" not in names


def test_openmvs_cuda_failure_falls_back_to_cpu(settings, photo_dir, args_log, monkeypatch):
    monkeypatch.setenv("FAKE_CUDA_FAIL", "1")
    p = new_project(settings, photo_dir)
    listener = RecordingListener()
    assert run(p, settings, tools=fake_toolset(openmvs_cuda=True), listener=listener)
    calls = read_args_log(args_log)
    dens = [c for c in calls if c[0] == "DensifyPointCloud"]
    assert len(dens) == 2
    assert dens[0][dens[0].index("--cuda-device") + 1] == "-1"
    assert "--cuda-device" not in dens[1]  # chạy bản CPU riêng
    mesh = [c for c in calls if c[0] == "ReconstructMesh"]
    assert len(mesh) == 1 and "--cuda-device" not in mesh[0]  # đã nhớ → không thử GPU nữa
    assert settings.openmvs_cuda_failed
    from render3d.core.settings import AppSettings

    assert AppSettings.load(settings._path).openmvs_cuda_failed
    assert any("CUDA" in w for w in listener.warnings)


def test_openmvs_cuda_only_build_uses_cpu_flag(settings, photo_dir, args_log, monkeypatch):
    monkeypatch.setenv("FAKE_CUDA_FAIL", "1")
    p = new_project(settings, photo_dir)
    assert run(p, settings, tools=fake_toolset(openmvs_cuda=True, separate_cpu=False))
    dens = [c for c in read_args_log(args_log) if c[0] == "DensifyPointCloud"]
    assert [d[d.index("--cuda-device") + 1] for d in dens] == ["-1", "-2"]
    tex = [c for c in read_args_log(args_log) if c[0] == "TextureMesh"]
    assert tex[0][tex[0].index("--cuda-device") + 1] == "-2"


def test_colmap_gpu_failure_retries_on_cpu(settings, photo_dir, args_log, monkeypatch):
    monkeypatch.setenv("FAKE_COLMAP_GPU_FAIL", "1")
    p = new_project(settings, photo_dir)
    assert run(p, settings, tools=fake_toolset(colmap_gpu=True))
    calls = read_args_log(args_log)
    # trích đặc trưng GPU lỗi → CPU, và so khớp đi thẳng bằng CPU (không thử GPU lần nữa)
    assert tool_names(calls)[:3] == ["feature_extractor", "feature_extractor", "exhaustive_matcher"]
    m = calls[2]
    assert m[m.index("--FeatureMatching.use_gpu") + 1] == "0"
    assert database_stats(p.database_path)["images"] == 10


def test_colmap_gpu_matcher_silent_failure_retries_on_cpu(settings, photo_dir, args_log, monkeypatch):
    # COLMAP 4.2: bộ so khớp GPU không khởi tạo được vẫn thoát mã 0, không ra cặp ảnh nào
    monkeypatch.setenv("FAKE_COLMAP_GPU_MATCH_FAIL", "1")
    p = new_project(settings, photo_dir)
    listener = RecordingListener()
    assert run(p, settings, tools=fake_toolset(colmap_gpu=True), listener=listener)
    calls = read_args_log(args_log)
    assert tool_names(calls)[:3] == ["feature_extractor", "exhaustive_matcher", "exhaustive_matcher"]
    assert [c[c.index("--FeatureMatching.use_gpu") + 1] for c in calls[1:3]] == ["1", "0"]
    assert any("So khớp bằng GPU lỗi" in w for w in listener.warnings)
    assert p.reload().steps["matching"].info["verified_pairs"] == 9


def test_sequential_matching_uses_capture_order_pairs(settings, tmp_path, args_log):
    d = tmp_path / "hai may"
    for i in range(12):  # xen kẽ ảnh dọc/ngang → 2 nhóm máy ảnh (g01/, g02/)
        make_photo(d / f"p{i:02d}.jpg", size=(400, 300) if i % 2 else (300, 400), seed=i)
    p = Project.create(settings.projects_dir, "Tuần tự", list_images(d), preset_options("balanced", matcher="sequential"))
    assert run(p, settings)
    p = p.reload()
    calls = read_args_log(args_log)
    mi = [c for c in calls if c[:2] == ["colmap", "matches_importer"]]
    assert len(mi) == 1 and mi[0][mi[0].index("--match_type") + 1] == "pairs"
    assert "sequential_matcher" not in tool_names(calls)
    names = [im.name for im in p.images]
    assert {n.split("/")[0] for n in names} == {"g01", "g02"}
    pairs = (p.sfm_dir / "pairs.txt").read_text(encoding="utf-8").split("\n")
    assert f"{names[0]} {names[1]}" in pairs  # ảnh liền nhau khi chụp, khác nhóm
    assert f"{names[0]} {names[11]}" in pairs  # nối vòng: ảnh cuối với ảnh đầu
    assert p.steps["matching"].info["verified_pairs"] == len([x for x in pairs if x])


def test_matching_option_change_clears_old_matches(settings, photo_dir, args_log):
    p = new_project(settings, photo_dir)
    assert run(p, settings)
    p = p.reload()
    p.options.guided_matching = not p.options.guided_matching
    p.save()
    log = p.logs_dir / "04_matching.log"
    before = log.read_text(encoding="utf-8")
    assert run(p, settings)
    new_part = log.read_text(encoding="utf-8")[len(before):]
    assert "matched 9 new pairs" in new_part  # không bị COLMAP bỏ qua vì kết quả cũ


def test_global_mapper_without_focal_prior_uses_incremental(settings, photo_dir, args_log, monkeypatch):
    monkeypatch.setenv("FAKE_PRIOR_FOCAL", "0")
    p = new_project(settings, photo_dir, mapper="global")
    listener = RecordingListener()
    assert run(p, settings, listener=listener)
    names = tool_names(read_args_log(args_log))
    assert "mapper" in names and "global_mapper" not in names
    assert any("tiêu cự" in w for w in listener.warnings)


def test_densify_discards_stale_depth_maps(settings, photo_dir, args_log):
    settings.keep_intermediate = True  # bản đồ độ sâu được giữ lại sau lần chạy
    p = new_project(settings, photo_dir)
    assert run(p, settings)
    p = p.reload()
    assert len(list(p.mvs_dir.glob("depth*.dmap"))) == 10
    log = p.logs_dir / "08_densify.log"
    first = log.read_text(encoding="utf-8")
    assert first.count("Depth-map for image") == 30  # log OpenMVS đọc từ file <App>-*.log
    assert not list(p.mvs_dir.glob("DensifyPointCloud-*.log"))  # đã chép vào log của Render3D rồi xóa
    p.options.densify_resolution_level = p.options.densify_resolution_level + 1
    p.save()
    assert run(p, settings)
    second = log.read_text(encoding="utf-8")[len(first):]
    assert second.count("Depth-map for image") == 30  # tính lại hết, không dùng bản đồ cũ


def test_openmvs_progress_from_log_file(settings, photo_dir):
    p = new_project(settings, photo_dir, refine=True)
    listener = RecordingListener()
    assert run(p, settings, listener=listener)
    best = {}
    for e in listener.events:
        if e[0] == "progress":
            best[e[1]] = max(best.get(e[1], 0), e[2])
    for step in ("densify", "mesh", "refine", "texture"):
        assert best.get(step, 0) >= 0.9, (step, best)
    assert any("Depth-map for image" in line for line in listener.logs)


def test_masks_plumbing(settings, photo_dir, args_log, monkeypatch):
    def fake_generate(images_dir, names, masks_dir, model_key, threads=0, progress=None, cancel=None):
        for n in names:
            w, h = Image.open(images_dir / n).size
            m = np.zeros((h, w), np.uint8)
            m[10:h - 10, w // 4: 3 * w // 4] = 255
            out = masks_dir / f"{n}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m).save(out)
        return []

    monkeypatch.setattr(masks_mod, "ensure_model", lambda *a, **k: None)
    monkeypatch.setattr(masks_mod, "generate_masks", fake_generate)
    p = new_project(settings, photo_dir, use_masks=True)
    assert run(p, settings)
    p = p.reload()
    assert p.steps["masks"].status == "done"
    calls = read_args_log(args_log)
    fe = calls[0]
    assert "--ImageReader.mask_path" in fe
    undist = [c for c in calls if c[:2] == ["colmap", "image_undistorter"]]
    assert len(undist) == 2  # ảnh + mặt nạ
    dens = [c for c in calls if c[0] == "DensifyPointCloud"][0]
    mp = dens[dens.index("--mask-path") + 1]
    assert mp.endswith(("\\", "/"))
    assert len(list((p.dense_dir / "masks").glob("*.mask.png"))) == 10
    tex = [c for c in calls if c[0] == "TextureMesh"][0]
    assert "--ignore-mask-label" in tex
    assert "mask_removed_faces" in p.steps["cleanup"].info


def test_tool_failure_then_fix(settings, photo_dir, args_log, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL_STEP", "ReconstructMesh")
    p = new_project(settings, photo_dir)
    with pytest.raises(ToolFailedError) as ei:
        run(p, settings)
    assert "ReconstructMesh" in ei.value.user_text()
    p = p.reload()
    assert p.status == "failed" and p.steps["mesh"].status == "failed"
    assert "FAKE failure" in (p.logs_dir / "09_mesh.log").read_text(encoding="utf-8")
    monkeypatch.delenv("FAKE_FAIL_STEP")
    n = len(read_args_log(args_log))
    assert run(p, settings)
    assert tool_names(read_args_log(args_log)[n:])[0] == "ReconstructMesh"


def test_too_few_photos(settings, tmp_path):
    d = tmp_path / "few"
    make_photo(d / "a.jpg")
    make_photo(d / "b.jpg", seed=2)
    p = Project.create(settings.projects_dir, "Ít ảnh", list_images(d), preset_options("fast"))
    with pytest.raises(ReconstructionError):
        run(p, settings)
    assert p.reload().steps["prepare"].status == "failed"


def test_non_ascii_workspace_rejected(settings, photo_dir, tmp_path):
    from render3d.core.errors import Render3DError

    p = Project.create(tmp_path / "thư mục", "X", list_images(photo_dir))
    with pytest.raises(Render3DError):
        run(p, settings)


def test_cli_run_and_batch(settings, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_toolset", lambda s: fake_toolset())
    photos = tmp_path / "Hien vat"
    for i in range(6):
        make_photo(photos / "Bình gốm" / f"{i}.jpg", seed=i)
        make_photo(photos / "Tượng đá" / f"{i}.jpg", seed=10 + i)
    (photos / "trống").mkdir()
    ws = tmp_path / "ws2"
    rc = cli.main(["run", str(photos / "Bình gốm"), "--workspace", str(ws), "--preset", "fast",
                   "--export", "glb,stl", "--size-cm", "15"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Bình gốm.glb" in out
    assert (ws / "projects" / "binh-gom" / "output" / "Bình gốm.stl").is_file()
    rc = cli.main(["batch", str(photos), "--workspace", str(ws), "--preset", "fast"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "2 hiện vật" in out
    assert (ws / "projects" / "tuong-da" / "output" / "Tượng đá.glb").is_file()
    assert cli.main(["list", "--workspace", str(ws)]) == 0
    assert "Tượng đá" in capsys.readouterr().out
    assert cli.main(["resume", "tuong-da", "--workspace", str(ws)]) == 0
