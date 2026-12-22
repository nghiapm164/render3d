"""Công cụ giả lập COLMAP/OpenMVS cho kiểm thử điều phối (không cần GPU hay binary thật).

Gọi: python fake_tool.py colmap <lệnh> [--opt value ...]
     python fake_tool.py <AppOpenMVS> [-i ...] [-o ...] [...]

Giống công cụ thật ở những điểm Render3D phụ thuộc:
  * COLMAP 4.2: in tiến độ ra stderr; bộ so khớp GPU lỗi khởi tạo vẫn thoát mã 0
    ("Failed to create feature matcher."); bỏ qua cặp ảnh đã có kết quả; có matches_importer.
  * OpenMVS 2.4: chuyển stdout/stderr khỏi đường ống ngay khi chạy (console riêng) và ghi log ra
    file <Ứng dụng>-<thời điểm>.log trong thư mục -w; bỏ qua ảnh đã có depthNNNN.dmap.

Biến môi trường:
  FAKE_CUDA_FAIL=1   OpenMVS thoát lỗi khi được yêu cầu dùng GPU (--cuda-device -1)
  FAKE_COLMAP_GPU_FAIL=1  COLMAP feature_extractor thoát lỗi khi use_gpu=1; bộ so khớp GPU lỗi (mã 0)
  FAKE_COLMAP_GPU_MATCH_FAIL=1  chỉ bộ so khớp GPU lỗi (thoát mã 0, không ra cặp nào)
  FAKE_PRIOR_FOCAL=0 camera không có tiêu cự ước lượng từ EXIF
  FAKE_SLOW=giây     DensifyPointCloud chạy chậm (để thử hủy)
  FAKE_FAIL_STEP=X   lệnh/ứng dụng X thoát lỗi
  FAKE_ARGS_LOG=file ghi lại mọi dòng lệnh (JSON lines)
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from render3d.core import colmap_model as cm  # noqa: E402
from render3d.core import meshio  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png"}


def parse(argv: list[str]) -> dict[str, str]:
    opts: dict[str, str] = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("-"):
            key = a.lstrip("-")
            if i + 1 < len(argv) and not argv[i + 1].startswith("--") and not (
                argv[i + 1].startswith("-") and len(argv[i + 1]) == 2 and argv[i + 1][1].isalpha()
            ):
                opts[key] = argv[i + 1]
                i += 2
            else:
                opts[key] = "1"
                i += 1
        else:
            i += 1
    return opts


def list_imgs(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


def ring_model(names: list[str], width: int, height: int, model: str = "SIMPLE_RADIAL") -> cm.SparseModel:
    """Camera xếp vòng quanh gốc tọa độ, trục đứng thế giới là +Z."""
    f = 1.2 * max(width, height)
    params = np.array([f, width / 2, height / 2, 0.01]) if model == "SIMPLE_RADIAL" else np.array(
        [f, f, width / 2, height / 2])
    cams = {1: cm.Camera(1, model, width, height, params)}
    images = {}
    up_world = np.array([0.0, 0.0, 1.0])
    for k, name in enumerate(names):
        ang = 2 * math.pi * k / max(1, len(names))
        C = np.array([4 * math.cos(ang), 4 * math.sin(ang), 1.0])
        fwd = -C / np.linalg.norm(C)
        right = np.cross(fwd, up_world)
        right /= np.linalg.norm(right)
        true_up = np.cross(right, fwd)
        R = np.stack([right, -true_up, fwd])
        t = -R @ C
        images[k + 1] = cm.ImageRec(k + 1, cm.rotmat_to_qvec(R), t, 1, name)
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(300, 3)) * 0.4
    pts = cm.Points3D(xyz, np.full((300, 3), 128, np.uint8), np.full(300, 0.6), np.full(300, 4, np.int64))
    return cm.SparseModel(cams, images, pts)


def fail_if(name: str) -> None:
    if os.environ.get("FAKE_FAIL_STEP") == name:
        print(f"FAKE failure in {name}")
        sys.exit(7)


# ---------------------------------------------------------------- COLMAP
MATCHERS = ("exhaustive_matcher", "matches_importer")


def add_pairs(db: Path, pairs: list[tuple[int, int]]) -> int:
    """Ghi kết quả so khớp; như COLMAP, bỏ qua cặp đã có matches + two_view_geometries."""
    con = sqlite3.connect(db)
    added = 0
    for a, b in pairs:
        pid = min(a, b) * 2147483647 + max(a, b)
        if con.execute("SELECT COUNT(*) FROM two_view_geometries WHERE pair_id=?", (pid,)).fetchone()[0]:
            continue
        con.execute("INSERT INTO matches VALUES (?,?,2,NULL)", (pid, 150))
        con.execute("INSERT INTO two_view_geometries VALUES (?,?,2,NULL,2)", (pid, 150))
        added += 1
    con.commit()
    con.close()
    return added


def colmap(cmd: str, o: dict[str, str]) -> int:
    fail_if(cmd)
    if o.get("log_target") != "stderr":  # Render3D không để glog ghi file vào %TEMP%
        print("expected --log_target stderr")
        return 2
    gpu_fail = os.environ.get("FAKE_COLMAP_GPU_FAIL")
    if cmd == "feature_extractor" and gpu_fail and o.get("FeatureExtraction.use_gpu") == "1":
        print("CUDA error: no kernel image is available")
        return 3
    if cmd in MATCHERS and o.get("FeatureMatching.use_gpu") == "1" and (
            gpu_fail or os.environ.get("FAKE_COLMAP_GPU_MATCH_FAIL")):
        print("Failed to create feature matcher.")  # COLMAP 4.2 vẫn thoát mã 0
        return 0
    if cmd == "feature_extractor":
        db = Path(o["database_path"])
        img_dir = Path(o["image_path"])
        names = list_imgs(img_dir)
        mask_dir = o.get("ImageReader.mask_path")
        if mask_dir:
            for n in names:
                if not (Path(mask_dir) / f"{n}.png").is_file():
                    print(f"Missing mask for {n}")
                    return 4
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE IF NOT EXISTS cameras (camera_id INTEGER PRIMARY KEY, model INTEGER, "
                    "width INTEGER, height INTEGER, params BLOB, prior_focal_length INTEGER)")
        con.execute("CREATE TABLE IF NOT EXISTS images (image_id INTEGER PRIMARY KEY, name TEXT, camera_id INTEGER)")
        con.execute("CREATE TABLE IF NOT EXISTS keypoints (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
        con.execute("CREATE TABLE IF NOT EXISTS matches (pair_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
        con.execute("CREATE TABLE IF NOT EXISTS two_view_geometries (pair_id INTEGER, rows INTEGER, cols INTEGER,"
                    " data BLOB, config INTEGER)")
        con.execute("INSERT INTO cameras VALUES (1, 2, 400, 300, NULL, ?)",
                    (int(os.environ.get("FAKE_PRIOR_FOCAL", "1")),))
        for i, n in enumerate(names, 1):
            con.execute("INSERT INTO images VALUES (?,?,1)", (i, n))
            con.execute("INSERT INTO keypoints VALUES (?,?,6,NULL)", (i, 2000))
            print(f"Processed file [{i}/{len(names)}]", flush=True)
        con.commit()
        con.close()
        return 0
    if cmd == "exhaustive_matcher":
        db = Path(o["database_path"])
        con = sqlite3.connect(db)
        n = con.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        con.close()
        print("Processing block [1/1, 1/1]", flush=True)
        added = add_pairs(db, [(i, i + 1) for i in range(1, n)])
        print(f"matched {added} new pairs in 0.010s")
        return 0
    if cmd == "matches_importer":
        db = Path(o["database_path"])
        if o.get("match_type") != "pairs":
            print("Invalid `match_type`")
            return 1
        con = sqlite3.connect(db)
        ids = {name: iid for iid, name in con.execute("SELECT image_id, name FROM images")}
        con.close()
        pairs = []
        for line in Path(o["match_list_path"]).read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(" ")
            if len(parts) != 2 or line.startswith("#"):
                continue
            missing = [x for x in parts if x not in ids]
            if missing:
                print(f"Image {missing[0]} does not exist.")
                continue
            pairs.append((ids[parts[0]], ids[parts[1]]))
        print("Processing block [1/1]", flush=True)
        add_pairs(db, pairs)
        return 0
    if cmd in ("mapper", "global_mapper"):
        con = sqlite3.connect(o["database_path"])
        names = [r[0] for r in con.execute("SELECT name FROM images ORDER BY image_id")]
        con.close()
        w, h = Image.open(Path(o["image_path"]) / names[0]).size
        out = Path(o["output_path"])
        cm.write_model_bin(ring_model(names, w, h), out / "0")
        cm.write_model_bin(ring_model(names[:2], w, h), out / "1")  # mô hình phụ nhỏ hơn
        for k in range(len(names)):
            print(f"Registering image #{k + 1} (num_reg_frames={k + 1})", flush=True)
        return 0
    if cmd == "image_undistorter":
        src = Path(o["image_path"])
        model = cm.read_model(Path(o["input_path"]))
        out = Path(o["output_path"])
        (out / "images").mkdir(parents=True, exist_ok=True)
        cams = {}
        for cid, cam in model.cameras.items():
            fx, fy, cx, cy = cam.intrinsics()
            cams[cid] = cm.Camera(cid, "PINHOLE", cam.width, cam.height, np.array([fx, fy, cx, cy]))
        for k, im in enumerate(model.images.values(), 1):
            target = out / "images" / im.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src / im.name, target)
            print(f"Undistorting image [{k}/{len(model.images)}]")
        cm.write_model_bin(cm.SparseModel(cams, model.images, model.points), out / "sparse")
        (out / "stereo").mkdir(exist_ok=True)
        return 0
    print(f"unknown colmap command {cmd}")
    return 1


# ---------------------------------------------------------------- OpenMVS
def detach_console() -> None:
    """Như OpenMVS (AllocConsole + freopen CONOUT$): stdout/stderr rời khỏi đường ống ngay khi chạy."""
    sys.stdout.flush()
    sys.stderr.flush()
    fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)


class MvsLog:
    """File log <Ứng dụng>-<thời điểm>.log trong thư mục -w, ghi và flush từng dòng."""

    def __init__(self, app: str, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{app}-{time.strftime('%y%m%d%H%M%S')}{os.getpid():06X}.log"
        self.fh = open(folder / name, "w", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        self.fh.write(f"{time.strftime('%H:%M:%S')} [App     ] {msg}\n")
        self.fh.flush()


def check_cuda(o: dict[str, str], log: MvsLog) -> int | None:
    if os.environ.get("FAKE_CUDA_FAIL") and o.get("cuda-device") == "-1":
        log("CUDA error: invalid device function")
        return 5
    return None


def vase_points(n: int = 20000) -> np.ndarray:
    rng = np.random.default_rng(0)
    z = rng.uniform(-1, 1, n)
    ang = rng.uniform(0, 2 * math.pi, n)
    r = 0.35 + 0.15 * np.cos(z * 2.5)
    return np.stack([r * np.cos(ang), r * np.sin(ang), z], axis=1)


def uv_sphere(radii=(0.5, 0.5, 1.0), center=(0, 0, 0), nu: int = 48, nv: int = 24) -> meshio.Mesh:
    verts = []
    for i in range(nv + 1):
        th = math.pi * i / nv
        for j in range(nu):
            ph = 2 * math.pi * j / nu
            verts.append([radii[0] * math.sin(th) * math.cos(ph) + center[0],
                          radii[1] * math.sin(th) * math.sin(ph) + center[1],
                          radii[2] * math.cos(th) + center[2]])
    faces = []
    for i in range(nv):
        for j in range(nu):
            a = i * nu + j
            b = i * nu + (j + 1) % nu
            c = (i + 1) * nu + j
            d = (i + 1) * nu + (j + 1) % nu
            if i > 0:
                faces.append([a, b, c])
            if i < nv - 1:
                faces.append([b, d, c])
    return meshio.Mesh(np.array(verts, float), np.array(faces, np.int64))


def openmvs(app: str, o: dict[str, str]) -> int:
    wf = Path(o.get("w", o.get("working-folder", ".")))
    detach_console()
    log = MvsLog(app, wf)
    if os.environ.get("FAKE_FAIL_STEP") == app:
        log(f"FAKE failure in {app}")
        return 7
    rc = check_cuda(o, log)
    if rc is not None:
        return rc
    out = Path(o["o"]) if "o" in o else None
    if app == "InterfaceCOLMAP":
        src = Path(o["i"])
        if not (src / "sparse" / "cameras.bin").is_file():
            log("no sparse model")
            return 2
        if not Path(o["image-folder"]).is_dir():
            log("image folder missing")
            return 2
        out.write_text("fake mvs scene\n")
        return 0
    if app == "DensifyPointCloud":
        if not Path(o["i"]).is_file():
            return 2
        if "mask-path" in o:
            mp = o["mask-path"]
            if not mp.endswith(("\\", "/")):
                log("mask path must end with separator")
                return 6
            dense_images = Path(o["i"]).parent.parent / "dense" / "images"
            for n in list_imgs(dense_images):
                if not Path(mp + Path(n).stem + ".mask.png").is_file():
                    log(f"missing mask {n}")
                    return 6
        slow = float(os.environ.get("FAKE_SLOW", "0") or 0)
        names = list_imgs(Path(o["i"]).parent.parent / "dense" / "images")
        passes = [(i, n) for _ in range(3) for i, n in enumerate(names)]  # 1 quang trắc + 2 hình học
        for i, n in enumerate(names):
            if not (wf / f"depth{i:04d}.dmap").is_file():
                continue
            passes = [x for x in passes if x[0] != i] + [(i, n), (i, n)]  # đã có → bỏ lượt đầu
        for i, n in passes:
            if slow:
                time.sleep(slow / max(1, len(passes)))
            (wf / f"depth{i:04d}.dmap").write_bytes(b"dmap")
            log(f"Depth-map for image {i:3d} {n}: 400x300 (10ms)")
        log("Depth-maps fused and filtered: 10 depth-maps, 20000 depths, 20000 points (100%), 1.00 hits (1s)")
        if o.get("remove-dmaps") == "1":
            for f in wf.glob("depth*.dmap"):
                f.unlink()
        out.write_text("fake dense scene\n")
        meshio.write_ply(out.with_suffix(".ply"), meshio.Mesh(vase_points(), np.zeros((0, 3), np.int64)))
        return 0
    if app == "ReconstructMesh":
        main = uv_sphere()
        junk = uv_sphere((0.05, 0.05, 0.05), (1.5, 1.5, 1.5), 8, 4)
        mesh = meshio.Mesh(np.vstack([main.vertices, junk.vertices]),
                           np.vstack([main.faces, junk.faces + len(main.vertices)]))
        log("Delaunay tetrahedralization completed: 20000 points -> 20000 vertices (1s)")
        log("Delaunay tetrahedras weighting completed: 1000 cells, 2000 faces (1s)")
        log("Delaunay tetrahedras graph-cut completed (1 flow): 1000 vertices, 2000 faces (1s)")
        log("Cleaned mesh: 1000 vertices, 2000 faces (1s)")
        meshio.write_ply(out.with_suffix(".ply"), mesh)
        out.write_text("fake mesh scene\n")
        log("Mesh reconstruction completed: 1000 vertices, 2000 faces (1s)")
        return 0
    if app == "RefineMesh":
        for scale in range(int(o.get("scales", "2"))):  # SceneRefine: iters = max(45/(thang+1), 8)
            for it in range(1, max(45 // (scale + 1), 8) + 1):
                log(f"\t{it:2d}. f: 0.01000 (1.0e-05)\tg: 0.01000 (1.0e-05 - 1.0e-05)\ts: 0.400\tv:     0")
        shutil.copyfile(o["m"], out.with_suffix(".ply"))
        log("Mesh refinement completed: 1000 vertices, 2000 faces (1s)")
        out.write_text("fake refine scene\n")
        return 0
    if app == "TextureMesh":
        mesh = meshio.read_ply(Path(o["m"]))
        n = mesh.num_faces
        uv = np.zeros((n * 3, 2), np.float32)
        cols = int(math.ceil(math.sqrt(n)))
        cell = 1.0 / cols
        for k in range(n):
            x0, y0 = (k % cols) * cell, (k // cols) * cell
            uv[3 * k] = [x0, y0]
            uv[3 * k + 1] = [x0 + cell * 0.9, y0]
            uv[3 * k + 2] = [x0, y0 + cell * 0.9]
        base = out.with_suffix("")
        tex_name = base.name + "_material_0_map_Kd.jpg"
        g = np.linspace(0, 255, 256, dtype=np.uint8)
        img = np.stack(np.meshgrid(g, g[::-1]), axis=-1)
        Image.fromarray(np.dstack([img, np.full((256, 256), 90, np.uint8)])).save(base.parent / tex_name)
        textured = meshio.Mesh(mesh.vertices, mesh.faces, uvs=uv, face_uvs=np.arange(3 * n).reshape(-1, 3),
                               face_material=np.zeros(n, np.int32),
                               materials=[meshio.Material("material_0", base.parent / tex_name)])
        log(f"Assigning the best view to each face completed: {n} faces, 1 patches (1s)")
        files = meshio.write_obj(base.with_suffix(".obj"), textured, texture_prefix=base.name + "_material_0_map_Kd")
        log("Generating texture atlas and image completed: 1 patches, 256 image size, 1 textures (1s)")
        out.write_text("fake texture scene\n")
        log(f"Mesh texturing completed: {mesh.num_vertices} vertices, {n} faces (1s)")
        return 0
    log(f"unknown app {app}")
    return 1


def main() -> int:
    tool = sys.argv[1]
    args = sys.argv[2:]
    log = os.environ.get("FAKE_ARGS_LOG")
    if log:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps([tool, *args], ensure_ascii=False) + "\n")
    if tool == "colmap":
        return colmap(args[0], parse(args[1:]))
    return openmvs(tool, parse(args))


if __name__ == "__main__":
    sys.exit(main())
