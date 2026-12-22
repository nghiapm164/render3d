import math

import numpy as np
import pytest
import trimesh
from PIL import Image

from render3d.core import colmap_model as cm
from render3d.core import meshio, meshops
from render3d.core.preview import render_preview
from tests.fake_tools.fake_tool import ring_model, uv_sphere


# ------------------------------------------------------------------ COLMAP model
def test_qvec_roundtrip():
    rng = np.random.default_rng(3)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        if q[0] < 0:
            q = -q
        R = cm.qvec_to_rotmat(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        q2 = cm.rotmat_to_qvec(R)
        assert np.allclose(q, q2, atol=1e-9)


def test_model_bin_roundtrip_and_find_models(tmp_path):
    names = [f"img_{i:04d}.jpg" for i in range(12)]
    model = ring_model(names, 400, 300)
    cm.write_model_bin(model, tmp_path / "sparse" / "0")
    cm.write_model_bin(ring_model(names[:3], 400, 300), tmp_path / "sparse" / "1")
    found = cm.find_models(tmp_path / "sparse")
    assert [p.name for p in found] == ["0", "1"]
    back = cm.read_model(found[0])
    assert back.num_images == 12 and back.num_points == 300
    im = back.images[1]
    assert im.name == "img_0000.jpg"
    assert np.allclose(im.center(), [4, 0, 1], atol=1e-9)
    assert im.up_vector()[2] > 0.9
    cam = back.cameras[1]
    assert cam.model == "SIMPLE_RADIAL" and cam.width == 400
    fx, fy, cx, cy = cam.intrinsics()
    assert fx == fy == pytest.approx(480) and cx == 200
    # điểm gốc tọa độ chiếu vào tâm ảnh
    uv, depth = cm.project(cam, im.rotation(), im.tvec, np.zeros((1, 3)))
    assert depth[0] > 0
    assert uv[0, 0] == pytest.approx(200, abs=1e-6)


# ------------------------------------------------------------------ mesh IO
def _textured_quad(tmp_path):
    tex = tmp_path / "tex.png"
    Image.fromarray(np.full((8, 8, 3), (200, 30, 30), np.uint8)).save(tex)
    v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    return meshio.Mesh(v, f, uvs=uv, face_uvs=f.copy(), face_material=np.zeros(2, np.int32),
                       materials=[meshio.Material("m0", tex)])


@pytest.mark.parametrize("binary", [True, False])
def test_ply_roundtrip(tmp_path, binary):
    m = uv_sphere()
    m = meshio.Mesh(m.vertices, m.faces,
                    vertex_colors=np.tile(np.array([[10, 20, 30]], np.uint8), (m.num_vertices, 1)))
    path = tmp_path / "s.ply"
    meshio.write_ply(path, m, binary=binary)
    back = meshio.read_ply(path)
    assert back.num_faces == m.num_faces and np.allclose(back.vertices, m.vertices, atol=1e-6)
    assert back.vertex_colors is not None and tuple(back.vertex_colors[0][:3]) == (10, 20, 30)
    assert meshio.ply_element_counts(path) == {"vertex": m.num_vertices, "face": m.num_faces}
    t = trimesh.load(path, process=False)
    assert len(t.faces) == m.num_faces


def test_obj_roundtrip_with_texture(tmp_path):
    m = _textured_quad(tmp_path)
    files = meshio.write_obj(tmp_path / "out" / "Bình gốm.obj", m)
    names = sorted(f.name for f in files)
    assert names == ["Binh_gom.mtl", "Binh_gom.png", "Bình gốm.obj"]
    back = meshio.read_obj(tmp_path / "out" / "Bình gốm.obj")
    assert back.num_faces == 2 and back.has_texture
    assert back.materials[0].texture.name == "Binh_gom.png"
    cols = meshio.sample_texture_colors(back)
    assert tuple(cols[0][:3]) == (200, 30, 30)


def test_mtl_texture_name_with_spaces(tmp_path):
    Image.new("RGB", (4, 4), (1, 2, 3)).save(tmp_path / "my tex.png")
    (tmp_path / "a.mtl").write_text("newmtl m\nmap_Kd -s 1 1 1 my tex.png\n", encoding="utf-8")
    (tmp_path / "a.obj").write_text("mtllib a.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n"
                                    "usemtl m\nf 1/1 2/2 3/3\n", encoding="utf-8")
    back = meshio.read_obj(tmp_path / "a.obj")
    assert back.materials[0].texture.name == "my tex.png"


def test_glb_valid(tmp_path):
    m = _textured_quad(tmp_path)
    path = tmp_path / "q.glb"
    meshio.write_glb(path, m, extras={"name": "Trống đồng"})
    data = path.read_bytes()
    assert data[:4] == b"glTF" and len(data) % 4 == 0
    js = meshio.read_glb_json(path)
    assert js["asset"]["version"] == "2.0"
    assert js["asset"]["extras"]["name"] == "Trống đồng"
    assert js["images"][0]["mimeType"] == "image/png"
    scene = trimesh.load(path)
    geom = list(scene.geometry.values())[0]
    assert len(geom.faces) == 2
    assert np.allclose(geom.bounds, [[0, 0, 0], [1, 1, 0]], atol=1e-6)


def test_glb_vertex_colors(tmp_path):
    m = uv_sphere()
    m = meshio.Mesh(m.vertices, m.faces, vertex_colors=np.full((m.num_vertices, 3), 128, np.uint8))
    path = tmp_path / "c.glb"
    meshio.write_glb(path, m)
    js = meshio.read_glb_json(path)
    prim = js["meshes"][0]["primitives"][0]
    assert "COLOR_0" in prim["attributes"]
    acc = js["accessors"][prim["attributes"]["COLOR_0"]]
    assert acc["type"] == "VEC4" and acc["normalized"]
    for view in js["bufferViews"]:
        assert view.get("byteOffset", 0) % 4 == 0
    trimesh.load(path)


def test_stl_roundtrip(tmp_path):
    m = uv_sphere()
    meshio.write_stl(tmp_path / "s.stl", m)
    back = meshio.read_stl(tmp_path / "s.stl")
    assert back.num_faces == m.num_faces
    t = trimesh.load(tmp_path / "s.stl")
    assert len(t.faces) == m.num_faces


# ------------------------------------------------------------------ mesh ops
def test_keep_main_components():
    a = uv_sphere()
    b = uv_sphere((0.05, 0.05, 0.05), (3, 0, 0), 8, 4)
    m = meshio.Mesh(np.vstack([a.vertices, b.vertices]), np.vstack([a.faces, b.faces + a.num_vertices]))
    out, stats = meshops.keep_main_components(m, 0.10)
    assert stats.components == 2 and stats.kept_components == 1
    assert out.num_faces == a.num_faces and out.num_vertices == a.num_vertices


def test_up_vector_and_normalization():
    names = [f"i{k}" for k in range(16)]
    model = ring_model(names, 400, 300)
    up, method = meshops.estimate_up_vector(model.camera_centers(), model.camera_ups())
    assert up[2] > 0.99
    verts = uv_sphere().vertices  # cao theo Z: 2, rộng 1
    norm = meshops.compute_normalization(verts, up, 0.30, "height", method)
    out = (np.c_[verts, np.ones(len(verts))] @ norm.matrix.T)[:, :3]
    assert out[:, 1].min() == pytest.approx(0.0, abs=1e-9)  # đáy ở y = 0
    height = out[:, 1].max() - out[:, 1].min()
    assert height == pytest.approx(0.30, rel=1e-6)
    assert norm.units == "m"
    assert abs(out[:, 0].mean()) < 1e-6 and abs(out[:, 2].mean()) < 1e-6
    rel = meshops.compute_normalization(verts, up, 0, "height", method)
    assert max(rel.size) == pytest.approx(1.0)
    assert rel.units != "m"


def test_carve_by_masks_removes_background_faces():
    names = [f"i{k}" for k in range(12)]
    model = ring_model(names, 400, 300)
    a = uv_sphere((0.3, 0.3, 0.3))
    b = uv_sphere((0.15, 0.15, 0.15), (0.0, 0.0, 0.9), 12, 6)  # trong khung hình nhưng ngoài mặt nạ
    m = meshio.Mesh(np.vstack([a.vertices, b.vertices]), np.vstack([a.faces, b.faces + a.num_vertices]))
    views = []
    for im in model.images.values():
        cam = model.cameras[im.camera_id]
        mask = np.zeros((300, 400), bool)
        mask[100:200, 150:250] = True
        views.append((im.rotation(), im.tvec, cam.intrinsics(), mask))
    out, removed = meshops.carve_by_masks(m, views)
    assert removed == b.num_faces
    assert out.num_faces == a.num_faces


def test_preview_renders_object():
    m = uv_sphere()
    m = meshio.Mesh(m.vertices, m.faces, vertex_colors=np.full((m.num_vertices, 3), (180, 60, 40), np.uint8))
    img = render_preview(m, size=128)
    arr = np.asarray(img)
    assert arr.shape == (128, 128, 3)
    obj = (np.abs(arr.astype(int) - np.array([238, 240, 243])).sum(axis=2) > 30).mean()
    assert 0.05 < obj < 0.9
    assert arr[64, 64, 0] > arr[64, 64, 2]  # màu đỏ cam ở giữa


def test_glb_read_back(tmp_path):
    m = _textured_quad(tmp_path)
    meshio.write_glb(tmp_path / "q.glb", m)
    back = meshio.read_glb(tmp_path / "q.glb", cache_dir=tmp_path / "cache")
    assert back.num_faces == 2 and back.has_texture
    assert np.allclose(np.sort(back.vertices, axis=0), np.sort(m.vertices, axis=0), atol=1e-6)
    # uv trở lại quy ước OBJ (gốc dưới-trái)
    order = np.lexsort(back.vertices.T[::-1])
    order0 = np.lexsort(m.vertices.T[::-1])
    assert np.allclose(back.uvs[order], m.uvs[order0], atol=1e-6)
    cols = meshio.sample_texture_colors(back)
    assert tuple(cols[0][:3]) == (200, 30, 30)
    s = uv_sphere()
    s = meshio.Mesh(s.vertices, s.faces, vertex_colors=np.full((s.num_vertices, 3), 77, np.uint8))
    meshio.write_glb(tmp_path / "s.glb", s)
    back = meshio.read_mesh(tmp_path / "s.glb")
    assert back.num_faces == s.num_faces and back.vertex_colors is not None
    assert int(back.vertex_colors[0][0]) == 77
