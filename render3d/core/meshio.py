"""Đọc/ghi lưới 3D: PLY, OBJ(+MTL+texture), GLB (glTF 2.0 nhị phân), STL — chỉ dùng numpy/Pillow.

Lưu ý tọa độ texture: OBJ dùng gốc (0,0) ở góc dưới-trái ảnh, glTF dùng góc trên-trái
→ khi ghi GLB lật v' = 1 − v.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import struct
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

# ===================================================================== kiểu dữ liệu


@dataclass
class Material:
    name: str
    texture: Path | None = None
    color: tuple[float, float, float] = (0.8, 0.8, 0.8)


@dataclass
class Mesh:
    vertices: np.ndarray  # (V,3) float64
    faces: np.ndarray  # (F,3) int64
    uvs: np.ndarray | None = None  # (T,2) float32
    face_uvs: np.ndarray | None = None  # (F,3) int64 → uvs
    face_material: np.ndarray | None = None  # (F,) int32
    materials: list[Material] = field(default_factory=list)
    vertex_colors: np.ndarray | None = None  # (V,3) uint8
    normals: np.ndarray | None = None  # (V,3) — tùy chọn

    @property
    def num_vertices(self) -> int:
        return int(len(self.vertices))

    @property
    def num_faces(self) -> int:
        return int(len(self.faces))

    @property
    def has_texture(self) -> bool:
        return self.uvs is not None and self.face_uvs is not None and any(m.texture for m in self.materials)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if not len(self.vertices):
            return np.zeros(3), np.zeros(3)
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def transformed(self, matrix: np.ndarray) -> "Mesh":
        M = np.asarray(matrix, dtype=np.float64)
        v = self.vertices @ M[:3, :3].T + M[:3, 3]
        normals = None
        if self.normals is not None:
            normals = self.normals @ np.linalg.inv(M[:3, :3]).T
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        return replace(self, vertices=v, normals=normals)

    def face_normals(self) -> np.ndarray:
        v = self.vertices
        f = self.faces
        n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    def vertex_normals(self) -> np.ndarray:
        v = self.vertices
        f = self.faces
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # theo diện tích
        vn = np.zeros_like(v)
        for k in range(3):
            np.add.at(vn, f[:, k], fn)
        return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)

    def surface_area(self) -> float:
        v = self.vertices
        f = self.faces
        return float(0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum())


# ===================================================================== PLY

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


@dataclass
class _PlyElement:
    name: str
    count: int
    props: list[tuple]  # ("scalar", name, type) | ("list", name, count_type, item_type)


def _parse_ply_header(fh) -> tuple[str, list[_PlyElement]]:
    magic = fh.readline().strip()
    if magic != b"ply":
        raise ValueError("Không phải file PLY")
    fmt = "ascii"
    elements: list[_PlyElement] = []
    while True:
        line = fh.readline()
        if not line:
            raise ValueError("Header PLY không kết thúc")
        parts = line.decode("ascii", errors="replace").strip().split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            elements.append(_PlyElement(parts[1], int(parts[2]), []))
        elif parts[0] == "property":
            if parts[1] == "list":
                elements[-1].props.append(("list", parts[4], parts[2], parts[3]))
            else:
                elements[-1].props.append(("scalar", parts[2], parts[1]))
        elif parts[0] == "end_header":
            break
    return fmt, elements


def ply_element_counts(path: Path) -> dict[str, int]:
    with open(path, "rb") as fh:
        _, elements = _parse_ply_header(fh)
    return {e.name: e.count for e in elements}


def read_ply(path: Path) -> Mesh:
    """Đọc PLY (ascii / binary_little_endian) — đỉnh, mặt tam giác, màu, pháp tuyến, texcoord theo mặt (OpenMVS)."""
    with open(path, "rb") as fh:
        fmt, elements = _parse_ply_header(fh)
        if fmt == "ascii":
            data = _read_ply_ascii(fh, elements)
        elif fmt == "binary_little_endian":
            data = _read_ply_binary(fh, elements, "<")
        elif fmt == "binary_big_endian":
            data = _read_ply_binary(fh, elements, ">")
        else:
            raise ValueError(f"Định dạng PLY không hỗ trợ: {fmt}")
    vert = data.get("vertex", {})
    if "x" not in vert:
        raise ValueError("PLY không có đỉnh")
    vertices = np.stack([vert["x"], vert["y"], vert["z"]], axis=1).astype(np.float64)
    colors = None
    for keys in (("red", "green", "blue"), ("r", "g", "b"), ("diffuse_red", "diffuse_green", "diffuse_blue")):
        if all(k in vert for k in keys):
            c = np.stack([vert[k] for k in keys], axis=1)
            colors = (np.clip(c * 255.0, 0, 255) if c.dtype.kind == "f" else c).astype(np.uint8)
            break
    normals = None
    if all(k in vert for k in ("nx", "ny", "nz")):
        normals = np.stack([vert["nx"], vert["ny"], vert["nz"]], axis=1).astype(np.float64)
    faces = np.zeros((0, 3), np.int64)
    uvs = face_uvs = face_mat = None
    face = data.get("face", {})
    for key in ("vertex_indices", "vertex_index"):
        if key in face:
            faces = np.asarray(face[key], dtype=np.int64)
            break
    if "texcoord" in face and len(faces):
        tc = np.asarray(face["texcoord"], dtype=np.float32).reshape(-1, 6)
        uvs = tc.reshape(-1, 2)
        face_uvs = np.arange(len(uvs), dtype=np.int64).reshape(-1, 3)
        face_mat = np.asarray(face.get("texnumber", np.zeros(len(faces))), dtype=np.int32)
    return Mesh(vertices, faces, uvs=uvs, face_uvs=face_uvs, face_material=face_mat, vertex_colors=colors, normals=normals)


def _read_ply_ascii(fh, elements: list[_PlyElement]) -> dict:
    out: dict[str, dict] = {}
    text = fh.read().decode("ascii", errors="replace").split("\n")
    li = 0
    for el in elements:
        cols: dict[str, list] = {p[1]: [] for p in el.props}
        for _ in range(el.count):
            while li < len(text) and not text[li].strip():
                li += 1
            vals = text[li].split()
            li += 1
            k = 0
            for p in el.props:
                if p[0] == "scalar":
                    cols[p[1]].append(float(vals[k]))
                    k += 1
                else:
                    n = int(vals[k])
                    cols[p[1]].append([float(x) for x in vals[k + 1:k + 1 + n]])
                    k += 1 + n
        conv = {}
        for p in el.props:
            if p[0] == "scalar":
                conv[p[1]] = np.asarray(cols[p[1]], dtype=_PLY_TYPES[p[2]])
            else:
                lst = cols[p[1]]
                if lst and all(len(x) == len(lst[0]) for x in lst):
                    conv[p[1]] = np.asarray(lst, dtype=_PLY_TYPES[p[3]])
                elif lst:
                    conv[p[1]] = _triangulate_lists(lst)
                else:
                    conv[p[1]] = np.zeros((0, 3), _PLY_TYPES[p[3]])
        out[el.name] = conv
    return out


def _triangulate_lists(lst: list) -> np.ndarray:
    tris = []
    for poly in lst:
        for k in range(1, len(poly) - 1):
            tris.append([poly[0], poly[k], poly[k + 1]])
    return np.asarray(tris, dtype=np.int64)


def _read_ply_binary(fh, elements: list[_PlyElement], endian: str) -> dict:
    out: dict[str, dict] = {}
    for el in elements:
        if all(p[0] == "scalar" for p in el.props):
            dtype = np.dtype([(p[1], endian + _PLY_TYPES[p[2]]) for p in el.props])
            raw = fh.read(dtype.itemsize * el.count)
            arr = np.frombuffer(raw, dtype=dtype, count=el.count)
            out[el.name] = {p[1]: arr[p[1]] for p in el.props}
            continue
        # Phần tử có list: đoán số phần tử cố định từ bản ghi đầu tiên, kiểm tra lại toàn bộ.
        start = fh.tell()
        counts = []
        for p in el.props:
            if p[0] == "list":
                ct = np.dtype(endian + _PLY_TYPES[p[2]])
                it = np.dtype(endian + _PLY_TYPES[p[3]])
                c = int(np.frombuffer(fh.read(ct.itemsize), dtype=ct)[0]) if el.count else 0
                counts.append(c)
                fh.seek(c * it.itemsize, 1)
            else:
                fh.seek(np.dtype(_PLY_TYPES[p[2]]).itemsize, 1)
        fh.seek(start)
        fields_ = []
        ci = 0
        for p in el.props:
            if p[0] == "list":
                fields_.append((p[1] + "__n", endian + _PLY_TYPES[p[2]]))
                fields_.append((p[1], endian + _PLY_TYPES[p[3]], (counts[ci],)))
                ci += 1
            else:
                fields_.append((p[1], endian + _PLY_TYPES[p[2]]))
        dtype = np.dtype(fields_)
        raw = fh.read(dtype.itemsize * el.count)
        ok = len(raw) == dtype.itemsize * el.count
        if ok:
            arr = np.frombuffer(raw, dtype=dtype, count=el.count)
            ci = 0
            for p in el.props:
                if p[0] == "list":
                    ok = ok and bool(np.all(arr[p[1] + "__n"] == counts[ci]))
                    ci += 1
        if ok:
            out[el.name] = {p[1]: arr[p[1]] for p in el.props}
            continue
        # Độ dài thay đổi (đa giác hỗn hợp) → đọc chậm từng bản ghi.
        fh.seek(start)
        cols: dict[str, list] = {p[1]: [] for p in el.props}
        for _ in range(el.count):
            for p in el.props:
                if p[0] == "scalar":
                    dt = np.dtype(endian + _PLY_TYPES[p[2]])
                    cols[p[1]].append(np.frombuffer(fh.read(dt.itemsize), dtype=dt)[0])
                else:
                    ct = np.dtype(endian + _PLY_TYPES[p[2]])
                    it = np.dtype(endian + _PLY_TYPES[p[3]])
                    n = int(np.frombuffer(fh.read(ct.itemsize), dtype=ct)[0])
                    cols[p[1]].append(np.frombuffer(fh.read(n * it.itemsize), dtype=it).tolist())
        conv = {}
        for p in el.props:
            if p[0] == "scalar":
                conv[p[1]] = np.asarray(cols[p[1]])
            else:
                conv[p[1]] = _triangulate_lists(cols[p[1]]) if p[1].startswith("vertex_ind") else np.asarray(cols[p[1]], dtype=object)
        out[el.name] = conv
    return out


def write_ply(path: Path, mesh: Mesh, binary: bool = True) -> None:
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.int32)
    vfields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if mesh.normals is not None:
        vfields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if mesh.vertex_colors is not None:
        vfields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    header = ["ply", f"format {'binary_little_endian' if binary else 'ascii'} 1.0", "comment Render3D",
              f"element vertex {len(v)}"]
    names = {"<f4": "float", "u1": "uchar"}
    header += [f"property {names[t]} {n}" for n, t in vfields]
    if len(f):
        header += [f"element face {len(f)}", "property list uchar int vertex_indices"]
    header.append("end_header")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        if binary:
            varr = np.empty(len(v), dtype=np.dtype(vfields))
            varr["x"], varr["y"], varr["z"] = v[:, 0], v[:, 1], v[:, 2]
            if mesh.normals is not None:
                n = np.asarray(mesh.normals, dtype=np.float32)
                varr["nx"], varr["ny"], varr["nz"] = n[:, 0], n[:, 1], n[:, 2]
            if mesh.vertex_colors is not None:
                c = np.asarray(mesh.vertex_colors, dtype=np.uint8)
                varr["red"], varr["green"], varr["blue"] = c[:, 0], c[:, 1], c[:, 2]
            fh.write(varr.tobytes())
            if len(f):
                farr = np.empty(len(f), dtype=np.dtype([("n", "u1"), ("v", "<i4", (3,))]))
                farr["n"] = 3
                farr["v"] = f
                fh.write(farr.tobytes())
        else:
            lines = []
            for i in range(len(v)):
                row = [f"{x:.6f}" for x in v[i]]
                if mesh.normals is not None:
                    row += [f"{x:.6f}" for x in mesh.normals[i]]
                if mesh.vertex_colors is not None:
                    row += [str(int(x)) for x in mesh.vertex_colors[i]]
                lines.append(" ".join(row))
            lines += [f"3 {a} {b} {c}" for a, b, c in f]
            fh.write(("\n".join(lines) + "\n").encode("ascii"))


# ===================================================================== OBJ


def _parse_mtl(path: Path) -> dict[str, Material]:
    mats: dict[str, Material] = {}
    if not path.is_file():
        return mats
    cur: Material | None = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, _, rest = line.partition(" ")
        rest = rest.strip()
        if key == "newmtl":
            cur = Material(rest)
            mats[rest] = cur
        elif cur is not None and key == "map_Kd" and rest:
            # Tên file có thể chứa dấu cách và có tùy chọn phía trước (-s 1 1 1 …).
            tokens = rest.split()
            tex = tokens[-1]
            for k in range(len(tokens)):
                cand = " ".join(tokens[k:])
                if (path.parent / cand).is_file():
                    tex = cand
                    break
            cur.texture = (path.parent / tex).resolve()
        elif cur is not None and key == "Kd":
            try:
                cur.color = tuple(float(x) for x in rest.split()[:3])  # type: ignore[assignment]
            except ValueError:
                pass
    return mats


def read_obj(path: Path) -> Mesh:
    """Đọc OBJ (tam giác/đa giác, nhiều vật liệu, texcoord) — tối ưu cho file lớn của OpenMVS."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    v_rows: list[str] = []
    vt_rows: list[str] = []
    f_v: list[list[int]] = []
    f_t: list[list[int]] = []
    f_m: list[int] = []
    materials: list[Material] = []
    mat_index: dict[str, int] = {}
    mtl_defs: dict[str, Material] = {}
    current = -1
    has_vt = False
    for line in text.splitlines():
        if not line:
            continue
        c0 = line[0]
        if c0 == "v":
            if line.startswith("v "):
                v_rows.append(line[2:])
            elif line.startswith("vt "):
                vt_rows.append(line[3:])
        elif c0 == "f" and line.startswith("f "):
            idx_v = []
            idx_t = []
            for tok in line[2:].split():
                parts = tok.split("/")
                idx_v.append(int(parts[0]))
                if len(parts) > 1 and parts[1]:
                    idx_t.append(int(parts[1]))
                    has_vt = True
                else:
                    idx_t.append(0)
            for k in range(1, len(idx_v) - 1):
                f_v.append([idx_v[0], idx_v[k], idx_v[k + 1]])
                f_t.append([idx_t[0], idx_t[k], idx_t[k + 1]])
                f_m.append(current)
        elif line.startswith("usemtl"):
            name = line[6:].strip()
            if name not in mat_index:
                mat_index[name] = len(materials)
                materials.append(mtl_defs.get(name, Material(name)))
            current = mat_index[name]
        elif line.startswith("mtllib"):
            mtl_defs.update(_parse_mtl(path.parent / line[6:].strip()))
            for i, m in enumerate(materials):
                if m.name in mtl_defs:
                    materials[i] = mtl_defs[m.name]
    vertices = np.array([row.split()[:3] for row in v_rows], dtype=np.float64) if v_rows else np.zeros((0, 3))
    colors = None
    if v_rows and len(v_rows[0].split()) >= 6:
        cols = np.array([row.split()[3:6] for row in v_rows], dtype=np.float64)
        colors = np.clip(cols * (255.0 if cols.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
    nv = len(vertices)
    faces = np.array(f_v, dtype=np.int64).reshape(-1, 3)
    faces = np.where(faces > 0, faces - 1, nv + faces)  # chỉ số âm = tính từ cuối
    uvs = face_uvs = None
    if has_vt and vt_rows:
        uvs = np.array([row.split()[:2] for row in vt_rows], dtype=np.float32)
        ft = np.array(f_t, dtype=np.int64).reshape(-1, 3)
        face_uvs = np.where(ft > 0, ft - 1, len(uvs) + ft)
    face_mat = np.array(f_m, dtype=np.int32) if f_m else np.zeros(len(faces), np.int32)
    if (face_mat < 0).any():
        if not materials:
            materials.append(Material("default"))
            face_mat[:] = 0
        else:
            face_mat[face_mat < 0] = 0
    return Mesh(vertices, faces, uvs=uvs, face_uvs=face_uvs, face_material=face_mat, materials=materials,
                vertex_colors=colors)


def ascii_name(stem: str) -> str:
    """'Bình gốm hoa lam' → 'Binh_gom_hoa_lam' (tên file an toàn cho MTL/texture)."""
    text = stem.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).encode("ascii", "ignore").decode()
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return text or "model"


def write_obj(path: Path, mesh: Mesh, texture_prefix: str | None = None) -> list[Path]:
    """Ghi OBJ + MTL, sao chép texture cạnh file. Trả về danh sách file đã ghi."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # MTL/texture dùng tên ASCII không dấu cách: nhiều phần mềm đọc sai "map_Kd Bình gốm.png".
    prefix = texture_prefix or ascii_name(path.stem)
    written = [path]
    mtl_path = path.parent / f"{ascii_name(path.stem)}.mtl"
    mats = mesh.materials or [Material("default")]
    tex_names: list[str | None] = []
    for i, m in enumerate(mats):
        if m.texture and Path(m.texture).is_file():
            ext = Path(m.texture).suffix.lower() or ".png"
            name = f"{prefix}_{i}{ext}" if len(mats) > 1 else f"{prefix}{ext}"
            if Path(m.texture).resolve() != (path.parent / name).resolve():
                shutil.copyfile(m.texture, path.parent / name)
            written.append(path.parent / name)
            tex_names.append(name)
        else:
            tex_names.append(None)
    with open(mtl_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Render3D\n")
        for i, m in enumerate(mats):
            fh.write(f"newmtl material_{i}\nKa 1 1 1\nKd {m.color[0]:.4f} {m.color[1]:.4f} {m.color[2]:.4f}\n")
            fh.write("Ks 0 0 0\nd 1\nillum 1\n")
            if tex_names[i]:
                fh.write(f"map_Kd {tex_names[i]}\n")
            fh.write("\n")
    written.append(mtl_path)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"# Render3D\nmtllib {mtl_path.name}\n")
        v = mesh.vertices
        if mesh.vertex_colors is not None and not mesh.has_texture:
            c = mesh.vertex_colors / 255.0
            fh.write("".join(f"v {a:.6f} {b:.6f} {d:.6f} {r:.4f} {g:.4f} {bl:.4f}\n"
                             for (a, b, d), (r, g, bl) in zip(v, c)))
        else:
            fh.write("".join(f"v {a:.6f} {b:.6f} {d:.6f}\n" for a, b, d in v))
        has_uv = mesh.uvs is not None and mesh.face_uvs is not None
        if has_uv:
            fh.write("".join(f"vt {a:.6f} {b:.6f}\n" for a, b in mesh.uvs))
        fm = mesh.face_material if mesh.face_material is not None else np.zeros(len(mesh.faces), np.int32)
        for mi in range(len(mats)):
            sel = np.nonzero(fm == mi)[0]
            if not len(sel):
                continue
            fh.write(f"usemtl material_{mi}\n")
            fv = mesh.faces[sel] + 1
            if has_uv:
                ft = mesh.face_uvs[sel] + 1
                fh.write("".join(f"f {a}/{x} {b}/{y} {c}/{z}\n" for (a, b, c), (x, y, z) in zip(fv, ft)))
            else:
                fh.write("".join(f"f {a} {b} {c}\n" for a, b, c in fv))
    return written


# ===================================================================== STL


def write_stl(path: Path, mesh: Mesh) -> None:
    v = mesh.vertices.astype(np.float32)
    f = mesh.faces
    tri = v[f]
    n = mesh.face_normals().astype(np.float32)
    rec = np.zeros(len(f), dtype=np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")]))
    rec["n"] = n
    rec["v"] = tri
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(b"Render3D binary STL".ljust(80, b" "))
        fh.write(struct.pack("<I", len(f)))
        fh.write(rec.tobytes())


def read_stl(path: Path) -> Mesh:
    data = Path(path).read_bytes()
    (n,) = struct.unpack_from("<I", data, 80)
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")]),
                        count=n, offset=84)
    verts = rec["v"].reshape(-1, 3).astype(np.float64)
    return Mesh(verts, np.arange(len(verts)).reshape(-1, 3))


# ===================================================================== GLB

_GL_FLOAT = 5126
_GL_UINT = 5125
_GL_ARRAY_BUFFER = 34962
_GL_ELEMENT_ARRAY_BUFFER = 34963


def _image_bytes(path: Path, max_size: int = 0) -> tuple[bytes, str]:
    data = Path(path).read_bytes()
    head = data[:8]
    is_jpeg = head[:3] == b"\xff\xd8\xff"
    is_png = head == b"\x89PNG\r\n\x1a\n"
    if (is_jpeg or is_png) and not max_size:
        return data, "image/jpeg" if is_jpeg else "image/png"
    img = Image.open(io.BytesIO(data))
    img.load()
    if max_size and max(img.size) > max_size:
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    if img.mode in ("RGBA", "LA"):
        img.save(out, "PNG")
        return out.getvalue(), "image/png"
    img.convert("RGB").save(out, "JPEG", quality=92)
    return out.getvalue(), "image/jpeg"


def split_by_material(mesh: Mesh) -> list[dict]:
    """Tách lưới thành các phần theo vật liệu, gộp cặp (đỉnh, uv) thành đỉnh glTF riêng."""
    parts = []
    nmat = max(1, len(mesh.materials))
    fm = mesh.face_material if mesh.face_material is not None else np.zeros(len(mesh.faces), np.int32)
    vnormals = mesh.normals if mesh.normals is not None else mesh.vertex_normals()
    has_uv = mesh.uvs is not None and mesh.face_uvs is not None
    for mi in range(nmat):
        sel = np.nonzero(fm == mi)[0]
        if not len(sel):
            continue
        fv = mesh.faces[sel].reshape(-1)
        if has_uv:
            ft = mesh.face_uvs[sel].reshape(-1)
            key = fv.astype(np.int64) * (len(mesh.uvs) + 1) + ft
        else:
            ft = None
            key = fv.astype(np.int64)
        uniq, first, inverse = np.unique(key, return_index=True, return_inverse=True)
        src_v = fv[first]
        part = {
            "material": mi,
            "positions": mesh.vertices[src_v].astype(np.float32),
            "normals": vnormals[src_v].astype(np.float32),
            "indices": inverse.astype(np.uint32).reshape(-1),
        }
        if has_uv:
            uv = mesh.uvs[ft[first]].astype(np.float32).copy()
            uv[:, 1] = 1.0 - uv[:, 1]
            part["uvs"] = uv
        if mesh.vertex_colors is not None:
            part["colors"] = mesh.vertex_colors[src_v]
        parts.append(part)
    return parts


def write_glb(path: Path, mesh: Mesh, unlit: bool = True, max_texture: int = 0, extras: dict | None = None) -> None:
    """Ghi glTF 2.0 nhị phân. Texture JPEG/PNG được nhúng nguyên bản (không nén lại)."""
    parts = split_by_material(mesh)
    bin_chunks: list[bytes] = []
    offset = 0
    buffer_views: list[dict] = []
    accessors: list[dict] = []

    def add_view(data: bytes, target: int | None = None) -> int:
        nonlocal offset
        pad = (-offset) % 4
        if pad:
            bin_chunks.append(b"\x00" * pad)
            offset += pad
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target:
            view["target"] = target
        bin_chunks.append(data)
        offset += len(data)
        buffer_views.append(view)
        return len(buffer_views) - 1

    def add_accessor(arr: np.ndarray, kind: str, comp: int, target: int, minmax: bool = False,
                     normalized: bool = False) -> int:
        view = add_view(np.ascontiguousarray(arr).tobytes(), target)
        acc = {"bufferView": view, "componentType": comp, "count": int(arr.shape[0]), "type": kind}
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        accessors.append(acc)
        return len(accessors) - 1

    images: list[dict] = []
    textures: list[dict] = []
    materials: list[dict] = []
    tex_of_material: dict[int, int] = {}
    mats = mesh.materials or [Material("default")]
    for mi, m in enumerate(mats):
        mat = {
            "name": m.name or f"material_{mi}",
            "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0},
            "doubleSided": True,
        }
        if m.texture and Path(m.texture).is_file() and mesh.uvs is not None:
            data, mime = _image_bytes(Path(m.texture), max_texture)
            view = add_view(data)
            images.append({"bufferView": view, "mimeType": mime})
            textures.append({"source": len(images) - 1, "sampler": 0})
            tex_of_material[mi] = len(textures) - 1
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(textures) - 1}
        else:
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [*m.color, 1.0]
        if unlit:
            mat["extensions"] = {"KHR_materials_unlit": {}}
        materials.append(mat)

    primitives = []
    for part in parts:
        attrs = {
            "POSITION": add_accessor(part["positions"], "VEC3", _GL_FLOAT, _GL_ARRAY_BUFFER, minmax=True),
            "NORMAL": add_accessor(part["normals"], "VEC3", _GL_FLOAT, _GL_ARRAY_BUFFER),
        }
        if "uvs" in part:
            attrs["TEXCOORD_0"] = add_accessor(part["uvs"], "VEC2", _GL_FLOAT, _GL_ARRAY_BUFFER)
        if "colors" in part and part["material"] not in tex_of_material:
            # glTF yêu cầu mỗi phần tử thuộc tính đỉnh căn lề 4 byte → dùng RGBA (VEC4 ubyte).
            rgba = np.full((len(part["colors"]), 4), 255, np.uint8)
            rgba[:, :3] = part["colors"]
            attrs["COLOR_0"] = add_accessor(rgba, "VEC4", 5121, _GL_ARRAY_BUFFER, normalized=True)
        idx = add_accessor(part["indices"].reshape(-1, 1), "SCALAR", _GL_UINT, _GL_ELEMENT_ARRAY_BUFFER)
        primitives.append({"attributes": attrs, "indices": idx, "material": part["material"], "mode": 4})

    gltf: dict = {
        "asset": {"version": "2.0", "generator": "Render3D"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "artifact"}],
        "meshes": [{"name": "artifact", "primitives": primitives}],
        "materials": materials,
        "buffers": [{"byteLength": 0}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    if extras:
        gltf["asset"]["extras"] = extras
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
    if unlit:
        gltf["extensionsUsed"] = ["KHR_materials_unlit"]
    pad = (-offset) % 4
    if pad:
        bin_chunks.append(b"\x00" * pad)
        offset += pad
    gltf["buffers"][0]["byteLength"] = offset
    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)
    bin_data = b"".join(bin_chunks)
    total = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        fh.write(json_bytes)
        fh.write(struct.pack("<I4s", len(bin_data), b"BIN\x00"))
        fh.write(bin_data)


_COMP_DTYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_TYPE_SIZES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T  # glTF lưu theo cột
    M = np.eye(4)
    if "scale" in node:
        M = np.diag([*node["scale"], 1.0]) @ M
    if "rotation" in node:
        x, y, z, w = node["rotation"]
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        T = np.eye(4)
        T[:3, :3] = R
        M = T @ M
    if "translation" in node:
        T = np.eye(4)
        T[:3, 3] = node["translation"]
        M = T @ M
    return M


def read_glb(path: Path, cache_dir: Path | None = None) -> Mesh:
    """Đọc GLB (glTF 2.0 nhị phân) đơn giản: gộp mọi primitive tam giác, áp dụng biến đổi node.

    Texture nhúng được ghi ra ``cache_dir`` (mặc định thư mục tạm) để dùng như file thường.
    """
    import hashlib
    import tempfile

    path = Path(path)
    data = path.read_bytes()
    magic, _version, _total = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError("Không phải file GLB")
    off = 12
    js: dict = {}
    bin_chunk = b""
    while off + 8 <= len(data):
        length, kind = struct.unpack_from("<I4s", data, off)
        chunk = data[off + 8: off + 8 + length]
        if kind == b"JSON":
            js = json.loads(chunk.decode("utf-8"))
        elif kind == b"BIN\x00":
            bin_chunk = chunk
        off += 8 + length

    def view_bytes(vi: int) -> bytes:
        bv = js["bufferViews"][vi]
        start = bv.get("byteOffset", 0)
        return bin_chunk[start: start + bv["byteLength"]]

    def accessor(ai: int) -> np.ndarray:
        acc = js["accessors"][ai]
        dtype = np.dtype(_COMP_DTYPES[acc["componentType"]])
        ncomp = _TYPE_SIZES[acc["type"]]
        count = acc["count"]
        if "bufferView" not in acc:
            return np.zeros((count, ncomp), dtype)
        bv = js["bufferViews"][acc["bufferView"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride", 0) or dtype.itemsize * ncomp
        if stride == dtype.itemsize * ncomp:
            arr = np.frombuffer(bin_chunk, dtype, count * ncomp, start).reshape(count, ncomp)
        else:
            raw = np.frombuffer(bin_chunk, np.uint8, stride * (count - 1) + dtype.itemsize * ncomp, start)
            rows = np.lib.stride_tricks.as_strided(raw, (count, dtype.itemsize * ncomp), (stride, 1))
            arr = rows.copy().view(dtype).reshape(count, ncomp)
        if acc.get("normalized") and dtype.kind in "ui":
            arr = arr.astype(np.float32) / float(np.iinfo(dtype).max)
        return arr

    digest = hashlib.sha1(data[:1 << 20]).hexdigest()[:12]
    cache = Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "render3d_glb" / digest
    materials: list[Material] = []
    for mi, mat in enumerate(js.get("materials", [])):
        pbr = mat.get("pbrMetallicRoughness", {})
        color = tuple(pbr.get("baseColorFactor", [1, 1, 1, 1])[:3])
        m = Material(mat.get("name") or f"material_{mi}", None, color)  # type: ignore[arg-type]
        tex_info = pbr.get("baseColorTexture")
        if tex_info is not None:
            tex = js["textures"][tex_info["index"]]
            img = js["images"][tex["source"]] if "source" in tex else None
            if img is not None and "bufferView" in img:
                ext = ".png" if img.get("mimeType") == "image/png" else ".jpg"
                cache.mkdir(parents=True, exist_ok=True)
                out = cache / f"tex_{mi}{ext}"
                if not out.is_file():
                    out.write_bytes(view_bytes(img["bufferView"]))
                m.texture = out
            elif img is not None and "uri" in img and not img["uri"].startswith("data:"):
                m.texture = (path.parent / img["uri"]).resolve()
        materials.append(m)

    verts, faces, uvs, cols, fmat = [], [], [], [], []
    any_uv = any_col = False
    base = 0

    def add_mesh(mesh_index: int, M: np.ndarray) -> None:
        nonlocal base, any_uv, any_col
        for prim in js["meshes"][mesh_index].get("primitives", []):
            if prim.get("mode", 4) != 4 or "POSITION" not in prim.get("attributes", {}):
                continue
            attrs = prim["attributes"]
            P = accessor(attrs["POSITION"]).astype(np.float64)
            P = P @ M[:3, :3].T + M[:3, 3]
            n = len(P)
            idx = (accessor(prim["indices"]).reshape(-1).astype(np.int64) if "indices" in prim
                   else np.arange(n, dtype=np.int64))
            F = idx.reshape(-1, 3)
            if np.linalg.det(M[:3, :3]) < 0:
                F = F[:, ::-1]
            verts.append(P)
            faces.append(F + base)
            if "TEXCOORD_0" in attrs:
                uv = accessor(attrs["TEXCOORD_0"]).astype(np.float32).copy()
                uv[:, 1] = 1.0 - uv[:, 1]
                uvs.append(uv)
                any_uv = True
            else:
                uvs.append(np.zeros((n, 2), np.float32))
            if "COLOR_0" in attrs:
                c = accessor(attrs["COLOR_0"])
                c = c if c.dtype == np.uint8 else np.clip(c * 255.0, 0, 255)
                cols.append(np.asarray(c)[:, :3].astype(np.uint8))
                any_col = True
            else:
                cols.append(np.full((n, 3), 200, np.uint8))
            fmat.append(np.full(len(F), prim.get("material", -1), np.int32))
            base += n

    def walk(ni: int, parent: np.ndarray) -> None:
        node = js["nodes"][ni]
        M = parent @ _node_matrix(node)
        if "mesh" in node:
            add_mesh(node["mesh"], M)
        for child in node.get("children", []):
            walk(child, M)

    scenes = js.get("scenes") or []
    if scenes:
        for ni in scenes[js.get("scene", 0)].get("nodes", []):
            walk(ni, np.eye(4))
    else:
        for mi in range(len(js.get("meshes", []))):
            add_mesh(mi, np.eye(4))
    if not verts:
        return Mesh(np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    V = np.vstack(verts)
    F = np.vstack(faces)
    fm = np.concatenate(fmat)
    if (fm < 0).any():
        materials.append(Material("default"))
        fm[fm < 0] = len(materials) - 1
    return Mesh(
        V, F,
        uvs=np.vstack(uvs) if any_uv else None,
        face_uvs=F.copy() if any_uv else None,
        face_material=fm,
        materials=materials,
        vertex_colors=np.vstack(cols) if any_col else None,
    )


def read_mesh(path: Path) -> Mesh:
    """Đọc lưới theo phần mở rộng (.glb, .obj, .ply, .stl)."""
    ext = Path(path).suffix.lower()
    if ext == ".glb":
        return read_glb(path)
    if ext == ".obj":
        return read_obj(path)
    if ext == ".ply":
        return read_ply(path)
    if ext == ".stl":
        return read_stl(path)
    raise ValueError(f"Không hỗ trợ định dạng {ext}")


def read_glb_json(path: Path) -> dict:
    data = Path(path).read_bytes()
    magic, version, total = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError("Không phải GLB")
    length, kind = struct.unpack_from("<I4s", data, 12)
    return json.loads(data[20:20 + length].decode("utf-8"))


# ===================================================================== tiện ích


def sample_texture_colors(mesh: Mesh) -> np.ndarray:
    """Màu theo đỉnh lấy mẫu từ texture (dùng cho PLY màu)."""
    colors = np.full((mesh.num_vertices, 3), 200, np.uint8)
    if not mesh.has_texture:
        return mesh.vertex_colors if mesh.vertex_colors is not None else colors
    fm = mesh.face_material if mesh.face_material is not None else np.zeros(mesh.num_faces, np.int32)
    for mi, m in enumerate(mesh.materials):
        if not m.texture or not Path(m.texture).is_file():
            continue
        sel = np.nonzero(fm == mi)[0]
        if not len(sel):
            continue
        img = Image.open(m.texture)
        img.draft("RGB", (2048, 2048))
        img = img.convert("RGB")
        if max(img.size) > 2048:
            img.thumbnail((2048, 2048))
        tex = np.asarray(img)
        h, w = tex.shape[:2]
        uv = mesh.uvs[mesh.face_uvs[sel].reshape(-1)]
        px = np.clip((uv[:, 0] * (w - 1)).round().astype(np.int64), 0, w - 1)
        py = np.clip(((1.0 - uv[:, 1]) * (h - 1)).round().astype(np.int64), 0, h - 1)
        colors[mesh.faces[sel].reshape(-1)] = tex[py, px]
    return colors


def remove_unreferenced(mesh: Mesh) -> Mesh:
    used = np.zeros(mesh.num_vertices, bool)
    used[mesh.faces.reshape(-1)] = True
    remap = -np.ones(mesh.num_vertices, np.int64)
    remap[used] = np.arange(int(used.sum()))
    return replace(
        mesh,
        vertices=mesh.vertices[used],
        faces=remap[mesh.faces],
        vertex_colors=None if mesh.vertex_colors is None else mesh.vertex_colors[used],
        normals=None if mesh.normals is None else mesh.normals[used],
    )


def select_faces(mesh: Mesh, keep: np.ndarray) -> Mesh:
    keep = np.asarray(keep)
    sub = replace(
        mesh,
        faces=mesh.faces[keep],
        face_uvs=None if mesh.face_uvs is None else mesh.face_uvs[keep],
        face_material=None if mesh.face_material is None else mesh.face_material[keep],
    )
    return remove_unreferenced(sub)
