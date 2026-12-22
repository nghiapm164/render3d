"""Khung xem mô hình 3D (OpenGL qua Qt — chạy được cả OpenGL phần cứng lẫn phần mềm khi dùng RDP).

Chỉ dùng API OpenGL của Qt (không dùng PyOpenGL) để chạy được với opengl32sw.dll (Mesa llvmpipe,
OpenGL 3.0) mà Qt tự chọn khi máy RDP chỉ có OpenGL 1.1. Shader viết tương thích GLSL 1.30 và 3.30.
"""

from __future__ import annotations

import ctypes
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QPoint, Qt, Signal
from PySide6.QtGui import QImage, QMatrix4x4, QOpenGLContext, QSurfaceFormat
from PySide6.QtOpenGL import (QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture,
                              QOpenGLVertexArrayObject)
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from ..core import meshio
from ..core.meshio import Mesh

GL_FLOAT = 0x1406
GL_UNSIGNED_BYTE = 0x1401
GL_UNSIGNED_INT = 0x1405
GL_TRIANGLES = 0x0004
GL_LINES = 0x0001
GL_POINTS = 0x0000
GL_DEPTH_TEST = 0x0B71
GL_BLEND = 0x0BE2
GL_CULL_FACE = 0x0B44
GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_COLOR_BUFFER_BIT = 0x4000
GL_DEPTH_BUFFER_BIT = 0x0100
GL_PROGRAM_POINT_SIZE = 0x8642
GL_MAX_TEXTURE_SIZE = 0x0D33
GL_LEQUAL = 0x0203
GL_MULTISAMPLE = 0x809D

MODES = {"texture": "Texture", "shaded": "Bóng đổ (đất sét)", "wire": "Khung lưới", "points": "Đám mây điểm"}

_VS = """
in vec3 aPos;
in vec3 aNormal;
in vec2 aUV;
in vec4 aColor;
uniform mat4 uMVP;
uniform mat4 uMV;
uniform float uPointSize;
uniform float uDepthBias;
out vec3 vN;
out vec2 vUV;
out vec4 vColor;
out vec3 vPos;
void main() {
    vec4 p = uMVP * vec4(aPos, 1.0);
    p.z -= uDepthBias * p.w;
    gl_Position = p;
    vN = mat3(uMV) * aNormal;
    vPos = (uMV * vec4(aPos, 1.0)).xyz;
    vUV = aUV;
    vColor = aColor;
    gl_PointSize = uPointSize;
}
"""

_FS = """
in vec3 vN;
in vec2 vUV;
in vec4 vColor;
in vec3 vPos;
uniform int uMode;      // 0 texture, 1 đất sét, 2 màu đỉnh, 3 màu phẳng
uniform int uHasTex;
uniform int uUnlit;
uniform sampler2D uTex;
uniform vec4 uColor;
out vec4 fragColor;
void main() {
    if (uMode == 3) { fragColor = uColor; return; }
    vec3 base;
    if (uMode == 0 && uHasTex == 1) base = texture(uTex, vUV).rgb;
    else if (uMode == 1) base = vec3(0.80, 0.78, 0.74);
    else base = vColor.rgb;
    vec3 v = normalize(-vPos);
    vec3 n = normalize(vN);
    if (dot(n, v) < 0.0) n = -n;
    float head = max(dot(n, v), 0.0);
    float key = max(dot(n, normalize(vec3(-0.35, 0.75, 0.55))), 0.0);
    float shade = (uUnlit == 1) ? 0.84 + 0.16 * head : 0.22 + 0.55 * head + 0.30 * key;
    fragColor = vec4(base * shade, 1.0);
}
"""


# ====================================================================== dữ liệu phía CPU


@dataclass
class PartData:
    positions: np.ndarray  # float32 N×3
    normals: np.ndarray  # float32 N×3
    indices: np.ndarray  # uint32 (3 × số mặt)
    uvs: np.ndarray | None = None  # float32 N×2 (gốc trên-trái như glTF)
    colors: np.ndarray | None = None  # uint8 N×4
    texture: np.ndarray | None = None  # uint8 H×W×3
    color: tuple[float, float, float] = (0.8, 0.8, 0.8)
    edges: np.ndarray | None = None  # uint32 (2 × số cạnh)


@dataclass
class ViewData:
    parts: list[PartData]
    lo: np.ndarray
    hi: np.ndarray
    num_faces: int
    num_vertices: int
    textured: bool
    units: str = ""
    notes: list[str] = field(default_factory=list)


def _unique_edges(indices: np.ndarray, n: int) -> np.ndarray:
    f = indices.reshape(-1, 3).astype(np.int64)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e.sort(axis=1)
    key = np.unique(e[:, 0] * (n + 1) + e[:, 1])
    return np.stack([key // (n + 1), key % (n + 1)], axis=1).astype(np.uint32).reshape(-1)


def prepare_view_data(mesh: Mesh, max_texture: int = 8192, units: str = "") -> ViewData:
    """Chuẩn bị bộ đệm đỉnh/chỉ số/texture (chạy ở luồng nền)."""
    notes: list[str] = []
    parts: list[PartData] = []
    if mesh.num_faces == 0:  # đám mây điểm
        n = mesh.num_vertices
        cols = (mesh.vertex_colors if mesh.vertex_colors is not None else np.full((n, 3), 180, np.uint8))
        parts.append(PartData(
            positions=mesh.vertices.astype(np.float32),
            normals=np.zeros((n, 3), np.float32),
            indices=np.zeros(0, np.uint32),
            colors=np.c_[cols[:, :3], np.full(n, 255, np.uint8)].astype(np.uint8),
        ))
    else:
        for raw in meshio.split_by_material(mesh):
            mat = mesh.materials[raw["material"]] if mesh.materials else meshio.Material("default")
            tex = None
            if "uvs" in raw and mat.texture and Path(mat.texture).is_file():
                img = Image.open(mat.texture)
                img.draft("RGB", (max_texture, max_texture))
                img = img.convert("RGB")
                if max(img.size) > max_texture:
                    notes.append(f"Texture {img.size[0]}×{img.size[1]} thu nhỏ còn {max_texture} để hiển thị.")
                    img.thumbnail((max_texture, max_texture), Image.Resampling.LANCZOS)
                tex = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
            colors = None
            if "colors" in raw:
                c = raw["colors"]
                colors = np.c_[c[:, :3], np.full(len(c), 255, np.uint8)].astype(np.uint8)
            parts.append(PartData(
                positions=raw["positions"],
                normals=raw["normals"],
                indices=raw["indices"],
                uvs=raw.get("uvs"),
                colors=colors,
                texture=tex,
                color=tuple(float(x) for x in mat.color[:3]),  # type: ignore[arg-type]
                edges=_unique_edges(raw["indices"], len(raw["positions"])) if mesh.num_faces <= 4_000_000 else None,
            ))
    lo, hi = (mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)) if mesh.num_vertices else (np.zeros(3), np.ones(3))
    return ViewData(parts, lo, hi, mesh.num_faces, mesh.num_vertices,
                    any(p.texture is not None for p in parts), units, notes)


class MeshLoader(QObject):
    """Đọc + chuẩn bị mô hình ở luồng nền."""

    loaded = Signal(object, str, str)  # ViewData | None, thông báo lỗi, khóa của lần tải

    def load(self, path: Path, units: str = "", max_texture: int = 8192, key: str = "") -> None:
        def work():
            try:
                mesh = meshio.read_mesh(path)
                self.loaded.emit(prepare_view_data(mesh, max_texture, units), "", key)
            except Exception as exc:  # noqa: BLE001
                self.loaded.emit(None, f"Không đọc được {Path(path).name}: {exc}", key)

        threading.Thread(target=work, daemon=True).start()


# ====================================================================== toán học


def _perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    return np.array([
        [f / aspect, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
        [0, 0, -1, 0],
    ])


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    if np.linalg.norm(s) < 1e-9:
        s = np.cross(f, np.array([0.0, 0.0, 1.0]))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def _qmat(M: np.ndarray) -> QMatrix4x4:
    return QMatrix4x4(*[float(x) for x in M.reshape(-1)])  # QMatrix4x4 nhận theo hàng


def nice_grid_step(extent: float) -> float:
    if extent <= 0:
        return 1.0
    raw = extent / 6
    p = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if raw <= m * p:
            return m * p
    return 10 * p


# ====================================================================== widget


class _GpuPart:
    def __init__(self) -> None:
        self.vao: QOpenGLVertexArrayObject | None = None
        self.edge_vao: QOpenGLVertexArrayObject | None = None
        self.buffers: list[QOpenGLBuffer] = []
        self.texture: QOpenGLTexture | None = None
        self.count = 0
        self.edge_count = 0
        self.num_vertices = 0
        self.has_colors = False
        self.color = (0.8, 0.8, 0.8)


class ModelViewer(QOpenGLWidget):
    gl_failed = Signal(str)
    info_changed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(320, 240)
        self.mode = "texture"
        self.show_grid = True
        self.background = (0.93, 0.94, 0.95)
        self.data: ViewData | None = None
        self._pending: ViewData | None = None
        self._gpu: list[_GpuPart] = []
        self._grid: tuple | None = None
        self._prog: QOpenGLShaderProgram | None = None
        self._draw_elements = None
        self._ok = False
        self.failure = ""
        self.gl_info = ""
        self._max_tex = 8192
        self._yaw, self._pitch, self._dist = 35.0, 20.0, 3.0
        self._target = np.zeros(3)
        self._radius = 1.0
        self._last: QPoint | None = None

    # ------------------------------------------------------------------ public API
    def set_view_data(self, data: ViewData | None) -> None:
        self.data = data
        self._pending = data
        if data is not None:
            self._fit(data)
        if self._ok:
            self.makeCurrent()
            self._upload_pending()
            self.doneCurrent()
        self.update()
        self.info_changed.emit(self.info_text())

    def clear(self) -> None:
        self.set_view_data(None)

    def set_mode(self, mode: str) -> None:
        if mode in MODES:
            self.mode = mode
            self.update()

    def set_grid(self, on: bool) -> None:
        self.show_grid = on
        self.update()

    def reset_view(self) -> None:
        if self.data is not None:
            self._fit(self.data)
        self.update()

    def screenshot(self, path: Path) -> bool:
        img = self.grabFramebuffer()
        return img.save(str(path))

    @property
    def max_texture_size(self) -> int:
        return self._max_tex

    def info_text(self) -> str:
        d = self.data
        if d is None:
            return ""
        size = d.hi - d.lo
        if d.units == "m":
            dims = f"{size[0] * 100:.1f} × {size[1] * 100:.1f} × {size[2] * 100:.1f} cm (R × C × S)"
        else:
            dims = f"{size[0]:.3f} × {size[1]:.3f} × {size[2]:.3f} (tỉ lệ tương đối)"
        txt = f"{d.num_faces:,} mặt · {d.num_vertices:,} đỉnh · {dims}".replace(",", ".")
        if self.show_grid:
            step = nice_grid_step(float(max(size[0], size[2]) * 1.6))
            txt += f" · ô lưới {step * 100:g} cm" if d.units == "m" else f" · ô lưới {step:g}"
        return txt

    # ------------------------------------------------------------------ GL
    def initializeGL(self) -> None:
        try:
            ctx = QOpenGLContext.currentContext()
            fmt = ctx.format()
            ver = (fmt.majorVersion(), fmt.minorVersion())
            f = ctx.functions()
            renderer = f.glGetString(0x1F01) or "?"
            version = f.glGetString(0x1F02) or "?"
            self.gl_info = f"{renderer} — OpenGL {version}"
            if ver < (3, 0):
                raise RuntimeError(f"OpenGL {ver[0]}.{ver[1]} quá cũ (cần ≥ 3.0). Trình điều khiển: {self.gl_info}")
            core = fmt.profile() == QSurfaceFormat.OpenGLContextProfile.CoreProfile or ver >= (3, 3)
            header = "#version 330 core\n" if core and ver >= (3, 3) else "#version 130\n"
            prog = QOpenGLShaderProgram(self)
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, header + _VS):
                raise RuntimeError("Lỗi biên dịch shader: " + prog.log())
            if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, header + _FS):
                raise RuntimeError("Lỗi biên dịch shader: " + prog.log())
            for loc, name in enumerate(("aPos", "aNormal", "aUV", "aColor")):
                prog.bindAttributeLocation(name, loc)
            if not prog.link():
                raise RuntimeError("Lỗi liên kết shader: " + prog.log())
            self._prog = prog
            addr = ctx.getProcAddress(b"glDrawElements")
            if not addr:
                raise RuntimeError("Không lấy được hàm glDrawElements.")
            proto = ctypes.WINFUNCTYPE if hasattr(ctypes, "WINFUNCTYPE") else ctypes.CFUNCTYPE
            self._draw_elements = proto(None, ctypes.c_uint, ctypes.c_int, ctypes.c_uint, ctypes.c_void_p)(int(addr))
            try:
                self._max_tex = int(f.glGetIntegerv(GL_MAX_TEXTURE_SIZE)) or 4096
            except Exception:  # noqa: BLE001
                self._max_tex = 4096
            f.glEnable(GL_DEPTH_TEST)
            f.glDepthFunc(GL_LEQUAL)
            self._ok = True
            # Ngữ cảnh mới (lần đầu hoặc tạo lại khi đổi cửa sổ cha): tải lại toàn bộ dữ liệu lên GPU.
            self._gpu = []
            self._grid = None
            self._pending = self.data
            self._upload_pending()
        except Exception as exc:  # noqa: BLE001
            self._ok = False
            self.failure = str(exc)
            self.gl_failed.emit(self.failure)

    def resizeGL(self, w: int, h: int) -> None:  # noqa: D401
        pass

    def paintGL(self) -> None:
        f = QOpenGLContext.currentContext().functions()
        r, g, b = self.background
        f.glClearColor(r, g, b, 1.0)
        f.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        if not self._ok or self._prog is None:
            return
        dpr = self.devicePixelRatioF()
        w, h = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
        f.glViewport(0, 0, w, h)
        f.glEnable(GL_DEPTH_TEST)
        f.glEnable(GL_PROGRAM_POINT_SIZE)
        f.glDisable(GL_CULL_FACE)
        view, proj = self._matrices(w / h)
        prog = self._prog
        prog.bind()
        prog.setUniformValue("uMV", _qmat(view))
        prog.setUniformValue("uMVP", _qmat(proj @ view))
        prog.setUniformValue1i("uTex", 0)
        prog.setUniformValue1f("uPointSize", 2.0 * dpr)
        prog.setUniformValue1f("uDepthBias", 0.0)
        textured_scene = self.data is not None and self.data.textured
        for part in self._gpu:
            if part.vao is None:
                continue
            part.vao.bind()
            if self.mode == "points" or part.count == 0:
                prog.setUniformValue1i("uMode", 2 if part.has_colors else 1)
                prog.setUniformValue1i("uUnlit", 1 if part.has_colors else 0)
                f.glDrawArrays(GL_POINTS, 0, part.num_vertices)
            else:
                if self.mode == "texture" and part.texture is not None:
                    part.texture.bind(0)
                    prog.setUniformValue1i("uMode", 0)
                    prog.setUniformValue1i("uHasTex", 1)
                    prog.setUniformValue1i("uUnlit", 1)
                elif self.mode == "texture" and part.has_colors:
                    prog.setUniformValue1i("uMode", 2)
                    prog.setUniformValue1i("uHasTex", 0)
                    prog.setUniformValue1i("uUnlit", 0)
                else:
                    prog.setUniformValue1i("uMode", 1)
                    prog.setUniformValue1i("uHasTex", 0)
                    prog.setUniformValue1i("uUnlit", 0)
                self._draw_elements(GL_TRIANGLES, part.count, GL_UNSIGNED_INT, None)
                if part.texture is not None:
                    part.texture.release()
            part.vao.release()
            if self.mode == "wire" and part.edge_vao is not None:
                part.edge_vao.bind()
                prog.setUniformValue1i("uMode", 3)
                prog.setUniformValue("uColor", 0.12, 0.20, 0.35, 1.0)
                prog.setUniformValue1f("uDepthBias", 0.0004)
                self._draw_elements(GL_LINES, part.edge_count, GL_UNSIGNED_INT, None)
                prog.setUniformValue1f("uDepthBias", 0.0)
                part.edge_vao.release()
        if self.show_grid and self._grid is not None:
            vao, count, _ = self._grid
            f.glEnable(GL_BLEND)
            f.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            vao.bind()
            prog.setUniformValue1i("uMode", 3)
            prog.setUniformValue("uColor", 0.30, 0.33, 0.40, 0.55 if textured_scene else 0.7)
            f.glDrawArrays(GL_LINES, 0, count)
            vao.release()
            f.glDisable(GL_BLEND)
        prog.release()

    # ------------------------------------------------------------------ upload
    def _free_gpu(self) -> None:
        for part in self._gpu:
            for buf in part.buffers:
                buf.destroy()
            if part.vao is not None:
                part.vao.destroy()
            if part.edge_vao is not None:
                part.edge_vao.destroy()
            if part.texture is not None:
                part.texture.destroy()
        self._gpu = []
        if self._grid is not None:
            vao, _, buf = self._grid
            buf.destroy()
            vao.destroy()
            self._grid = None

    def _buffer(self, data: np.ndarray, kind=QOpenGLBuffer.Type.VertexBuffer) -> QOpenGLBuffer:
        buf = QOpenGLBuffer(kind)
        buf.create()
        buf.bind()
        arr = np.ascontiguousarray(data)
        buf.allocate(arr.tobytes(), arr.nbytes)
        return buf

    def _upload_pending(self) -> None:
        if self._pending is None and self.data is not None:
            return
        data = self._pending
        self._pending = None
        self._free_gpu()
        if data is None or self._prog is None:
            return
        prog = self._prog
        prog.bind()
        for p in data.parts:
            gp = _GpuPart()
            gp.num_vertices = len(p.positions)
            gp.count = int(len(p.indices))
            gp.color = p.color
            vao = QOpenGLVertexArrayObject(self)
            vao.create()
            vao.bind()
            pos_buf = self._buffer(p.positions.astype(np.float32))
            prog.enableAttributeArray(0)
            prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, 0)
            nrm_buf = self._buffer(p.normals.astype(np.float32))
            prog.enableAttributeArray(1)
            prog.setAttributeBuffer(1, GL_FLOAT, 0, 3, 0)
            gp.buffers += [pos_buf, nrm_buf]
            # Luôn cấp đủ bộ đệm (giá trị thuộc tính hằng là trạng thái toàn cục, không lưu trong VAO).
            n = len(p.positions)
            uvs = p.uvs if p.uvs is not None else np.zeros((n, 2), np.float32)
            gp.buffers.append(self._buffer(uvs.astype(np.float32)))
            prog.enableAttributeArray(2)
            prog.setAttributeBuffer(2, GL_FLOAT, 0, 2, 0)
            if p.colors is not None:
                colors = p.colors.astype(np.uint8)
                gp.has_colors = True
            else:
                rgb = np.clip(np.array(p.color[:3]) * 255, 0, 255).astype(np.uint8)
                colors = np.tile(np.r_[rgb, 255].astype(np.uint8), (n, 1))
            gp.buffers.append(self._buffer(colors))
            prog.enableAttributeArray(3)
            prog.setAttributeBuffer(3, GL_UNSIGNED_BYTE, 0, 4, 0)
            if gp.count:
                gp.buffers.append(self._buffer(p.indices.astype(np.uint32), QOpenGLBuffer.Type.IndexBuffer))
            vao.release()
            gp.vao = vao
            if p.edges is not None and len(p.edges):
                evao = QOpenGLVertexArrayObject(self)
                evao.create()
                evao.bind()
                pos_buf.bind()
                prog.enableAttributeArray(0)
                prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, 0)
                nrm_buf.bind()
                prog.enableAttributeArray(1)
                prog.setAttributeBuffer(1, GL_FLOAT, 0, 3, 0)
                gp.buffers.append(self._buffer(p.edges.astype(np.uint32), QOpenGLBuffer.Type.IndexBuffer))
                evao.release()
                gp.edge_vao = evao
                gp.edge_count = int(len(p.edges))
            if p.texture is not None:
                tex = p.texture
                if max(tex.shape[:2]) > self._max_tex:
                    img = Image.fromarray(tex)
                    img.thumbnail((self._max_tex, self._max_tex), Image.Resampling.LANCZOS)
                    tex = np.ascontiguousarray(np.asarray(img))
                h, w = tex.shape[:2]
                qimg = QImage(tex.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()
                t = QOpenGLTexture(qimg, QOpenGLTexture.MipMapGeneration.GenerateMipMaps)
                t.setMinificationFilter(QOpenGLTexture.Filter.LinearMipMapLinear)
                t.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
                t.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
                gp.texture = t
            self._gpu.append(gp)
        self._build_grid(data)
        prog.release()

    def _build_grid(self, data: ViewData) -> None:
        size = data.hi - data.lo
        extent = float(max(size[0], size[2]) * 1.6) or 1.0
        step = nice_grid_step(extent)
        n = int(math.ceil(extent / step / 2)) + 1
        cx = round(float((data.lo[0] + data.hi[0]) / 2) / step) * step
        cz = round(float((data.lo[2] + data.hi[2]) / 2) / step) * step
        y = float(data.lo[1]) if data.units != "m" else 0.0
        lines = []
        for i in range(-n, n + 1):
            lines += [[cx + i * step, y, cz - n * step], [cx + i * step, y, cz + n * step]]
            lines += [[cx - n * step, y, cz + i * step], [cx + n * step, y, cz + i * step]]
        arr = np.array(lines, np.float32)
        prog = self._prog
        vao = QOpenGLVertexArrayObject(self)
        vao.create()
        vao.bind()
        buf = self._buffer(arr)
        prog.enableAttributeArray(0)
        prog.setAttributeBuffer(0, GL_FLOAT, 0, 3, 0)
        for loc in (1, 2, 3):  # chế độ màu phẳng không dùng các thuộc tính này
            prog.disableAttributeArray(loc)
        vao.release()
        self._grid = (vao, len(arr), buf)

    # ------------------------------------------------------------------ camera
    def _fit(self, data: ViewData) -> None:
        self._target = (data.lo + data.hi) / 2.0
        self._radius = max(float(np.linalg.norm(data.hi - data.lo)) / 2.0, 1e-6)
        self._dist = self._radius / math.sin(math.radians(35) / 2) * 1.05
        self._yaw, self._pitch = 35.0, 18.0

    def _eye(self) -> np.ndarray:
        yaw, pitch = math.radians(self._yaw), math.radians(self._pitch)
        d = np.array([math.cos(pitch) * math.sin(yaw), math.sin(pitch), math.cos(pitch) * math.cos(yaw)])
        return self._target + d * self._dist

    def _matrices(self, aspect: float) -> tuple[np.ndarray, np.ndarray]:
        eye = self._eye()
        view = _look_at(eye, self._target, np.array([0.0, 1.0, 0.0]))
        near = max(self._dist - self._radius * 3, self._dist * 0.01, 1e-5)
        far = self._dist + self._radius * 4
        return view, _perspective(35.0, aspect, near, far)

    def mousePressEvent(self, e) -> None:
        self._last = e.position().toPoint()

    def mouseReleaseEvent(self, e) -> None:
        self._last = None

    def mouseMoveEvent(self, e) -> None:
        if self._last is None:
            return
        pos = e.position().toPoint()
        dx, dy = pos.x() - self._last.x(), pos.y() - self._last.y()
        self._last = pos
        if e.buttons() & Qt.MouseButton.LeftButton and not (e.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            self._yaw -= dx * 0.4
            self._pitch = max(-89.0, min(89.0, self._pitch + dy * 0.4))
        else:  # chuột phải/giữa hoặc Shift+trái: kéo
            view, _ = self._matrices(1.0)
            right, up = view[0, :3], view[1, :3]
            scale = 2 * self._dist * math.tan(math.radians(35) / 2) / max(1, self.height())
            self._target = self._target - right * dx * scale + up * dy * scale
        self.update()

    def wheelEvent(self, e) -> None:
        steps = e.angleDelta().y() / 120.0
        self._dist = max(self._radius * 0.05, min(self._radius * 50, self._dist * (0.88 ** steps)))
        self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        self.reset_view()

    def keyPressEvent(self, e) -> None:
        key = e.key()
        mapping = {Qt.Key.Key_1: "texture", Qt.Key.Key_2: "shaded", Qt.Key.Key_3: "wire", Qt.Key.Key_4: "points"}
        if key in mapping:
            self.set_mode(mapping[key])
        elif key in (Qt.Key.Key_R, Qt.Key.Key_F):
            self.reset_view()
        elif key == Qt.Key.Key_G:
            self.set_grid(not self.show_grid)
        else:
            super().keyPressEvent(e)

    def closeEvent(self, e) -> None:
        if self._ok:
            self.makeCurrent()
            self._free_gpu()
            self.doneCurrent()
        super().closeEvent(e)
