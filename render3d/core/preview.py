"""Ảnh xem trước của mô hình, vẽ bằng phần mềm (numpy) — không cần OpenGL, chạy được cả qua RDP/CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .meshio import Mesh


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    if np.linalg.norm(r) < 1e-9:
        r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, f])  # hàng: phải, lên, phía trước


def _load_textures(mesh: Mesh, max_size: int = 2048) -> list[np.ndarray | None]:
    texs: list[np.ndarray | None] = []
    for m in mesh.materials:
        if m.texture and Path(m.texture).is_file():
            img = Image.open(m.texture)
            img.draft("RGB", (max_size, max_size))
            img = img.convert("RGB")
            if max(img.size) > max_size:
                img.thumbnail((max_size, max_size))
            texs.append(np.asarray(img))
        else:
            texs.append(None)
    return texs


def render_preview(
    mesh: Mesh,
    size: int = 768,
    azimuth_deg: float = 35.0,
    elevation_deg: float = 20.0,
    background: tuple[int, int, int] = (238, 240, 243),
    samples_per_pixel: float = 3.0,
    seed: int = 0,
) -> Image.Image:
    """Vẽ mô hình (trục Y hướng lên) bằng cách rải điểm mẫu trên bề mặt + bộ đệm độ sâu."""
    W = H = int(size)
    img = np.empty((H, W, 3), np.uint8)
    img[:] = background
    if mesh.num_faces == 0 and mesh.num_vertices == 0:
        return Image.fromarray(img)
    V = mesh.vertices
    lo, hi = V.min(axis=0), V.max(axis=0)
    center = (lo + hi) / 2
    radius = max(float(np.linalg.norm(hi - lo)) / 2, 1e-9)
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    direction = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    fov = np.radians(30)
    dist = radius / np.sin(fov / 2) * 1.05
    eye = center + direction * dist
    Rv = _look_at(eye, center, np.array([0.0, 1.0, 0.0]))
    focal = (W / 2) / np.tan(fov / 2)
    rng = np.random.default_rng(seed)

    if mesh.num_faces:
        f = mesh.faces
        a, b, c = V[f[:, 0]], V[f[:, 1]], V[f[:, 2]]
        cross = np.cross(b - a, c - a)
        area = np.linalg.norm(cross, axis=1)
        normals = cross / np.maximum(area[:, None], 1e-20)
        total = area.sum()
        if total <= 0:
            return Image.fromarray(img)
        # Số mẫu ≈ samples_per_pixel × diện tích chiếu ước lượng.
        n_samples = int(min(6_000_000, max(200_000, samples_per_pixel * W * H * 1.2)))
        face_idx = rng.choice(len(f), size=n_samples, p=area / total)
        r1 = np.sqrt(rng.random(n_samples))
        r2 = rng.random(n_samples)
        w0, w1, w2 = 1 - r1, r1 * (1 - r2), r1 * r2
        P = a[face_idx] * w0[:, None] + b[face_idx] * w1[:, None] + c[face_idx] * w2[:, None]
        N = normals[face_idx]
        colors = np.full((n_samples, 3), 190.0)
        if mesh.has_texture:
            texs = _load_textures(mesh)
            fm = mesh.face_material if mesh.face_material is not None else np.zeros(len(f), np.int32)
            uvi = mesh.face_uvs[face_idx]
            uv = (mesh.uvs[uvi[:, 0]] * w0[:, None] + mesh.uvs[uvi[:, 1]] * w1[:, None]
                  + mesh.uvs[uvi[:, 2]] * w2[:, None])
            mats = fm[face_idx]
            for mi, tex in enumerate(texs):
                if tex is None:
                    continue
                sel = mats == mi
                th, tw = tex.shape[:2]
                px = np.clip((uv[sel, 0] * (tw - 1)).astype(np.int64), 0, tw - 1)
                py = np.clip(((1 - uv[sel, 1]) * (th - 1)).astype(np.int64), 0, th - 1)
                colors[sel] = tex[py, px]
        elif mesh.vertex_colors is not None:
            vc = mesh.vertex_colors.astype(np.float64)
            fi = f[face_idx]
            colors = vc[fi[:, 0]] * w0[:, None] + vc[fi[:, 1]] * w1[:, None] + vc[fi[:, 2]] * w2[:, None]
        # Chiếu sáng: đèn theo hướng nhìn + đèn trên cao.
        view_dir = (eye - P)
        view_dir /= np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-12)
        ndotv = np.abs((N * view_dir).sum(axis=1))
        ndotl = np.abs(N @ np.array([0.3, 0.9, 0.3]) / np.linalg.norm([0.3, 0.9, 0.3]))
        if mesh.has_texture:
            shade = 0.80 + 0.20 * ndotv  # texture đã chứa ánh sáng thật
        else:
            shade = 0.30 + 0.50 * ndotv + 0.25 * ndotl
        colors = np.clip(colors * shade[:, None], 0, 255)
    else:  # đám mây điểm
        P = V
        colors = (mesh.vertex_colors.astype(np.float64) if mesh.vertex_colors is not None
                  else np.full((len(V), 3), 120.0))

    cam = (P - eye) @ Rv.T
    z = cam[:, 2]
    ok = z > 1e-9
    u = (focal * cam[ok, 0] / z[ok] + W / 2).astype(np.int64)
    v = (-focal * cam[ok, 1] / z[ok] + H / 2).astype(np.int64)
    zz = z[ok]
    col = colors[ok]
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, zz, col = u[inside], v[inside], zz[inside], col[inside]
    lin = v * W + u
    order = np.lexsort((zz, lin))
    lin_sorted = lin[order]
    first = np.ones(len(order), bool)
    first[1:] = lin_sorted[1:] != lin_sorted[:-1]
    sel = order[first]
    flat = img.reshape(-1, 3)
    flat[lin[sel]] = col[sel].astype(np.uint8)
    covered = np.zeros(H * W, bool)
    covered[lin[sel]] = True
    cov = covered.reshape(H, W)
    # Loại điểm của mặt khuất lọt qua khe giữa các điểm mẫu: sâu hơn hẳn điểm gần nhất xung quanh.
    depth = np.full(H * W, np.inf)
    depth[lin[sel]] = zz[sel]
    D = depth.reshape(H, W)
    local_min = D.copy()
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy or dx:
                np.minimum(local_min, np.roll(np.roll(D, dy, 0), dx, 1), out=local_min)
    hidden = cov & (D > local_min + 0.04 * radius)
    img[hidden] = background
    cov = cov & ~hidden
    # Lấp lỗ nhỏ giữa các điểm mẫu: điểm ảnh trống có ≥ 3 lân cận đã vẽ lấy màu trung bình của chúng
    # (không làm phình đường viền của vật thể).
    arr = img.astype(np.float32)
    for _ in range(2):
        acc = np.zeros_like(arr)
        cnt = np.zeros((H, W), np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sc = np.roll(np.roll(cov, dy, 0), dx, 1)
                acc += np.roll(np.roll(arr, dy, 0), dx, 1) * sc[..., None]
                cnt += sc
        fill = (~cov) & (cnt >= 3)
        arr[fill] = acc[fill] / cnt[fill, None]
        cov = cov | fill
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def save_preview(mesh: Mesh, path: Path, size: int = 768, views: int = 1) -> Path:
    if views <= 1:
        render_preview(mesh, size=size).save(path)
        return path
    tiles = [render_preview(mesh, size=size, azimuth_deg=35 + 360 * i / views) for i in range(views)]
    sheet = Image.new("RGB", (size * views, size), (238, 240, 243))
    for i, t in enumerate(tiles):
        sheet.paste(t, (i * size, 0))
    sheet.save(path)
    return path
