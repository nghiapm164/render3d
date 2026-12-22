"""Báo cáo kết quả (HTML tiếng Việt + JSON) cho mỗi hiện vật."""

from __future__ import annotations

import html
import json
import time
from pathlib import Path

from .presets import PRESET_LABELS
from .project import STATUS_LABELS, Project


def fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds or 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h} giờ {m:02d} phút"
    if m:
        return f"{m} phút {s:02d} giây"
    return f"{s} giây"


def fmt_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def write_report(project: Project, step_titles: dict[str, str]) -> tuple[Path, Path]:
    out = project.output_dir
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "name": project.name,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "status": project.status,
        "options": project.options.to_dict(),
        "stats": project.stats,
        "warnings": project.warnings,
        "steps": {k: {"status": v.status, "seconds": round(v.seconds, 1), "message": v.message}
                  for k, v in project.steps.items()},
        "outputs": project.outputs,
        "photos": len(project.images),
    }
    json_path = out / "report.json"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    e = html.escape
    rows = summary_rows(project)
    step_rows = "".join(
        f"<tr><td>{e(step_titles.get(k, k))}</td><td>{e(_status_vi(v.status))}</td>"
        f"<td>{fmt_duration(v.seconds) if v.seconds else ''}</td><td>{e(v.message)}</td></tr>"
        for k, v in project.steps.items()
    )
    files = []
    for fmt, rels in project.outputs.items():
        for rel in rels:
            p = project.root / rel
            if p.is_file() and p.parent == out:
                files.append(f"<li><a href=\"{e(p.name)}\">{e(p.name)}</a> — {fmt_bytes(p.stat().st_size)}</li>")
    warn = "".join(f"<li>{e(w)}</li>" for w in project.warnings) or "<li>Không có</li>"
    preview = "<img src=\"preview.png\" alt=\"Ảnh xem trước\">" if (out / "preview.png").is_file() else ""
    page = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="utf-8"><title>Báo cáo – {e(project.name)}</title>
<style>
body{{font-family:'Segoe UI',Arial,sans-serif;margin:32px;color:#1f2933;background:#fafbfc}}
h1{{font-size:24px;margin:0 0 4px}} .sub{{color:#61707e;margin-bottom:24px}}
.grid{{display:flex;gap:28px;flex-wrap:wrap}} img{{max-width:520px;border:1px solid #d8dee4;border-radius:8px;background:#fff}}
table{{border-collapse:collapse;background:#fff;min-width:420px}} td,th{{border:1px solid #d8dee4;padding:6px 10px;text-align:left;vertical-align:top}}
th{{background:#eef2f6}} h2{{font-size:18px;margin-top:28px}}
</style></head><body>
<h1>{e(project.name)}</h1>
<div class="sub">Trạng thái: {e(STATUS_LABELS.get(project.status, project.status))} · Tạo lúc {e(data['generated_at'])} · Render3D</div>
<div class="grid"><div>{preview}</div><table>{''.join(f'<tr><th>{e(a)}</th><td>{e(str(b))}</td></tr>' for a, b in rows)}</table></div>
<h2>File kết quả</h2><ul>{''.join(files) or '<li>Chưa có</li>'}</ul>
<h2>Cảnh báo</h2><ul>{warn}</ul>
<h2>Các bước xử lý</h2>
<table><tr><th>Bước</th><th>Trạng thái</th><th>Thời gian</th><th>Ghi chú</th></tr>{step_rows}</table>
</body></html>"""
    html_path = out / "report.html"
    html_path.write_text(page, encoding="utf-8")
    return html_path, json_path


def fmt_int(value) -> str:
    """1234567 → '1.234.567' (dấu chấm phân cách hàng nghìn kiểu Việt Nam)."""
    try:
        return f"{int(value):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "–"


def summary_rows(project: Project) -> list[tuple[str, str]]:
    """Các dòng thống kê chính (dùng cho báo cáo và giao diện)."""
    st = project.stats
    sparse = st.get("sparse", {})
    model = st.get("model", {})
    size = model.get("size") or [0, 0, 0]
    units = model.get("units", "")
    n_photos = len(project.images) or len(project.sources)
    if not model:
        size_text = "–"
    elif units == "m":
        size_text = f"{size[0] * 100:.1f} × {size[1] * 100:.1f} × {size[2] * 100:.1f} cm (rộng × cao × sâu)"
    else:
        size_text = "Tỉ lệ tương đối (chưa nhập kích thước thật; cạnh dài nhất = 1)"
    err = sparse.get("mean_reprojection_error_px")
    total = st.get("total_seconds")
    return [
        ("Số ảnh đầu vào", fmt_int(n_photos)),
        ("Ảnh định vị được", f"{fmt_int(sparse['registered_images'])} / {n_photos}" if sparse else "–"),
        ("Sai số chiếu lại trung bình", f"{err:.2f} px" if isinstance(err, (int, float)) else "–"),
        ("Điểm 3D thưa", fmt_int(sparse.get("points3d")) if sparse else "–"),
        ("Điểm 3D dày", fmt_int(st.get("dense_points")) if st.get("dense_points") else "–"),
        ("Số mặt lưới", fmt_int(model.get("faces")) if model else "–"),
        ("Số tấm texture", fmt_int(model.get("textures")) if model else "–"),
        ("Kích thước", size_text),
        ("Chế độ", PRESET_LABELS.get(project.options.preset, project.options.preset)),
        ("Thiết bị", st.get("compute", "–")),
        ("Tổng thời gian", fmt_duration(total) if total else "–"),
    ]


def _status_vi(status: str) -> str:
    return {
        "pending": "Chưa chạy",
        "running": "Đang chạy",
        "done": "Xong",
        "skipped": "Bỏ qua",
        "failed": "Lỗi",
        "cancelled": "Đã dừng",
    }.get(status, status)
