"""Vẽ biểu tượng ứng dụng (bình gốm 3D trên lưới) → render3d/resources/render3d.ico + .png."""

from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "render3d" / "resources"


def draw(size: int = 512) -> Image.Image:
    s = size / 512
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([16 * s, 16 * s, 496 * s, 496 * s], radius=96 * s, fill=(28, 61, 122, 255))
    # lưới nền phối cảnh
    for i in range(-3, 4):
        x0 = 256 * s + i * 70 * s
        d.line([(256 * s + i * 26 * s, 330 * s), (x0, 470 * s)], fill=(78, 120, 190, 255), width=max(1, int(5 * s)))
    for k, y in enumerate((350, 385, 425, 470)):
        half = (150 + k * 45) * s
        d.line([(256 * s - half, y * s), (256 * s + half, y * s)], fill=(78, 120, 190, 255), width=max(1, int(5 * s)))
    # bình gốm: thân bầu + cổ
    body = [(256 * s + dx * s, dy * s) for dx, dy in [
        (-40, 96), (40, 96), (34, 130), (60, 165), (118, 230), (128, 290), (104, 350), (60, 392),
        (-60, 392), (-104, 350), (-128, 290), (-118, 230), (-60, 165), (-34, 130)]]
    d.polygon(body, fill=(242, 184, 92, 255))
    # bóng đổ bên phải
    shade = [(256 * s + dx * s, dy * s) for dx, dy in [
        (40, 96), (34, 130), (60, 165), (118, 230), (128, 290), (104, 350), (60, 392), (30, 392), (70, 340),
        (86, 290), (78, 230), (36, 165), (18, 130), (22, 96)]]
    d.polygon(shade, fill=(214, 140, 58, 255))
    d.ellipse([216 * s, 86 * s, 296 * s, 106 * s], fill=(120, 70, 30, 255))
    # hoa văn
    d.arc([150 * s, 235 * s, 362 * s, 305 * s], 10, 170, fill=(28, 61, 122, 255), width=max(1, int(9 * s)))
    d.arc([160 * s, 275 * s, 352 * s, 340 * s], 10, 170, fill=(28, 61, 122, 255), width=max(1, int(6 * s)))
    # cắt theo khung bo góc
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([16 * s, 16 * s, 496 * s, 496 * s], radius=96 * s, fill=255)
    out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    big = draw(512)
    big.save(OUT / "render3d.png")
    big.save(OUT / "render3d.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("created", OUT / "render3d.ico")


if __name__ == "__main__":
    main()
