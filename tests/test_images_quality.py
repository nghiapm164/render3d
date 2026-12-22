from pathlib import Path

from PIL import Image

from render3d.core import quality
from render3d.core.images import list_images, natural_key, prepare_images
from tests.conftest import make_photo


def test_list_images_natural_order(tmp_path):
    for name in ["IMG_10.jpg", "IMG_2.JPG", "IMG_1.png", "notes.txt", "x.heic"]:
        (tmp_path / name).write_bytes(b"x")
    names = [p.name for p in list_images(tmp_path)]
    assert names == ["IMG_1.png", "IMG_2.JPG", "IMG_10.jpg", "x.heic"]
    assert natural_key("a2") < natural_key("a10")


def test_prepare_resizes_rotates_and_keeps_exif(tmp_path):
    src = make_photo(tmp_path / "src" / "a.jpg", size=(1200, 800), orientation=6, focal=50.0)
    prepared, errors = prepare_images([src], tmp_path / "out", max_size=600)
    assert not errors
    im = prepared[0]
    assert im.name == "img_0001.jpg"
    assert (im.width, im.height) == (400, 600)  # xoay 90° theo EXIF rồi thu nhỏ
    assert (im.orig_width, im.orig_height) == (1200, 800)
    assert im.make == "TestCam" and abs(im.focal_mm - 50.0) < 1e-6
    out = Image.open(tmp_path / "out" / im.name)
    exif = out.getexif()
    assert exif.get(0x0112, 1) == 1  # không còn cờ xoay
    assert exif.get(0x010F) == "TestCam"
    assert abs(float(exif.get_ifd(0x8769)[0x920A]) - 50.0) < 1e-6


def test_prepare_groups_by_camera(tmp_path):
    a = make_photo(tmp_path / "a.jpg", model="X1")
    b = make_photo(tmp_path / "b.jpg", model="X2")
    c = make_photo(tmp_path / "c.jpg", model="X1")
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    prepared, errors = prepare_images([a, b, c, bad], tmp_path / "out", max_size=0)
    assert len(errors) == 1 and "bad.jpg" in errors[0]
    names = [p.name for p in prepared]
    assert names == ["g01/img_0001.jpg", "g02/img_0002.jpg", "g01/img_0003.jpg"]
    for n in names:
        assert (tmp_path / "out" / n).is_file()


def test_png_with_alpha_flattened(tmp_path):
    img = Image.new("RGBA", (64, 48), (255, 0, 0, 0))
    img.save(tmp_path / "t.png")
    prepared, _ = prepare_images([tmp_path / "t.png"], tmp_path / "out", 0)
    out = Image.open(tmp_path / "out" / prepared[0].name)
    assert out.mode == "RGB"
    assert out.getpixel((10, 10))[0] < 200  # nền xám, không phải đỏ trong suốt


def test_quality_flags_blur_and_duplicates(tmp_path):
    paths = [make_photo(tmp_path / f"p{i}.jpg", size=(1200, 900), seed=i) for i in range(6)]
    paths.append(make_photo(tmp_path / "blurry.jpg", size=(1200, 900), seed=99, blur=True))
    dup = tmp_path / "dup.jpg"
    dup.write_bytes(paths[0].read_bytes())
    paths.append(dup)
    rep = quality.analyze_set(paths)
    by_name = {p.name: p for p in rep.photos}
    assert any("mờ" in i for i in by_name["blurry.jpg"].issues)
    assert not by_name["p1.jpg"].issues
    assert ("p0.jpg", "dup.jpg") in [tuple(d) for d in rep.duplicates]
    assert any("20" in w for w in rep.warnings)  # ít hơn 20 ảnh
    assert rep.to_dict()["photos"]
