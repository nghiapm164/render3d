# Render3D – Dựng mô hình 3D hiện vật từ ảnh chụp

Render3D là phần mềm Windows dựng **mô hình 3D có texture** của hiện vật từ bộ ảnh chụp vòng quanh
(photogrammetry). Mỗi hiện vật cho ra một file 3D (GLB, OBJ, PLY, STL) đã được xoay đứng thẳng,
đặt lên mặt phẳng và — nếu nhập kích thước thật — đúng tỉ lệ.

- **Giao diện tiếng Việt** (PySide6/Qt), dùng tốt qua **Remote Desktop** trên máy chủ cloud có GPU.
- **Dòng lệnh** `render3d-cli` để dựng hàng loạt.
- Lõi dựng: **COLMAP 4.2.1** (định vị camera) + **OpenMVS 2.4.0** (đám mây điểm dày, lưới, texture);
  tự dùng GPU NVIDIA (CUDA) nếu có và tự chuyển sang CPU khi GPU lỗi.
- Dừng/chạy tiếp được giữa chừng; đổi thiết lập chỉ chạy lại các bước bị ảnh hưởng.

Tài liệu:

| Tài liệu | Nội dung |
|---|---|
| [docs/HUONG_DAN_SU_DUNG.md](docs/HUONG_DAN_SU_DUNG.md) | Hướng dẫn cài đặt trên máy chủ và sử dụng hằng ngày |
| [docs/THIET_KE.md](docs/THIET_KE.md) | Thiết kế: kiến trúc, quy trình 13 bước, GPU/CPU, kiểm thử, lộ trình |

## Cấu trúc mã nguồn

```
render3d/
  core/          lõi xử lý, không phụ thuộc giao diện
    pipeline.py    điều phối 13 bước, chạy tiếp, GPU→CPU
    tools.py       tải/kiểm tra COLMAP, OpenMVS (SHA256 ghim cứng)
    images.py      chuẩn hóa ảnh (EXIF, HEIC, nhóm máy ảnh)
    quality.py     kiểm tra ảnh mờ/tối/trùng
    masks.py       tách nền bằng ONNX (ISNet/U²-Net)
    colmap_model.py, meshio.py, meshops.py, preview.py, report.py ...
  gui/           giao diện PySide6 (cửa sổ chính, hộp thoại, khung xem 3D OpenGL)
  cli.py         render3d-cli
tests/           pytest; tests/fake_tools giả lập COLMAP/OpenMVS để kiểm thử không cần GPU
packaging/       PyInstaller spec, Inno Setup, giấy phép bên thứ ba
scripts/         setup_dev.ps1, build.ps1, make_icon.py
tools/           COLMAP/OpenMVS đã tải (không đưa vào git)
```

## Phát triển (máy local)

Yêu cầu: Windows 10/11 64-bit, Python 3.12.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_dev.ps1      # tạo .venv, cài thư viện
.venv\Scripts\python.exe -m render3d                                 # mở giao diện
.venv\Scripts\python.exe -m render3d tools install --variant cpu     # tải COLMAP + OpenMVS bản CPU
.venv\Scripts\python.exe -m pytest                                   # chạy kiểm thử
```

Máy không có GPU NVIDIA vẫn phát triển và kiểm thử đầy đủ: bộ kiểm thử dùng công cụ giả lập
(`tests/fake_tools/fake_tool.py`), còn bản CPU của COLMAP/OpenMVS chạy được trên mọi máy.

Kiểm thử với COLMAP/OpenMVS thật (bộ ảnh mẫu Middlebury trong `testdata/`, mất vài phút trên CPU):

```powershell
$env:RENDER3D_REAL_TOOLS = "1"; .venv\Scripts\python.exe -m pytest tests\test_real_tools.py -s
```

## Đóng gói

```powershell
powershell -ExecutionPolicy Bypass -File scripts\build.ps1              # chạy test + đóng gói
powershell -ExecutionPolicy Bypass -File scripts\build.ps1 -WithTools   # kèm thư mục tools + vc_redist (máy chủ không cần Internet)
```

Kết quả: `dist\Render3D\` (gồm `Render3D.exe`, `render3d-cli.exe`) và `dist\Render3D-1.0.0-win64.zip`.
Bản đóng gói tự kiểm tra bằng `Render3D.exe --selftest <thư mục>` (dựng cửa sổ ẩn, thử OpenGL).
Tùy chọn: `iscc packaging\render3d.iss` tạo bộ cài `Render3D-1.0.0-Setup.exe` (cần Inno Setup 6).

## Triển khai lên máy chủ cloud (tóm tắt)

1. Copy `Render3D-1.0.0-win64.zip` lên máy chủ (qua Remote Desktop), giải nén vào thư mục **`D:\Render3D`**
   (đường dẫn không dấu, không dấu cách) → có `D:\Render3D\Render3D.exe`.
2. Cập nhật driver NVIDIA (**≥ 580** để COLMAP dùng CUDA 13).
3. Chạy `Render3D.exe` → *Công cụ* → *Tải bản khuyến nghị* (COLMAP + OpenMVS bản CUDA và CPU).
   Nếu dòng *Visual C++ Runtime* màu cam → bấm *Cài/Cập nhật Visual C++ Runtime…* (cần quyền quản trị).
4. *Cài đặt* → chọn thư mục làm việc trên ổ dữ liệu lớn (ví dụ `D:\Render3D_Data`).

Chi tiết: [docs/HUONG_DAN_SU_DUNG.md](docs/HUONG_DAN_SU_DUNG.md).

## Dòng lệnh

```text
render3d-cli run   <thư mục ảnh> [--name "Tên"] [--preset fast|balanced|high] [--masks]
                   [--size-cm 24 --size-axis height] [--export glb,obj,ply,stl]
render3d-cli batch <thư mục cha>     mỗi thư mục con = 1 hiện vật
render3d-cli resume <dự án>          chạy tiếp dự án dở dang
render3d-cli check <thư mục ảnh>     kiểm tra chất lượng ảnh
render3d-cli tools status|install|vcredist   công cụ COLMAP/OpenMVS, Visual C++ Runtime
render3d-cli info | list             thông tin máy / danh sách dự án
```

## Giấy phép thành phần

COLMAP (BSD), OpenMVS (AGPL-3.0 — chạy như chương trình riêng, không liên kết), Qt/PySide6 (LGPL-3.0),
NumPy, Pillow, ONNX Runtime, mô hình ISNet/U²-Net (Apache-2.0). Xem `packaging/licenses/THIRD_PARTY_NOTICES.txt`.
