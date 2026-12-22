# Render3D — Thiết kế phần mềm dựng mô hình 3D hiện vật từ ảnh chụp

> Phiên bản tài liệu: 1.0 · Ngày: 22/12/2026 · Trạng thái: đã chốt hướng, đang triển khai v1.0

## 1. Mục tiêu và phạm vi

| Hạng mục | Nội dung |
|---|---|
| Đầu vào | Mỗi hiện vật: **≥ 20 ảnh chụp vòng quanh**, các ảnh chồng lấn nhau (JPG, PNG, TIFF, HEIC, BMP, WEBP) |
| Đầu ra | **1 mô hình 3D có texture** cho mỗi hiện vật: **GLB** (mặc định, 1 file, xem được trên web/Windows), **OBJ** (+MTL +ảnh texture), **PLY**, **STL** (in 3D); kèm ảnh xem trước và báo cáo chất lượng |
| Phương pháp | **Photogrammetry** (đo ảnh): COLMAP (định vị camera) + OpenMVS (đám mây điểm dày, lưới, texture) — hình dạng và tỉ lệ đúng thực tế, texture lấy từ ảnh gốc |
| Môi trường chạy thật | Máy chủ **Windows** thuê trên cloud, GPU NVIDIA (RTX 5060 Ti hoặc tương đương), thao tác qua **Remote Desktop** |
| Môi trường build/test | Máy local Windows 10, CPU i7-4770K, không có GPU NVIDIA → phần mềm phải **chạy được hoàn toàn bằng CPU** (chậm hơn) |
| Ngôn ngữ giao diện | Tiếng Việt |

**Ngoài phạm vi v1.0** (để dành cho các bản sau, xem mục 13): tạo 3D bằng AI từ 1–5 ảnh; đo đạc bằng thước tham chiếu đặt trong ảnh; chỉnh sửa lưới thủ công.

## 2. Kiến trúc tổng thể

```
┌──────────────────────────── Render3D.exe (PySide6 / Qt) ────────────────────────────┐
│  Giao diện: Danh sách hiện vật │ Ảnh & kiểm tra chất lượng │ Xử lý & nhật ký │ Xem 3D │
│                                 ▲  tín hiệu tiến độ / log (Qt signals)               │
│                          Bộ quản lý hàng đợi (JobQueue, threading.Thread)             │
└─────────────────────────────────┬────────────────────────────────────────────────────┘
                                  │ gọi
┌─────────────────────────────────▼──── Lõi xử lý render3d.core (Python) ──────────────┐
│ ToolManager (tìm/tải COLMAP, OpenMVS, kiểm SHA256) · GPU detect (nvidia-smi)          │
│ Pipeline: các bước có checkpoint, hủy an toàn, tự lùi về CPU khi CUDA lỗi            │
│ Chuẩn bị ảnh · Kiểm tra chất lượng · Tách nền (ONNX) · Đọc mô hình COLMAP             │
│ Hậu xử lý lưới (numpy) · Xuất GLB/OBJ/PLY/STL · Báo cáo                                │
└───────┬──────────────────────────────────────────────┬───────────────────────────────┘
        │ subprocess (log trực tiếp, kill cả cây tiến trình) │
┌───────▼────────────────┐                ┌───────────────▼────────────────────────────┐
│ COLMAP 4.2.1 (colmap.exe) │              │ OpenMVS 2.4.0 (InterfaceCOLMAP, Densify…,   │
│ bản CUDA hoặc CPU        │              │ ReconstructMesh, RefineMesh, TextureMesh)   │
└────────────────────────┘                └────────────────────────────────────────────┘
render3d-cli.exe dùng chung lõi → chạy hàng loạt không cần giao diện (script, lập lịch).
```

**Lý do chọn công nghệ**

- **Python 3.12 + PySide6 (Qt 6)**: ứng dụng desktop Windows thực thụ, chạy tốt qua Remote Desktop, hệ sinh thái xử lý ảnh/lưới phong phú (numpy, Pillow, onnxruntime), dễ kiểm thử tự động.
- **COLMAP + OpenMVS gọi dưới dạng chương trình ngoài**: là bộ công cụ mã nguồn mở tốt nhất hiện nay cho lưới có texture chính xác; tách tiến trình giúp hủy/khôi phục an toàn và tuân thủ giấy phép AGPL của OpenMVS.
- **Trình xem 3D OpenGL (QOpenGLWidget, API OpenGL của Qt)**: nhẹ, không cần trình duyệt nhúng; chạy cả OpenGL phần cứng 3.3 lẫn OpenGL phần mềm 3.0 (Mesa llvmpipe đi kèm Qt) khi phiên Remote Desktop không cấp OpenGL phần cứng.

## 3. Quy trình xử lý (pipeline)

Mỗi bước ghi trạng thái vào `project.json` (checkpoint). Khi chạy lại, bước đã xong được bỏ qua → **tiếp tục từ chỗ dở dang** sau khi mất điện, ngắt RDP, hay bấm Dừng.

| # | Bước | Công cụ | Đầu ra chính | GPU? |
|---|---|---|---|---|
| 0 | Chuẩn bị ảnh: đọc EXIF, xoay đúng chiều, HEIC→JPG, đặt tên ASCII `img_0001.jpg`, thu nhỏ theo chế độ, đo độ nét/phơi sáng, tìm ảnh trùng | Python (Pillow) | `images/`, `photo_report.json` | – |
| 1 | (Tùy chọn) Tách nền → mặt nạ | ONNX (ISNet / U²-Net) | `masks/` | CPU/GPU |
| 2 | Trích xuất đặc trưng SIFT | `colmap feature_extractor` | `sfm/database.db` | ✔ |
| 3 | So khớp ảnh: vét cạn (≤ 300 ảnh) hoặc tuần tự (> 300 ảnh / ảnh từ video) | `colmap exhaustive_matcher` / `sequential_matcher` | database | ✔ |
| 4 | Dựng thưa (định vị camera) | `colmap mapper` (hoặc `global_mapper`) | `sfm/sparse/N/` → chọn mô hình nhiều ảnh nhất | – |
| 5 | Khử méo ảnh (+ khử méo mặt nạ) | `colmap image_undistorter` | `dense/` | – |
| 6 | Chuyển sang OpenMVS | `InterfaceCOLMAP` | `mvs/scene.mvs` | – |
| 7 | Đám mây điểm dày (tự giới hạn vùng hiện vật bằng ROI) | `DensifyPointCloud` | `scene_dense.mvs/.ply` | ✔ |
| 8 | Dựng lưới, lọc mảnh rời, vá lỗ nhỏ, giảm số mặt | `ReconstructMesh` | `scene_mesh.ply` | – |
| 9 | (Tùy chọn) Tinh chỉnh chi tiết lưới | `RefineMesh` | `scene_mesh_refine.ply` | ✔ |
| 10 | Dán texture từ ảnh gốc | `TextureMesh` | `scene_textured.obj` + texture | ✔ |
| 11 | Hậu xử lý: giữ khối lớn nhất, xoay đứng (trục Y lên), đặt tâm, co giãn theo kích thước thật (nếu nhập) | Python | lưới đã chuẩn hóa | – |
| 12 | Xuất file + ảnh xem trước + báo cáo | Python (numpy, Pillow) | `output/<tên>.glb/.obj/.ply/.stl`, `preview.png`, `report.html` | – |

**Kiểm tra chất lượng sau từng bước** (hiện cảnh báo tiếng Việt kèm gợi ý):

- Bước 0: ảnh mờ (phương sai Laplacian thấp), quá tối/cháy sáng, độ phân giải thấp, ảnh trùng, trộn nhiều máy ảnh.
- Bước 4: tỉ lệ ảnh định vị được < 70 % → "Ảnh thiếu chồng lấn, hãy chụp thêm ảnh giữa các góc"; sai số chiếu lại > 1.5 px; nhiều mô hình rời nhau.
- Bước 7–10: quá ít điểm/mặt, texture có vùng trống lớn.

## 4. Chế độ chất lượng

| Thông số | Nhanh (xem thử) | Cân bằng (mặc định) | Chất lượng cao |
|---|---|---|---|
| Kích thước ảnh tối đa khi trích đặc trưng | 1600 px | 2400 px | 3200 px |
| Số đặc trưng SIFT tối đa / ảnh | 8 192 | 8 192 | 16 384 |
| Ảnh dùng cho đám mây điểm dày | 800 px | 1 200 px | 3 200 px |
| Số mặt lưới mục tiêu | 150 000 | 500 000 | 1 500 000 |
| Tinh chỉnh lưới (RefineMesh) | Không | Không | Có |
| Texture tối đa | 4 096 px | 8 192 px | 8 192 px (nhiều tấm) |
| Thời gian ước tính, 100 ảnh 24 MP, máy chủ GPU 8 nhân | 5–10 phút | 15–30 phút | 45–90 phút |

Người dùng nâng cao có thể chỉnh từng thông số trong hộp "Tùy chọn nâng cao" (lưu theo từng dự án).

## 5. GPU, CUDA và dự phòng CPU

- **Phát hiện GPU** bằng `nvidia-smi` (tên GPU, VRAM, driver, compute capability).
- **COLMAP 4.2.1 bản CUDA** được biên dịch với CUDA 13.2 cho kiến trúc 75–120 (Turing → Blackwell), **chạy trực tiếp trên RTX 5060 Ti (sm_120)**. Yêu cầu driver NVIDIA **≥ 580**; GPU cũ hơn Turing (GTX 10xx) không chạy được bản này → tự dùng bản CPU.
- **OpenMVS 2.4.0 bản CUDA** được biên dịch thủ công cho GPU của tác giả (chế độ "native"), không đảm bảo chạy trên Blackwell → phần mềm **thử CUDA trước; nếu bước lỗi thì tự chạy lại bằng CPU** (`--cuda-device -2`) và ghi nhớ để lần sau dùng CPU ngay.
- Máy local (không có NVIDIA) → dùng bản CPU của cả hai công cụ.
- Các bước tốn CPU (dựng lưới, texture) chiếm phần lớn thời gian → máy chủ nên có **≥ 8 nhân CPU**.

## 6. Giao diện người dùng

```
┌ Render3D ─ Dựng mô hình 3D hiện vật ───────────────────────────────────────────────┐
│ [＋ Hiện vật mới] [Nhập hàng loạt] [▶ Dựng 3D] [■ Dừng] [Dừng tất cả]  [Công cụ] … │
├──────────────────────┬──────────────────────────────────────────────────────────────┤
│ HIỆN VẬT             │  [ Ảnh (48) ] [ Xử lý ] [ Mô hình 3D ] [ Kết quả ]            │
│ ● Trống đồng   ✔ Xong │ ┌────────────────────────────────────────────────────────┐   │
│ ◐ Bình gốm   45 %    │ │  (lưới ảnh thu nhỏ — ảnh mờ/tối có viền cam + lý do)    │   │
│ ○ Tượng Phật  Chờ    │ │  hoặc: danh sách 13 bước + thanh tiến độ + nhật ký       │   │
│                      │ │  hoặc: trình xem 3D xoay/phóng to, chế độ texture/lưới/điểm│  │
│                      │ └────────────────────────────────────────────────────────┘   │
│                      │ Chất lượng: [Cân bằng ▾]                   [Tùy chọn nâng cao] │
│                      │ ☐ Tách nền tự động      Kích thước thật: [ 25 ] cm (chiều cao) │
│                      │ Xuất: ☑ GLB ☑ OBJ ☐ PLY ☐ STL                      [▶ Dựng 3D] │
└──────────────────────┴──────────────────────────────────────────────────────────────┘
```

- **Nhập hàng loạt**: chọn 1 thư mục cha, mỗi thư mục con (tên tiếng Việt thoải mái) là 1 hiện vật → tạo dự án và xếp hàng đợi; xử lý lần lượt (một việc một lúc vì dùng hết CPU/GPU).
- **Mô hình 3D**: xoay (chuột trái), dời (chuột phải/giữa), phóng to (lăn chuột); chế độ texture/màu xám/khung lưới/đám mây điểm; chụp ảnh màn hình. Thẻ **Kết quả**: mở file/thư mục, sao chép kết quả, **Xuất lại / đổi kích thước…**.
- **Cài đặt**: thư mục làm việc (bắt buộc đường dẫn không dấu, ví dụ `D:\Render3D_Data`), số luồng CPU, dùng GPU/CPU, giữ hay xóa file trung gian sau khi xong (tiết kiệm đĩa). Tải/kiểm tra công cụ nằm ở cửa sổ riêng **Công cụ**.
- **Hướng dẫn chụp ảnh** tích hợp sẵn (mục 14).

## 7. Tổ chức dữ liệu trên đĩa

```
<Thư mục làm việc>\                       (đường dẫn ASCII, ví dụ D:\Render3D_Data)
  projects\
    trong-dong-ngoc-lu-0001\               (tên thư mục ASCII sinh tự động từ tên tiếng Việt)
      project.json                         tên hiện vật (tiếng Việt), danh sách ảnh gốc, tùy chọn, trạng thái từng bước, thời gian, thống kê
      images\img_0001.jpg …                ảnh đã chuẩn hóa (tên ASCII, đã xoay EXIF)
      masks\img_0001.jpg.png …             (tùy chọn) mặt nạ cho COLMAP
      sfm\database.db, sfm\sparse\0\       COLMAP
      dense\                               ảnh đã khử méo + mô hình cho OpenMVS
      mvs\scene*.mvs, *.ply, *.obj, *.png  OpenMVS
      output\<Tên hiện vật>.glb/.obj/.mtl/.png/.ply/.stl, preview.png, report.html
      logs\03_features.log …
```

- **Tên tiếng Việt / dấu cách**: COLMAP/OpenMVS chỉ được chạy bên trong thư mục dự án ASCII; ảnh được sao chép và đổi tên ASCII; tên hiện vật tiếng Việt giữ trong `project.json` và dùng cho tên file kết quả.
- **Dung lượng**: ước tính trước khi chạy (≈ 3–6 GB cho 100 ảnh 24 MP ở chế độ Cân bằng); cảnh báo nếu ổ đĩa không đủ; tùy chọn tự xóa `dense\` và bản đồ độ sâu sau khi xong.

## 8. Hậu xử lý lưới

1. **Giữ khối lớn nhất**: loại mảnh rời nhỏ (bàn, nền, bụi điểm) bằng phân tích thành phần liên thông (numpy).
2. **Xoay đứng**: trục "lên" = pháp tuyến mặt phẳng chứa các vị trí camera (vòng chụp), định hướng theo trung bình hướng "lên" của các ảnh → xoay về **+Y** (chuẩn glTF), STL xuất theo **+Z**.
3. **Đặt tâm** đáy hiện vật tại gốc tọa độ.
4. **Tỉ lệ thật** (tùy chọn): người dùng nhập chiều cao/rộng thật (cm) → co giãn cho đúng; nếu không nhập, đơn vị là tùy ý (ghi rõ trong báo cáo).
5. **Mặt nạ (nếu bật tách nền)**: loại các đỉnh lưới chiếu vào vùng nền ở đa số ảnh nhìn thấy nó.

## 9. Trình xem 3D và Remote Desktop

- `QOpenGLWidget` + lớp OpenGL của chính Qt (`QOpenGLShaderProgram`, `QOpenGLBuffer`, `QOpenGLTexture`); không dùng PyOpenGL vì PyOpenGL gọi thẳng `opengl32.dll` của hệ thống nên không chạy được với OpenGL phần mềm của Qt. `glDrawElements` được gọi qua địa chỉ hàm do Qt cung cấp (`QOpenGLContext.getProcAddress` + ctypes). Shader viết tương thích GLSL 1.30 và 3.30 (chọn tiêu đề `#version` theo ngữ cảnh lúc chạy).
- Một số máy chủ không cấp OpenGL phần cứng trong phiên RDP → Qt tự chuyển sang **OpenGL phần mềm** (`opengl32sw.dll` — Mesa llvmpipe, OpenGL 3.0) khi OpenGL hệ thống chỉ là 1.1; người dùng cũng có thể chọn cố định trong Cài đặt → Hiển thị (OpenGL phần cứng / phần mềm / tắt xem 3D). Khuyến nghị bật Group Policy *"Use hardware graphics adapters for all Remote Desktop Services sessions"* để dùng GPU.
- CUDA hoạt động bình thường trong phiên RDP (driver NVIDIA hiện đại).

## 10. Đóng gói và triển khai

- **PyInstaller** → thư mục `Render3D\` gồm `Render3D.exe` (giao diện), `render3d-cli.exe` (dòng lệnh), thư viện Python; nén zip để copy lên máy chủ (bản "portable", không cần cài Python).
- **Công cụ ngoài** (`tools\colmap`, `tools\openmvs`): Tool Manager tải đúng phiên bản đã ghim (COLMAP 4.2.1, OpenMVS 2.4.0) từ GitHub, kiểm tra SHA256; chọn bản **CUDA** khi phát hiện GPU NVIDIA, ngược lại bản **CPU**. Có thể tải sẵn để dùng offline.
- **Liên kết tải công cụ** (dùng khi máy chủ không có Internet: tải trên máy khác, chép lên máy chủ, chọn *Công cụ → Cài từ file đã tải…*; phần mềm kiểm tra SHA256 trước khi giải nén):

  | Công cụ | File | SHA256 |
  |---|---|---|
  | COLMAP 4.2.1 CPU | https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-nocuda.zip | `c493d88cb4a43f21afba42cb55bf786e5434a0420e73db0ba1454c5d8b3686ae` |
  | COLMAP 4.2.1 CUDA | https://github.com/colmap/colmap/releases/download/4.2.1/colmap-x64-windows-cuda.zip | `e9c5cbd84c2ea986d2e970a2473fc2d2e6b34a2cdcf5d3df2765c319a63af881` |
  | OpenMVS 2.4.0 CPU | https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_Windows_x64.zip | `0c31660c15c9ebc4c106873cf67564d9570d404aef7a6403451da1b6178b2167` |
  | OpenMVS 2.4.0 CUDA | https://github.com/cdcseacave/openMVS/releases/download/v2.4.0/OpenMVS_Windows_x64_CUDA.7z | `6aac6b14ef478e501d2514cd1d74ed20e659b53b3bc2835d45a473ddfb921621` |

  Hoặc đóng gói kèm sẵn công cụ: `scripts\build.ps1 -WithTools` (kèm cả `redist\vc_redist.x64.exe`).
- **Tải qua HTTPS**: xác thực chứng chỉ bằng API gốc của Windows (`truststore`) — Windows tự bổ sung root CA /
  chứng chỉ trung gian còn thiếu, điều mà OpenSSL của Python không làm được (máy chủ mới cài thường chỉ có ít
  root CA → lỗi `CERTIFICATE_VERIFY_FAILED` ngắt quãng với GitHub). Dự phòng: OpenSSL + bộ root CA Mozilla
  (`certifi`). Lỗi mạng được báo bằng tiếng Việt (DNS, hết giờ, HTTP 4xx/5xx, mất kết nối, đầy ổ đĩa).
- **Microsoft Visual C++ Runtime**: COLMAP (biên dịch bằng bộ công cụ MSVC 14.51) và OpenMVS (14.44) cần bộ
  *Visual C++ Redistributable x64*; Windows Server mới cài thường chưa có → công cụ không khởi động
  (mã 0xC0000135). Xử lý (`core/vcrt.py`):
  1. Bản đóng gói mang theo bộ DLL runtime mới nhất của máy build (`_internal\vcrt`, chọn bản mới nhất
     của từng DLL giữa System32 và PySide6).
  2. Trước mỗi lần chạy: nếu hệ thống *thiếu* hoặc *cũ hơn* bản mang theo → chép DLL vào cạnh exe của
     công cụ (triển khai "app-local" Microsoft hỗ trợ; ghi danh sách vào `.render3d_vcrt`); khi hệ thống
     đã đủ mới → tự gỡ các bản chép đó để không che khuất bản của hệ thống.
  3. *Công cụ → Cài Visual C++ Runtime* / `render3d-cli tools vcredist`: tải `https://aka.ms/vc14/vc_redist.x64.exe`
     (hoặc dùng `redist\vc_redist.x64.exe` đi kèm), kiểm tra chữ ký số Authenticode của Microsoft, chạy
     với quyền quản trị (UAC) ở chế độ im lặng.
  4. Mã thoát NTSTATUS của công cụ (0xC0000135, 0xC0000139, 0xC0000005, 0xC000012D…) được hiển thị
     dạng hex kèm giải thích và cách xử lý bằng tiếng Việt.
- **Cấu hình máy chủ khuyến nghị**: GPU NVIDIA Turing trở lên, ≥ 8 GB VRAM (RTX 5060 Ti 16 GB rất phù hợp); CPU ≥ 8 nhân; RAM ≥ 32 GB (64 GB nếu > 300 ảnh 24 MP); SSD NVMe ≥ 200 GB; Windows 10/11 hoặc Server 2022/2025; driver NVIDIA ≥ 580.
- **Vận hành qua RDP**: khi rời máy hãy **Disconnect** (đóng cửa sổ RDP), **không Sign out** — đăng xuất sẽ dừng tiến trình đang dựng. Chuyển ảnh lên server bằng file nén + Google Drive/OneDrive/rclone/SFTP thay vì kéo thả qua RDP (chậm).

## 11. Kiểm thử

| Loại | Nội dung | Môi trường |
|---|---|---|
| Unit test (pytest) | chuẩn bị ảnh (EXIF, HEIC, tên ASCII), chỉ số chất lượng ảnh, đọc/ghi mô hình COLMAP, ước lượng trục đứng, làm sạch lưới, xuất 4 định dạng, cấu hình chế độ | local |
| Kiểm thử điều phối | toàn bộ pipeline với **công cụ giả lập** (fake colmap/OpenMVS): thứ tự bước, checkpoint/tiếp tục, hủy giữa chừng, tự lùi CPU khi CUDA lỗi, báo lỗi tiếng Việt | local |
| End-to-end thật | bộ dữ liệu Middlebury **templeRing** (47 ảnh, tượng đền) và **dinoRing** (48 ảnh, khủng long ít vân) — có hiệu chuẩn camera thật làm chuẩn đối chiếu | local CPU, sau đó máy chủ GPU |
| Giao diện | khởi động, tạo dự án, chụp ảnh màn hình trình xem 3D | local |

## 12. Rủi ro và cách giảm thiểu

| Rủi ro | Giảm thiểu |
|---|---|
| Ảnh thiếu chồng lấn → ít ảnh định vị được | Kiểm tra sau bước 4, cảnh báo + hướng dẫn chụp bổ sung |
| Bề mặt bóng, trong suốt, đồng màu (gốm men, kính, kim loại) | Hướng dẫn: ánh sáng khuếch tán, phân cực, bột phủ mờ tạm thời; dùng tách nền + chế độ Cao |
| Chụp trên bàn xoay, nền đứng yên làm COLMAP nhầm | Bật "Tách nền" → mặt nạ cho COLMAP và OpenMVS |
| OpenMVS CUDA không chạy trên GPU mới | Tự động chạy lại bằng CPU |
| Thiếu dung lượng đĩa | Ước tính trước, cảnh báo, tự xóa file trung gian |
| Không có OpenGL trong RDP | Tự chuyển OpenGL phần mềm |
| Đường dẫn tiếng Việt làm công cụ lỗi | Thư mục làm việc ASCII + sao chép/đổi tên ảnh |
| Giấy phép AGPL của OpenMVS | Gọi như chương trình riêng, không sửa/không liên kết mã; kèm thông tin giấy phép và link mã nguồn khi phân phối |

## 13. Lộ trình

- **v1.0 (đợt này)**: pipeline photogrammetry đầy đủ, GPU + dự phòng CPU, hàng đợi hàng loạt, kiểm tra ảnh, tách nền tùy chọn, trình xem 3D, xuất GLB/OBJ/PLY/STL, báo cáo, CLI, đóng gói portable.
- **v1.1**: thước tỉ lệ (đánh dấu 2 điểm có khoảng cách biết trước), cắt lưới bằng hộp giới hạn, xuất trang HTML 3D để chia sẻ, tối ưu bản nhẹ cho web.
- **v2.0**: chế độ **AI cho hiện vật chỉ có 1–5 ảnh** (Hunyuan3D / TRELLIS chạy trên GPU máy chủ trong môi trường Python riêng; kết quả được gắn nhãn "mô hình AI – không dùng để đo đạc"); thử nghiệm Gaussian Splatting.

## 14. Hướng dẫn chụp ảnh (tóm tắt — có trong phần mềm)

1. **Số lượng**: 30–80 ảnh cho hiện vật nhỏ/vừa; mỗi ảnh chồng lấn ≥ 60–70 % với ảnh kế tiếp.
2. **Vòng chụp**: 3 vòng quanh hiện vật — ngang tầm, chếch trên ~30°, chếch dưới (nếu được); mỗi vòng 24–36 ảnh (mỗi 10–15°); thêm vài ảnh chụp đỉnh.
3. **Ánh sáng**: dịu, đều, tránh bóng gắt và phản chiếu; không dùng đèn flash gắn máy.
4. **Máy ảnh**: cố định tiêu cự (không zoom giữa chừng), khẩu f/8–f/11 để đủ nét sâu, ISO thấp, chân máy nếu thiếu sáng; ảnh nét, không rung.
5. **Bàn xoay**: nền trơn một màu và bật "Tách nền" trong phần mềm; hoặc đi vòng quanh hiện vật đứng yên.
6. **Kích thước thật**: ghi lại chiều cao/rộng thật để nhập khi dựng; (v1.1) đặt thước tham chiếu cạnh hiện vật.
7. **Tránh**: chụp xuyên kính tủ trưng bày, vật thể trong suốt/gương, thay đổi bối cảnh giữa các ảnh.

## 15. Giấy phép thành phần

| Thành phần | Giấy phép | Ghi chú |
|---|---|---|
| COLMAP 4.2.1 | BSD (new BSD) | gọi `colmap.exe` |
| OpenMVS 2.4.0 | AGPL-3.0 | gọi như chương trình riêng, không chỉnh sửa |
| Qt 6 / PySide6 | LGPL-3.0 | liên kết động |
| U²-Net, ISNet (mô hình tách nền) | Apache-2.0 | tải khi dùng lần đầu |
| numpy, Pillow, pillow-heif, psutil, py7zr, onnxruntime | BSD / HPND / MIT / LGPL | |
