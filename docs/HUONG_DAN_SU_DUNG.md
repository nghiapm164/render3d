# Hướng dẫn sử dụng Render3D

Render3D biến bộ ảnh chụp vòng quanh một hiện vật thành **một file 3D có màu sắc thật** (texture).
Tài liệu này hướng dẫn cài đặt trên máy chủ cloud có GPU và cách dùng hằng ngày qua Remote Desktop.

---

## 1. Yêu cầu máy chủ

| Thành phần | Tối thiểu | Khuyến nghị |
|---|---|---|
| Hệ điều hành | Windows 10/11 hoặc Windows Server 2019+ (64-bit) | Windows Server 2022 / Windows 11 |
| GPU | Không bắt buộc (chạy CPU, chậm hơn nhiều) | NVIDIA RTX (ví dụ RTX 5060 Ti 16 GB), **driver ≥ 580** |
| CPU / RAM | 4 nhân / 16 GB | 8+ nhân / 32–64 GB (chế độ Chất lượng cao cần nhiều RAM) |
| Ổ đĩa | 50 GB trống | SSD, 200 GB+ trống cho thư mục làm việc |

> Mỗi hiện vật cần dung lượng tạm vài GB trong lúc dựng (ước tính hiện ngay khi tạo dự án).
> Sau khi xong có thể bấm **Dọn file trung gian** để chỉ giữ kết quả.

## 2. Cài đặt

1. Copy file `Render3D-1.0.0-win64.zip` lên máy chủ (dán qua Remote Desktop hoặc tải từ ổ lưu trữ của bạn).
2. Giải nén **vào thư mục `D:\Render3D`** (hoặc `C:\Render3D`) — sau khi giải nén phải có
   `D:\Render3D\Render3D.exe` (file zip không chứa thư mục bọc ngoài). **Không** dùng thư mục có dấu
   tiếng Việt hoặc dấu cách.
   *Cập nhật bản mới*: đóng Render3D, xóa thư mục `_internal` cũ, giải nén bản mới đè vào cùng thư mục
   (thư mục `tools` và dữ liệu dự án được giữ nguyên).
3. Cập nhật driver NVIDIA bản mới (≥ 580). Kiểm tra: mở PowerShell, gõ `nvidia-smi`.
4. Chạy `Render3D.exe`. Lần đầu:
   - Chọn **thư mục làm việc** (nơi lưu dự án), ví dụ `D:\Render3D_Data` — phải là đường dẫn không dấu.
   - Bấm **Mở trình tải** → **Tải bản khuyến nghị**. Phần mềm tự chọn COLMAP/OpenMVS bản GPU (CUDA)
     nếu có GPU NVIDIA phù hợp, kèm bản CPU dự phòng. Dung lượng tải 150–580 MB.
   - Máy chủ không có Internet: tải sẵn các file `.zip/.7z` (liên kết trong `THIET_KE.md`, mục 10),
     chép lên máy chủ, rồi chọn dòng tương ứng → **Cài từ file đã tải…**. Phần mềm kiểm tra mã SHA256.
   - Trong cùng cửa sổ **Công cụ**, dòng **Visual C++ Runtime** cho biết máy đã có bộ thư viện
     Microsoft Visual C++ (COLMAP/OpenMVS cần) chưa. Nếu dòng này màu cam, bấm
     **Cài/Cập nhật Visual C++ Runtime…** và chấp nhận hộp thoại quyền quản trị. Khi máy chưa có,
     Render3D tự dùng bản thư viện đi kèm nên vẫn chạy được, nhưng nên cài bản chính thức mới nhất.

## 3. Đưa ảnh lên máy chủ

- **Nhanh nhất**: nén ảnh thành zip trên máy của bạn → copy/dán vào cửa sổ Remote Desktop → giải nén
  vào ổ của máy chủ (ví dụ `D:\Anh_hien_vat\Binh_gom_01\`).
- Hoặc chia sẻ ổ đĩa qua Remote Desktop (*Local Resources → More… → Drives*) rồi chép sang máy chủ.
  Không nên dựng trực tiếp từ ổ chia sẻ `\\tsclient` vì đọc rất chậm.
- Tổ chức thư mục: **mỗi hiện vật một thư mục**. Tên thư mục ảnh có thể có dấu tiếng Việt.

## 4. Dựng một hiện vật

1. Bấm **＋ Hiện vật mới** (hoặc kéo thả thư mục ảnh vào cửa sổ).
2. Đặt tên (có dấu thoải mái), chọn **thư mục ảnh**.
3. Chọn **Chất lượng**:

   | Chế độ | Khi nào dùng | Kết quả |
   |---|---|---|
   | Nhanh (xem thử) | Kiểm tra bộ ảnh có dựng được không | ~150 nghìn mặt, texture 4K |
   | Cân bằng | Mặc định cho đa số hiện vật | ~500 nghìn mặt, texture 8K |
   | Chất lượng cao | Hiện vật quan trọng, cần chi tiết | ~1,5 triệu mặt, tinh chỉnh lưới, texture 8K |

4. **Tách nền tự động**: bật khi chụp trên bàn xoay hoặc nền trơn — loại bỏ bàn/nền khỏi mô hình.
   Lần đầu dùng sẽ tải mô hình AI (~180 MB).
5. **Kích thước thật** (tùy chọn): nhập chiều cao (hoặc rộng/sâu/cạnh dài nhất) thật của hiện vật để
   mô hình đúng tỉ lệ. Để trống nếu không biết.
6. **Xuất file**: chọn định dạng (xem mục 7).
7. Bấm **Tạo và dựng ngay**. Theo dõi ở thẻ **Xử lý**: tiến độ từng bước, thời gian còn lại, nhật ký, cảnh báo.
8. Xong, phần mềm tự chuyển sang thẻ **Mô hình 3D**: xoay (chuột trái), kéo (chuột phải/giữa), phóng to
   (lăn chuột), nháy đúp để về góc nhìn ban đầu. Chế độ hiển thị: Texture / Đất sét / Khung lưới / Điểm.
9. Thẻ **Kết quả**: danh sách file, nút mở thư mục, báo cáo, **Xuất lại / đổi kích thước** (chỉ chạy lại
   bước xuất — vài giây), **Sao chép kết quả tới…**.

### Trước khi dựng: kiểm tra ảnh

Ở thẻ **Ảnh**, bấm **Kiểm tra chất lượng**: ảnh bị mờ/rung, quá tối, cháy sáng, độ phân giải thấp
hoặc trùng nhau sẽ có viền cam. Bỏ ảnh xấu bằng **Bỏ ảnh đã chọn** (ảnh gốc không bị xóa).

### Dựng lại với thiết lập khác

Đổi thiết lập rồi bấm **Dựng 3D**: phần mềm chỉ chạy lại các bước bị ảnh hưởng (ví dụ đổi kích thước
texture chỉ chạy lại bước dán texture và xuất file). Muốn giữ kết quả cũ để so sánh: chuột phải vào
hiện vật → **Nhân bản (thử thiết lập khác)**.

## 5. Dựng hàng loạt

1. Xếp ảnh mỗi hiện vật vào một thư mục con, ví dụ:
   ```
   D:\Anh_hien_vat\
       Bình gốm men lam\   (40 ảnh)
       Trống đồng\         (65 ảnh)
       Tượng đá Chăm\      (52 ảnh)
   ```
2. Bấm **Nhập hàng loạt** → chọn `D:\Anh_hien_vat` → bỏ chọn thư mục không cần → **Tạo và đưa vào hàng đợi dựng**.
3. Các hiện vật được dựng lần lượt (mỗi lần một, vì mỗi hiện vật đã dùng hết GPU/CPU). Thanh trạng thái
   cho biết đang dựng gì và còn bao nhiêu trong hàng đợi.

## 6. Làm việc qua Remote Desktop

- Khi đang dựng, có thể **đóng cửa sổ Remote Desktop (Disconnect)** — phần mềm vẫn chạy trên máy chủ.
  **Không chọn Sign out / Log off** (sẽ tắt phần mềm). Phần mềm giữ máy chủ không ngủ khi đang dựng.
- Nếu mất kết nối, máy chủ khởi động lại hoặc lỡ tắt phần mềm: mở lại Render3D, phần mềm hỏi
  **Chạy tiếp** các hiện vật dở dang — chạy tiếp từ bước bị ngắt, không làm lại từ đầu.
- Khung xem 3D bị đen hoặc báo lỗi OpenGL: **Cài đặt → Hiển thị → OpenGL phần mềm**, khởi động lại
  Render3D. (Quản trị máy chủ có thể bật Group Policy *Use hardware graphics adapters for all Remote
  Desktop Services sessions* để dùng GPU cho hiển thị.)

## 7. Các định dạng kết quả

Kết quả nằm trong `<thư mục làm việc>\projects\<tên-dự-án>\output\`:

| File | Dùng để | Mở bằng |
|---|---|---|
| `<Tên>.glb` | Chia sẻ, xem nhanh, đưa lên web/Sketchfab | 3D Viewer của Windows, Blender, trình duyệt (model-viewer) |
| `<Tên>.obj` + `.mtl` + ảnh texture | Chỉnh sửa trong phần mềm 3D | Blender, 3ds Max, MeshLab |
| `<Tên>.ply` | Màu theo đỉnh, phân tích | MeshLab, CloudCompare |
| `<Tên>.stl` | In 3D (không màu, đơn vị mm, trục Z hướng lên) | Phần mềm in 3D (Cura, PrusaSlicer…) |
| `preview.png`, `report.html` | Ảnh xem trước, báo cáo số liệu | Trình duyệt |

Ghi chú: file `.mtl` và ảnh texture của OBJ dùng tên không dấu (ví dụ `Binh_gom.mtl`) để mọi phần mềm
đọc được; khi chép OBJ đi nơi khác phải chép **cả ba file**.

Mô hình đã được: xoay đứng thẳng (trục Y hướng lên trong GLB/OBJ/PLY), đáy đặt ở mặt phẳng y = 0,
tâm ở giữa. Có kích thước thật → đơn vị **mét** (GLB/OBJ/PLY) và **mm** (STL). Không có → cạnh dài nhất = 1
(STL: 100 mm).

## 8. Xử lý sự cố

| Hiện tượng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| "Không tìm được cặp ảnh nào khớp nhau" | Ảnh không chồng lấn, quá mờ, bề mặt trơn | Chụp lại: chồng lấn 60–70 %, đủ sáng, thêm ảnh |
| "Chỉ định vị được x/y ảnh" | Thiếu ảnh nối các góc, ảnh mờ | Chụp thêm ảnh xen giữa; bỏ ảnh mờ; thử chế độ Chất lượng cao (so khớp kỹ hơn) |
| Mô hình bị thủng, thiếu một mặt | Mặt đó không được chụp đủ | Chụp thêm vòng ảnh ở góc cao/thấp |
| Mô hình dính cả bàn, nền | Không tách nền | Bật **Tách nền tự động** rồi dựng lại |
| Mô hình bị nhòe, gồ ghề | Ảnh mờ, ánh sáng thay đổi, vật thể bóng/phản chiếu | Chụp với ánh sáng dịu, chân máy, khẩu f/8–f/11 |
| Cảnh báo "OpenMVS bản CUDA không chạy được" | Bản CUDA không hỗ trợ GPU này | Không cần làm gì: đã tự chuyển sang CPU (chậm hơn). Có thể thử lại trong Cài đặt → Xử lý |
| Thẻ **Xử lý → Cảnh báo** ghi "… → COLMAP chạy CPU" dù có GPU (thanh trạng thái chỉ hiện tên GPU; rê chuột lên để xem lý do) | Driver NVIDIA cũ (< 580) | Cập nhật driver NVIDIA |
| "Thư mục làm việc phải là đường dẫn không dấu…" / "Thư mục dự án có ký tự có dấu" | COLMAP/OpenMVS không xử lý được đường dẫn có dấu | Chọn thư mục làm việc như `D:\Render3D_Data` |
| Hết dung lượng | Ảnh nhiều, độ phân giải cao | Dọn file trung gian các dự án cũ; chọn chế độ Nhanh/Cân bằng |
| "COLMAP/OpenMVS kết thúc với lỗi (mã 0xC0000135)" hoặc 0xC0000139 | Thiếu hoặc quá cũ bộ Microsoft Visual C++ Redistributable | **Công cụ → Cài/Cập nhật Visual C++ Runtime…** (hoặc `render3d-cli tools vcredist`), rồi bấm **Dựng 3D** |
| "Không xác thực được chứng chỉ HTTPS" / "Không kết nối được Internet" khi tải công cụ | Ngày giờ máy sai, proxy/tường lửa chặn, máy không có Internet | Chỉnh ngày giờ; kiểm tra mạng. Tường lửa cần cho phép `github.com`, `release-assets.githubusercontent.com`, `objects.githubusercontent.com` (công cụ), `aka.ms`, `download.visualstudio.microsoft.com` (Visual C++). Hoặc tải file trên máy khác rồi **Cài từ file đã tải…** (Visual C++: chép `vc_redist.x64.exe` vào thư mục `redist` cạnh `Render3D.exe`) |
| Lỗi mã 0xC0000005 / 0xC000012D giữa chừng | Thiếu RAM/VRAM | Đóng phần mềm khác; chọn chế độ Nhanh/Cân bằng; tăng pagefile của Windows |

Nhật ký chi tiết từng bước: thẻ **Xử lý → Thư mục nhật ký** (file `logs\NN_<bước>.log`). Lỗi phần mềm
được ghi vào `%APPDATA%\Render3D\crash.log`.

## 9. Dòng lệnh (người dùng nâng cao)

Mở PowerShell trong thư mục `D:\Render3D`:

```powershell
.\render3d-cli.exe info                                    # máy, GPU, công cụ
.\render3d-cli.exe check "D:\Anh_hien_vat\Trống đồng"      # kiểm tra ảnh
.\render3d-cli.exe run "D:\Anh_hien_vat\Trống đồng" --preset balanced --size-cm 60 --export glb,obj
.\render3d-cli.exe batch "D:\Anh_hien_vat" --preset fast --masks
.\render3d-cli.exe resume trong-dong                       # chạy tiếp dự án dở dang
.\render3d-cli.exe list                                    # liệt kê dự án
.\render3d-cli.exe tools status                            # công cụ, GPU, Visual C++ Runtime
.\render3d-cli.exe tools vcredist                          # cài/cập nhật Visual C++ Runtime (cần quyền quản trị)
```

Ctrl+C để dừng (chạy tiếp được bằng `resume`).

## 10. Dữ liệu được lưu ở đâu

| Nội dung | Vị trí |
|---|---|
| Dự án (ảnh đã chuẩn hóa, file trung gian, kết quả) | `<thư mục làm việc>\projects\<tên-không-dấu>\` |
| Kết quả | `...\<tên-không-dấu>\output\` |
| Cài đặt, mô hình AI tách nền, nhật ký lỗi | `%APPDATA%\Render3D\` |
| Công cụ COLMAP/OpenMVS | `D:\Render3D\tools\` |

Ảnh gốc của bạn **không bao giờ bị sửa hay xóa** — phần mềm chỉ đọc và tạo bản sao đã chuẩn hóa.
