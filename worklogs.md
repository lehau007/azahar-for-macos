# Worklog: renderer Metal cho Azahar trên Apple Silicon

Giai đoạn: 26–27/11/2026. Kế hoạch và quy tắc chi tiết: [docs/metal-renderer/PLAN.md](docs/metal-renderer/PLAN.md).

## 1. Trạng thái hiện tại

- Toàn bộ code đã nằm trên nhánh `metal-renderer`. Không còn nhánh nào chưa merge, không có stash.
- **Chưa push** (nhánh chưa có upstream). `master` giữ nguyên, `metal-renderer` đi trước `master`, không tụt commit nào.
- Renderer chạy được: Pokemon Ultra Sun boot và chạy từ màn tiêu đề đến màn đặt tên trên Metal.
- Test trên code cuối (commit `c1e78a39f`, trước file này):
  - Test Metal: **115/115 pass**, kể cả khi bật Metal API + GPU validation.
  - Test sẵn có của dự án: **64 pass, 5 skip**.
- Máy dùng để làm: Apple M1 Pro, macOS 15.7.

## 2. Cách build và chạy

### Test

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DENABLE_QT=OFF -DENABLE_METAL=ON -DENABLE_TESTS=ON -DENABLE_ROOM=OFF
ninja -C build tests
cd build && ./bin/Release/tests "[metal]"        # test Metal
cd build && ./bin/Release/tests "exclude:[metal]" # test sẵn có
```

### Ứng dụng có giao diện

```sh
cmake -S . -B build-qt -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DENABLE_QT=ON -DENABLE_METAL=ON -DENABLE_FFMPEG=OFF -DENABLE_WEB_SERVICE=OFF
cmake --build build-qt --target citra_meta
build-qt/bin/Release/azahar.app/Contents/MacOS/azahar
```

Chọn **Metal** ở Settings → Graphics → Graphics API.

> **Sao lưu `~/Library/Application Support/Azahar` trước khi mở.** Bản build này dùng chung
> save và cấu hình với Azahar sẵn có trên máy.

### Chạy game không cửa sổ (để so sánh và đo)

```sh
cd build
METAL_GAME_ROM=<đường dẫn ROM> METAL_GAME_USER=<thư mục trống> METAL_GAME_OUT=<thư mục ảnh> \
  ./bin/Release/tests "Run a game headless"
```

Biến tuỳ chọn: `METAL_GAME_API=metal|software`, `METAL_GAME_FRAMES`, `METAL_GAME_SHOT_EVERY`,
`METAL_GAME_SCALE`, `METAL_GAME_NEAREST=1`. Công cụ tự bấm A định kỳ. Cùng một backend chạy hai
lần cho ảnh giống hệt nhau.

## 3. Những gì đã làm

### Cách làm

Viết test so sánh đầu ra trước (oracle là software renderer của dự án), chia từng nhóm test cho
subagent chạy trong worktree riêng, sau đó chạy lại test và review diff rồi mới merge.

### Phase 0: khung dự án

- Thêm `GraphicsAPI::Metal` và cờ CMake `ENABLE_METAL` (cần `ENABLE_VULKAN` vì dùng lại bộ sinh
  shader SPIR-V).
- Thêm hai phụ thuộc: **metal-cpp** (tải lúc cấu hình, khoá bằng SHA-256) và submodule
  **SPIRV-Cross**.
- Header và stub cho mọi thành phần, harness so sánh, test T0–T7.
- Sửa một chỗ treo có sẵn trong `common/thread_worker.h` (mất tín hiệu đánh thức khi huỷ
  `StatefulThreadWorker`).

### Phase 1–3: renderer (`src/video_core/renderer_metal/`, khoảng 6.700 dòng)

| Phần | Nội dung | Test |
|---|---|---|
| Hạ tầng (A) | device, scheduler theo timeline, stream buffer | T1 (14) |
| Texture (B) | surface cache, chuyển định dạng, blit, reinterpret | T2 (5), T3 (12) |
| Shader (C) | SPIR-V/GLSL → MSL, cache pipeline | T4 (6) |
| Hiển thị (G) | LCD, layout, screenshot, `CAMetalLayer` | T7 (7) |
| Đường vẽ (D) | vertex shader phần cứng, depth/stencil/blend | T5 core (26), pipeline (8), T6 (9) |
| Texture + TEV (E) | mọi định dạng, wrap/border, cube, TEV số nguyên | T5 tex (9) |
| Hiệu ứng (F) | lighting, fog, proctex, shadow | light (4), fog (1), proctex (1), shadow (2) |

Số trong ngoặc là số test case. T0 (11) kiểm tra chính harness.

### Phase 4: chạy game thật

- Thêm tuỳ chọn Metal vào giao diện Qt.
- Viết công cụ chạy game không cửa sổ (`src/tests/video_core/metal/t8_game_run.cpp`).
- Chạy Pokemon Ultra Sun 5400 khung và so từng mốc với software renderer.
- Mở ứng dụng thật với Metal validation: không có lỗi, log xác nhận đã vẽ lên `CAMetalLayer`.

## 4. Lỗi đã tìm và sửa

### Màn hình xám cả phiên chơi (lỗi nặng nhất, `9ce6d4d32`)

- **Triệu chứng:** thỉnh thoảng cả phiên chỉ hiện màu xoá nền của game. Log giống hệt lượt bình
  thường, không có lỗi GPU.
- **Nguyên nhân:** `ShaderSetup::uniforms` trong code **gốc** của dự án không được khởi tạo. Rác
  trong các uniform kiểu `bool` làm cờ `uniforms_dirty` mang giá trị không phải 0 hay 1, nên
  uniform của vertex shader không bao giờ được nạp lên GPU.
- **Sửa:** `Uniforms uniforms{};`, kèm test `[shader_setup]` (fail trước khi sửa, pass sau khi
  sửa).
- Lỗi này cũng từng làm software renderer kẹt giữa chừng.
- **Mẹo:** gặp lỗi chập chờn thì chạy với `MallocScribble=1`, loại lỗi này sẽ xảy ra đều đặn.

### Lỗi phát hiện khi review, test không bắt được

- Kích thước framebuffer LCD do game ghi không được giới hạn, có thể tràn số và ghi quá buffer
  (`ee6fdd590`).
- Bản sao texture dùng khi vừa vẽ vừa đọc không được tạo lại khi surface đổi kích thước
  (`fb320c0c3`).

## 5. Thay đổi vào code ngoài renderer Metal

| File | Thay đổi |
|---|---|
| `pica/shader_setup.h` | sửa lỗi uniform chưa khởi tạo (ảnh hưởng mọi backend) |
| `common/thread_worker.h` | sửa treo khi huỷ thread worker (ảnh hưởng mọi backend) |
| `shader/generator/glsl_fs_shader_gen.*`, `glsl_shader_gen.*` | đường riêng cho Metal: trộn màu trong shader, depth, lưới đỉnh, wrap/border, TEV số nguyên |
| `pica_fs_config.h`, `shader_gen.h`, `profile.h` | thêm trường chỉ Metal dùng, bằng 0 với GL/Vulkan |
| `spv_fs_shader_gen.cpp` | `CopyInverted` cho Metal |
| `citra_qt/*`, `common/settings.*`, `video_core.cpp`, CMake | đăng ký và chọn backend Metal |

**Cần xem xét:** theo thiết kế, output shader cho OpenGL và Vulkan không đổi. Agent E đã so mã
fragment shader sinh ra với 6144 cấu hình, các phần còn lại chỉ kiểm tra bằng cách đọc code.
OpenGL và Vulkan **vẫn build được nhưng chưa được chạy thử** sau các thay đổi này.

## 6. Những điểm cần xem xét lại

### 6.1 Lỗi và khác biệt còn mở (ưu tiên cao)

1. **Quả Poké Ball (khung 2400):** đỏ trên Metal, hồng nhạt trên software (kênh G và B của
   software cao hơn khoảng 80). Lọc texture không phải nguyên nhân. Chưa tìm ra lệnh vẽ gây ra,
   **chưa biết bên nào đúng**.
2. **Màn tiêu đề (khung 300):** còn khoảng 1,1% pixel lệch hơn 16/255 dù đã ép lọc nearest. Chưa
   điều tra.
3. **Giật do biên dịch shader:** lần đầu có khung đứng tới khoảng 1,4 giây; khi macOS đã cache
   thì tối đa khoảng 125 ms. Shader đang biên dịch đồng bộ, chưa có cache của riêng emulator.

### 6.2 Chưa được kiểm chứng

- **Hình trong cửa sổ thật:** chỉ xác nhận qua log, chưa nhìn tận mắt. Điều khiển, đổi kích
  thước cửa sổ, toàn màn hình, cửa sổ phụ: chưa thử.
- **Game:** mới chạy đoạn mở đầu của một game. Đi ngoài bản đồ, trận đấu, game khác: chưa chạy.
- **Hiệu năng cảnh nặng:** chưa đo. Đoạn mở đầu chạy không giới hạn đạt vài trăm đến hơn 1000
  khung/giây (không cửa sổ).
- **Có code nhưng không có test:** chế độ 3D (anaglyph, interlaced, side-by-side, cardboard),
  custom normal map, vừa vẽ vừa đọc một texture, shadow cube, resolution scale cao trong game
  thật. Cube map chỉ test với RGBA8.

### 6.3 Chưa hiện thực

- MSAA (vẽ không khử răng cưa, có ghi cảnh báo).
- Bộ lọc texture nâng cao (Anime4K, ...) và shader hậu kỳ: cài đặt không có tác dụng (suy ra từ
  code, chưa thử).
- Cache shader trên đĩa, biên dịch shader bất đồng bộ.
- Gas mode, ghi video, shadow rendering trên GPU không có raster order groups.
- Draw có geometry shader đi đường vertex shader bằng CPU.

### 6.4 Test đã nới hoặc đổi: nên soát lại

Mỗi thay đổi đều đối chiếu với code software renderer trước khi sửa.

| Thay đổi | Lý do |
|---|---|
| Depth D24 nội suy: dung sai 4 → **48** đơn vị (trên 16,7 triệu) | bias của luật tô tam giác lọt vào phép nội suy depth của software, lệch tới khoảng 31 |
| Depth phẳng ở T6: khớp tuyệt đối → lệch 1 | nhiễu float rồi cắt cụt |
| Màu đúng 0.5 đổi thành `128/255` | 127.5 làm tròn được cả hai phía |
| Gradient RGB5A1: cho 1% pixel lệch | alpha 1-bit lật tại đường alpha = 0.5 |
| Chuyển đổi RGB565/RGB5A1 ở T3: dung sai 9 | một bước 5-bit giãn thành 8 hoặc 9 |
| Harness đặt `flip = 1`, thêm test riêng cho `flip = 0` | software bỏ qua bit lật |
| Shadow map: so theo (depth 24-bit, cường độ) thay vì từng byte, depth cho lệch 48 | vài đơn vị depth tràn sang byte kế |
| Shadow sampling: đưa `w` vào vị trí đỉnh | tránh lấy mẫu giữa hai texel (software không lọc PCF) |
| Wrap với toạ độ âm: so với mô hình `floor` trên CPU | software làm tròn về 0 |
| Sửa ảnh kỳ vọng của test mipmap | lỗi trong test |
| TEV: **siết** từ lệch 2 hoặc 4 xuống khớp tuyệt đối | TEV trên Metal tính số nguyên |

Dung sai của lighting và proctex vẫn là **giá trị ước lượng ban đầu**, chưa đo lại để siết.

### 6.5 Giới hạn của oracle (software renderer)

- Không lọc bilinear hay mipmap: hai phần này so với mô hình CPU.
- Không lọc PCF cho shadow.
- Làm tròn toạ độ texture âm về phía 0. Metal làm tròn xuống giống backend OpenGL và Vulkan.
  **Chưa biết phần cứng 3DS thật làm thế nào**; nếu thấy lệch một texel ở viền, xem chỗ này.
- Hàm lấy khung hình ra màn hình dùng `pixel_stride - x`, có vẻ lệch một pixel (nhận thấy khi đọc
  code, chưa test). Công cụ chạy game tự đọc framebuffer nên không bị ảnh hưởng.
- Giống software không có nghĩa là giống máy thật. Chưa so với phần cứng hay Vulkan.

### 6.6 Quyết định thiết kế đổi tốc độ lấy độ chính xác

- Blending và logic op tính trong fragment shader (đọc pixel hiện tại bằng framebuffer fetch).
- Depth được cắt cụt trong shader.
- Đỉnh được làm tròn về lưới 1/16 pixel (không áp dụng cho đỉnh do GPU tạo ra khi clip).
- Mọi fragment shader trừ shadow đi qua GLSL → glslang → SPIRV-Cross, có thể là một phần nguyên
  nhân giật.
- Tắt fast math khi biên dịch MSL.

Khi tối ưu hiệu năng, đây là những chỗ nên đo trước.

### 6.7 Rủi ro nhỏ đã ghi nhận

- Hiếm khi: bảng LUT của lighting có thể bị ghi đè trước khi GPU đọc, nếu việc upload vertex làm
  submit command buffer ngay sau khi nạp LUT. Chưa tái hiện được.
- Texture RGB565/RGB5A1 lọc linear không được giãn bit như phần cứng (sai dưới 1 đơn vị).
- Vừa vẽ vừa đọc texture sẽ copy cả texture ở mỗi lần vẽ, có thể chậm.

### 6.8 Nghi vấn trong code gốc do subagent báo (chưa tự kiểm chứng, chưa sửa)

- `spv_fs_shader_gen.cpp`: `OpFMix` sai kiểu với proctex lọc mipmap-linear (Metal đi đường GLSL
  nên không bị, Vulkan có thể bị).
- TEV stage 0: nguồn alpha `Previous` được bộ sinh shader thay bằng source 3, software không làm
  vậy.

### 6.9 Môi trường build và ứng dụng

- Phải tắt FFmpeg và web service vì header Homebrew đè lên `fmt` và OpenSSL đi kèm dự án. Bản
  build này **không ghi được video và không có tính năng online**.
- Bundle `.app` chỉ chạy tại chỗ (chữ ký không đầy đủ, Qt nằm trong `build-qt/`). Chạy file nhị
  phân trực tiếp; lệnh `open` chưa thử.
- Ứng dụng không thoát khi nhận SIGTERM (`kill`).
- Cấu hình lưu `graphics_api=3`; bản Azahar chính thức có thể không hiểu giá trị này (chưa thử).
- Code chưa được chạy `clang-format` thống nhất.

### 6.10 Ghi chú quy trình

Hai subagent từng bị chế độ auto mode từ chối một thao tác: một lệnh sửa tạm bộ sinh shader để
thử giả thuyết (không thực hiện), và một lệnh `git checkout` để bỏ thay đổi format (agent thay
bằng cách gỡ riêng các đoạn format, diff đã được xem lại).

## 7. Việc nên làm tiếp

1. Chơi thử trong cửa sổ thật, nhất là ngoài bản đồ và trận đấu; ghi lại chỗ hình sai.
2. Giảm giật: biên dịch shader bất đồng bộ và cache shader xuống đĩa.
3. Truy quả Poké Ball (so từng lệnh vẽ giữa hai backend) và màn tiêu đề.
4. Đo hiệu năng cảnh nặng.
5. Thêm test cho các phần ở mục 6.2; đo lại dung sai lighting và proctex.
6. Chạy thử OpenGL và Vulkan để chắc không bị ảnh hưởng.
7. CiTrace replay (T8 theo kế hoạch ban đầu): chưa bắt đầu.

## 8. Dọn dẹp

- Đã xoá 7 worktree của subagent (khoảng 11 GB) và bản build AddressSanitizer tạm.
- Còn 7 branch `worktree-agent-*`, đều đã merge, xoá được khi muốn:
  `git branch --list 'worktree-agent-*' | xargs git branch -d`
- Còn lại `build/` (khoảng 1,1 GB) và `build-qt/` (khoảng 2 GB).
