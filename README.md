# Chạy chấm thử Kaggle Agent Harness trên GitHub Codespaces (miễn phí)

Repo này để chạy bản chấm thử bộ đề PLE bằng máy ảo miễn phí của GitHub
(Codespaces) — máy của bạn không cần cài gì cả, chỉ cần trình duyệt.

## Chuẩn bị 1 lần duy nhất (quan trọng, làm trước)

Codespaces tự tắt sau một lúc không dùng. Hãy nới thời gian chờ lên tối đa
để nó không tắt giữa chừng khi đang chạy:

1. Bấm vào ảnh đại diện GitHub của bạn (góc phải trên) -> **Settings**.
2. Ở cột trái, tìm mục **Codespaces**.
3. Tìm **Default idle timeout**, đặt thành **240 minutes** rồi lưu.

## Bước 1: Tạo Codespace

1. Mở trang repo **kaggle-agent-harness** của bạn trên GitHub.
2. Bấm nút **Code** màu xanh lá -> chọn tab **Codespaces**.
3. Bấm **Create codespace on main**.
4. Nếu được chọn cấu hình máy: bấm dấu **...** (hoặc **New with options**)
   rồi chọn máy **4-core / 16 GB RAM**. Đừng chọn máy 2-core, sẽ thiếu RAM.
5. Đợi máy ảo khởi động: lần đầu mất vài phút, khi thấy dòng chữ
   **"Sẵn sàng!"** trong cửa sổ thiết lập là xong.

## Bước 2: Chạy

1. Trong màn hình soạn thảo vừa mở, vào menu **Terminal -> New Terminal**.
2. Gõ đúng dòng này rồi bấm Enter:

   ```
   bash start.sh
   ```

3. Script sẽ tự làm hết: giải nén gói, kiểm tra Docker, cài công cụ,
   tải bộ đề (khoảng 955 MB), chạy thử 3 bài trước, đạt mới chạy tiếp
   toàn bộ 29 bài. Mọi thứ hiện ra đều được ghi lại vào file log.

## Bước 3: Đợi chạy xong và gửi kết quả về

- **Giữ nguyên tab trình duyệt đang mở** trong lúc nó chạy. Chạy đủ 29 bài
  có thể mất nhiều giờ. Codespaces miễn phí cho khoảng **30 giờ/tháng** ở
  cấu hình máy này, nên đừng mở máy ảo chơi khi không chạy chấm thử.
- Nếu nó bị dừng giữa chừng (hết giờ, tắt tab, mất mạng...): cứ mở lại
  Codespace đó, mở Terminal và chạy lại **`bash start.sh`** — nó tự chạy
  tiếp phần còn dở, không phải làm lại từ đầu.
- Khi chạy xong (thấy chữ **XONG**), tải kết quả về: ở cột file bên trái,
  tìm thư mục **`work/pc-package/results/`**, bấm chuột phải vào nó ->
  **Download**, rồi gửi thư mục đó cho Muse.
- Nếu script báo **DỪNG** kèm lỗi: mở file log mới nhất trong thư mục
  `work/pc-package/results/` (tên dạng `run-....log`), tải về gửi cho
  Muse, hoặc chụp màn hình Terminal gửi cũng được.

## Cảnh báo — đọc kỹ

- Repo này phải để **PRIVATE** (riêng tư) tuyệt đối: trong gói
  `pc-package.zip` có chứa **khóa Hugging Face và khóa Gemini của bạn**.
  **Không bao giờ** chuyển repo sang Public, không chia sẻ link repo
  cho bất kỳ ai.
- **Đừng xóa Codespace** trước khi đã tải thư mục `results/` về và gửi
  cho Muse — xóa Codespace là mất hết kết quả đã chạy.
