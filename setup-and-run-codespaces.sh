#!/usr/bin/env bash
# Bản chạy riêng cho GitHub Codespaces — file này được start.sh chép vào
# trong thư mục pc-package/ đã giải nén rồi chạy tại đó.
#
# Khác biệt duy nhất so với bản gốc: trong Codespaces, Docker chạy kiểu
# "docker-in-docker" nên lúc mới mở/tạo Codespace, Docker có thể cần vài
# giây tới vài phút mới sẵn sàng. Script này CHỜ Docker (tối đa 5 phút)
# thay vì báo lỗi ngay như bản gốc (bản gốc còn ghi nhầm là "cài Docker
# Desktop" — trong Codespaces không cần và không cài được Docker Desktop).
# Khi Docker đã sẵn sàng, nó chuyển thẳng sang script gốc setup-and-run.sh
# để toàn bộ quy trình chấm thử chỉ có 1 bản duy nhất.
set -uo pipefail

cd "$(dirname "$0")"

if ! command -v docker >/dev/null 2>&1; then
  echo "DỪNG: Không thấy Docker trong Codespace này."
  echo "Hãy xóa Codespace này, tạo lại từ đầu, và báo cho Muse nếu vẫn lỗi."
  exit 1
fi

echo "Đang chờ Docker trong Codespace sẵn sàng..."
for i in $(seq 1 60); do
  if docker info >/dev/null 2>&1; then
    echo "Docker đã sẵn sàng — bắt đầu chạy bản gốc setup-and-run.sh"
    exec bash "$PWD/setup-and-run.sh"
  fi
  sleep 5
done

echo "DỪNG: Đợi 5 phút mà Docker vẫn chưa sẵn sàng."
echo "Hãy đợi thêm vài phút rồi chạy lại:  bash start.sh"
echo "Nếu vẫn lỗi, chụp màn hình Terminal gửi cho Muse."
exit 1
