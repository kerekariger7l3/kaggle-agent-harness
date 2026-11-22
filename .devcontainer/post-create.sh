#!/usr/bin/env bash
# Chạy đúng 1 lần khi Codespace được tạo mới (postCreateCommand).
# Việc duy nhất: chờ Docker (docker-in-docker) sẵn sàng rồi báo cho người dùng.
# KHÔNG tự chạy bản chấm thử — người dùng tự chạy: bash start.sh
set -uo pipefail

echo "Đang thiết lập Codespace — chờ Docker sẵn sàng (thường dưới 1 phút)..."

for i in $(seq 1 60); do
  if docker info >/dev/null 2>&1; then
    echo
    echo "=== Sẵn sàng! ==="
    echo "Mở Terminal (menu Terminal -> New Terminal) rồi chạy:  bash start.sh"
    exit 0
  fi
  sleep 5
done

echo
echo "Docker chờ hơn 5 phút vẫn chưa sẵn sàng — cứ đợi thêm một chút rồi chạy:  bash start.sh"
echo "(Lệnh start.sh cũng sẽ tự chờ Docker trước khi bắt đầu.)"
