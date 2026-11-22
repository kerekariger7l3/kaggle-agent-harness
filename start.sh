#!/usr/bin/env bash
# Điểm bắt đầu duy nhất trong GitHub Codespaces.
# Việc nó làm: giải nén pc-package.zip vào ./work (nếu chưa giải nén),
# chép bản chạy riêng cho Codespaces vào trong gói, rồi chạy nó.
# Chạy lại bao nhiêu lần cũng an toàn: đã giải nén rồi thì bỏ qua,
# phần tải đề / chạy thử trong gói cũng tự chạy tiếp phần còn dở.
set -uo pipefail

cd "$(dirname "$0")"
ROOT="$PWD"
WORK="$ROOT/work"
PKG="$WORK/pc-package"

if [ ! -f "$PKG/setup-and-run.sh" ]; then
  echo "Đang giải nén pc-package.zip vào thư mục work/ ..."
  mkdir -p "$WORK"
  if command -v unzip >/dev/null 2>&1; then
    unzip -q -o "$ROOT/pc-package.zip" -d "$WORK"
  else
    python3 -m zipfile -e "$ROOT/pc-package.zip" "$WORK"
  fi
fi

if [ ! -f "$PKG/setup-and-run.sh" ]; then
  echo "DỪNG: Giải nén xong mà vẫn không thấy gói chạy (work/pc-package/setup-and-run.sh)."
  echo "Hãy chụp màn hình Terminal gửi cho Muse."
  exit 1
fi

# Chép bản Codespaces (chờ Docker rồi mới chạy) vào trong gói — chép lại
# mỗi lần chạy để luôn dùng bản mới nhất trong repo.
cp "$ROOT/setup-and-run-codespaces.sh" "$PKG/setup-and-run-codespaces.sh"

cd "$PKG"
exec bash setup-and-run-codespaces.sh
