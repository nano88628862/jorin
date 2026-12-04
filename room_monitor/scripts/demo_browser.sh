#!/usr/bin/env bash
# 시연 전용 브라우저 (2026-12-04). 평소 쓰는 Chromium 과 따로 도는 별도 프로필로 /demo 화면만 전체 화면으로 띄운다.
#   실행:   scripts/demo_browser.sh          (서버가 꺼져 있으면 검출 모드로 먼저 켬)
#   종료:   시연 창에서 Alt+F4   (F11 = 전체 화면 켜기/끄기)
# 프로필: ~/snap/chromium/common/demo-browser (snap Chromium 이 쓸 수 있는 위치). 방문 기록·탭이 평소 브라우저와 섞이지 않는다.
set -u
cd "$(dirname "$0")/.." || exit 1
URL="http://127.0.0.1:${CAM_PORT:-8080}/demo"
PROFILE="$HOME/snap/chromium/common/demo-browser"

# 젯슨 모니터(:0)에 띄우기 (SSH·VS Code 터미널에서 실행해도 모니터에 뜨도록)
export DISPLAY="${DISPLAY:-:0}"
[ -z "${XAUTHORITY:-}" ] && [ -f "/run/user/$(id -u)/gdm/Xauthority" ] && export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"

if ! curl -sf -m 2 "http://127.0.0.1:${CAM_PORT:-8080}/health" >/dev/null; then
  echo "서버가 꺼져 있어 검출 모드로 켭니다..."
  scripts/cam.sh start detect || { echo "서버 시작 실패 — scripts/cam.sh log 50 으로 확인"; exit 1; }
fi

if pgrep -u "$(id -u)" -f -- "--user-data-dir=$PROFILE" >/dev/null; then
  echo "시연 브라우저가 이미 열려 있습니다 (창을 앞으로 가져오려면 작업 표시줄에서 선택)"; exit 0
fi

mkdir -p "$PROFILE"
read -r W H < <(xrandr 2>/dev/null | awk '/\*/{split($1,s,"x"); print s[1], s[2]; exit}')
setsid nohup /snap/bin/chromium --user-data-dir="$PROFILE" --app="$URL" \
  --start-fullscreen --window-position=0,0 --window-size="${W:-1920},${H:-1080}" \
  --no-first-run --no-default-browser-check --disable-translate --disable-features=Translate \
  --password-store=basic --autoplay-policy=no-user-gesture-required \
  >/dev/null 2>&1 < /dev/null &
echo "시연 브라우저 실행: $URL (전체 화면, 나가기 Alt+F4 / 전체 화면 해제 F11)"
