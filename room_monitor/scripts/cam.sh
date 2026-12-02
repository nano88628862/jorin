#!/usr/bin/env bash
# room_monitor 카메라 스트림 제어: start [detect] | stop | restart [detect] | status | log
# 모델 선택: CAM_MODEL=models/yolo11s-pose.pt scripts/cam.sh restart detect  (기본은 .engine 우선, 실패 시 .pt)
# start detect → pose_stream.py (YOLO Pose 검출모드), 그냥 start → camera_stream.py (원본 영상)
# 중복 실행 방지: pid 파일 + 포트 점유 + /dev/video0 사용자 확인
set -u
cd "$(dirname "$0")/.." || exit 1
PORT="${CAM_PORT:-8080}"
DEV="${CAM_DEV:-/dev/video0}"
PIDF="logs/camera_stream.pid"
LOG="logs/camera_stream.log"
mkdir -p logs

running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }

start() {
  if running; then echo "이미 실행 중 (pid $(cat "$PIDF")) → http://127.0.0.1:$PORT"; return 0; fi
  if ss -tln | grep -q "127.0.0.1:$PORT \|0.0.0.0:$PORT \|\*:$PORT "; then
    echo "실패: 포트 $PORT 가 다른 프로세스에 사용 중"; ss -tlnp | grep ":$PORT "; return 1; fi
  # 다른 프로세스가 카메라를 잡고 있으면 최대 8초 대기 (예: 재시작 반복 중인 myprogram.service가 잠깐씩 점유)
  local busy=""
  for _ in $(seq 1 16); do
    busy=$(fuser "$DEV" 2>/dev/null | xargs)
    [ -z "$busy" ] && break
    sleep 0.5
  done
  if [ -n "$busy" ]; then
    echo "실패: $DEV 를 다른 프로세스가 계속 사용 중:"; ps -o pid,etime,cmd -p "${busy// /,}" 2>/dev/null; return 1; fi
  echo "=== $(date '+%F %T') start" >> "$LOG"
  local app=camera_stream.py; [ "${MODE:-}" = detect ] && app=pose_stream.py
  echo "모드: $app" >> "$LOG"
  # CAM_MODEL=models/yolo11s-pose.pt 처럼 지정하면 검출모드 모델 선택 (기본 auto: .engine 시험 → 실패 시 .pt 복구)
  local extra=(); [ "$app" = pose_stream.py ] && [ -n "${CAM_MODEL:-}" ] && extra=(--model "$CAM_MODEL")
  setsid nohup .venv/bin/python -u "$app" --dev "$DEV" --port "$PORT" "${extra[@]}" >> "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  for _ in $(seq 1 60); do
    sleep 0.5
    if ! running; then echo "실패: 프로세스 종료됨. 로그:"; tail -n 15 "$LOG"; rm -f "$PIDF"; return 1; fi
    if curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
      echo "성공: pid $(cat "$PIDF"), http://127.0.0.1:$PORT ($(curl -s -m 2 "http://127.0.0.1:$PORT/health"))"; return 0; fi
  done
  echo "실패: 30초 안에 응답 없음. 로그:"; tail -n 15 "$LOG"; return 1
}

stop() {
  if ! running; then echo "실행 중 아님"; rm -f "$PIDF"; return 0; fi
  # 안전장치: 데이터 수집 촬영 중(rec=on)이거나 시나리오 녹화 중이면 중지·재시작 거부 (FORCE=1 로만 강제)
  if [ "${FORCE:-0}" != 1 ]; then
    local h; h=$(curl -s -m 2 "http://127.0.0.1:$PORT/health" || true)
    if echo "$h" | grep -q "rec=on"; then
      echo "거부: 데이터 수집 촬영 중입니다 (rec=on). 촬영을 끝낸 뒤 다시 실행하세요. 강제: FORCE=1 $0 ${CMD:-stop}"; return 3; fi
    if curl -s -m 2 "http://127.0.0.1:$PORT/api/rec/state" | grep -q '"active": true'; then
      echo "거부: 시나리오 녹화 중입니다. 녹화를 끝낸 뒤 다시 실행하세요. 강제: FORCE=1 $0 ${CMD:-stop}"; return 3; fi
  fi
  local pid; pid=$(cat "$PIDF")
  kill "$pid"
  for _ in $(seq 1 10); do kill -0 "$pid" 2>/dev/null || break; sleep 0.3; done
  kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
  rm -f "$PIDF"; echo "=== $(date '+%F %T') stop" >> "$LOG"
  echo "종료됨 (pid $pid)"
}

status() {
  if running; then echo "실행 중: pid $(cat "$PIDF"), $(curl -s -m 2 "http://127.0.0.1:$PORT/health" || echo '응답 없음')"
  else echo "카메라 스트림: 꺼짐"; fi
  echo "--- $DEV 사용 프로세스"; fuser -v "$DEV" 2>&1 | tail -n +2 || true
  echo "--- 포트 $PORT"; ss -tlnp | grep ":$PORT " || echo "(사용 안 함)"
}

MODE="${2:-}"
case "${1:-status}" in
  start) start ;; stop) CMD=stop stop ;; restart) CMD=restart; stop && start ;; status) status ;;
  log) tail -n "${2:-40}" "$LOG" ;;
  *) echo "usage: $0 start [detect]|stop|restart [detect]|status|log [N]"; exit 2 ;;
esac
