#!/usr/bin/env bash
# Jetson 홈(~/)에서 2025-09-01 이후 수정된 작업 파일 → GitHub(nano88628862/jorin) 자동 저장.
# cron이 10분마다 실행: 대상 파일을 ~/room_monitor_github 로 홈 폴더 구조 그대로 미러링 → 변경 있으면 commit + push.
#
# 올리지 않는 것
#   - 숨김 폴더/파일(.ssh, .cache, .vscode, .venv 등), snap, 설치 파일(*.deb, *.tar.gz, *.vsix, VSCode-linux-x64)
#   - 얼굴이 찍힐 수 있는 카메라 영상/사진: 모든 *.mp4 *.avi *.mkv *.mov,
#     room_monitor·my_project 안의 *.jpg *.png
#   - 낙상 사건 기록·스냅샷: ~/room_monitor/events/ (2026-12-02 추가)
#   - 촬영 데이터 전체: ~/room_monitor/recordings/ (관절 좌표·피험자 정보 등 개인·생체 데이터, 2026-12-02부터 제외)
#   - 레이더 바이탈 기록 radar.jsonl · radar_summary.json (호흡·심박 = 건강 데이터, 2026-12-03 추가)
#   - 95MB 넘는 파일(GitHub 100MB 제한), *.bak.*, *.pid, __pycache__
# 수동 실행: ~/room_monitor/scripts/git_autosync.sh   로그: ~/room_monitor/logs/git_autosync.log
set -u
SINCE="2025-09-01"
REPO="$HOME/room_monitor_github"
LOG="$HOME/room_monitor/logs/git_autosync.log"

mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
exec 9>"/tmp/room_monitor_autosync.lock"
flock -n 9 || exit 0   # 이전 실행이 아직 돌고 있으면 건너뜀

cd "$REPO" || { echo "$(date '+%F %T') 저장소 없음: $REPO"; exit 1; }
LIST=$(mktemp /tmp/autosync_list.XXXXXX)
trap 'rm -f -- "$LIST"' EXIT

# 1) 올릴 파일 목록 (홈 기준 경로, rsync 패턴용으로 /로 시작, 와일드카드 문자는 이스케이프)
find "$HOME" -mindepth 1 \
  \( -path "$HOME/.*" -o -path "$HOME/snap" -o -path "$HOME/installVSCode" -o -path "$REPO" \
     -o -path "$HOME/room_monitor/recordings" \
     -o -path "$HOME/room_monitor/events" \
     -o -path "$HOME/Desktop/VSCode-linux-x64" -o -path "$HOME/Downloads/VSCode-linux-x64" \
     -o -name .venv -o -name __pycache__ -o -name .git -o -name node_modules \) -prune -o \
  -type f -newermt "$SINCE" -size -95M \
  ! -name '*.deb' ! -name '*.tar.gz' ! -name '*.vsix' ! -name '*.snap' ! -name '*.assert' \
  ! -name 'radar.jsonl' ! -name 'radar_summary.json' \
  ! -name '.*' ! -name 'wget-log*' ! -name '*.pyc' ! -name '*.pid' ! -name '*.bak.*' ! -name 'git_autosync.log' \
  ! -iname '*.mp4' ! -iname '*.avi' ! -iname '*.mkv' ! -iname '*.mov' \
  ! \( \( -path "$HOME/room_monitor/*" -o -path "$HOME/my_project/*" \) \
       \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) \) \
  -printf '/%P\n' | sed 's/[][*?\\]/\\&/g' > "$LIST"

# 2) 목록에 있는 파일만 미러링. 목록에서 빠진 파일은 저장소에서도 삭제(--delete-excluded).
#    P = 저장소에만 있는 .git / README.md / .gitignore 보호
rsync -a --delete --delete-excluded --prune-empty-dirs \
  --filter='P /.git/' --filter='P /README.md' --filter='P /.gitignore' \
  --include-from="$LIST" \
  --exclude='/.*' --exclude='/snap/' --exclude='/installVSCode/' --exclude='/room_monitor_github/' \
  --exclude='/room_monitor/recordings/' \
  --exclude='/room_monitor/events/' \
  --exclude='/Desktop/VSCode-linux-x64/' --exclude='/Downloads/VSCode-linux-x64/' \
  --exclude='.venv/' --exclude='__pycache__/' --exclude='.git/' --exclude='node_modules/' \
  --include='*/' --exclude='*' \
  "$HOME/" "$REPO/"

git add -A
if ! git diff --cached --quiet; then
  # 민감 정보가 섞이면 커밋하지 않음 (이 스크립트 자신은 검사 패턴이 들어 있어서 제외)
  if git diff --cached -U0 -- . ':!room_monitor/scripts/git_autosync.sh' | grep -nE '^\+.*(ghp_[A-Za-z0-9]{20,}|github_pat_|BEGIN [A-Z ]*PRIVATE KEY|AKIA[0-9A-Z]{16}|(password|passwd|api_key|secret)[[:space:]]*[=:][[:space:]]*["'"'"'][^"'"'"']{4,})'; then
    echo "$(date '+%F %T') 중단: 민감 정보로 보이는 내용 발견 (위 줄). 커밋하지 않음."
    git reset -q
    exit 1
  fi
  files=$(git diff --cached --name-status | awk '{print $1" "$2}' | head -30)
  n=$(git diff --cached --name-only | wc -l)
  git commit -q -m "자동 저장 $(date '+%F %H:%M') (${n}개 파일)" -m "$files" || exit 1
  echo "$(date '+%F %T') 커밋: $(git log -1 --format=%h) ${n}개 파일"
fi

# 아직 안 올라간 커밋이 있으면 push (이전 push 실패분 포함)
ahead=$(git rev-list --count origin/main..main 2>/dev/null || echo 1)
if [ "$ahead" -gt 0 ]; then
  if git push -q origin main; then
    echo "$(date '+%F %T') push 완료 (${ahead}개 커밋)"
  else
    echo "$(date '+%F %T') push 실패 (다음 실행 때 다시 시도)"
  fi
fi
