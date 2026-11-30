#!/usr/bin/env bash
# room_monitor 코드 → GitHub(nano88628862/jorin) 자동 저장.
# cron이 10분마다 실행: 코드 파일만 ~/room_monitor_github 로 복사 → 변경 있으면 commit + push.
# 올리지 않는 것: .venv, models(가중치), recordings(얼굴이 찍힌 영상·관절 데이터), logs, bench/out, 이미지/영상, *.bak.*
# 수동 실행: ~/room_monitor/scripts/git_autosync.sh   로그: ~/room_monitor/logs/git_autosync.log
set -u
SRC="$HOME/room_monitor/"
REPO="$HOME/room_monitor_github"
LOG="$HOME/room_monitor/logs/git_autosync.log"
MAX_SIZE=5M   # 이보다 큰 파일은 올리지 않음

mkdir -p "$(dirname "$LOG")"
exec >>"$LOG" 2>&1
exec 9>"/tmp/room_monitor_autosync.lock"
flock -n 9 || exit 0   # 이전 실행이 아직 돌고 있으면 건너뜀

cd "$REPO" || { echo "$(date '+%F %T') 저장소 없음: $REPO"; exit 1; }

# 코드 파일만 미러링. P = 저장소 쪽에만 있는 파일 보호(.git, README, .gitignore)
rsync -a --delete --prune-empty-dirs --max-size="$MAX_SIZE" \
  --filter='P .git/' --filter='P README.md' --filter='P .gitignore' \
  --exclude='.venv/' --exclude='models/' --exclude='recordings/' --exclude='logs/' \
  --exclude='bench/out/' --exclude='__pycache__/' --exclude='*.bak.*' \
  --include='*/' \
  --include='*.py' --include='*.sh' --include='*.html' --include='*.css' --include='*.js' \
  --include='*.md' --include='*.txt' --include='*.cfg' --include='*.json' --include='*.yaml' --include='*.yml' \
  --exclude='*' \
  "$SRC" "$REPO/"

git add -A
if ! git diff --cached --quiet; then
  # 민감 정보가 섞이면 커밋하지 않음
  if git diff --cached -U0 -- . ':!scripts/git_autosync.sh' | grep -nE '^\+.*(ghp_[A-Za-z0-9]{20,}|github_pat_|BEGIN [A-Z ]*PRIVATE KEY|AKIA[0-9A-Z]{16}|(password|passwd|api_key|secret)[[:space:]]*[=:][[:space:]]*["'"'"'][^"'"'"']{4,})'; then
    echo "$(date '+%F %T') 중단: 민감 정보로 보이는 내용 발견 (위 줄). 커밋하지 않음."
    git reset -q
    exit 1
  fi
  files=$(git diff --cached --name-status | awk '{print $1" "$2}' | head -20)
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
