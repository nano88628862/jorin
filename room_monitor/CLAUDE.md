# room_monitor (종합설계 낙상 감지) — Jetson 작업 규칙

이 폴더는 Jetson Orin Nano(`/home/jorin/room_monitor`)에 있다. Claude Code가 이 폴더에서 실행되면 **Jetson 위에서 실행되는 것**이므로 명령을 직접(로컬로) 실행한다. ssh로 다시 접속하지 않는다. 사용자에게는 한국어로 답한다.
노트북에서 원격으로 작업하는 방법은 `~/capstone_laptop_kit/CLAUDE.md`에 있다.

## 핵심 정보
- 카메라: Logitech C920 `/dev/video0`. 한 번에 한 프로세스만 사용할 수 있다.
- Python은 반드시 `.venv/bin/python`을 쓴다 (torch 2.8 / ultralytics / TensorRT, `constraints.txt` 고정). 패키지·JetPack·CUDA를 업그레이드하지 않는다.
- 영상 서버는 `127.0.0.1:8080`에서만 열린다(학교 Wi-Fi에 노출 금지, `0.0.0.0`으로 바꾸지 않는다).
- 팀원 파일은 삭제하거나 덮어쓰지 않는다. 수정할 때는 `파일.bak.YYYYmmdd_HHMMSS`로 백업을 먼저 만든다.
- `scripts/git_autosync.sh`가 `~/room_monitor_github`로 복사해서 GitHub에 올린다. 비밀정보를 이 폴더에 두지 않는다.

## 자연어 요청 → 실행
명령을 실행한 뒤 **출력을 확인하고** 성공/실패를 보고한다.

| 요청 | 실행 |
|---|---|
| "검출 모드 켜 줘" | `scripts/cam.sh status`로 확인 → 꺼져 있으면 `scripts/cam.sh start detect`, 일반 모드로 켜져 있으면 `scripts/cam.sh restart detect`, 이미 detect 모드면 그대로 둔다 |
| "카메라 켜 줘" (원본 영상) | `scripts/cam.sh start` |
| "카메라/검출 꺼 줘" | `scripts/cam.sh stop` → `status`로 꺼졌는지 확인 |
| "상태 확인해 줘" | `scripts/cam.sh status` (`/health`: mode, fps, persons, posture, rec) |
| "오류 확인해 줘" | `scripts/cam.sh log 50`, `ls /dev/video*`, `fuser -v /dev/video0` |
| "실행 중인 프로그램 확인해 줘" | `ps -eo pid,etime,pcpu,pmem,cmd --sort=-pcpu | grep -E "python|yolo" | grep -v grep; ss -tlnp` |

서버를 켠 뒤에는 사용자에게 반드시 다음 내용을 안내한다. 포트 전달은 **사용자가 직접** 한다.
- **영상 보기:**
  1. VS Code 하단 **포트(PORTS)** 탭 → **포트 전달** → `8080`을 입력한다.
  2. 포트 탭의 "전달된 주소"(보통 `localhost:8080`)를 브라우저에서 연다.
  - 이미 다른 창이 8080을 쓰고 있으면 VS Code가 8081처럼 다른 로컬 포트를 배정한다. 포트 탭에 표시된 주소를 쓴다.
  - VS Code 없이 볼 때: `ssh -N -L 8080:127.0.0.1:8080 jorin@<젯슨IP>` 후 `http://localhost:8080`
- **포트 전달은 VS Code 창마다 따로 걸린다.** 다른 창(예: `~/my_project`를 연 창)에서 서버를 켰다면 그 창에만 전달이 걸려 있다. 서버는 어느 창에서 켜든 `~/room_monitor`의 같은 프로세스 하나다.

## 알려진 문제
- `myprogram.service`(예전 라인트레이싱 `~/my_project/save_image.py`)가 약 3초마다 크래시·재시작하며 `/dev/video0`을 잠깐씩 잡는다. `cam.sh start`가 최대 8초까지 기다렸다가 카메라를 잡는다. 근본 해결(`sudo systemctl disable --now myprogram.service`)은 사용자 승인을 받은 뒤 사용자가 직접 실행한다.
