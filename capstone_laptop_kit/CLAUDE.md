# 종합설계과제 (낙상 감지 시스템) — 노트북 작업공간

이 작업공간은 **노트북(로컬)**이다. 실제 코드와 실행 환경은 원격 **Jetson**(`capstone-jetson`)에 있다.
모든 실행(카메라, Python)은 SSH로 Jetson에서 한다. 노트북에서 Python/카메라를 실행하지 않는다.
사용자에게는 **한국어**로 답한다.

## 1. 프로젝트 목적
영남대 전자공학과 종합설계과제. 카메라(USB 웹캠 + YOLO Pose)와 mmWave 레이더(TI IWR6843ISK)를 함께 써서 실내 낙상을 감지한다.
- **현재 범위:** 원격 개발환경 구성과 카메라 실행·영상 확인까지
- **이후 개발 예정 (지금은 하지 않음):** 낙상 판단 알고리즘, 레이더 연동, GUI, 알림
- 예전 **DOFBOT 프로젝트와는 다른 프로젝트**다. DOFBOT 쪽 SSH/SSH FS 설정은 읽기만 하고 수정하거나 삭제하지 않는다.

## 2. Jetson 환경 (2026-11-30 실측)
| 항목 | 값 |
|---|---|
| 보드 | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super (aarch64) |
| OS | Ubuntu 22.04.5 LTS, kernel 5.15.148-tegra |
| L4T / JetPack | L4T R36.4.7 (JetPack 6.2.x 계열, `nvidia-jetpack` 메타패키지는 설치 안 됨), CUDA 12.6 |
| Python | 시스템 3.10.12 (cv2 4.12.0) / **프로젝트 venv** `~/room_monitor/.venv` (3.10.12) |
| venv 주요 패키지 | opencv-python 4.11.0.86, torch 2.8.0, torchvision 0.23.0, ultralytics 8.4.222, tensorrt 10.3.0, onnx 1.23.2, numpy 1.26.4 (`constraints.txt`로 고정) |
| 네트워크 | 학교 Wi-Fi `wlP1p1s0`, IP **165.229.126.211** (DHCP라 바뀔 수 있음) |
| 계정 | `jorin` (sudo는 비밀번호 필요) |
| 카메라 | Logitech HD Pro Webcam C920 → **`/dev/video0`** (`/dev/video1`은 메타데이터 노드). MJPG 1280×720 / 640×480 @30fps |
| GUI | Jetson에 모니터가 연결되어 GNOME 세션 `:0`이 떠 있음 |

**업그레이드 금지:** Python, CUDA, OpenCV, JetPack, torch를 임의로 업그레이드하거나 재설치하지 않는다. pip 설치는 사용자에게 먼저 묻고, `-c constraints.txt`로 버전을 고정한다.

## 3. SSH 접속
- 별칭: **`capstone-jetson`** (노트북 `~/.ssh/config`, Windows는 `%USERPROFILE%\.ssh\config`)
```
Host capstone-jetson
    HostName 165.229.126.211
    User jorin
    IdentityFile ~/.ssh/id_ed25519_capstone   # 실제로 쓰는 키 경로로 맞출 것
    IdentitiesOnly yes
    ServerAliveInterval 30
    ServerAliveCountMax 3
```
- 연결 확인: `ssh -o BatchMode=yes -o ConnectTimeout=5 capstone-jetson 'hostname; hostname -I'`
  - `BatchMode=yes`를 붙여서 비밀번호 대기로 멈추는 일을 막는다. 실패하면 키 인증이 안 되는 상태다.
- Claude의 Bash 도구는 비밀번호를 입력할 수 없다. 비밀번호가 필요한 작업(키 최초 등록 등)은 사용자에게 터미널에서 직접 실행해 달라고 요청한다.
- 비밀번호와 개인키 내용은 어디에도 기록하지 않는다.

## 4. SSH FS (VS Code 탐색기용)
VS Code 사용자 `settings.json`의 `sshfs.configs` 배열에 항목을 **추가**한다. DOFBOT 항목은 그대로 둔다.
```json
{
  "name": "capstone-jetson",
  "label": "종합설계 Jetson (room_monitor)",
  "host": "165.229.126.211",
  "port": 22,
  "username": "jorin",
  "privateKeyPath": "C:\\Users\\<사용자>\\.ssh\\id_ed25519_capstone",
  "root": "/home/jorin/room_monitor"
}
```
- 사용법: VS Code 왼쪽 SSH FS 아이콘 → `capstone-jetson` → "Add as Workspace folder" 또는 "Connect"
- **Claude Code는 SSH FS 가상 파일시스템(`ssh://capstone-jetson/...`)에 접근할 수 없다.** SSH FS는 VS Code 안에서만 동작하고 노트북 디스크에 마운트되지 않기 때문이다. Claude는 항상 `ssh` / `scp`로 원격 파일을 다룬다.

## 5. room_monitor (Jetson)
절대 경로: **`/home/jorin/room_monitor`** (git 저장소 아님, 팀원이 만듦)
```
room_monitor/
├── camera_viewer.py     # [팀원] USB 카메라 뷰어. cv2.imshow → Jetson 모니터. q/ESC 종료, s 스냅샷
├── pose_viewer.py       # [팀원] YOLO11 Pose 뷰어 (models/yolo11s-pose.engine), imshow
├── radar_test.py        # [팀원] IWR6843ISK 시리얼 연결 테스트 (cfg/iwr6843isk_oob_3d.cfg)
├── bench/pose_bench.py  # [팀원] YOLO pose 모델별 FPS/자원 벤치마크, 결과 bench/out/
├── models/              # yolo11{n,s,m,l}-pose.pt, yolo11s-pose.onnx (.engine은 export로 생성)
├── cfg/                 # 레이더 cfg
├── constraints.txt      # torch 2.8.0 / torchvision 0.23.0 / numpy<2 고정
├── .venv/               # 프로젝트 Python 환경 (반드시 이걸 사용)
├── camera_stream.py     # [추가] MJPEG 스트리밍 서버 (127.0.0.1:8080), 노트북에서 영상 보기용
├── scripts/cam.sh       # [추가] 스트림 start/stop/restart/status/log, 중복 실행·포트 충돌 방지
└── logs/                # [추가] camera_stream.log, camera_stream.pid
```
- 팀원이 작성한 파일은 삭제하거나 덮어쓰지 않는다. 수정이 필요하면 먼저 이유를 설명하고, 백업(`파일.bak.YYYYmmdd_HHMMSS`)을 만든 뒤 수정한다.
- Python 실행은 항상 `cd ~/room_monitor && .venv/bin/python ...`으로 한다.

## 6. 카메라
### 노트북에서 실시간 보기 (권장)
1. 켜기: `ssh capstone-jetson '~/room_monitor/scripts/cam.sh start'` → 출력에 `성공:`이 나와야 한다.
2. 포트 포워딩 (백그라운드 실행): `ssh -N -o ExitOnForwardFailure=yes -L 8080:127.0.0.1:8080 capstone-jetson`
3. 브라우저에서 **http://localhost:8080** 접속 (`/stream`, `/snapshot.jpg`, `/health`)
4. 끄기: `ssh capstone-jetson '~/room_monitor/scripts/cam.sh stop'` 후 포워딩 ssh 프로세스도 종료
- 스트림 서버는 127.0.0.1에만 바인딩한다. 학교 Wi-Fi의 다른 사람은 `165.229.126.211:8080`으로 접근할 수 없다(실측 확인). `--host 0.0.0.0`으로 바꾸지 않는다.
- 상태: `cam.sh status` / 로그: `cam.sh log 50`
- 노트북 8080 포트가 이미 사용 중이면 `-L 18080:127.0.0.1:8080`처럼 로컬 포트만 바꾼다.

### Jetson 모니터에 띄우기 (팀원 원본 코드)
- `ssh capstone-jetson 'cd ~/room_monitor && DISPLAY=:0 .venv/bin/python camera_viewer.py'` (Jetson 모니터 앞에서 q로 종료)
- 원격 종료: `ssh capstone-jetson 'pkill -f camera_viewer.py'`
- 카메라는 한 프로세스만 쓸 수 있다. camera_viewer / pose_viewer / bench / camera_stream은 동시에 실행할 수 없다. 실행 전에 `cam.sh status`로 `/dev/video0`을 누가 쓰는지 확인한다.

### 알려진 문제: myprogram.service
`/etc/systemd/system/myprogram.service`(예전 라인트레이싱 프로젝트 `~/my_project/save_image.py`, 종합설계와 무관)가 enabled + `Restart=always` 상태다. DISPLAY가 없어서 약 3초마다 크래시하고 재시작하며, 그때마다 `/dev/video0`을 잠깐 잡는다.
- `cam.sh start`는 최대 8초까지 카메라가 비기를 기다린 뒤 카메라를 차지한다. 일단 잡고 나면 충돌하지 않는다.
- 근본적으로 해결하려면 사용자 승인 후 Jetson에서 `sudo systemctl disable --now myprogram.service`를 실행한다(비밀번호 필요 → 사용자가 직접 실행). 소유자와 확인하기 전에는 서비스 파일을 삭제하지 않는다.

## 7. 원격 파일 읽기/수정 (Claude 작업 방식)
- 읽기: `ssh capstone-jetson 'cat ~/room_monitor/<파일>'` (긴 파일은 `sed -n '1,200p'`)
- 구조 보기: `ssh capstone-jetson 'cd ~/room_monitor && find . -path ./.venv -prune -o -type f -print | sort'`
- 수정 절차:
  1. 원격 백업: `ssh capstone-jetson 'cp ~/room_monitor/F ~/room_monitor/F.bak.$(date +%Y%m%d_%H%M%S)'`
  2. 로컬로 가져오기: `scp capstone-jetson:room_monitor/F ./.remote/F`
  3. 로컬에서 Edit 도구로 수정한 뒤 diff 확인
  4. 되돌려 보내기: `scp ./.remote/F capstone-jetson:room_monitor/F`
  5. Jetson에서 `.venv/bin/python -m py_compile F`로 문법 확인
- 새 파일은 로컬에서 작성한 뒤 scp로 올린다. 원격에 이미 같은 이름이 있는지 먼저 확인한다.
- `.remote/`는 임시 작업용 복사본이다. 진짜 원본은 항상 Jetson에 있다.
- 사용자는 SSH FS로 같은 파일을 VS Code에서 열 수 있다. 사용자가 수정 중일 수 있으니 덮어쓰기 직전에 원격 파일을 다시 받아서 비교한다.

## 8. 자연어 요청 → 작업 규칙
명령은 Claude가 Bash 도구로 직접 실행하고, **출력을 확인한 뒤** 성공/실패를 보고한다. 실행하지 않은 일을 성공했다고 하지 않는다.

| 사용자 요청 | 수행할 작업 |
|---|---|
| "젯슨 연결해 줘" | `ssh -o BatchMode=yes -o ConnectTimeout=5 capstone-jetson 'hostname; hostname -I; uptime'` → 실패하면 §10 |
| "젯슨 연결 상태 확인해 줘" | 위 명령 + `ssh capstone-jetson 'df -h / | tail -1; free -h | sed -n 2p; ~/room_monitor/scripts/cam.sh status'` (가능하면 `tegrastats --interval 1000` 1회) |
| "room_monitor 열어 줘" | §7의 구조 보기 명령으로 파일 목록을 보여 준다. 탐색기에서 열려면 SSH FS → `capstone-jetson` 연결을 사용자에게 안내한다(VS Code UI 조작은 사용자가 함) |
| "젯슨 카메라 켜 줘" | `ssh capstone-jetson '~/room_monitor/scripts/cam.sh start'` |
| "카메라 영상 보여 줘" | 스트림이 꺼져 있으면 켠다 → 포트 포워딩을 백그라운드로 실행 → `curl -s localhost:8080/health`로 확인 → http://localhost:8080 안내. 필요하면 `curl -s -o snap.jpg localhost:8080/snapshot.jpg`로 받아서 이미지로 보여 준다 |
| "젯슨 카메라 꺼 줘" | `ssh capstone-jetson '~/room_monitor/scripts/cam.sh stop'` + 노트북의 8080 포워딩 ssh 프로세스 종료 + `cam.sh status`로 꺼졌는지 확인 |
| "젯슨에서 이 코드 실행해 줘" | 로컬 파일이면 scp로 올린 뒤(덮어쓰기 주의) `ssh capstone-jetson 'cd ~/room_monitor && timeout <N> .venv/bin/python <파일>'`. 오래 걸리면 `nohup ... > logs/<이름>.log 2>&1 &`로 실행하고 로그를 확인한다. GUI(imshow) 코드는 `DISPLAY=:0`을 붙인다. 카메라를 쓰는 코드면 먼저 스트림을 끈다 |
| "젯슨 오류 확인해 줘" | `cam.sh log 50`, 최근 실행한 로그, `journalctl --user -n 50`, `dmesg`는 권한이 필요할 수 있음. `ls /dev/video*`, `v4l2-ctl --list-devices`, `nvidia-smi` 대신 `tegrastats` |
| "현재 실행 중인 프로그램 확인해 줘" | `ssh capstone-jetson 'ps -eo pid,etime,pcpu,pmem,cmd --sort=-pcpu | grep -E "python|yolo|gst" | grep -v grep; fuser -v /dev/video0; ss -tlnp'` |

**원칙**
- sudo, systemd, apt, 네트워크 설정을 바꿀 때는 먼저 설명하고 승인을 받는다(sudo 비밀번호는 사용자가 직접 입력).
- 학교 네트워크 정책을 우회하지 않는다(외부 터널링 서비스, 0.0.0.0 공개 바인딩 금지).
- 다른 사람이 실행한 프로세스(예: `yolo export`)는 사용자 확인 없이 종료하지 않는다.
- VS Code UI 조작이나 물리적인 작업(케이블, 카메라 위치)만 사용자에게 요청한다.

## 9. SSH 키 인증 상태
- Jetson `~/.ssh/authorized_keys`에는 현재 `ssh-ed25519 ... leechangmin@DESKTOP-IRLLUA6` 키 1개가 있다(2026-11-30 확인).
- 노트북 공개키가 이것과 같으면 그 키를 `IdentityFile`로 쓴다. 다르면 종합설계 전용 키 `~/.ssh/id_ed25519_capstone`을 새로 만들어 등록한다. 기존 키는 덮어쓰지 않는다.

## 10. IP 변경 / 재연결 / 문제 해결
| 증상 | 조치 |
|---|---|
| `Connection timed out` / `No route to host` | Jetson IP가 바뀌었을 가능성. Jetson 모니터에서 `hostname -I` 확인(또는 팀원에게 문의) → 노트북 `~/.ssh/config`의 `HostName`과 SSH FS `host` **두 곳 모두** 수정 → 이 파일 §2·§3·§4의 IP도 업데이트. 노트북과 Jetson이 같은 Wi-Fi에 있는지 확인 |
| `Permission denied (publickey,password)` | `ssh -v capstone-jetson`으로 어떤 키를 시도하는지 확인. `IdentityFile` 경로, authorized_keys 등록 여부 확인 |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | Jetson을 다시 설치했거나 IP를 다른 기기가 받았을 수 있음. 원인을 확인한 뒤 사용자 승인을 받고 `ssh-keygen -R <IP>` 실행 |
| `cam.sh start` → "다른 프로세스가 계속 사용 중" | 출력된 프로세스 확인. 팀원 프로그램이면 사용자에게 묻는다. myprogram.service면 §6 참고 |
| `cam.sh start` → "포트 8080 사용 중" | `ss -tlnp | grep :8080`로 확인 → `CAM_PORT=8081 cam.sh start`로 실행하고 포워딩도 8081로 맞춘다 |
| 카메라 open 실패 / `/dev/video0` 없음 | `ls /dev/video*`, `v4l2-ctl --list-devices`. USB를 다시 꽂아 달라고 요청(물리 작업) → 번호가 바뀌면 `CAM_DEV=/dev/videoN` |
| 브라우저에서 영상 안 보임 | Jetson `cam.sh status`가 ok인지 → 노트북 포워딩 ssh가 살아 있는지 → `curl localhost:8080/health` |
| 영상이 끊김 | Wi-Fi 대역폭 문제. `camera_stream.py --max-fps 10 --quality 60` 또는 `--width 640 --height 480`(cam.sh 수정 대신 직접 실행해도 됨) |
| SSH FS 연결 실패 | SSH FS 출력 로그 확인, `privateKeyPath`와 `host` 확인. 터미널 `ssh capstone-jetson`이 되는지부터 확인 |
