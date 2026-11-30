# jorin — Jetson Orin Nano 작업 모음

Jetson 홈 폴더에서 **2025-09-01 이후 수정된 작업 파일**이 10분마다 자동으로 저장된다
(`room_monitor/scripts/git_autosync.sh`, cron). 폴더 구조는 Jetson 홈(`~/`)과 같다.

| 폴더 | 내용 |
|---|---|
| `room_monitor/` | **종합설계: 낙상 감지** — YOLO11 Pose 검출, 자세 판단, 데이터 수집, 레이더 테스트 |
| `fall_detection/` | 낙상 감지 시스템 모듈 구조(뼈대) |
| `capstone_laptop_kit/` | 노트북 ↔ Jetson 원격 개발 환경 설정 안내 |
| `my_project/` | 스마트카 라인/차선 트레이싱, GPIO·카메라 테스트 |
| `jetsoncode/`, `hello.py` | Jetson 기본 테스트 |
| `Desktop/`, `Downloads/` | 수업 발표 자료(pptx) |
| `Pictures/` | 설치·실행 화면 캡처 |

## room_monitor 주요 파일
| 파일 | 설명 |
|---|---|
| `pose_stream.py` + `web/detect.html` | 검출모드·데이터 수집 화면 (http://localhost:8080, `scripts/cam.sh start detect`) |
| `posture.py` | 1차 자세 판단 규칙 (서기/앉기/쪼그려 앉기/허리 숙이기/눕기) |
| `collect.py` | 수집 프로토콜 · 정답 라벨 저장 |
| `pose_viewer.py`, `camera_viewer.py`, `bench/pose_bench.py` | 팀원 작성: Pose 뷰어·카메라 뷰어·모델 벤치마크 |
| `models/` | YOLO11 pose 가중치 (n/s/m/l .pt, s .onnx/.engine) |
| `recordings/` | 녹화별 관절 데이터(`keypoints.jsonl`)·라벨·요약. **영상(mp4)은 개인정보 때문에 올리지 않음** |

자동 저장에서 제외: 카메라 영상·사진(얼굴), 숨김 폴더(.ssh 등), 설치 파일, 95MB 넘는 파일.
