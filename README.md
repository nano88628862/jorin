# room_monitor — 낙상 감지 (Jetson Orin Nano)

종합설계과제. USB 카메라 + YOLO11 Pose로 자세를 판단하고 쓰러짐을 감지한다.
Jetson `~/room_monitor`의 코드가 10분마다 이 저장소로 자동 저장된다 (`scripts/git_autosync.sh`).

| 파일 | 설명 |
|---|---|
| `camera_viewer.py` | USB 카메라 뷰어 (cv2.imshow) |
| `pose_viewer.py` | YOLO11 Pose 실시간 뷰어 + 녹화 |
| `bench/pose_bench.py` | YOLO pose 모델별 FPS/자원 벤치마크 |
| `radar_test.py`, `cfg/` | IWR6843ISK 레이더 연결 테스트 / 설정 |
| `camera_stream.py` | 원본 영상 MJPEG 스트리밍 |
| `pose_stream.py` | 검출모드 + 데이터 수집 서버 (http://localhost:8080) |
| `posture.py` | 1차 자세 판단 규칙 (서기/앉기/쪼그려 앉기/허리 숙이기/눕기) |
| `collect.py` | 데이터 수집 프로토콜 · 정답 라벨 저장 |
| `web/detect.html` | 수집 화면 |
| `scripts/cam.sh` | 스트림 켜기/끄기 (`start detect`로 검출모드) |
| `constraints.txt` | torch / torchvision / numpy 버전 고정 |

올리지 않는 것: 모델 가중치(`models/`), 녹화 영상·관절 데이터(`recordings/`), 로그, 5MB 넘는 파일.
