# room_monitor — 카메라 / YOLO Pose 코드

종합설계과제(낙상 감지) Jetson Orin Nano용 코드입니다.

| 파일 | 설명 |
|---|---|
| `camera_viewer.py` | USB 카메라 뷰어 (cv2.imshow). q/ESC 종료, s 스냅샷 |
| `pose_viewer.py` | YOLO11 Pose 실시간 뷰어 + 녹화 (pose.mp4, raw.mp4, keypoints.jsonl) |
| `bench/pose_bench.py` | YOLO pose 모델별 FPS/자원 벤치마크 |
| `constraints.txt` | torch / torchvision / numpy 버전 고정 |

모델 파일(`models/*.pt`, `.onnx`, `.engine`)은 용량 때문에 저장소에 포함하지 않았습니다.
`ultralytics`로 `yolo11s-pose.pt` 등을 받아 `models/`에 두세요.

실행 예: `DISPLAY=:0 .venv/bin/python pose_viewer.py --model models/yolo11s-pose.pt`
