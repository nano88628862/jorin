#!/usr/bin/env python3
"""USB 카메라 실시간 뷰어. q/ESC 종료, s 스냅샷 저장."""
import argparse, time
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--dev", default="/dev/video0")
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
a = ap.parse_args()

for attempt in range(5):  # 간헐적으로 첫 open이 실패해서 재시도
    cap = cv2.VideoCapture(a.dev, cv2.CAP_V4L2)
    if cap.isOpened():
        break
    cap.release(); time.sleep(0.5)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
cap.set(cv2.CAP_PROP_FPS, 30)
if not cap.isOpened():
    raise SystemExit(f"카메라를 열 수 없음: {a.dev}")

win = "Camera Viewer"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
cv2.resizeWindow(win, a.width, a.height)
fps, n, t0 = 0.0, 0, time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        print("프레임 읽기 실패"); break
    n += 1
    if time.time() - t0 >= 1.0:
        fps, n, t0 = n / (time.time() - t0), 0, time.time()
    h, w = frame.shape[:2]
    cv2.putText(frame, f"{w}x{h}  {fps:.1f} fps  [q]quit [s]snap", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow(win, frame)
    k = cv2.waitKey(1) & 0xFF
    if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
        break
    if k == ord("s"):
        fn = time.strftime("snap_%Y%m%d_%H%M%S.jpg"); cv2.imwrite(fn, frame); print("saved", fn)
cap.release(); cv2.destroyAllWindows()
