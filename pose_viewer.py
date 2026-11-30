#!/usr/bin/env python3
"""YOLO Pose 실시간 뷰어 (젯슨 모니터에 cv2.imshow) + 녹화.
관절/스켈레톤 + FPS 표시, q 또는 ESC 종료, s 스냅샷 저장.
녹화(기본 켜짐): recordings/<시각>/ 에
  pose.mp4        관절이 그려진 영상
  raw.mp4         원본 카메라 영상 (나중에 다른 모델로 재분석용)
  keypoints.jsonl 프레임별 사람 박스/17개 관절 좌표(x,y,conf)
사용: DISPLAY=:0 .venv/bin/python pose_viewer.py [--model models/yolo11s-pose.pt] [--no-record]
"""
import argparse, json, os, threading, time
import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="models/yolo11s-pose.pt")
ap.add_argument("--dev", default="/dev/video0")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.5)
ap.add_argument("--no-record", action="store_true")
ap.add_argument("--rec-fps", type=float, default=30.0)
a = ap.parse_args()


class Grabber:
    """카메라를 별도 스레드에서 읽어 항상 최신 프레임만 유지 (추론 지연 누적 방지)."""

    def __init__(self, dev):
        for _ in range(5):  # 간헐적 open 실패 대비 재시도
            self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            if self.cap.isOpened():
                break
            self.cap.release(); time.sleep(0.5)
        else:
            raise SystemExit(f"카메라를 열 수 없음: {dev}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.frame, self.seq, self.run = None, 0, True
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            if ok:
                with self.cond:
                    self.frame, self.seq = f, self.seq + 1
                    self.cond.notify_all()

    def next(self, last):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > last, timeout=2)
            return self.frame, self.seq

    def stop(self):
        self.run = False; time.sleep(0.1); self.cap.release()


model = YOLO(a.model, task="pose")
g = Grabber(a.dev)
win = "YOLO Pose"
cv2.namedWindow(win, cv2.WINDOW_NORMAL)
cv2.resizeWindow(win, 1280, 960)

rec_dir, vw_pose, vw_raw, kp_file = None, None, None, None
if not a.no_record:
    rec_dir = os.path.join("recordings", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(rec_dir, exist_ok=True)
    kp_file = open(os.path.join(rec_dir, "keypoints.jsonl"), "w")
    print("녹화 저장 위치:", rec_dir)

seq, fps, t_prev, t_start, n_frames = 0, 0.0, time.time(), time.time(), 0
try:
    while True:
        frame, seq = g.next(seq)
        if frame is None:
            print("프레임 없음"); break
        r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, device=0, verbose=False)[0]
        out = r.plot()  # 박스 + 관절 + 스켈레톤
        n_frames += 1
        if rec_dir:
            if vw_pose is None:
                h, w = frame.shape[:2]
                cc = cv2.VideoWriter_fourcc(*"mp4v")
                vw_pose = cv2.VideoWriter(os.path.join(rec_dir, "pose.mp4"), cc, a.rec_fps, (w, h))
                vw_raw = cv2.VideoWriter(os.path.join(rec_dir, "raw.mp4"), cc, a.rec_fps, (w, h))
            vw_raw.write(frame)
            persons = []
            if r.keypoints is not None and len(r.keypoints):
                kxy, kcf = r.keypoints.xy.tolist(), r.keypoints.conf.tolist()
                boxes, bconf = r.boxes.xyxy.tolist(), r.boxes.conf.tolist()
                for i in range(len(kxy)):
                    persons.append({
                        "box": [round(v, 1) for v in boxes[i]], "conf": round(bconf[i], 3),
                        "kpts": [[round(x, 1), round(y, 1), round(c, 3)] for (x, y), c in zip(kxy[i], kcf[i])],
                    })
            kp_file.write(json.dumps({"frame": n_frames, "t": round(time.time() - t_start, 3),
                                      "persons": persons}) + "\n")
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6)) if fps else 1.0 / max(now - t_prev, 1e-6)
        t_prev = now
        n = 0 if r.keypoints is None else len(r.keypoints)
        txt = f"FPS {fps:5.1f} | infer {sum(r.speed.values()):4.1f}ms | persons {n} | [q]quit [s]snap"
        cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(out, txt, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if rec_dir:
            vw_pose.write(out)
            cv2.circle(out, (out.shape[1] - 20, 15), 7, (0, 0, 255), -1)  # 화면에만 REC 표시
        cv2.imshow(win, out)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == ord("s"):
            fn = time.strftime("pose_snap_%Y%m%d_%H%M%S.jpg"); cv2.imwrite(fn, out); print("saved", fn)
finally:
    g.stop(); cv2.destroyAllWindows()
    if rec_dir:
        for vw in (vw_pose, vw_raw):
            if vw is not None:
                vw.release()
        kp_file.close()
        dur = time.time() - t_start
        print(f"녹화 종료: {rec_dir}  ({n_frames}프레임, {dur:.1f}초, 평균 {n_frames / max(dur, 1e-6):.1f} FPS)")
