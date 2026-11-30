#!/usr/bin/env python3
"""YOLO Pose 실시간 벤치마크 (USB 카메라 입력).
- 카메라는 별도 스레드에서 최신 프레임만 유지, 메인 루프는 새 프레임마다 추론
- e2e FPS: 카메라→추론→후처리까지 실제 처리 속도 (카메라 30fps가 상한)
- infer ms: ultralytics preprocess+inference+postprocess 합
- tegrastats를 측정 구간 동안 같이 돌려 RAM/GPU(GR3D)/CPU 평균 계산
사용: python bench/pose_bench.py --model models/yolo11s-pose.pt [--frames 300] [--half]
결과는 JSON 한 줄로 stdout 마지막에 출력, 마지막 주석 프레임은 bench/out/<name>.jpg
"""
import argparse, json, os, re, subprocess, threading, time
import cv2, psutil, torch
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--dev", default="/dev/video0")
ap.add_argument("--frames", type=int, default=300)
ap.add_argument("--warmup", type=int, default=30)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--half", action="store_true")
a = ap.parse_args()
name = os.path.splitext(os.path.basename(a.model))[0] + ("_half" if a.half else "")
os.makedirs("bench/out", exist_ok=True)


class Grabber:
    def __init__(self, dev):
        for _ in range(5):
            self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
            if self.cap.isOpened():
                break
            time.sleep(0.5)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.frame, self.seq, self.run = None, 0, True
        self.cond = threading.Condition()
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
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


proc = psutil.Process()
model = YOLO(a.model, task="pose")
g = Grabber(a.dev)
seq = 0
for _ in range(a.warmup):
    f, seq = g.next(seq)
    model.predict(f, imgsz=a.imgsz, half=a.half, device=0, verbose=False)

ts_log = f"bench/out/{name}_tegrastats.log"
ts = subprocess.Popen(["tegrastats", "--interval", "500"], stdout=open(ts_log, "w"))
cpu_proc = proc.cpu_percent(None)
infer_ms, rss_peak, kp_frames = [], 0, 0
t0 = time.time()
for i in range(a.frames):
    f, seq = g.next(seq)
    r = model.predict(f, imgsz=a.imgsz, half=a.half, device=0, verbose=False)[0]
    infer_ms.append(sum(r.speed.values()))
    if r.keypoints is not None and len(r.keypoints):
        kp_frames += 1
    if i % 30 == 0:
        rss_peak = max(rss_peak, proc.memory_info().rss)
elapsed = time.time() - t0
cpu_proc = proc.cpu_percent(None)
ts.terminate(); ts.wait()
cv2.imwrite(f"bench/out/{name}.jpg", r.plot())
g.stop()

# tegrastats 파싱: "RAM 4321/7620MB ... CPU [12%@1510,...] ... GR3D_FREQ 45%"
ram, gpu, cpu = [], [], []
for line in open(ts_log):
    m = re.search(r"RAM (\d+)/(\d+)MB", line); ram.append(int(m.group(1))) if m else None
    m = re.search(r"GR3D_FREQ (\d+)%", line); gpu.append(int(m.group(1))) if m else None
    m = re.search(r"CPU \[([^\]]+)\]", line)
    if m:
        v = [int(x) for x in re.findall(r"(\d+)%@", m.group(1))]
        cpu.append(sum(v) / len(v) if v else 0)
avg = lambda x: round(sum(x) / len(x), 1) if x else None
infer_ms.sort()
print(json.dumps({
    "model": name, "frames": a.frames,
    "fps_e2e": round(a.frames / elapsed, 1),
    "infer_ms_avg": round(sum(infer_ms) / len(infer_ms), 1),
    "infer_ms_p95": round(infer_ms[int(len(infer_ms) * 0.95)], 1),
    "fps_infer_only": round(1000 / (sum(infer_ms) / len(infer_ms)), 1),
    "proc_rss_mb": round(rss_peak / 2**20),
    "sys_ram_mb_avg": avg(ram), "sys_ram_mb_max": max(ram) if ram else None,
    "gpu_util_avg": avg(gpu), "gpu_util_max": max(gpu) if gpu else None,
    "cpu_sys_avg": avg(cpu), "cpu_proc_pct": round(cpu_proc, 1),
    "pose_detect_ratio": round(kp_frames / a.frames, 2),
}))
