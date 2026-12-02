#!/usr/bin/env python3
"""yolo11s-pose .pt vs TensorRT .engine 비교 (같은 프레임 입력).
사용: .venv/bin/python tools/compare_models.py <영상.mp4> [--frames 200]
검출 서버(카메라/GPU)를 끈 상태에서 실행한다. 결과는 stdout 마지막 줄 JSON.
"""
import argparse, gc, json, os, statistics, subprocess, threading, time
import cv2, numpy as np, psutil, torch
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--frames", type=int, default=200)
ap.add_argument("--pt", default="models/yolo11s-pose.pt")
ap.add_argument("--engine", default="models/yolo11s-pose.engine")
a = ap.parse_args()

cap = cv2.VideoCapture(a.video)
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
idx = np.linspace(0, n - 1, min(a.frames, n)).astype(int)
frames = []
for i in idx:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
    ok, f = cap.read()
    if ok:
        frames.append(f)
cap.release()
print(f"입력: {a.video} 에서 {len(frames)}프레임", flush=True)


class Tegra:
    def __init__(self):
        self.ram, self.gpu, self.p = [], [], subprocess.Popen(["tegrastats", "--interval", "200"], stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        import re
        for line in self.p.stdout:
            m = re.search(r"RAM (\d+)/", line); g = re.search(r"GR3D_FREQ (\d+)%", line)
            if m: self.ram.append(int(m.group(1)))
            if g: self.gpu.append(int(g.group(1)))

    def stop(self):
        self.p.terminate()
        return {"sys_ram_mb_max": max(self.ram) if self.ram else None,
                "gpu_util_avg": round(statistics.mean(self.gpu), 1) if self.gpu else None}


def run(path):
    m = YOLO(path, task="pose")
    for f in frames[:10]:   # 워밍업
        m.predict(f, imgsz=640, conf=0.5, device=0, verbose=False)
    tg = Tegra(); time.sleep(0.5)
    res, lat, spd = [], [], []
    for f in frames:
        t = time.perf_counter()
        r = m.predict(f, imgsz=640, conf=0.5, device=0, verbose=False)[0]
        lat.append((time.perf_counter() - t) * 1000)
        spd.append(sum(r.speed.values()))
        if r.keypoints is not None and len(r.keypoints):
            res.append((r.boxes.xyxy.cpu().numpy(), r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()))
        else:
            res.append((np.zeros((0, 4)), np.zeros((0, 17, 2)), np.zeros((0, 17))))
    st = tg.stop()
    info = {"model": path, "lat_ms_avg": round(statistics.mean(lat), 1), "lat_ms_p95": round(float(np.percentile(lat, 95)), 1),
            "ultra_ms_avg": round(statistics.mean(spd), 1), "fps_infer": round(1000 / statistics.mean(lat), 1),
            "proc_rss_mb": round(psutil.Process().memory_info().rss / 1e6), **st}
    del m; gc.collect(); torch.cuda.empty_cache()
    return info, res


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


ipt, rpt = run(a.pt)
print("pt:", ipt, flush=True)
ien, ren = run(a.engine)
print("engine:", ien, flush=True)

same_n, pairs, kerr, cdiff, vis_agree = 0, 0, [], [], []
for (bp, kp, cp), (be, ke, ce) in zip(rpt, ren):
    same_n += len(bp) == len(be)
    for i in range(len(bp)):   # pt 의 각 사람을 engine 에서 IoU 최대인 사람과 짝지음
        if not len(be):
            continue
        j = max(range(len(be)), key=lambda j: iou(bp[i], be[j]))
        if iou(bp[i], be[j]) < 0.5:
            continue
        pairs += 1
        both = (cp[i] >= 0.5) & (ce[j] >= 0.5)
        if both.any():
            kerr.extend(np.linalg.norm(kp[i][both] - ke[j][both], axis=1).tolist())
        cdiff.extend(np.abs(cp[i] - ce[j]).tolist())
        vis_agree.extend(((cp[i] >= 0.5) == (ce[j] >= 0.5)).tolist())
cmp = {"frames": len(frames), "person_count_same_pct": round(100 * same_n / len(frames), 1), "matched_persons": pairs,
       "kp_err_px_mean": round(statistics.mean(kerr), 2) if kerr else None,
       "kp_err_px_p95": round(float(np.percentile(kerr, 95)), 2) if kerr else None,
       "kp_conf_absdiff_mean": round(statistics.mean(cdiff), 4) if cdiff else None,
       "kp_visibility_agree_pct": round(100 * statistics.mean(vis_agree), 1) if vis_agree else None}
print(json.dumps({"pt": ipt, "engine": ien, "compare": cmp}, ensure_ascii=False))
