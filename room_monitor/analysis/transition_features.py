#!/usr/bin/env python3
"""낙상 의심(FALL) 순간의 '자세 전환 패턴' 특징 — 정상 눕기 오경고 원인 분석용 (과거 프레임만 사용).
각 v2 FALL 사건이 생기는 순간 기준으로:
  gap        = 바닥 높이 시작 시각 - 마지막 급하강(hip_v≥v_fall) 시각 (초)
  sit_hold   = 바닥 높이 시작 전 4초 동안 '바닥에 앉은 자세'(골반 하강≥0.6, 몸통<45°) 관측 시간 (초)
  v_entry    = 바닥 높이 시작 전후(-1~+0.5초) 골반 하강 속도 최대
  w_entry    = 같은 구간 몸통 기울기 증가 속도 최대 (도/초)
  peak_v     = 급하강 최대 속도
사용: .venv/bin/python analysis/transition_features.py  (dev 시도 + live_runs 녹화본)
"""
import sys, os, glob, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_rf as TR, dataset as D
sys.path.insert(0, D.ROOT)
import fall_detector as F
from analyze_dataset import wcsv, OUT


def episode_feats(seq):
    """seq: [(t, out, det_state_dict)] → FALL 사건 순간의 특징 목록."""
    res, hist, prev = [], [], None
    for t, out, low_start, last_desc, peak_v in seq:
        hist.append((t, out.get("hip_drop"), out.get("hip_v"), out.get("torso_deg")))
        inc = out.get("incident")
        if inc and inc["kind"] == "FALL" and inc["seq"] != prev:
            prev = inc["seq"]
            ls = low_start if low_start is not None else t
            pre = [h for h in hist if ls - 4.0 <= h[0] < ls]
            sit = 0.0
            for a, b in zip(pre, pre[1:]):
                if a[1] is not None and a[1] >= 0.6 and a[3] is not None and a[3] < 45 and 0 < b[0] - a[0] <= 0.5:
                    sit += b[0] - a[0]
            ent = [h for h in hist if ls - 1.0 <= h[0] <= ls + 0.5]
            ve = max([h[2] for h in ent if h[2] is not None] or [float("nan")])
            tw = [h for h in hist if ls - 1.5 <= h[0] <= ls + 0.5 and h[3] is not None]
            we = max([(b[3] - a[3]) / (b[0] - a[0]) for a, b in zip(tw, tw[1:]) if b[0] - a[0] > 0.01] or [float("nan")])
            res.append(dict(t=round(t, 2), gap=round(ls - last_desc, 2) if last_desc else None, sit_hold=round(sit, 2),
                            v_entry=round(ve, 2), w_entry=round(we, 1), peak_v=round(peak_v, 2)))
    return res


def run_frames(rows):
    det = F.FallDetector(roi=None)
    seq = []
    for t, k, b, pos in rows:
        out = det.update(t, k, b, pos)
        seq.append((t, out, det.low_start, det.last_descent, det.peak_v))
    return seq


def main():
    out_rows = []
    takes, _, _ = TR.collect(None)
    for T in takes:
        rows = []
        for i in range(len(T["t"])):
            if not T["live"][i]:
                continue
            has = bool(np.isfinite(T["box"][i, 0]))
            rows.append((float(T["t"][i]), T["kpts"][i].tolist() if has else None, T["box"][i].tolist() if has else None,
                         str(T["pred"][i]) if has else None))
        for e in episode_feats(run_frames(rows)):
            out_rows.append(dict(src="dev", id=T["session"][-12:], scenario=T["scenario"], person=T["pid"], fall=T["fall"], **e))
    for d in sorted(glob.glob(os.path.join(D.ROOT, "live_runs", "2026*_S*"))):
        if not os.path.exists(os.path.join(d, "keypoints.jsonl")) or d.endswith("_replay"):
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        if s.get("kind") != "live_recording":
            continue
        fr = D.load_frames({"name": os.path.basename(d), "dir": d})
        o = np.argsort(fr["ts"])
        rows = [(float(fr["ts"][i]), fr["kpts"][i].tolist() if np.isfinite(fr["box"][i, 0]) else None,
                 fr["box"][i].tolist() if np.isfinite(fr["box"][i, 0]) else None,
                 (fr["pred"][i] or "NONE") if np.isfinite(fr["box"][i, 0]) else None) for i in o]
        t0 = float(fr["ts"][o[0]] - fr["t"][o[0]])
        for e in episode_feats(run_frames(rows)):
            e["t"] = round(e["t"] - t0, 2)
            sc = s["scenario"]
            out_rows.append(dict(src="run", id=os.path.basename(d)[:15], scenario=sc, person=s.get("subject") or "live",
                                 fall=0 if sc in ("S1", "S4", "S8", "S9", "S10") else 1, **e))
    wcsv(os.path.join(OUT, "transition_features.csv"), out_rows)
    for r in sorted(out_rows, key=lambda r: (r["fall"], r["scenario"])):
        print(f"{'낙상' if r['fall'] else '정상'} {r['src']} {r['scenario']:26s} {r['person']:4s} t={r['t']:6} gap={r['gap']} sit={r['sit_hold']} v_entry={r['v_entry']} w_entry={r['w_entry']} peak={r['peak_v']}")


if __name__ == "__main__":
    main()
