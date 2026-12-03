#!/usr/bin/env python3
"""vital_watch.py(낙상 후 호흡 약함 의심) 를 저장된 녹화로 다시 돌려 본다 — 읽기 전용.

입력: live_runs/<시각>_<ID>/ 의 keypoints.jsonl(카메라 판단·사건) + radar.jsonl(레이더 프레임·바이탈). 둘 다 같은 시계(time.time()).
대상: 레이더가 같이 저장된 모든 시나리오 녹화(중단된 것 포함, 표시함). 기대값:
  V10 = 숨 참기(50~70초) → WEAK 가 나와야 함 / V9·V6·그 밖 = 숨 참기 없음 → WEAK 가 나오면 안 됨.
  (V5 는 앉아서 숨 참기라 낙상 사건이 없어 판단 대상이 아님)
사용: .venv/bin/python analysis/eval_vital.py [--csv analysis/vital_eval.csv]
"""
import argparse, csv, glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import vital_watch


def run(d, params=None):
    kp = [json.loads(l) for l in open(os.path.join(d, "keypoints.jsonl"))]
    rd = [json.loads(l) for l in open(os.path.join(d, "radar.jsonl"))]
    t0 = next((k["ts"] - k["t"] for k in kp if k["t"] >= 0), kp[0]["ts"])
    ev = sorted([(k["ts"], "cam", k) for k in kp] + [(x["t"], x["type"], x) for x in rd if x.get("type") in ("frame", "vitals")],
                key=lambda e: e[0])
    vw = vital_watch.VitalWatch(params)
    seq, first_weak, statuses, last = [], None, set(), None
    for ts, kind, x in ev:
        if kind == "frame":
            vw.feed_frame(ts, bool(x.get("tracks")))
        elif kind == "vitals":
            vw.feed_vitals(ts, x["breath_dev"], x.get("br"), x.get("hr"), x.get("breath_wave"), x.get("dt"))
        else:
            v2 = x.get("v2") or {}
            o = vw.step(ts, v2.get("incident"), True, v2.get("lie_s"))
            statuses.add(o["status"])
            if o["status"] != last:
                seq.append((round(ts - t0, 1), o["status"]))
                last = o["status"]
            if o["status"] == "WEAK" and first_weak is None:
                first_weak = round(ts - t0, 1)
    return dict(seq=seq, first_weak=first_weak, statuses=statuses)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(ROOT, "analysis", "vital_eval.csv"))
    a = ap.parse_args()
    rows = []
    for d in sorted(glob.glob(os.path.join(ROOT, "live_runs", "2026*"))):
        if d.endswith("_replay") or not all(os.path.exists(os.path.join(d, f)) for f in ("radar.jsonl", "keypoints.jsonl", "summary.json")):
            continue
        s = json.load(open(os.path.join(d, "summary.json")))
        sid = s.get("scenario", "")
        r = run(d)
        hold = sid == "V10"
        if hold and s.get("stopped_early") and s.get("duration_s", 0) < 75 and r["first_weak"] is None:
            verdict = "중단(숨 참기 전에 멈춤)"
        elif not any(st not in ("IDLE",) for st in r["statuses"]):
            verdict = "판단 대상 아님(사건 없음)"
        elif hold:
            verdict = ("✓ 검출" if r["first_weak"] is not None else "✗ 놓침") if "NO_TARGET" not in r["statuses"] or r["first_weak"] else "확인 불가(레이더 대상 없음)"
        else:
            verdict = "✗ 오경고" if r["first_weak"] is not None else "✓ 경고 없음"
        rows.append(dict(dir=os.path.basename(d), scenario=sid, stopped_early=s.get("stopped_early"), expect="WEAK" if hold else "없음",
                         first_weak_s=r["first_weak"], verdict=verdict, sequence=" → ".join(f"{t}s {st}" for t, st in r["seq"])))
        print(f"{os.path.basename(d):26s} {'(중단)' if s.get('stopped_early') else '':5s} {verdict:22s} 첫 WEAK {r['first_weak']}\n     {rows[-1]['sequence']}")
    with open(a.csv, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("저장:", a.csv)


if __name__ == "__main__":
    main()
