#!/usr/bin/env python3
"""선정값 FallDetector 를 모든 시도에 재생 → 판단 가능 시간 비율·상태 분포·키포인트 유효율.
사용: cd ~/room_monitor && .venv/bin/python analysis/availability.py"""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D
from analyze_dataset import wcsv, OUT
sys.path.insert(0, D.ROOT)
import fall_detector as FD

groups = json.load(open(os.path.join(OUT, "person_groups.json")))
person = {s: g for g, ss in groups.items() if not g.startswith("_") for s in ss}
takes = [T for T in D.build_takes(D.list_sessions(), verbose=False)
         if T["status"] == "done" and not T["ann_bad"] and T["session"] in person]
rows, tot = [], collections.Counter()
for T in takes:
    det = FD.FallDetector()
    c = collections.Counter()
    for i in range(len(T["t"])):
        if not T["live"][i]:
            continue
        has = np.isfinite(T["box"][i, 0])
        out = det.update(float(T["t"][i]), T["kpts"][i].tolist() if has else None, T["box"][i].tolist() if has else None,
                         str(T["pred"][i]) if has else None)
        if T["seg"][i] != "prep":
            c[out["state"]] += 1
    n = sum(c.values())
    tot.update(c)
    rows.append(dict(session=T["session"], person=person[T["session"]], scenario=T["scenario"], frames=n,
                     judgeable_pct=100 * (n - c["UNKNOWN"] - c["INIT"]) / max(n, 1), **{k: c[k] for k in FD.STATES}))
n = sum(tot.values())
summary = dict(frames=n, judgeable_pct=100 * (n - tot["UNKNOWN"] - tot["INIT"]) / n,
               **{f"{k}_pct": 100 * tot[k] / n for k in FD.STATES},
               core_valid_pct=100 * float(np.mean(np.concatenate([T["core_ok"][T["live"] & (T["seg"] != "prep")] for T in takes]))),
               all17_valid_pct=100 * float(np.mean(np.concatenate([T["nvalid"][T["live"] & (T["seg"] != "prep")] == 17 for T in takes]))))
wcsv(os.path.join(OUT, "availability_by_take.csv"), rows)
json.dump(summary, open(os.path.join(OUT, "availability_summary.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary, ensure_ascii=False, indent=1))
low = sorted(rows, key=lambda r: r["judgeable_pct"])[:6]
for r in low: print(r["scenario"], r["person"], round(r["judgeable_pct"], 1), {k: r[k] for k in FD.STATES if r[k]})

# ---- 실제 운영과 같이 세션 전체를 끊지 않고 재생 (기준 자세가 시도 사이에 유지됨)
cont = collections.Counter()
by_sess = collections.defaultdict(list)
for T in takes:
    by_sess[T["session"]].append(T)
for sname, ts_ in by_sess.items():
    det = FD.FallDetector()
    frames = sorted([(T["t_abs0"] + T["t"][i], T, i) for T in ts_ for i in range(len(T["t"])) if T["live"][i]], key=lambda x: x[0])
    for tt, T, i in frames:
        has = np.isfinite(T["box"][i, 0])
        out = det.update(float(tt), T["kpts"][i].tolist() if has else None, T["box"][i].tolist() if has else None,
                         str(T["pred"][i]) if has else None)
        if T["seg"][i] != "prep":
            cont[out["state"]] += 1
n2 = sum(cont.values())
summary["continuous_judgeable_pct"] = 100 * (n2 - cont["UNKNOWN"] - cont["INIT"]) / n2
summary["continuous_INIT_pct"] = 100 * cont["INIT"] / n2
summary["continuous_UNKNOWN_pct"] = 100 * cont["UNKNOWN"] / n2
json.dump(summary, open(os.path.join(OUT, "availability_summary.json"), "w"), indent=1, ensure_ascii=False)
print("세션 연속 재생:", {k: round(v, 2) for k, v in summary.items() if k.startswith("continuous")})

# ---- 연속 재생에서의 낙상 의심 경고 (시도별 판정 창: 양성 t≥-1, 음성 준비 구간 제외)
res = []
for sname, ts_ in by_sess.items():
    det = FD.FallDetector()
    frames = sorted([(T["t_abs0"] + T["t"][i], T, i) for T in ts_ for i in range(len(T["t"])) if T["live"][i]], key=lambda x: x[0])
    first = {}
    prev = None
    for tt, T, i in frames:
        has = np.isfinite(T["box"][i, 0])
        out = det.update(float(tt), T["kpts"][i].tolist() if has else None, T["box"][i].tolist() if has else None,
                         str(T["pred"][i]) if has else None)
        new_alarm = out["state"] == "FALL" and prev != "FALL"
        prev = out["state"]
        ok = (T["t"][i] >= -1.0) if T["fall"] else (T["seg"][i] != "prep")
        if new_alarm and ok and id(T) not in first:
            first[id(T)] = T["t"][i]
    for T in ts_:
        res.append((T["fall"], id(T) in first))
tp = sum(f and a for f, a in res); fn = sum(f and not a for f, a in res)
fp = sum((not f) and a for f, a in res); tn = sum((not f) and not a for f, a in res)
summary["continuous_detect"] = dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=tp / (tp + fn), fpr=fp / (fp + tn))
json.dump(summary, open(os.path.join(OUT, "availability_summary.json"), "w"), indent=1, ensure_ascii=False)
print("연속 재생 검출:", summary["continuous_detect"])
