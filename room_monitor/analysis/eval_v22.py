#!/usr/bin/env python3
"""v2.1 vs v2.2(연속 하강 조건) 비교: 개발 데이터(사람 단위 교차검증) + live_runs 녹화본 회귀 시험(학습·선택에 안 씀).
사용: cd ~/room_monitor && nice -n 10 .venv/bin/python analysis/eval_v22.py"""
import sys, os, glob, json, itertools, types, importlib.machinery, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_rf as TR, dataset as D
from analyze_dataset import wcsv, OUT
sys.path.insert(0, D.ROOT); sys.path.insert(0, os.path.join(D.ROOT, "live_runs"))
import fall_detector as F22
import run_scenario as RS
def _load_version(prefix):
    """fall_detector.py 백업 중 VERSION 이 prefix 로 시작하는 가장 최근 것."""
    for b in sorted(glob.glob(os.path.join(D.ROOT, "fall_detector.py.bak.*")), reverse=True):
        m = types.ModuleType("fd_" + prefix.replace(".", "_"))
        try:
            importlib.machinery.SourceFileLoader(m.__name__, b).exec_module(m)
        except Exception:
            continue
        if m.VERSION.startswith(prefix):
            return m
    raise SystemExit(f"{prefix} 백업 없음")


F21 = _load_version("v2.1")


def replay_take(mod, T, **prm):
    det = mod.FallDetector(roi=T["roi"], **prm)
    fall = None; ll = None; rec = False; prev = None
    for i in range(len(T["t"])):
        if not T["live"][i]:
            continue
        has = bool(np.isfinite(T["box"][i, 0])); t = float(T["t"][i])
        out = det.update(t, T["kpts"][i].tolist() if has else None, T["box"][i].tolist() if has else None, str(T["pred"][i]) if has else None)
        inc = out.get("incident"); ok = (t >= -1.0) if T["fall"] else (T["seg"][i] != "prep")
        if inc and inc["seq"] != prev and not inc["recovered"] and ok:
            if inc["kind"] == "FALL" and fall is None: fall = t
            if inc["kind"] == "LONG_LIE" and ll is None: ll = t
        if inc: prev = inc["seq"]
        rec |= out["state"] == "RECOVERED"
    return fall, ll, rec


def replay_run(mod, d, **prm):
    s = json.load(open(os.path.join(d, "summary.json")))
    fr = D.load_frames({"name": os.path.basename(d), "dir": d}); o = np.argsort(fr["ts"])
    det = mod.FallDetector(roi=s.get("floor_roi"), **prm); log = []; last = -9
    for i in o:
        has = bool(np.isfinite(fr["box"][i, 0])); t = float(fr["t"][i])
        out = det.update(float(fr["ts"][i]), fr["kpts"][i].tolist() if has else None, fr["box"][i].tolist() if has else None, (fr["pred"][i] or "NONE") if has else None)
        if t >= 0 and t - last >= 0.1:
            last = t; log.append(dict(t=round(t, 2), state=out["state"]))
    sc = RS.SCENARIOS.get(s["scenario"])
    return s["scenario"], RS.evaluate(sc["expect"], log) if sc and log else []


def main():
    takes, _, _ = TR.collect(None)
    pid = np.array([T["pid"] for T in takes]); persons = sorted(set(pid))
    grid = [dict(cont_gap=g, cont_v=v) for g, v in itertools.product([1.0, 1.5, 2.0], [0.4, 0.5, 0.6])]
    res = {"v2.1": [replay_take(F21, T) for T in takes], "v2.2_off": [replay_take(F22, T, cont_gap=0) for T in takes]}
    for p in grid:
        res[json.dumps(p)] = [replay_take(F22, T, **p) for T in takes]
    M = lambda key, idx: TR.metrics([takes[i] for i in idx], [res[key][i][0] for i in idx])
    allidx = list(range(len(takes))); rows = []
    for key in res:
        m = M(key, allidx)
        fl = [i for i in allidx if takes[i]["scenario"] == "floor_lie"]
        rows.append(dict(cfg=key, tp=m["tp"], fn=m["fn"], fp=m["fp"], tn=m["tn"], recall=m["recall"], fpr=m["fpr"], f1=m["f1"],
                         lat_med=m["lat_med"], lat_p95=m["lat_p95"], floor_lie_fp=sum(res[key][i][0] is not None for i in fl),
                         backward=sum(res[key][i][0] is not None for i in allidx if takes[i]["scenario"] == "fall_backward"),
                         to_lying=sum(res[key][i][0] is not None or res[key][i][1] is not None for i in allidx if "to_lying" in takes[i]["scenario"]),
                         long_lie_takes=sum(res[key][i][1] is not None for i in allidx)))
    pooled = [None] * len(takes); sel = []
    gkeys = [json.dumps(p) for p in grid]
    for p in persons:
        tr = [i for i in allidx if pid[i] != p]; te = [i for i in allidx if pid[i] == p]
        b = max(gkeys, key=lambda k: (round(M(k, tr)["f1"], 4), -M(k, tr)["fp"]))
        sel.append((p, b))
        for i in te: pooled[i] = res[b][i][0]
    mcv = TR.metrics(takes, pooled)
    rows.append(dict(cfg="v2.2 사람 단위 교차검증(선택 " + ",".join(sorted({s[1] for s in sel})) + ")", tp=mcv["tp"], fn=mcv["fn"], fp=mcv["fp"], tn=mcv["tn"],
                     recall=mcv["recall"], fpr=mcv["fpr"], f1=mcv["f1"], lat_med=mcv["lat_med"], lat_p95=mcv["lat_p95"]))
    wcsv(os.path.join(OUT, "v22_compare.csv"), rows)
    for r in rows:
        print(f"{r['cfg'][:60]:60s} TP{r['tp']} FN{r['fn']} FP{r['fp']} TN{r['tn']} rec={r['recall']:.3f} fpr={r['fpr']:.3f} f1={r['f1']:.3f} lat={r['lat_med']:.2f}/{r['lat_p95']:.2f} 바닥눕기FP={r.get('floor_lie_fp','')} 뒤로={r.get('backward','')} 주저앉은뒤쓰러짐={r.get('to_lying','')}")
    # 녹화본 회귀 시험
    print("\n== live_runs 녹화본 다시 검출 (자동 판정 통과 항목 수)")
    rr = []
    for d in sorted(glob.glob(os.path.join(D.ROOT, "live_runs", "2026*_S*"))):
        try:
            s = json.load(open(os.path.join(d, "summary.json")))
        except Exception:
            continue
        if s.get("kind") != "live_recording" or s.get("duration_s", 0) < 30 or not os.path.exists(os.path.join(d, "keypoints.jsonl")):
            continue
        out = {}
        for name, mod, prm in (("v2.1", F21, {}), ("v2.2", F22, {})):
            sc, chk = replay_run(mod, d, **prm)
            out[name] = chk
        rr.append(dict(run=os.path.basename(d), scenario=sc, v21=sum(c["ok"] for c in out["v2.1"]), v22=sum(c["ok"] for c in out["v2.2"]), n=len(out["v2.2"]),
                       v22_detail=" | ".join(("O " if c["ok"] else "X ") + c["detail"] for c in out["v2.2"])))
        print(f"  {rr[-1]['run']:22s} {sc:4s} v2.1 {rr[-1]['v21']}/{rr[-1]['n']} → v2.2 {rr[-1]['v22']}/{rr[-1]['n']}  {rr[-1]['v22_detail'][:160]}")
    wcsv(os.path.join(OUT, "v22_live_regression.csv"), rr)


if __name__ == "__main__":
    main()
