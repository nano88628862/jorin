#!/usr/bin/env python3
"""v2 낙상 판단(fall_detector.py) 평가·임계값 탐색. v1(fall_detector_v1.py)과 같은 데이터·같은 판정 기준으로 비교.
사용: cd ~/room_monitor && nice -n 10 .venv/bin/python analysis/optimize_v2.py
- 신호(기준 자세·골반/머리 하강·박스 비율·속도·자세)는 FallDetector v2 를 그대로 재생해서 얻는다(실시간과 같은 계산).
- 경로 A 조건을 격자 탐색 → 외형 그룹(사람) 4겹 교차검증으로 선정 → 선정값을 FallDetector 로 다시 재생해 일치 확인.
- 경로 B(장시간 바닥 누움)는 '낙상 검출'로 집계하지 않고 별도로 집계한다.
판정: 양성(낙상 모사) = 행동 안내 1초 전 이후 '낙상 의심(FALL)' 사건 발생, 음성 = 준비 구간 밖에서 FALL 사건 발생 시 오경고.
바닥 영역(ROI)은 2026-12-02 촬영 당시 카메라 화면 기준(FLOOR_ROI_1202). 카메라를 옮기면 실시간 화면에서 다시 지정해야 한다.
"""
import itertools, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import optimize_thresholds as O  # noqa: E402  (load, metrics 재사용)
from analyze_dataset import wcsv, OUT, PLOTS  # noqa: E402
sys.path.insert(0, os.path.dirname(OUT))
import fall_detector as F2  # noqa: E402
import fall_detector_v1 as F1  # noqa: E402

FLOOR_ROI_1202 = [[45, 318], [470, 300], [475, 345], [640, 420], [640, 480], [0, 480], [0, 405]]
GRID = dict(v_fall=[0.6, 0.8, 1.0], low_drop=[0.8, 0.9, 1.0], low_hyst=[0.0, 0.1, 0.2, 0.3],
            alt=[None] + [(h, d, b) for h in (0.4, 0.5) for d in (1.2, 1.4, 1.6) for b in (0.45, 0.55)],
            dwell=[1.5, 2.0, 3.0], window=[2.0, 3.0, 4.0])


def signals(T):
    """FallDetector v2 를 경고 없이 재생 → 프레임별 신호 (관절 있는 프레임만)."""
    det = F2.FallDetector(v_fall=99, lie_long=1e9, lie_escalate=1e9)
    rec = []
    for i in range(len(T["t"])):
        if not T["live"][i]:
            continue
        has = bool(np.isfinite(T["box"][i, 0]))
        k = T["kpts"][i].tolist() if has else None
        out = det.update(float(T["t"][i]), k, T["box"][i].tolist() if has else None, str(T["pred"][i]) if has else None)
        if out.get("torso_deg") is None and out.get("hip_drop") is None:
            continue
        hp = F2._mid(k, F2.LHIP, F2.RHIP, 0.5) if has else None
        rec.append((float(T["t"][i]), out["hip_drop"], out["head_drop"], out["box_ratio"], out["hip_v"], out["posture"],
                    out["torso_deg"], hp, T["seg"][i] != "prep"))
    return rec


def eval_A(rec, prm, fall_take):
    """FallDetector v2 경로 A 와 같은 순서로 계산 → 첫 FALL 시각 (판정 창 안)."""
    v_fall, low_drop, hyst, alt, dwell, window = prm["v_fall"], prm["low_drop"], prm["low_hyst"], prm["alt"], prm["dwell"], prm["window"]
    in_low, low_start, low_s, last_t, last_desc = False, None, 0.0, None, None

    def cond(hd, he, br, m):
        if hd is None:
            return False
        if hd >= low_drop - m:
            return True
        return alt is not None and hd >= alt[0] - m and he is not None and he >= alt[1] - m and br is not None and br <= alt[2] + m
    for (t, hd, he, br, hv, pos, torso, hp, nonprep) in rec:
        dt = t - last_t if last_t is not None else 0.0
        last_t = t
        was = in_low
        in_low = cond(hd, he, br, hyst) if was else cond(hd, he, br, 0.0)
        if in_low and not was:
            low_start, low_s = t, 0.0
        elif not in_low:
            low_start, low_s = None, 0.0
        elif 0 < dt <= 0.5:
            low_s += dt
        if hv is not None and hv >= v_fall:
            last_desc = t
        if in_low and last_desc is not None and low_start is not None and last_desc >= low_start - window and low_s >= dwell:
            ok = (t >= -1.0) if fall_take else nonprep
            if ok:
                return t
    return None


def replay(T, cls, roi=None, **prm):
    """실제 클래스로 재생 → (첫 FALL 시각, 첫 LONG_LIE 시각, 단계2 시각) 판정 창 안."""
    det = cls(**prm) if cls is F1.FallDetector else cls(roi=roi, **prm)
    fa = la = esc = None
    for i in range(len(T["t"])):
        if not T["live"][i]:
            continue
        has = bool(np.isfinite(T["box"][i, 0]))
        out = det.update(float(T["t"][i]), T["kpts"][i].tolist() if has else None, T["box"][i].tolist() if has else None,
                         str(T["pred"][i]) if has else None)
        t = float(T["t"][i])
        ok = (t >= -1.0) if T["fall"] else (T["seg"][i] != "prep")
        inc = out.get("incident")
        if cls is F1.FallDetector:
            if out["alarm"] and ok and fa is None:
                fa = t
            continue
        if inc and ok:
            if inc["kind"] == "FALL" and fa is None:
                fa = t
            if inc["kind"] == "LONG_LIE" and la is None:
                la = t
            if inc["stage"] >= 2 and esc is None:
                esc = t
    return fa, la, esc


def metrics_from(takes, alarms):
    return O.metrics([dict(T=T, alarm=a, ref=T["row"].get("t_floor_est")) for T, a in zip(takes, alarms)])


def main():
    t0 = time.time()
    takes = O.load()
    persons = sorted(set(T["pid"] for T in takes))
    t1 = time.time()
    recs = [signals(T) for T in takes]
    t_sig = time.time() - t1
    print(f"신호 재생 {t_sig:.1f}s", flush=True)
    keys = list(GRID)
    combos = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    t1 = time.time()
    table = np.full((len(combos), len(takes)), np.nan)
    for ci, prm in enumerate(combos):
        for ti, (T, rec) in enumerate(zip(takes, recs)):
            a = eval_A(rec, prm, T["fall"])
            if a is not None:
                table[ci, ti] = a
    t_grid = time.time() - t1
    print(f"격자 {len(combos)}조합 {t_grid:.1f}s", flush=True)

    def met(ci, mask=None):
        idx = range(len(takes)) if mask is None else [i for i in range(len(takes)) if mask[i]]
        return metrics_from([takes[i] for i in idx], [None if np.isnan(table[ci, i]) else table[ci, i] for i in idx])
    allm = [met(ci) for ci in range(len(combos))]
    rows = [dict({k: (str(v) if k == "alt" else v) for k, v in combos[ci].items()}, **allm[ci]) for ci in range(len(combos))]
    order = sorted(range(len(combos)), key=lambda ci: O.objective(allm[ci]), reverse=True)
    wcsv(os.path.join(OUT, "v2_threshold_results.csv"), [rows[ci] for ci in order])
    # ---- 사람 단위 4겹
    pid = np.array([T["pid"] for T in takes])
    cv_rows, pooled_alarm = [], [None] * len(takes)
    for p in persons:
        tr, te = pid != p, pid == p
        best = max(range(len(combos)), key=lambda ci: O.objective(met(ci, tr)))
        mt = met(best, te)
        for i in np.where(te)[0]:
            pooled_alarm[i] = None if np.isnan(table[best, i]) else table[best, i]
        cv_rows.append(dict(held_out=p, **{f"sel_{k}": str(v) for k, v in combos[best].items()}, train_f1=met(best, tr)["f1"],
                            test_tp=mt["tp"], test_fn=mt["fn"], test_fp=mt["fp"], test_tn=mt["tn"], test_recall=mt["recall"],
                            test_fpr=mt["fpr"], test_f1=mt["f1"], test_lat_med=mt["lat_med"]))
    mp = metrics_from(takes, pooled_alarm)
    cv_rows.append(dict(held_out="합계(4겹)", test_tp=mp["tp"], test_fn=mp["fn"], test_fp=mp["fp"], test_tn=mp["tn"],
                        test_recall=mp["recall"], test_fpr=mp["fpr"], test_f1=mp["f1"], test_lat_med=mp["lat_med"], test_lat_p95=mp["lat_p95"]))
    wcsv(os.path.join(OUT, "v2_cv_results.csv"), cv_rows)
    best_all = combos[order[0]]
    print("dev 최고:", best_all, {k: allm[order[0]][k] for k in ("tp", "fn", "fp", "tn", "f1")}, flush=True)
    # 견고성: 상위 F1 과 0.01 이내 조합들에서 각 매개변수 값 분포
    topf = allm[order[0]]["f1"]
    plateau = [combos[ci] for ci in order if allm[ci]["f1"] >= topf - 0.01]
    plat = {k: sorted({str(c[k]) for c in plateau}) for k in keys}
    # ---- 최종 매개변수 (dev 전체 최고) → v2 클래스 재생으로 일치 확인 + 경로 B 동시 평가
    final = {k: v for k, v in best_all.items() if k != "alt"}
    if best_all["alt"] is None:
        final.update(alt_hip=99.0, alt_head=99.0, alt_box=-1.0)
    else:
        final.update(alt_hip=best_all["alt"][0], alt_head=best_all["alt"][1], alt_box=best_all["alt"][2])
    t1 = time.time()
    rep = [replay(T, F2.FallDetector, roi=FLOOR_ROI_1202, **final) for T in takes]
    t_rep = time.time() - t1
    v2_fall = [r[0] for r in rep]
    m_v2 = metrics_from(takes, v2_fall)
    m_vec = allm[order[0]]
    v1 = [replay(T, F1.FallDetector)[0] for T in takes]
    m_v1 = metrics_from(takes, v1)
    # ---- 시나리오별 (v1 vs v2, 경로 B)
    sc = {}
    for T, a1, (fa, la, esc) in zip(takes, v1, rep):
        d = sc.setdefault(T["scenario"], dict(scenario=T["scenario"], fall=T["fall"], takes=0, v1_fall=0, v2_fall=0, v2_long_lie=0,
                                              v2_escalated=0, persons_v2_fall=""))
        d["takes"] += 1
        d["v1_fall"] += a1 is not None
        d["v2_fall"] += fa is not None
        d["v2_long_lie"] += la is not None
        d["v2_escalated"] += esc is not None
        if fa is not None:
            d["persons_v2_fall"] += T["pid"]
    wcsv(os.path.join(OUT, "v2_by_scenario.csv"), sorted(sc.values(), key=lambda d: (-d["fall"], d["scenario"])))
    # ---- 경로 B 단독 검토: 경로 A 를 끈 상태에서 바닥 누움 시간 기준별로 어떤 시도가 '확인 필요'가 되는가
    b_rows = []
    for lie_long in (3.0, 5.0, 10.0):
        off = dict(final, v_fall=99.0, lie_long=lie_long)
        res = [replay(T, F2.FallDetector, roi=FLOOR_ROI_1202, **off)[1] for T in takes]
        for grp, fn in (("낙상 모사", lambda T: T["fall"] == 1), ("의도적 바닥 눕기·플랭크", lambda T: T["scenario"] in ("floor_lie", "pushup_plank", "stretching")),
                        ("기본 자세 눕기(매트)", lambda T: T["scenario"] in ("lying_side", "lying_toward")),
                        ("침대·소파(의자) 눕기", lambda T: T["scenario"] == "bed_lie"),
                        ("그 외 정상·징후·기본", lambda T: T["fall"] == 0 and T["scenario"] not in ("floor_lie", "pushup_plank", "stretching", "lying_side", "lying_toward", "bed_lie"))):
            idx = [i for i, T in enumerate(takes) if fn(T)]
            n = sum(res[i] is not None for i in idx)
            b_rows.append(dict(lie_long=lie_long, group=grp, takes=len(idx), long_lie=n, pct=100 * n / max(len(idx), 1),
                               scenarios=",".join(sorted({takes[i]["scenario"] for i in idx if res[i] is not None}))))
    wcsv(os.path.join(OUT, "v2_pathB_review.csv"), b_rows)
    # ---- 프로그램 시작 시 이미 누워 있는 경우: 기준 자세 없이 '마지막 구간'부터 재생 (ROI 사용)
    s_rows = []
    for T in takes:
        if T["scenario"] not in ("fall_left", "fall_right", "fall_forward", "fall_backward", "chair_to_floor", "push_fall", "fall",
                                 "floor_lie", "lying_side", "lying_toward", "bed_lie"):
            continue
        fm = T["live"] & (T["seg"] == T["final_seg"])
        if not fm.any():
            continue
        start = np.where(fm)[0][0]
        det = F2.FallDetector(roi=FLOOR_ROI_1202, **dict(final, lie_long=5.0))
        hit, last_lie = None, 0.0
        for i in range(start, len(T["t"])):
            if not T["live"][i]:
                continue
            has = bool(np.isfinite(T["box"][i, 0]))
            out = det.update(float(T["t"][i]), T["kpts"][i].tolist() if has else None, T["box"][i].tolist() if has else None,
                             str(T["pred"][i]) if has else None)
            last_lie = out["lie_s"]
            inc = out.get("incident")
            if inc and hit is None:
                hit = float(T["t"][i] - T["t"][start])
        s_rows.append(dict(scenario=T["scenario"], person=T["pid"], observed_s=round(float(T["t"][len(T["t"]) - 1] - T["t"][start]), 1),
                           max_lie_s=last_lie, long_lie_at_5s=hit, ref_available=False))
    wcsv(os.path.join(OUT, "v2_start_lying.csv"), s_rows)
    # ---- 세션 연속 재생 (실제 운영과 같은 조건)
    by_sess = {}
    for T in takes:
        by_sess.setdefault(T["session"], []).append(T)
    cont = {"v1": [], "v2": []}
    avail = {"v2": [0, 0]}
    for name, ts_ in by_sess.items():
        frames = sorted([(T["t_abs0"] + T["t"][i], T, i) for T in ts_ for i in range(len(T["t"])) if T["live"][i]], key=lambda x: x[0])
        for tag, cls in (("v1", F1.FallDetector), ("v2", F2.FallDetector)):
            det = cls() if cls is F1.FallDetector else cls(roi=FLOOR_ROI_1202, **final)
            first, prev_seq = {}, None
            for tt, T, i in frames:
                has = bool(np.isfinite(T["box"][i, 0]))
                out = det.update(float(tt), T["kpts"][i].tolist() if has else None, T["box"][i].tolist() if has else None,
                                 str(T["pred"][i]) if has else None)
                ok = (T["t"][i] >= -1.0) if T["fall"] else (T["seg"][i] != "prep")
                if tag == "v1":
                    new = out["state"] == "FALL" and prev_seq != "FALL"
                    prev_seq = out["state"]
                else:
                    inc = out.get("incident")
                    new = bool(inc and inc["kind"] == "FALL" and inc["seq"] != prev_seq)
                    if inc:
                        prev_seq = inc["seq"] if new else prev_seq
                    if T["seg"][i] != "prep":
                        avail["v2"][1] += 1
                        avail["v2"][0] += out["state"] not in ("INIT", "UNKNOWN", "NO_PERSON", "CAMERA_ERROR")
                if new and ok and id(T) not in first:
                    first[id(T)] = tt
            cont[tag] += [(T, first.get(id(T))) for T in ts_]
    m_c1 = metrics_from([x[0] for x in cont["v1"]], [x[1] for x in cont["v1"]])
    m_c2 = metrics_from([x[0] for x in cont["v2"]], [x[1] for x in cont["v2"]])
    comp = [dict(method="v1 (기존 상태 머신, dev 선정값)", **m_v1), dict(method="v2 경로 A (dev 전체 선정, 클래스 재생)", **m_v2),
            dict(method="v2 경로 A (사람 단위 4겹 교차검증)", **mp), dict(method="v1 세션 연속 재생", **m_c1),
            dict(method="v2 세션 연속 재생", **m_c2)]
    wcsv(os.path.join(OUT, "v2_method_comparison.csv"), comp)
    summary = dict(final_params=final, plateau=plat, vector_vs_replay=dict(vec={k: m_vec[k] for k in ("tp", "fn", "fp", "tn")},
                   replay={k: m_v2[k] for k in ("tp", "fn", "fp", "tn")}), continuous_judgeable_pct=100 * avail["v2"][0] / max(avail["v2"][1], 1),
                   floor_roi_1202=FLOOR_ROI_1202, timing=dict(signals_s=round(t_sig, 1), grid_s=round(t_grid, 1), replay_s=round(t_rep, 1),
                   total_s=round(time.time() - t0, 1)), combos=len(combos))
    json.dump(summary, open(os.path.join(OUT, "v2_summary.json"), "w"), indent=1, ensure_ascii=False, default=float)
    print(json.dumps(summary, ensure_ascii=False, default=float)[:1500])
    for r in comp:
        print(f"{r['method'][:34]:34s} TP{r['tp']} FN{r['fn']} FP{r['fp']} TN{r['tn']} rec={r['recall']:.3f} fpr={r['fpr']:.3f} f1={r['f1']:.3f} lat={r['lat_med']:.2f}/{r['lat_p95']:.2f}")


if __name__ == "__main__":
    main()
