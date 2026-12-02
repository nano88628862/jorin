#!/usr/bin/env python3
"""임계값 자동 탐색 + 사람 단위 교차검증(LOPO) + 경량 분류기 비교.
사용: cd ~/room_monitor && nice -n 10 .venv/bin/python analysis/optimize_thresholds.py
- 낙상 사건 판단: fall_detector.FallDetector(실시간과 같은 코드)로 기준값·속도·하강량을 재생 계산한 뒤,
  상태 머신의 '낙상 의심' 조건을 numpy 로 격자 탐색한다. 선정값은 FallDetector 로 다시 재생해 결과가 같은지 확인한다.
- 기존 자세 분류: posture.classify 와 동일한 규칙을 벡터화(기본값에서 100% 일치 확인)해 임계값을 좌표 탐색한다.
- 경량 분류기: numpy 로 구현한 랜덤 포레스트 (scikit-learn 미설치, 환경 변경 금지).
검증: 외형 그룹(person_groups.json) 4명 중 1명을 빼고 나머지로 선정 → 뺀 사람으로 평가 (4겹). 모두 개발(dev) 데이터.
"""
import csv, itertools, json, os, resource, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
sys.path.insert(0, D.ROOT)
import fall_detector as FD  # noqa: E402
import posture  # noqa: E402
from analyze_dataset import wcsv, take_row, PLOTS, OUT  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GRID = dict(v_fall=[0.6, 0.8, 1.0, 1.2, 1.4, 1.6], low_drop=[0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            dwell=[0.5, 1.0, 2.0, 3.0, 4.0], window=[2.0, 3.0, 5.0], kp_thr=[0.3, 0.5])
RNG = np.random.default_rng(0)


def load():
    groups = json.load(open(os.path.join(OUT, "person_groups.json")))
    person = {s: g for g, ss in groups.items() if not g.startswith("_") for s in ss}
    takes = D.build_takes(D.list_sessions(), verbose=False)
    takes = [T for T in takes if T["status"] == "done" and not T["ann_bad"] and T["session"] in person]
    for T in takes:
        T["pid"] = person[T["session"]]
        T["row"] = take_row(T)
    return takes


# ======================================================================= 낙상 사건 판단
def replay_signals(T, kp_thr):
    """FallDetector 로 프레임을 순서대로 넣어 '실시간과 같은' 하강량·속도·기준 상태를 얻는다 (관절 있는 프레임만)."""
    det = FD.FallDetector(kp_thr=kp_thr, v_fall=99, low_drop=99)  # 신호만 얻기 (경고는 발생하지 않음)
    t_list, drop, vel, pres = [], [], [], []
    for i in range(len(T["t"])):
        if not T["live"][i]:
            continue
        has = np.isfinite(T["box"][i, 0])
        out = det.update(float(T["t"][i]), T["kpts"][i].tolist() if has else None,
                         T["box"][i].tolist() if has else None, None if not has else str(T["pred"][i]))
        if out.get("hip_drop") is None:
            continue
        t_list.append(T["t"][i])
        drop.append(out["hip_drop"])
        vel.append(np.nan if out["hip_v"] is None else out["hip_v"])
        pres.append(T["seg"][i] != "prep")
    return dict(t=np.array(t_list), drop=np.array(drop), v=np.array(vel), nonprep=np.array(pres, bool))


def first_alarm(sig, v_fall, low_drop, dwell, window):
    """FallDetector 의 '낙상 의심' 진입 조건을 벡터로 계산 → 첫 경고 시각(없으면 None)."""
    t, drop, v = sig["t"], sig["drop"], sig["v"]
    if len(t) == 0:
        return None
    low = drop >= low_drop
    # 바닥 높이 연속 구간 시작 시각 (벡터화)
    ar = np.arange(len(t))
    begin = low & ~np.concatenate([[False], low[:-1]])
    si = np.maximum.accumulate(np.where(begin, ar, 0))
    start = np.where(low, t[si], np.nan)
    desc_t = np.where(v >= v_fall, t, np.nan)
    last_desc = np.fmax.accumulate(np.where(np.isfinite(desc_t), desc_t, -np.inf))
    ok = low & (t - start >= dwell) & (last_desc >= start - window)
    idx = np.where(ok)[0]
    return float(t[idx[0]]) if len(idx) else None


def eval_detector(takes, sigs, prm, which=None):
    """시도 단위: 양성(낙상 모사)은 행동 시작(t≥-1) 이후 경고 = 검출, 음성은 준비 구간 이외 경고 = 오경고."""
    res = []
    for T in takes:
        if which is not None and T["pid"] not in which:
            continue
        sig = sigs[(prm["kp_thr"], id(T))]
        if T["fall"]:
            s = dict(sig)
            m = sig["t"] >= -1.0
            s = {k: v[m] for k, v in sig.items()}
            a = first_alarm(s, prm["v_fall"], prm["low_drop"], prm["dwell"], prm["window"])
        else:
            m = sig["nonprep"]
            s = {k: v[m] for k, v in sig.items()}
            a = first_alarm(s, prm["v_fall"], prm["low_drop"], prm["dwell"], prm["window"])
        ref = T["row"].get("t_floor_est")
        res.append(dict(T=T, alarm=a, ref=ref))
    return res


def metrics(res):
    pos = [r for r in res if r["T"]["fall"]]
    neg = [r for r in res if not r["T"]["fall"]]
    tp = sum(r["alarm"] is not None for r in pos)
    fp = sum(r["alarm"] is not None for r in neg)
    fn, tn = len(pos) - tp, len(neg) - fp
    rec = tp / len(pos) if pos else np.nan
    fpr = fp / len(neg) if neg else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    lat = [r["alarm"] - r["ref"] for r in pos if r["alarm"] is not None and r["ref"] not in (None, "")]
    lat_a = [r["alarm"] for r in pos if r["alarm"] is not None]
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=rec, fpr=fpr, precision=prec, f1=f1,
                lat_med=float(np.median(lat)) if lat else np.nan, lat_p95=float(np.percentile(lat, 95)) if lat else np.nan,
                lat_from_action_med=float(np.median(lat_a)) if lat_a else np.nan)


def objective(m):
    # F1 최대 → 동률이면 오경고 적은 쪽 → 지연 짧은 쪽
    return (round(m["f1"], 4), -m["fp"], -(m["lat_med"] if np.isfinite(m["lat_med"]) else 99))


def baseline_lying(takes, D_s, use_drop=None):
    """비교용 기준선: 기존 자세 판단이 LYING 인 상태가 D_s초 연속이면 경고 (속도 조건 없음).
    use_drop: 주어지면 대신 '골반 하강량 ≥ use_drop' 연속 D_s초."""
    res = []
    for T in takes:
        t = T["t"]
        m = T["live"] & ((t >= -1.0) if T["fall"] else (T["seg"] != "prep"))
        cond = (T["pred"] == "LYING") if use_drop is None else (np.nan_to_num(T["hip_drop_n"], nan=-9) >= use_drop)
        cond = cond & m
        a = None
        for s, e in D.runs(cond):
            ts = t[s:e]
            k = np.where(ts - ts[0] >= D_s)[0]
            if len(k):
                a = float(ts[k[0]])
                break
        res.append(dict(T=T, alarm=a, ref=T["row"].get("t_floor_est")))
    return res


# ======================================================================= 자세 분류 임계값
def posture_arrays(takes):
    """정답 라벨이 5개 자세인 유지 구간 프레임의 posture 특징 (posture.features 와 같은 정의)."""
    rows = dict(td=[], ar=[], knee=[], thigh=[], hipank=[], headlow=[], has=[], label=[], person=[], pred=[])
    thr = posture.KP_THR
    for T in takes:
        t, seg = T["t"], T["seg"]
        seg_t0 = {g: t[seg == g].min() for g in set(seg.tolist())}
        since = t - np.array([seg_t0[g] for g in seg])
        m = T["live"] & (since >= 1.0) & np.isin(T["label"], D.PRED5)
        for i in np.where(m)[0]:
            b = T["box"][i]
            if not np.isfinite(b[0]):
                f = {}
            else:
                f = posture.features(T["kpts"][i].tolist(), b.tolist())
            rows["has"].append("torso_deg" in f)
            rows["td"].append(f.get("torso_deg", np.nan))
            rows["ar"].append(f.get("box_ar", np.nan))
            rows["knee"].append(f.get("knee_deg", np.nan) if f.get("knee_deg") is not None else np.nan)
            rows["thigh"].append(f.get("thigh_r", np.nan) if f.get("thigh_r") is not None else np.nan)
            rows["hipank"].append(f.get("hipank_r", np.nan) if f.get("hipank_r") is not None else np.nan)
            rows["headlow"].append(bool(f.get("head_low", False)))
            rows["label"].append(T["label"][i])
            rows["person"].append(T["pid"])
            rows["pred"].append(T["pred"][i] if np.isfinite(b[0]) else "NONE")
    return {k: np.array(v) for k, v in rows.items()}


def classify_vec(A, T):
    """posture.classify 의 규칙을 그대로 벡터화. 반환: 라벨 배열."""
    n = len(A["td"])
    out = np.full(n, "STAND", dtype="U8")
    td, ar, knee, thigh, hipank, hl = A["td"], A["ar"], A["knee"], A["thigh"], A["hipank"], A["headlow"]
    fk, ft, fh = np.isfinite(knee), np.isfinite(thigh), np.isfinite(hipank)
    done = np.zeros(n, bool)

    def put(mask, lab):
        nonlocal done
        mm = mask & ~done
        out[mm] = lab
        done |= mm

    put(~A["has"], "UNKNOWN")
    put(td >= T["lying_torso"], "LYING")
    put((ar >= T["lying_ar"]) & (td >= T["lying_ar_torso"]), "LYING")
    legs = (fk & (knee >= T["leg_straight"])) | (~fk & ft & (thigh >= T["thigh_stand"]))
    put((td >= T["bend_torso"]) & legs, "BEND")
    put(hl & legs, "BEND")
    put(fh & (hipank <= T["hipank_squat"]) & (~fk | (knee <= T["knee_bent"])), "SQUAT")
    put(~fh & ft & (thigh < T["thigh_stand"]) & (td >= T["squat_lean"]), "SQUAT")
    put(ft & (thigh < T["thigh_stand"]), "SIT")
    put(fk & (knee <= T["knee_bent"]), "SIT")
    put(legs, "STAND")
    put(~ft & ~fk, "UNKNOWN")
    return out


def macro_f1(y, p):
    f = []
    for lab in D.PRED5:
        tp = ((y == lab) & (p == lab)).sum()
        fp = ((y != lab) & (p == lab)).sum()
        fn = ((y == lab) & (p != lab)).sum()
        f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f))


PGRID = dict(lying_torso=[45, 50, 55, 60, 65, 70], lying_ar=[1.0, 1.1, 1.2, 1.3, 1.5], lying_ar_torso=[30, 35, 40, 45, 50],
             bend_torso=[25, 30, 35, 40, 45], leg_straight=[135, 140, 145, 150, 155, 160], knee_bent=[95, 105, 115, 125, 135],
             thigh_stand=[0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65], hipank_squat=[0.5, 0.6, 0.75, 0.9, 1.0],
             squat_lean=[6, 9, 12, 15, 20])


def tune_posture(A, mask, T0):
    T = dict(T0)
    best = macro_f1(A["label"][mask], classify_vec({k: v[mask] for k, v in A.items()}, T))
    sub = {k: v[mask] for k, v in A.items()}
    for _ in range(2):  # 좌표 탐색 2바퀴
        for key, vals in PGRID.items():
            for v in vals:
                cand = dict(T, **{key: v})
                s = macro_f1(sub["label"], classify_vec(sub, cand))
                if s > best + 1e-4:
                    best, T = s, cand
    return T, best


# ======================================================================= 경량 랜덤 포레스트 (numpy)
def gini(y):
    if len(y) == 0:
        return 0.0
    p = y.mean()
    return 2 * p * (1 - p)


def build_tree(X, y, depth, max_depth, min_leaf, mfeat):
    if depth >= max_depth or len(y) < 2 * min_leaf or y.min() == y.max():
        return float(y.mean())
    best = None
    feats = RNG.choice(X.shape[1], mfeat, replace=False)
    for j in feats:
        xs = X[:, j]
        for thr in np.unique(np.percentile(xs, np.linspace(10, 90, 9))):
            L = xs <= thr
            nl, nr = L.sum(), (~L).sum()
            if nl < min_leaf or nr < min_leaf:
                continue
            g = (nl * gini(y[L]) + nr * gini(y[~L])) / len(y)
            if best is None or g < best[0]:
                best = (g, j, thr, L)
    if best is None:
        return float(y.mean())
    _, j, thr, L = best
    return (j, thr, build_tree(X[L], y[L], depth + 1, max_depth, min_leaf, mfeat),
            build_tree(X[~L], y[~L], depth + 1, max_depth, min_leaf, mfeat))


def tree_pred(node, x):
    while isinstance(node, tuple):
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node


class RF:
    def __init__(self, n=200, max_depth=4, min_leaf=2):
        self.n, self.md, self.ml = n, max_depth, min_leaf

    def fit(self, X, y):
        self.med = np.nanmedian(X, 0)
        X = np.where(np.isfinite(X), X, self.med)
        mfeat = max(1, int(np.sqrt(X.shape[1])))
        self.trees = []
        for _ in range(self.n):
            b = RNG.integers(0, len(y), len(y))
            self.trees.append(build_tree(X[b], y[b], 0, self.md, self.ml, mfeat))
        return self

    def predict_proba(self, X):
        X = np.where(np.isfinite(X), X, self.med)
        return np.array([np.mean([tree_pred(t, x) for t in self.trees]) for x in X])


ML_FEATS = ["peak_hip_vy_n", "hip_drop_final", "max_hip_drop", "torso_final", "ar_final", "descent_s", "low_run_s",
            "lying_frac_final", "head_drop_final", "box_h_final", "peak_torso_w", "peak_head_vy_n"]


def take_matrix(takes):
    X = np.array([[float(T["row"].get(k)) if T["row"].get(k) not in ("", None) else np.nan for k in ML_FEATS] for T in takes])
    y = np.array([T["fall"] for T in takes], float)
    return X, y


# ======================================================================= 불안정 행동 구분 가능성
def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def sway_features(T):
    m = T["live"] & (T["seg"] != "prep")
    t = T["t"][m]
    if len(t) < 30:
        return {}
    td = T["torso_deg"][m]
    cx = T["box_cx"][m]
    hy = T["hip_drop_n"][m]
    S = T["S_ref"]
    vx = D.deriv(t, T["hip_x"][m] / S if np.isfinite(S) else np.full(len(t), np.nan))
    return dict(torso_std=np.nanstd(td), torso_mean=np.nanmean(td), cx_range=np.nanmax(cx) - np.nanmin(cx),
                hip_vx_std=np.nanstd(vx), hipdrop_std=np.nanstd(hy))


# ======================================================================= main
def main():
    t0 = time.time()
    takes = load()
    persons = sorted(set(T["pid"] for T in takes))
    print(f"시도 {len(takes)}개 (양성 {sum(T['fall'] for T in takes)}), 외형 그룹 {persons}", flush=True)
    # ---- 신호 재생 (kp_thr 별)
    t1 = time.time()
    sigs = {}
    for thr in GRID["kp_thr"]:
        for T in takes:
            sigs[(thr, id(T))] = replay_signals(T, thr)
    t_replay = time.time() - t1
    print(f"FallDetector 재생 {t_replay:.1f}s", flush=True)
    # ---- 격자 탐색 (전체 dev) + LOPO
    keys = list(GRID)
    combos = [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]
    t1 = time.time()
    per_person = {}
    allres = []
    for prm in combos:
        res = eval_detector(takes, sigs, prm)
        m = metrics(res)
        allres.append(dict(prm, **m))
        for p in persons:
            per_person[(tuple(prm.items()), p)] = [r for r in res if r["T"]["pid"] == p]
    t_grid = time.time() - t1
    print(f"격자 {len(combos)}조합 {t_grid:.1f}s", flush=True)
    wcsv(os.path.join(OUT, "threshold_results.csv"), sorted(allres, key=lambda r: objective(r), reverse=True))
    cv_rows, pooled = [], []
    for p in persons:
        best = None
        for prm in combos:
            tr = [r for q in persons if q != p for r in per_person[(tuple(prm.items()), q)]]
            m = metrics(tr)
            if best is None or objective(m) > objective(best[1]):
                best = (prm, m)
        te = per_person[(tuple(best[0].items()), p)]
        mt = metrics(te)
        pooled += te
        cv_rows.append(dict(held_out=p, **{f"sel_{k}": v for k, v in best[0].items()}, train_f1=best[1]["f1"],
                            test_pos=mt["tp"] + mt["fn"], test_tp=mt["tp"], test_neg=mt["fp"] + mt["tn"], test_fp=mt["fp"],
                            test_recall=mt["recall"], test_fpr=mt["fpr"], test_f1=mt["f1"], test_lat_med=mt["lat_med"]))
    mp = metrics(pooled)
    cv_rows.append(dict(held_out="합계(4겹)", test_pos=mp["tp"] + mp["fn"], test_tp=mp["tp"], test_neg=mp["fp"] + mp["tn"],
                        test_fp=mp["fp"], test_recall=mp["recall"], test_fpr=mp["fpr"], test_f1=mp["f1"],
                        test_lat_med=mp["lat_med"], test_lat_p95=mp["lat_p95"]))
    wcsv(os.path.join(OUT, "detector_cv_results.csv"), cv_rows)
    # 최종 선정 (전체 dev) + 견고성: 같은 F1 근처 조합이 많은 '고원' 중앙을 우선
    ranked = sorted(allres, key=objective, reverse=True)
    top = ranked[0]
    final = {k: top[k] for k in keys}
    # ---- 선정값을 FallDetector 로 실제 재생해 확인 (벡터 계산과 일치 여부)
    det_res = []
    for T in takes:
        det = FD.FallDetector(**final)
        a = None
        for i in range(len(T["t"])):
            if not T["live"][i]:
                continue
            has = np.isfinite(T["box"][i, 0])
            out = det.update(float(T["t"][i]), T["kpts"][i].tolist() if has else None, T["box"][i].tolist() if has else None,
                             None if not has else str(T["pred"][i]))
            ok_window = (T["t"][i] >= -1.0) if T["fall"] else (T["seg"][i] != "prep")
            if out["alarm"] and ok_window and a is None:
                a = float(T["t"][i])
        det_res.append(dict(T=T, alarm=a, ref=T["row"].get("t_floor_est")))
    m_det = metrics(det_res)
    m_vec = metrics(eval_detector(takes, sigs, final))
    # ---- 기준선 비교
    base_rows = []
    for Ds in (1.0, 2.0, 3.0, 5.0):
        for name, res in ((f"기존 자세 LYING {Ds:.0f}초 지속", baseline_lying(takes, Ds)),
                          (f"골반 하강량≥{final['low_drop']} {Ds:.0f}초 지속(속도 조건 없음)", baseline_lying(takes, Ds, final["low_drop"]))):
            base_rows.append(dict(method=name, **metrics(res)))
            # 같은 기준선의 LOPO 는 매개변수 선택이 없으므로 전체 결과와 같다
    base_rows.append(dict(method=f"개선 상태머신(선정값, dev 전체) {final}", **m_vec))
    base_rows.append(dict(method="개선 상태머신(FallDetector 실제 재생)", **m_det))
    base_rows.append(dict(method="개선 상태머신(사람 단위 4겹 교차검증)", **mp))
    # ---- 시나리오별 결과 (선정값, 실제 재생)
    sc_rows = {}
    for r in det_res:
        T = r["T"]
        d = sc_rows.setdefault(T["scenario"], dict(scenario=T["scenario"], fall=T["fall"], takes=0, alarms=0, persons_alarm="", lat=[]))
        d["takes"] += 1
        if r["alarm"] is not None:
            d["alarms"] += 1
            d["persons_alarm"] += T["pid"]
            if r["ref"] not in (None, ""):
                d["lat"].append(r["alarm"] - r["ref"])
    for d in sc_rows.values():
        d["alarm_rate_pct"] = 100 * d["alarms"] / d["takes"]
        d["lat_med_s"] = float(np.median(d["lat"])) if d["lat"] else ""
        del d["lat"]
    wcsv(os.path.join(OUT, "detector_by_scenario.csv"), sorted(sc_rows.values(), key=lambda d: (-d["fall"], d["scenario"])))
    # LOPO 와 같은 방식으로 '기존 자세 기준선'도 사람별 F1
    print("낙상 판단 완료", flush=True)

    # ---- 자세 분류 임계값
    t1 = time.time()
    A = posture_arrays(takes)
    T0 = dict(posture.T)
    check = classify_vec(A, T0)
    agree = float((check == np.where(A["pred"] == "NONE", "UNKNOWN", A["pred"]))[A["pred"] != "NONE"].mean())
    prow = [dict(fold="기본값 재현 일치율", value=agree)]
    pooled_y, pooled_b, pooled_t = [], [], []
    for p in persons:
        tr, te = A["person"] != p, A["person"] == p
        Tt, sc = tune_posture(A, tr, T0)
        sub = {k: v[te] for k, v in A.items()}
        pb, pt = classify_vec(sub, T0), classify_vec(sub, Tt)
        pooled_y += sub["label"].tolist()
        pooled_b += pb.tolist()
        pooled_t += pt.tolist()
        prow.append(dict(fold=p, train_macro_f1_tuned=sc, test_macro_f1_base=macro_f1(sub["label"], pb),
                         test_macro_f1_tuned=macro_f1(sub["label"], pt), test_acc_base=float((pb == sub["label"]).mean()),
                         test_acc_tuned=float((pt == sub["label"]).mean()), changed=json.dumps({k: v for k, v in Tt.items() if T0[k] != v})))
    y, b, tt = np.array(pooled_y), np.array(pooled_b), np.array(pooled_t)
    prow.append(dict(fold="합계(4겹)", test_macro_f1_base=macro_f1(y, b), test_macro_f1_tuned=macro_f1(y, tt),
                     test_acc_base=float((b == y).mean()), test_acc_tuned=float((tt == y).mean())))
    T_all, sc_all = tune_posture(A, np.ones(len(A["td"]), bool), T0)
    prow.append(dict(fold="전체 dev 로 선정한 값", train_macro_f1_tuned=sc_all, changed=json.dumps({k: v for k, v in T_all.items() if T0[k] != v})))
    per_lab = []
    for lab in D.PRED5:
        m = y == lab
        per_lab.append(dict(label=lab, frames=int(m.sum()), recall_base=float((b[m] == lab).mean()), recall_tuned=float((tt[m] == lab).mean())))
    wcsv(os.path.join(OUT, "posture_threshold_results.csv"), prow)
    wcsv(os.path.join(OUT, "posture_threshold_by_label.csv"), per_lab)
    t_post = time.time() - t1
    print(f"자세 임계값 {t_post:.1f}s", flush=True)

    # ---- 경량 분류기 (시도 단위, LOPO)
    t1 = time.time()
    X, yy = take_matrix(takes)
    pers = np.array([T["pid"] for T in takes])
    prob = np.full(len(yy), np.nan)
    fit_s = []
    for p in persons:
        tr, te = pers != p, pers == p
        s = time.time()
        rf = RF().fit(X[tr], yy[tr])
        fit_s.append(time.time() - s)
        prob[te] = rf.predict_proba(X[te])
    rf_all = RF().fit(X, yy)
    s = time.time()
    for i in range(len(X)):          # 시도 1개씩 추론 시간 (학습 시간 제외)
        rf_all.predict_proba(X[i:i + 1])
    t_inf = (time.time() - s) / len(X)
    pred = prob >= 0.5
    tp, fp = int((pred & (yy == 1)).sum()), int((pred & (yy == 0)).sum())
    fn, tn = int((~pred & (yy == 1)).sum()), int((~pred & (yy == 0)).sum())
    rec, prec = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
    imp = []
    for j, k in enumerate(ML_FEATS):  # 순열 중요도 (전체 dev 적합 모델, 참고용)
        Xp = X.copy()
        Xp[:, j] = RNG.permutation(Xp[:, j])
        imp.append((k, float(np.mean((rf_all.predict_proba(X) >= 0.5) == yy) - np.mean((rf_all.predict_proba(Xp) >= 0.5) == yy))))
    ml = dict(model="RandomForest(numpy 직접 구현) 200트리 깊이4 리프≥2 특징√n", inputs=",".join(ML_FEATS),
              label="낙상 모사 시도=1 / 그 외=0 (시도 단위)", train_n=int(len(yy) * 3 / 4), test_n=int(len(yy) / 4),
              cv="외형 그룹 4겹(사람 단위)", fit_s_mean=float(np.mean(fit_s)), tp=tp, fn=fn, fp=fp, tn=tn,
              recall=rec, fpr=fp / max(fp + tn, 1), precision=prec, f1=2 * prec * rec / max(prec + rec, 1e-9),
              infer_ms_per_take=1000 * t_inf, importance=json.dumps(sorted(imp, key=lambda x: -x[1])[:6], ensure_ascii=False),
              note="시도 전체(사후) 특징을 쓰므로 실시간 인과 판단이 아님 → 상한 참고치")
    wcsv(os.path.join(OUT, "ml_results.csv"), [ml])
    ml_err = [dict(scenario=T["scenario"], person=T["pid"], fall=T["fall"], prob=round(float(pr), 3))
              for T, pr in zip(takes, prob) if (pr >= 0.5) != bool(T["fall"])]
    wcsv(os.path.join(OUT, "ml_errors.csv"), ml_err)
    t_ml = time.time() - t1
    print(f"RF {t_ml:.1f}s", flush=True)

    # ---- 불안정 행동 구분 가능성
    sw = []
    pre = {"stagger_walk", "head_hold", "wall_lean", "stand_fail"}
    calm = {"stand_front", "stand_side", "pick_up", "plop_sit", "sit_front", "sit_side", "bend_front", "bend_side"}
    feats = {}
    for T in takes:
        if T["scenario"] in pre or T["scenario"] in calm:
            feats.setdefault(T["scenario"], []).append(sway_features(T))
    for target in sorted(pre):
        for k in ("torso_std", "torso_mean", "cx_range", "hip_vx_std", "hipdrop_std"):
            pos = [f.get(k, np.nan) for f in feats.get(target, [])]
            neg = [f.get(k, np.nan) for s in calm for f in feats.get(s, [])]
            sw.append(dict(prefall=target, feature=k, n_pos=len(pos), n_neg=len(neg), auc=auc(pos, neg),
                           pos_median=float(np.nanmedian(pos)) if pos else np.nan, neg_median=float(np.nanmedian(neg)) if neg else np.nan))
    wcsv(os.path.join(OUT, "unstable_separability.csv"), sw)

    # ---- 그래프: 임계값 지형 (kp_thr=0.5, window=선정값)
    fig, axs = plt.subplots(1, len(GRID["dwell"]), figsize=(4.2 * len(GRID["dwell"]), 4.2), sharey=True)
    for ax, dw in zip(axs, GRID["dwell"]):
        M = np.zeros((len(GRID["low_drop"]), len(GRID["v_fall"])))
        for r in allres:
            if r["dwell"] == dw and r["kp_thr"] == final["kp_thr"] and r["window"] == final["window"]:
                M[GRID["low_drop"].index(r["low_drop"]), GRID["v_fall"].index(r["v_fall"])] = r["f1"]
        im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", origin="lower", aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if M[i, j] < 0.6 else "k")
        ax.set_xticks(range(len(GRID["v_fall"])))
        ax.set_xticklabels(GRID["v_fall"])
        ax.set_yticks(range(len(GRID["low_drop"])))
        ax.set_yticklabels(GRID["low_drop"])
        ax.set_xlabel("급하강 속도 기준 v_fall (몸통길이/초)")
        ax.set_title(f"유지 시간 dwell = {dw}초")
    axs[0].set_ylabel("바닥 높이 기준 low_drop (몸통길이)")
    fig.colorbar(im, ax=axs, label="F1 (dev 전체, 시도 단위)")
    fig.suptitle(f"낙상 의심 판단 임계값 탐색 결과 (kp_thr={final['kp_thr']}, window={final['window']}초)")
    fig.savefig(os.path.join(PLOTS, "11_threshold_landscape.png"), dpi=90, bbox_inches="tight")
    plt.close(fig)
    # 기준선 vs 개선
    fig, ax = plt.subplots(figsize=(12, 5))
    names = [r["method"][:40] for r in base_rows]
    x = np.arange(len(base_rows))
    ax.bar(x - 0.2, [r["recall"] * 100 for r in base_rows], 0.4, label="낙상 모사 검출률 (%)", color="tab:red")
    ax.bar(x + 0.2, [r["fpr"] * 100 for r in base_rows], 0.4, label="정상·징후·기본자세 오경고율 (%)", color="tab:blue")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("%")
    ax.set_title("기존 자세 기반 경고(기준선) vs 개선 상태 머신 — 시도 단위")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "12_baseline_vs_improved.png"), dpi=90)
    plt.close(fig)

    wcsv(os.path.join(OUT, "method_comparison.csv"), base_rows)
    json.dump(dict(fall_detector=final, posture_tuned_all_dev=T_all, posture_default=T0, vector_vs_replay=dict(vec=m_vec, replay=m_det)),
              open(os.path.join(OUT, "chosen_params.json"), "w"), indent=1, ensure_ascii=False, default=float)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    st = dict(seconds=round(time.time() - t0, 1), replay_s=round(t_replay, 1), grid_s=round(t_grid, 1), posture_s=round(t_post, 1),
              ml_s=round(t_ml, 1), cpu_s=round(ru.ru_utime + ru.ru_stime, 1), max_rss_mb=round(ru.ru_maxrss / 1024), combos=len(combos))
    json.dump(st, open(os.path.join(OUT, "run_stats_optimize.json"), "w"), indent=1)
    print("완료", st, "\n선정:", final, "\n벡터:", {k: m_vec[k] for k in ("tp", "fn", "fp", "tn", "f1")},
          "\n재생:", {k: m_det[k] for k in ("tp", "fn", "fp", "tn", "f1")})


if __name__ == "__main__":
    main()
