#!/usr/bin/env python3
"""실시간 Random Forest(슬라이딩 윈도우) 학습·평가·저장. 추가 촬영 후에도 이 명령 하나로 다시 학습한다.
  cd ~/room_monitor && nice -n 10 .venv/bin/python analysis/train_rf.py            # 학습·평가 (v2 보다 좋으면 적용 설정)
  ... train_rf.py --no-apply   # 평가·저장만, 실시간 적용 설정(cfg/fall_model.json)은 바꾸지 않음
  ... train_rf.py --apply      # 교차검증 결과와 관계없이 적용 (권장하지 않음)
데이터: recordings/ 의 schema 2 세션 중 summary.json 이 있는 세션의 '완료(done)' 시도. split=test 세션은 쓰지 않는다.
사람 구분: 피험자 ID 가 P01 인 세션은 analysis/person_groups.json(외형 그룹 A~D), 그 밖에는 기록된 피험자 ID.
라벨(0.5초 간격 창): 낙상 모사 시도의 쓰러진 뒤 구간(after 시작 +1초 이후, 기본 세트 '쓰러짐'은 유지 3초 이후)=1,
                   정상·징후·기본 자세 시도의 준비 구간 밖 + 낙상 시도의 서 있는 구간(normal)=0, 쓰러지는 도중은 제외.
검증: 사람 단위 교차검증(한 사람을 통째로 빼고 학습). 결합 방식·임계값도 같은 방식으로 고른다.
결과: models/fall_rf_<시각>.json (트리·특징 목록·학습 데이터 목록·설정·검증 결과), analysis/rf_*.csv, analysis/rf_report.json
"""
import argparse, collections, itertools, json, os, resource, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402
from analyze_dataset import take_row, wcsv, OUT  # noqa: E402
sys.path.insert(0, D.ROOT)
import fall_detector as F2  # noqa: E402
import fall_rf as FR  # noqa: E402

ROI_1202 = [[45, 318], [470, 300], [475, 345], [640, 420], [640, 480], [0, 480], [0, 405]]
CAMERA_MOVE = "2026-12-02 16:30:00"   # 16:16 재부팅 뒤 카메라가 실험실로 옮겨짐 → 이후 세션은 바닥 영역 없음
RF_GRID = [dict(n_trees=60, max_depth=d, min_leaf=l) for d, l in ((4, 20), (6, 10), (8, 5))]
COMBO = dict(theta=[0.5, 0.6, 0.7, 0.8], dwell=[1.0, 2.0, 3.0], rv=[0.0, 0.5], theta_f=[0.3, 0.5])


def person_of(s, groups):
    m = s["meta"] or {}
    if m.get("subject") == "P01":
        if s["name"] not in groups and s["name"].startswith("collect_20261203"):
            return "P01_1203"   # 2026-12-03 P01 세션은 한 사람으로 가정 (12-02 외형 그룹과 별개, 사용자 확인 전 가정)
        return groups.get(s["name"])
    return m.get("subject")


def collect(args):
    groups = json.load(open(os.path.join(OUT, "person_groups.json")))
    gmap = {x: g for g, xs in groups.items() if not g.startswith("_") for x in xs}
    sessions, excluded = [], []
    for s in D.list_sessions():
        m = s["meta"] or {}
        if s["schema"] != 2 or m.get("subject") in (None, "SYSTEST"):
            continue
        if not s["summary"]:
            excluded.append(dict(session=s["name"], reason="summary.json 없음 (촬영 중단·전원 꺼짐, 영상 손상 가능)"))
            continue
        if m.get("split") == "test":
            excluded.append(dict(session=s["name"], reason="최종 검증용(test) — 학습·선택에 사용 금지"))
            continue
        p = person_of(s, gmap)
        if not p:
            excluded.append(dict(session=s["name"], reason="피험자 그룹 미확인"))
            continue
        s["pid"] = p
        sessions.append(s)
    takes = []
    for T in D.build_takes(sessions, verbose=False):
        if T["status"] != "done" or T["ann_bad"]:
            if T["status"] not in ("unknown",):
                excluded.append(dict(session=T["session"], take=f"{T['scenario']} att{T['attempt']}", reason=f"상태 {T['status']}"))
            continue
        s = next(x for x in sessions if x["name"] == T["session"])
        T["pid"] = s["pid"]
        T["roi"] = ROI_1202 if (s["meta"].get("started", "") < CAMERA_MOVE) else None
        T["row"] = take_row(T)
        takes.append(T)
    if args is None or not getattr(args, "no_live", False):   # 2026-12-03: 시나리오 녹화(live_runs/)도 학습에 사용
        import live_takes
        lt, lex = live_takes.live_takes()
        for T in lt:
            T["row"] = take_row(T)
            takes.append(T)
        excluded += lex
    return takes, excluded, sessions


def replay(T):
    """v2 를 시도 처음부터 재생 → 프레임별 (t, 특징, v2 FALL 새 사건 여부, 판정창 여부, 라벨)."""
    det = F2.FallDetector(roi=T["roi"])
    win = FR.Window()
    seg_t0 = {}
    for g in set(T["seg"].tolist()):
        seg_t0[g] = T["t"][T["seg"] == g].min()
    rows, prev_seq = [], None
    for i in range(len(T["t"])):
        if not T["live"][i]:
            continue
        has = bool(np.isfinite(T["box"][i, 0]))
        k = T["kpts"][i].tolist() if has else None
        b = T["box"][i].tolist() if has else None
        t = float(T["t"][i])
        out = det.update(t, k, b, str(T["pred"][i]) if has else None)
        inc = out.get("incident")
        newfall = bool(inc and inc["kind"] == "FALL" and not inc["recovered"] and inc["seq"] != prev_seq)
        if inc:
            prev_seq = inc["seq"] if inc["kind"] == "FALL" else prev_seq
        if out.get("hip_drop") is None and out.get("torso_deg") is None:
            continue
        x = win.update(t, out, k, b)
        seg = T["seg"][i]
        ok = (t >= -1.0) if T["fall"] else (seg != "prep")
        y = None
        if T["fall"]:
            if T["scenario"] == "fall":
                y = 1 if (T["label"][i] == "FALL" and t - seg_t0.get(seg, t) >= 3.0) else (0 if seg == "prep" and out["posture"] == "STAND" else None)
            elif seg == "after" and t - seg_t0["after"] >= 1.0:
                y = 1
            elif seg == "normal":
                y = 0
        elif seg != "prep":
            y = 0
        rows.append((t, x, newfall, ok, y))
    return rows


def take_eval(rows, fall, votes, mode, p):
    """시도 단위 경고 여부 (판정창 안 첫 경고). votes: 프레임별 RF 투표(없으면 nan)."""
    pos_since, first = None, None
    for (t, x, newfall, ok, y), v in zip(rows, votes):
        alarm = False
        if mode in ("v2", "rescue", "filter", "both") and newfall:
            if mode in ("filter", "both"):
                alarm = v == v and v >= p["theta_f"]
            else:
                alarm = True
        if mode in ("rescue", "both"):
            if v == v and v >= p["theta"]:
                pos_since = t if pos_since is None else pos_since
                if t - pos_since >= p["dwell"] and (p["rv"] == 0 or (x[7] == x[7] and x[7] >= p["rv"])):
                    alarm = True
            elif v == v:
                pos_since = None
        if alarm and ok:
            first = t
            break
    return first


def metrics(takes, alarms):
    pos = [a for T, a in zip(takes, alarms) if T["fall"]]
    neg = [a for T, a in zip(takes, alarms) if not T["fall"]]
    tp, fp = sum(a is not None for a in pos), sum(a is not None for a in neg)
    fn, tn = len(pos) - tp, len(neg) - fp
    rec, fpr = tp / max(len(pos), 1), fp / max(len(neg), 1)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else 0.0
    lat = [a - T["row"]["t_floor_est"] for T, a in zip(takes, alarms) if T["fall"] and a is not None and T["row"].get("t_floor_est") not in ("", None)]
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=rec, fpr=fpr, precision=prec, f1=f1,
                accuracy=(tp + tn) / max(len(takes), 1),
                lat_med=float(np.median(lat)) if lat else float("nan"), lat_p95=float(np.percentile(lat, 95)) if lat else float("nan"))


def obj(m):
    return (round(m["f1"], 4), -m["fp"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no-apply", action="store_true")
    ap.add_argument("--no-live", action="store_true", help="시나리오 녹화(live_runs/)는 빼고 데이터 수집 세션만 사용")
    ap.add_argument("--modes", default="v2,rescue,filter,both",
                    help="고를 결합 방식 (쉼표). 예: v2,filter = RF 는 급하강 낙상 후보를 거르는 데만 사용 (RF 단독 낙상 판단 없음)")
    a = ap.parse_args()
    t0 = time.time()
    takes, excluded, sessions = collect(a)
    persons = sorted({T["pid"] for T in takes})
    print(f"시도 {len(takes)} (낙상 {sum(T['fall'] for T in takes)}) · 사람 {persons} · 제외 {len(excluded)}", flush=True)
    t1 = time.time()
    R = [replay(T) for T in takes]
    t_replay = time.time() - t1
    # ---- 학습용 창 (0.5초 간격)
    def windows(idx):
        X, Y = [], []
        for i in idx:
            last = -9
            for (t, x, nf, ok, y) in R[i]:
                if y is None or t - last < 0.5:
                    continue
                last = t
                X.append(x)
                Y.append(y)
        return np.array(X, float), np.array(Y, float)
    pid = np.array([T["pid"] for T in takes])
    # ---- RF 하이퍼파라미터: 사람 단위 교차검증 (창 단위 F1)
    t1 = time.time()
    hp_rows, oof = [], {}
    for cfg in RF_GRID:
        tp = fp = fn = 0
        votes_all = {}
        for p in persons:
            tr = [i for i in range(len(takes)) if pid[i] != p]
            te = [i for i in range(len(takes)) if pid[i] == p]
            X, Y = windows(tr)
            m = FR.RF(**cfg).fit(X, Y)
            Xt, Yt = windows(te)
            if len(Yt):
                pr = m.votes(Xt) >= 0.5
                tp += int((pr & (Yt == 1)).sum())
                fp += int((pr & (Yt == 0)).sum())
                fn += int((~pr & (Yt == 1)).sum())
            for i in te:   # 프레임별 투표 (실시간처럼 3프레임마다 계산, 사이는 직전 값 유지)
                vs, last = [], float("nan")
                for k, (t, x, nf, ok, y) in enumerate(R[i]):
                    if k % 3 == 0:
                        last = m.vote(x)
                    vs.append(last)
                votes_all[i] = vs
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        hp_rows.append(dict(cfg, win_tp=tp, win_fp=fp, win_fn=fn, win_precision=prec, win_recall=rec,
                            win_f1=2 * prec * rec / max(prec + rec, 1e-9)))
        oof[json.dumps(cfg)] = votes_all
        print("  RF", cfg, "창 F1", round(hp_rows[-1]["win_f1"], 3), flush=True)
    t_cv = time.time() - t1
    best_cfg = max(hp_rows, key=lambda r: r["win_f1"])
    best_cfg = {k: best_cfg[k] for k in ("n_trees", "max_depth", "min_leaf")}
    V = oof[json.dumps(best_cfg)]
    # ---- 결합 방식: 사람 단위 교차검증으로 선택·평가
    combos = [("v2", {})]
    for th, dw, rv in itertools.product(COMBO["theta"], COMBO["dwell"], COMBO["rv"]):
        combos.append(("rescue", dict(theta=th, dwell=dw, rv=rv)))
    for tf in COMBO["theta_f"]:
        combos.append(("filter", dict(theta_f=tf)))
    for th, dw, rv, tf in itertools.product(COMBO["theta"], COMBO["dwell"], COMBO["rv"], COMBO["theta_f"]):
        combos.append(("both", dict(theta=th, dwell=dw, rv=rv, theta_f=tf)))
    allow = set(a.modes.split(","))
    combos = [c for c in combos if c[0] in allow or c[0] == "v2"]
    table = [[take_eval(R[i], takes[i]["fall"], V[i], mode, p) for i in range(len(takes))] for mode, p in combos]
    met = lambda ci, idx: metrics([takes[i] for i in idx], [table[ci][i] for i in idx])
    allidx = list(range(len(takes)))
    pooled, cv_rows = [None] * len(takes), []
    for p in persons:
        tr = [i for i in allidx if pid[i] != p]
        te = [i for i in allidx if pid[i] == p]
        b = max(range(len(combos)), key=lambda ci: obj(met(ci, tr)))
        for i in te:
            pooled[i] = table[b][i]
        mt = met(b, te)
        cv_rows.append(dict(held_out=p, mode=combos[b][0], params=json.dumps(combos[b][1]), **{k: mt[k] for k in ("tp", "fn", "fp", "tn", "f1")}))
    m_cv = metrics(takes, pooled)
    m_v2 = met(0, allidx)
    v2_cv = m_v2   # v2 는 이 데이터로 다시 고르지 않음 (임계값 고정) → 전체 = 교차검증과 같음
    best_all = max(range(len(combos)), key=lambda ci: obj(met(ci, allidx)))
    m_best_all = met(best_all, allidx)
    improved = m_cv["f1"] > v2_cv["f1"] + 1e-9 and m_cv["fpr"] <= max(v2_cv["fpr"], 0.05) + 1e-9
    # 2026-12-03 안전장치: 데이터 수집 세션만 놓고 봤을 때 낙상 검출률이 지금 적용 중인 모델의 교차검증 검출률보다 낮으면 적용하지 않는다
    #   (쉬운 시나리오 낙상이 많이 섞이면 전체 검출률이 부풀 수 있으므로 기존 데이터 부분으로 비교)
    base_idx = [i for i, T in enumerate(takes) if not T.get("live_run")]
    m_cv_base = metrics([takes[i] for i in base_idx], [pooled[i] for i in base_idx])
    m_v2_base = metrics([takes[i] for i in base_idx], [table[0][i] for i in base_idx])
    prev_rec = None
    try:
        _act = json.load(open(FR.ACTIVE))
        if _act.get("enabled"):
            _pm = json.load(open(os.path.join(D.ROOT, _act["model"])))
            prev_rec = (_pm.get("meta") or _pm)["cv"]["rf"]["recall"]
    except (OSError, ValueError, KeyError, TypeError):
        prev_rec = None
    recall_ok = prev_rec is None or m_cv_base["recall"] >= prev_rec - 1e-9
    print(f"  기존 데이터 부분 검출률: v2 {m_v2_base['recall']:.3f} · 새 모델 {m_cv_base['recall']:.3f} · 적용 중 모델 {prev_rec} → {'통과' if recall_ok else '미달(적용 안 함)'}", flush=True)
    improved = improved and recall_ok
    # ---- 시나리오별 (v2 vs RF 결합, 교차검증 결과)
    sc = collections.OrderedDict()
    for i, T in enumerate(takes):
        d = sc.setdefault(T["scenario"], dict(scenario=T["scenario"], fall=T["fall"], takes=0, v2=0, rf_cv=0, persons=""))
        d["takes"] += 1
        d["v2"] += table[0][i] is not None
        d["rf_cv"] += pooled[i] is not None
        d["persons"] = ",".join(sorted(set(filter(None, d["persons"].split(","))) | {T["pid"]}))
    # ---- 최종 모델 (전체 개발 데이터) 저장
    t1 = time.time()
    X, Y = windows(allidx)
    final = FR.RF(**best_cfg).fit(X, Y)
    t_fit = time.time() - t1
    t1 = time.time()
    for x in X[:500]:
        final.vote(list(x))
    infer_ms = (time.time() - t1) / min(500, len(X)) * 1000
    stamp = time.strftime("%Y%m%d_%H%M")
    path = os.path.join("models", f"fall_rf_{stamp}.json")
    mode, params = combos[best_all]
    meta = dict(version=f"rf-{stamp}", created=time.strftime("%F %T"), algo_v2=F2.VERSION, v2_params={k: v for k, v in F2.DEFAULTS.items()},
                combine=dict(mode=mode, **params), windows=dict(n=len(Y), pos=int(Y.sum())), persons=persons,
                sessions=sorted({T["session"] for T in takes}), takes=len(takes),
                cv=dict(v2=v2_cv, rf=m_cv, folds=cv_rows), rf_cv_choice_note="결합 방식은 사람 단위 교차검증으로 고른 뒤, 저장 모델은 전체 데이터 최고 조합",
                label_rule="쓰러진 뒤(after+1초)=1, 정상·징후·기본(준비 제외)+낙상 전 서기=0, 쓰러지는 도중 제외", features=FR.FEATURES)
    json.dump(final.to_json(meta), open(os.path.join(D.ROOT, path), "w"))
    apply = a.apply or (improved and not a.no_apply)
    prev = {}
    try:
        prev = json.load(open(FR.ACTIVE))
    except (OSError, ValueError):
        pass
    if not a.no_apply:
        act = dict(model=path, enabled=bool(apply), version=meta["version"], combine=meta["combine"], updated=time.strftime("%F %T"),
                   reason=("교차검증에서 v2 보다 F1 향상·오경고율 유지·기존 데이터 검출률 유지" if improved else
                           ("낙상 검출률이 적용 중 모델보다 낮아 적용 안 함 → v2 만 사용" if not recall_ok else "교차검증에서 v2 보다 나아지지 않음 → v2 만 사용"))
                   + (" (--apply 강제)" if a.apply and not improved else ""), previous=prev.get("model"))
        os.makedirs(os.path.dirname(FR.ACTIVE), exist_ok=True)
        json.dump(act, open(FR.ACTIVE, "w"), ensure_ascii=False, indent=1)
    wcsv(os.path.join(OUT, "rf_hyperparams.csv"), hp_rows)
    wcsv(os.path.join(OUT, "rf_cv_folds.csv"), cv_rows)
    wcsv(os.path.join(OUT, "rf_by_scenario.csv"), list(sc.values()))
    wcsv(os.path.join(OUT, "rf_excluded.csv"), excluded)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    rep = dict(model=path, applied=bool(apply) and not a.no_apply, improved=improved, best_rf_cfg=best_cfg, combine_all=dict(mode=mode, **params),
               v2=v2_cv, rf_cv=m_cv, rf_all_dev=m_best_all, base_only=dict(v2=m_v2_base, rf_cv=m_cv_base, prev_recall=prev_rec, recall_ok=recall_ok),
               live_takes=sum(1 for T in takes if T.get("live_run")), windows=meta["windows"], persons=persons,
               takes=len(takes), falls=sum(T["fall"] for T in takes), excluded=len(excluded),
               timing=dict(replay_s=round(t_replay, 1), cv_s=round(t_cv, 1), fit_final_s=round(t_fit, 1), infer_ms_per_window=round(infer_ms, 3),
                           total_s=round(time.time() - t0, 1)), max_rss_mb=round(ru.ru_maxrss / 1024))
    json.dump(rep, open(os.path.join(OUT, "rf_report.json"), "w"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(rep, ensure_ascii=False, default=float, indent=1))


if __name__ == "__main__":
    main()
