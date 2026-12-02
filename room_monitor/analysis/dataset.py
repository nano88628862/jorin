"""공통 로더 + 특징값 계산 (오프라인 분석 전용, 원본 데이터는 읽기만 한다).

- recordings/*/keypoints.jsonl 을 한 줄씩 읽어 '판단 대상(main) 1명'의 관절·박스와 라벨을 numpy 배열로 만든다.
- 결과는 analysis/cache/<세션>.npz 로 캐시 (원본보다 새로우면 재사용).
- 특징값은 모두 저장된 키포인트에서 다시 계산한다 (conf < 임계값 관절은 NaN, 0 대입 없음).
- 속도는 프레임 수가 아니라 실제 촬영 시각(ts) 기준 국소 선형회귀(±0.2초)로 계산한다.
"""
import glob, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = os.path.join(ROOT, "recordings")
# 관절 좌표 캐시·프레임 단위 특징값은 개인·생체 데이터 → GitHub 자동 업로드(git_autosync.sh) 대상이 아닌 숨김 폴더에 둔다
PRIVATE = os.path.expanduser("~/.cache/room_monitor_analysis")
CACHE = os.path.join(PRIVATE, "cache")
sys.path.insert(0, ROOT)
import posture  # noqa: E402  (실시간 판단 코드와 동일한 함수로 재현 확인용, 수정하지 않음)

W, H = 640, 480
KP_THR = 0.5
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKNE, RKNE, LANK, RANK = range(17)
KP_NAMES = ["코", "왼눈", "오른눈", "왼귀", "오른귀", "왼어깨", "오른어깨", "왼팔꿈치", "오른팔꿈치",
            "왼손목", "오른손목", "왼골반", "오른골반", "왼무릎", "오른무릎", "왼발목", "오른발목"]
STR_FIELDS = ["phase", "seg", "label", "pred", "pred_smooth", "scenario", "cat", "cls"]


# ---------------------------------------------------------------- 세션 목록
def list_sessions():
    out = []
    for d in sorted(glob.glob(os.path.join(REC, "*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        s = dict(name=name, dir=d, meta=None, summary=None, ann=None, schema=None)
        for key, fn in (("meta", "meta.json"), ("summary", "summary.json"), ("ann", "annotations.json")):
            p = os.path.join(d, fn)
            if os.path.exists(p):
                try:
                    s[key] = json.load(open(p))
                except Exception as e:  # 깨진 파일도 목록에는 남긴다
                    s[key + "_err"] = str(e)
        s["schema"] = (s["meta"] or {}).get("schema", 1 if s["meta"] else None)
        s["files"] = sorted(os.listdir(d))
        out.append(s)
    assign_rounds(out)
    return out


def assign_rounds(sessions):
    """schema 2 피험자 세션을 시간순으로 묶음(round). basic 계획이 시작될 때 새 묶음."""
    r = 0
    for s in sessions:
        m = s["meta"] or {}
        if s["schema"] != 2 or m.get("subject") in (None, "SYSTEST"):
            s["round"] = None
            continue
        if m.get("plan") == "basic" or r == 0:
            r += 1
        s["round"] = r


# ---------------------------------------------------------------- 프레임 로드
def load_frames(s, use_cache=True):
    """세션 하나의 프레임 배열 dict. schema 2 전용."""
    kp = os.path.join(s["dir"], "keypoints.jsonl")
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, s["name"] + ".npz")
    if use_cache and os.path.exists(cp) and os.path.getmtime(cp) > os.path.getmtime(kp):
        z = np.load(cp, allow_pickle=False)
        return {k: z[k] for k in z.files}
    cols = {k: [] for k in ["frame", "vframe", "cam_seq", "ts", "t", "si", "attempt", "act", "nperson",
                            "infer_ms", "full"] + STR_FIELDS}
    kpts, boxes, bad_lines = [], [], 0
    nan17 = [[math.nan] * 3] * 17
    with open(kp) as fp:
        for line in fp:
            try:
                r = json.loads(line)
            except Exception:
                bad_lines += 1
                continue
            cols["frame"].append(r.get("frame", -1))
            cols["vframe"].append(r["vframe"] if r.get("vframe") is not None else -1)
            cols["cam_seq"].append(r.get("cam_seq", -1) if r.get("cam_seq") is not None else -1)
            cols["ts"].append(r.get("ts", math.nan))
            cols["t"].append(r.get("t", math.nan))
            cols["si"].append(r.get("si", -1) if r.get("si") is not None else -1)
            cols["attempt"].append(r.get("attempt", -1) if r.get("attempt") is not None else -1)
            cols["act"].append(r.get("act") or 0)
            ps = r.get("persons") or []
            cols["nperson"].append(len(ps))
            cols["infer_ms"].append(r.get("infer_ms") if r.get("infer_ms") is not None else math.nan)
            cols["full"].append(-1 if r.get("full") is None else int(bool(r["full"])))
            for k in STR_FIELDS:
                v = r.get(k)
                cols[k].append("" if v is None else str(v))
            m = r.get("main")
            if m is not None and 0 <= m < len(ps):
                kpts.append(ps[m]["kpts"])
                boxes.append(ps[m]["box"])
            else:
                kpts.append(nan17)
                boxes.append([math.nan] * 4)
    fr = {k: np.array(v) for k, v in cols.items() if k not in STR_FIELDS}
    for k in STR_FIELDS:
        fr[k] = np.array(cols[k], dtype="U24")
    fr["kpts"] = np.array(kpts, dtype=np.float32).reshape(-1, 17, 3)
    fr["box"] = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    fr["bad_lines"] = np.array(bad_lines)
    np.savez_compressed(cp, **fr)
    return fr


# ---------------------------------------------------------------- 특징값
def _mid(k, v, i, j):
    """두 관절 중 유효한 것들의 평균 (n,2). 둘 다 무효면 NaN."""
    a, b = k[:, i, :2], k[:, j, :2]
    va, vb = v[:, i:i + 1], v[:, j:j + 1]
    s = np.where(va, a, 0) + np.where(vb, b, 0)
    n = va.astype(float) + vb.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip((v1 * v2).sum(1) / n, -1, 1)
    out = np.degrees(np.arccos(cos))
    out[~(n > 1e-6)] = np.nan
    return out


def deriv(t, y, half=0.2, min_n=4, min_span=0.15):
    """시각 t(초) 기준 국소 선형회귀 기울기. NaN 표본은 제외하고, 표본 부족 시 NaN."""
    m = np.isfinite(y) & np.isfinite(t)
    t0 = t - np.nanmin(t) if len(t) else t
    tt, yy = np.where(m, t0, 0.0), np.where(m, y, 0.0)
    c = lambda a: np.concatenate([[0.0], np.cumsum(a)])
    S0, St, Sy, Stt, Sty = c(m.astype(float)), c(tt), c(yy), c(tt * tt), c(tt * yy)
    lo = np.searchsorted(t0, t0 - half, "left")
    hi = np.searchsorted(t0, t0 + half, "right")
    n = S0[hi] - S0[lo]
    st, sy, stt, sty = St[hi] - St[lo], Sy[hi] - Sy[lo], Stt[hi] - Stt[lo], Sty[hi] - Sty[lo]
    den = n * stt - st * st
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (n * sty - st * sy) / den
        span = np.sqrt(np.maximum(den, 0)) / np.maximum(n, 1) * 2  # ≈ 2·표준편차(초)
    slope[(n < min_n) | ~(span >= min_span) | ~np.isfinite(slope)] = np.nan
    return slope


def frame_features(fr, thr=KP_THR):
    """프레임별 특징값 dict (모두 길이 n). 관절 미검출은 NaN."""
    k = fr["kpts"].astype(np.float64)
    v = k[:, :, 2] >= thr
    sh, hp = _mid(k, v, LSH, RSH), _mid(k, v, LHIP, RHIP)
    kn, an = _mid(k, v, LKNE, RKNE), _mid(k, v, LANK, RANK)
    d = hp - sh
    L = np.hypot(d[:, 0], d[:, 1])
    L[~(L >= 5)] = np.nan
    torso = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1])))
    torso[~np.isfinite(L)] = np.nan
    knees = []
    for h, kk, aa in ((LHIP, LKNE, LANK), (RHIP, RKNE, RANK)):
        ang = _angle(k[:, h, :2], k[:, kk, :2], k[:, aa, :2])
        ang[~(v[:, h] & v[:, kk] & v[:, aa])] = np.nan
        knees.append(ang)
    head = np.where(v[:, [NOSE]], k[:, NOSE, :2], np.nan)
    eyes_ears = _mid(_mid_stack(k), _mid_stack_v(v), 0, 1)
    head = np.where(np.isfinite(head), head, eyes_ears)
    b = fr["box"].astype(np.float64)
    bw, bh = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        ar = bw / bh
    f = dict(
        torso_deg=torso, torso_len=L,
        knee_l=knees[0], knee_r=knees[1],
        hip_x=hp[:, 0], hip_y=hp[:, 1], head_y=head[:, 1], sh_y=sh[:, 1],
        knee_y=kn[:, 1], ank_y=an[:, 1],
        box_ar=ar, box_cx=(b[:, 0] + b[:, 2]) / 2 / W, box_cy=(b[:, 1] + b[:, 3]) / 2 / H, box_h=bh / H,
        box_bottom=b[:, 3] / H, box_top=b[:, 1] / H,
        core_ok=(v[:, LSH] | v[:, RSH]) & (v[:, LHIP] | v[:, RHIP]),
        legs_ok=(v[:, LKNE] | v[:, RKNE]) & (v[:, LANK] | v[:, RANK]),
        person=np.isfinite(b[:, 0]),
        nvalid=v.sum(1),
    )
    kv = np.vstack(knees)
    cnt = np.isfinite(kv).sum(0)
    f["knee"] = np.where(cnt > 0, np.nansum(kv, 0) / np.maximum(cnt, 1), np.nan)
    return f, v


def _mid_stack(k):
    """눈·귀 4점 평균을 2점 형식으로 맞추기 위한 보조: (눈평균, 귀평균)."""
    return np.stack([k[:, [LEYE, REYE], :].mean(1), k[:, [LEAR, REAR], :].mean(1)], 1)


def _mid_stack_v(v):
    return np.stack([v[:, LEYE] & v[:, REYE], v[:, LEAR] & v[:, REAR]], 1)


def take_keys(fr):
    """(si, attempt) 별 프레임 인덱스 (시각순)."""
    keys = {}
    si, at = fr["si"], fr["attempt"]
    for key in sorted(set(zip(si.tolist(), at.tolist()))):
        idx = np.where((si == key[0]) & (at == key[1]))[0]
        idx = idx[np.argsort(fr["ts"][idx], kind="stable")]
        keys[key] = idx
    return keys


def take_dynamics(fr, f, idx):
    """한 시도(take) 안에서: 기준 몸통길이 S_ref, 정규화 높이·속도 (일시정지 프레임 제외)."""
    ts = fr["ts"][idx].astype(np.float64)
    live = fr["phase"][idx] != "pause"
    up = live & (f["torso_deg"][idx] < 30)
    normal = up & (fr["seg"][idx] == "normal")
    L = f["torso_len"][idx]
    S = np.nanmedian(L[normal]) if np.isfinite(L[normal]).sum() >= 10 else (
        np.nanmedian(L[up]) if np.isfinite(L[up]).sum() >= 10 else np.nanmedian(L[live]) if np.isfinite(L[live]).any() else np.nan)
    hy = np.where(live, f["hip_y"][idx], np.nan)
    hd = np.where(live, f["head_y"][idx], np.nan)
    ref_mask = normal if np.isfinite(hy[normal]).sum() >= 10 else up
    hy_ref = np.nanmedian(hy[ref_mask]) if np.isfinite(hy[ref_mask]).any() else np.nan
    hd_ref = np.nanmedian(hd[ref_mask]) if np.isfinite(hd[ref_mask]).any() else np.nan
    td = np.where(live, f["torso_deg"][idx], np.nan)
    out = dict(ts=ts, live=live, S_ref=S, hip_y_ref=hy_ref, head_y_ref=hd_ref,
               hip_vy=deriv(ts, hy), head_vy=deriv(ts, hd), torso_w=deriv(ts, td),
               ar_v=deriv(ts, np.where(live, f["box_ar"][idx], np.nan)))
    with np.errstate(invalid="ignore", divide="ignore"):
        out["hip_vy_n"] = out["hip_vy"] / S
        out["head_vy_n"] = out["head_vy"] / S
        out["hip_drop_n"] = (hy - hy_ref) / S      # 서 있을 때 대비 골반 하강량 (몸통길이 단위, 아래로 +)
        out["head_drop_n"] = (hd - hd_ref) / S
    return out


def recompute_posture(fr, idx=None):
    """posture.py 의 features/classify 를 저장된 키포인트에 그대로 적용 (실시간 판단 재현 확인)."""
    idx = np.arange(len(fr["ts"])) if idx is None else idx
    out = np.empty(len(idx), dtype="U8")
    k, b = fr["kpts"], fr["box"]
    for j, i in enumerate(idx):
        if not np.isfinite(b[i, 0]):
            out[j] = "NONE"
            continue
        lab, _ = posture.classify(posture.features(k[i].tolist(), b[i].tolist()))
        out[j] = lab
    return out


def runs(mask):
    """True 연속 구간 [(start, end_exclusive)]."""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


# ---------------------------------------------------------------- 시도(take) 단위 묶음
POSITIVE_SCEN = {"fall"}          # 기본 세트의 '쓰러짐 재현'도 낙상 모사로 본다
PRED5 = ["STAND", "SIT", "SQUAT", "BEND", "LYING"]


def is_fall(cls, scen):
    return cls == "FALL" or scen in POSITIVE_SCEN


def build_takes(sessions, subjects=None, verbose=True):
    """schema 2 세션의 모든 시도(take)를 시계열과 함께 반환.
    take dict: 메타 + 시계열(t: 행동 시작 기준 초) + 기록/관절 품질 플래그."""
    takes = []
    for s in sessions:
        m, sm = s["meta"] or {}, s["summary"] or {}
        if s["schema"] != 2 or not os.path.exists(os.path.join(s["dir"], "keypoints.jsonl")):
            continue
        if subjects and m.get("subject") not in subjects:
            continue
        fr = load_frames(s)
        if not len(fr["ts"]):
            continue
        f, v = frame_features(fr)
        post = np.where(fr["pred"] == "", "NONE", fr["pred"])           # 실시간 판단 (재현 100% 확인)
        ann = ((s.get("ann") or {}).get("takes") or {})
        info = {}
        for st in sm.get("steps", []):
            for tk in st.get("takes") or []:
                info[(st["si"], tk["attempt"])] = (st, tk)
        for key, idx in take_keys(fr).items():
            si, at = key
            if si < 0:
                continue
            st, tk = info.get(key, (None, None))
            scen = fr["scenario"][idx[0]] or fr["step"][idx[0]] if "step" in fr else fr["scenario"][idx[0]]
            cls, cat = fr["cls"][idx[0]], fr["cat"][idx[0]]
            dyn = take_dynamics(fr, f, idx)
            segs = fr["seg"][idx]
            ts = dyn["ts"]
            seg_start = {}
            for g in dict.fromkeys(segs.tolist()):
                seg_start[g] = ts[segs == g].min()
            order = sorted(seg_start, key=seg_start.get)
            nonprep = [g for g in order if g != "prep"]
            act_seg = next((g for g in nonprep if g in ("transition", "action")), nonprep[0] if nonprep else "prep")
            t0 = seg_start.get(act_seg, ts[0])
            final_seg = nonprep[-1] if nonprep else "prep"
            a = ann.get(f"{si}:{at}", {})
            T = dict(session=s["name"], round=s.get("round"), subject=m.get("subject"), split=m.get("split"),
                     view=m.get("view"), si=si, attempt=at, scenario=scen, cat=cat, cls=cls,
                     name=(st or {}).get("name", scen), status=(tk or {}).get("status", "unknown"),
                     fall=int(is_fall(cls, scen)), ann_bad=bool(a.get("bad")), ann_act=a.get("act"),
                     marks=(tk or {}).get("marks") or [], seg_order=order, act_seg=act_seg, final_seg=final_seg,
                     idx=idx, t=ts - t0, t_abs0=t0, seg=segs, label=fr["label"][idx], live=dyn["live"],
                     pred=post[idx], pred_smooth=fr["pred_smooth"][idx], vframe=fr["vframe"][idx],
                     S_ref=dyn["S_ref"], hip_y_ref=dyn["hip_y_ref"],
                     hip_drop_n=dyn["hip_drop_n"], head_drop_n=dyn["head_drop_n"],
                     hip_vy_n=dyn["hip_vy_n"], head_vy_n=dyn["head_vy_n"], torso_w=dyn["torso_w"],
                     infer_ms=fr["infer_ms"][idx], nperson=fr["nperson"][idx], full=fr["full"][idx],
                     kconf=fr["kpts"][idx, :, 2], kvalid=v[idx], kpts=fr["kpts"][idx], box=fr["box"][idx], frames_total=len(fr["ts"]))
            for name in ("torso_deg", "knee", "knee_l", "knee_r", "box_ar", "box_cx", "box_cy", "box_h",
                         "box_bottom", "hip_x", "hip_y", "head_y", "torso_len", "core_ok", "legs_ok", "person", "nvalid"):
                T[name] = f[name][idx]
            takes.append(T)
        if verbose:
            print(f"  {s['name']}: {len(fr['ts'])}행", flush=True)
    return takes
