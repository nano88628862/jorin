#!/usr/bin/env python3
"""1차 수집 데이터 전수 조사 + 품질 검사 + 특징값 + 기존 자세 판단 성능 + 그래프.
사용: cd ~/room_monitor && nice -n 10 .venv/bin/python analysis/analyze_dataset.py [--no-frames]
원본(recordings/)은 읽기만 한다. 결과:
  analysis/dataset_summary.csv, take_summary.csv, take_features.csv, scenario_comparison.csv,
  posture_confusion.csv, posture_by_scenario.csv, joint_visibility.csv, feature_stats.csv, plots/*.png,
  plots/frames/*.jpg (얼굴 포함 → 자동 업로드 제외 확장자)
  ~/.cache/room_monitor_analysis/frame_features.csv.gz (프레임 단위, 개인·생체 데이터라 업로드 경로 밖)
"""
import argparse, csv, gzip, json, os, resource, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dataset as D  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

OUT = os.path.join(D.ROOT, "analysis")
PLOTS = os.path.join(OUT, "plots")
for fam in ("NanumGothic", "NanumSquare", "Noto Sans CJK KR", "Noto Sans CJK TC", "Noto Sans CJK JP"):
    if any(fam == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fam
        break
plt.rcParams["axes.unicode_minus"] = False
GUARD = 1.0  # 구간 시작 후 이 시간(초)은 자세 전환 중일 수 있으므로 자세 정답 비교에서 제외
PRED_COLS = D.PRED5 + ["UNKNOWN", "NONE"]
KO = {"STAND": "서기", "SIT": "의자앉기", "SQUAT": "쪼그려앉기", "BEND": "허리숙이기", "LYING": "눕기",
      "UNKNOWN": "판단보류", "NONE": "사람없음", "FLOOR_SIT": "바닥앉기", "PRONE": "엎드림/플랭크",
      "WALK": "걷기", "TRANSITION": "전환중", "OTHER": "기타", "RECOVER": "복귀", "FALL": "쓰러짐"}


def wcsv(path, rows, fields=None):
    if not rows:
        open(path, "w").write("")
        return
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def nanstat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, mean=np.nan, median=np.nan, std=np.nan, min=np.nan, max=np.nan, p05=np.nan, p95=np.nan)
    return dict(n=len(x), mean=x.mean(), median=np.median(x), std=x.std(), min=x.min(), max=x.max(),
                p05=np.percentile(x, 5), p95=np.percentile(x, 95))


def fnum(x, nd=1):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


# ======================================================================= 1. 세션 전수 조사
def session_inventory(sessions):
    rows = []
    for s in sessions:
        m, sm = s["meta"] or {}, s["summary"] or {}
        r = dict(session=s["name"], schema=s["schema"] or "없음", subject=m.get("subject", ""), plan=m.get("plan", ""),
                 view=m.get("view", ""), split=m.get("split", ""), round=s.get("round") or "", model=m.get("model", ""),
                 model_format=os.path.splitext(m.get("model", ""))[1].lstrip(".") or "", end_reason=sm.get("why", ""),
                 files=" ".join(s["files"]))
        kp = os.path.join(s["dir"], "keypoints.jsonl")
        r["kp_rows"] = sum(1 for _ in open(kp)) if os.path.exists(kp) else 0
        fcsv = os.path.join(s["dir"], "frames.csv")
        if os.path.exists(fcsv):
            a = np.genfromtxt(fcsv, delimiter=",", skip_header=1)
            a = a.reshape(-1, 3) if a.size else np.zeros((0, 3))
            seq, ts = a[:, 1], a[:, 2]
            r["video_frames_csv"] = len(a)
            r["cam_dup_frames"] = int(len(seq) - len(np.unique(seq)))
            gaps = np.diff(np.sort(np.unique(seq)))
            r["cam_dropped_frames"] = int((gaps[gaps > 1] - 1).sum()) if len(gaps) else 0
            dur = ts.max() - ts.min() if len(ts) > 1 else np.nan
            r["camera_fps"] = fnum((len(ts) - 1) / dur, 2) if dur and dur > 0 else ""
            r["duration_s"] = fnum(dur, 1)
        else:
            r.update(video_frames_csv="", cam_dup_frames="", cam_dropped_frames="", camera_fps="",
                     duration_s=fnum(sm.get("seconds"), 1) if sm.get("seconds") else "")
        v = sm.get("video") or {}
        r["video_frames"] = v.get("frames", "")
        r["video_seconds"] = v.get("video_seconds", "")
        r["video_fix"] = v.get("fix", "")
        sv = sm.get("save") or {}
        r["save_ok"] = sv.get("video_ok", "") if sv else ""
        if s["schema"] == 2 and r["kp_rows"]:
            fr = D.load_frames(s)
            ts = fr["ts"]
            r["proc_fps"] = fnum(len(ts) / (ts.max() - ts.min()), 2) if len(ts) > 1 else ""
            r["kp_dup_rows"] = int(len(fr["cam_seq"]) - len(np.unique(fr["cam_seq"])))
            r["kp_bad_lines"] = int(fr["bad_lines"])
            vf = r["video_frames"] or r["video_frames_csv"]
            r["kp_per_video_frame"] = fnum(r["kp_rows"] / vf, 3) if vf else ""
            live = fr["phase"] != "pause"
            r["person_rate"] = fnum(100 * np.isfinite(fr["box"][live, 0]).mean(), 1)
            full = fr["full"][live]
            r["full_rate"] = fnum(100 * (full == 1).mean(), 1)
            r["infer_ms_median"] = fnum(np.nanmedian(fr["infer_ms"]), 1)
            r["multi_person_rate"] = fnum(100 * (fr["nperson"][live] >= 2).mean(), 1)
        rows.append(r)
    return rows


# ======================================================================= 2. 시도 단위 요약·특징
def final_mask(T):
    return (T["seg"] == T["final_seg"]) & T["live"]


def take_row(T):
    live = T["live"]
    nonprep = live & (T["seg"] != "prep")
    fm = final_mask(T)
    t = T["t"]
    r = {k: T[k] for k in ("session", "round", "subject", "split", "view", "si", "attempt", "scenario", "name",
                           "cat", "cls", "status", "fall", "ann_bad")}
    r["frames"] = int(len(t))
    r["dur_s"] = fnum(t[-1] - t[0], 2)
    r["action_s"] = fnum(t[nonprep].max() - t[nonprep].min(), 2) if nonprep.any() else ""
    r["marks"] = len(T["marks"])
    r["person_rate"] = fnum(100 * T["person"][nonprep].mean(), 1) if nonprep.any() else ""
    r["full_rate"] = fnum(100 * (T["full"][nonprep] == 1).mean(), 1) if nonprep.any() else ""
    r["core_rate_final"] = fnum(100 * T["core_ok"][fm].mean(), 1) if fm.any() else ""
    r["legs_rate_final"] = fnum(100 * T["legs_ok"][fm].mean(), 1) if fm.any() else ""
    r["multi_person_rate"] = fnum(100 * (T["nperson"][nonprep] >= 2).mean(), 1) if nonprep.any() else ""
    # 기록 / 관절 품질 판정
    reasons = []
    if T["status"] != "done":
        reasons.append(f"상태={T['status']}")
    if T["ann_bad"]:
        reasons.append("검토화면 bad 표시")
    if not nonprep.any():
        reasons.append("동작 구간 없음")
    r["record_ok"] = int(not reasons)
    pr = T["person"][nonprep].mean() if nonprep.any() else 0
    cr = T["core_ok"][fm].mean() if fm.any() else 0
    q = []
    if pr < 0.8:
        q.append(f"사람검출 {pr*100:.0f}%")
    if cr < 0.7:
        q.append(f"마지막구간 어깨·골반 {cr*100:.0f}%")
    r["pose_ok"] = int(r["record_ok"] and not q)
    r["exclude_reason"] = "; ".join(reasons + q)
    # 동적 특징 (행동 시작 t=0 기준)
    S = T["S_ref"]
    r["S_ref_px"] = fnum(S, 1)
    w = nonprep & (t >= -1.0)
    v = np.where(w, T["hip_vy_n"], np.nan)
    if np.isfinite(v).any():
        j = int(np.nanargmax(v))
        r["peak_hip_vy_n"], r["t_peak"] = fnum(v[j], 3), fnum(t[j], 2)
    else:
        r["peak_hip_vy_n"] = r["t_peak"] = ""
    r["peak_head_vy_n"] = fnum(np.nanmax(np.where(w, T["head_vy_n"], np.nan)), 3) if np.isfinite(np.where(w, T["head_vy_n"], np.nan)).any() else ""
    tw = np.where(w, T["torso_w"], np.nan)
    r["peak_torso_w"] = fnum(np.nanmax(tw), 1) if np.isfinite(tw).any() else ""
    last = fm & (t >= t[fm].max() - 3.0) if fm.any() else fm
    for key, name in (("hip_drop_n", "hip_drop_final"), ("head_drop_n", "head_drop_final"), ("torso_deg", "torso_final"),
                      ("box_ar", "ar_final"), ("box_bottom", "box_bottom_final"), ("box_h", "box_h_final"),
                      ("knee", "knee_final")):
        x = T[key][last]
        r[name] = fnum(np.nanmedian(x), 3) if np.isfinite(x).any() else ""
    hd = np.where(nonprep, T["hip_drop_n"], np.nan)
    r["max_hip_drop"] = fnum(np.nanmax(hd), 3) if np.isfinite(hd).any() else ""
    # 하강 시간: 최종 하강량의 10% → 90% (중앙값 필터 후)
    r["descent_s"] = ""
    if r["hip_drop_final"] != "" and r["hip_drop_final"] > 0.5:
        Dn = r["hip_drop_final"]
        hs = medfilt(hd, 7)
        i90 = np.where((hs >= 0.9 * Dn) & (t >= -1))[0]
        if len(i90):
            k90 = i90[0]
            i10 = np.where((hs[:k90] <= 0.1 * Dn))[0]
            if len(i10):
                r["descent_s"] = fnum(t[k90] - t[i10[-1]], 2)
                r["t_floor_est"] = fnum(t[k90], 2)
    # 누움 지속·판단 불가
    pf = T["pred"]
    if fm.any():
        r["lying_frac_final"] = fnum(100 * (pf[fm] == "LYING").mean(), 1)
        r["unknown_frac_final"] = fnum(100 * np.isin(pf[fm], ["UNKNOWN", "NONE"]).mean(), 1)
        best = 0.0
        for a, b in D.runs((pf == "LYING") & fm):
            best = max(best, t[b - 1] - t[a])
        r["lying_run_s"] = fnum(best, 2)
        low = fm & ((pf == "LYING") | (T["hip_drop_n"] >= 1.0))
        best = 0.0
        for a, b in D.runs(low):
            best = max(best, t[b - 1] - t[a])
        r["low_run_s"] = fnum(best, 2)
    # 정상 복귀 시간 (복귀 계열): 낮은 자세에서 상승 시작 → 서기 1초 연속
    r["recovery_s"] = ""
    if T["scenario"] in ("recover", "lying_getup"):
        up = np.where(nonprep & (T["hip_vy_n"] < -0.3))[0]
        if len(up):
            t_rise = t[up[0]]
            st = (pf == "STAND") & nonprep & (t > t_rise)
            for a, b in D.runs(st):
                if t[b - 1] - t[a] >= 1.0:
                    r["recovery_s"] = fnum(t[a] - t_rise, 2)
                    break
    return r


def medfilt(x, k=7):
    x = np.asarray(x, float)
    n, h = len(x), k // 2
    out = np.full(n, np.nan)
    for i in range(n):
        w = x[max(0, i - h):i + h + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = np.median(w)
    return out


# ======================================================================= 3. 기존 자세 판단 평가
def posture_eval(takes):
    """정답 라벨이 5개 자세 중 하나인 '유지 구간' 프레임에서 실시간 판단(pred, pred_smooth) 비교."""
    conf = {k: np.zeros((len(D.PRED5), len(PRED_COLS)), int) for k in ("pred", "pred_smooth")}
    all_lab = {}
    per_scen, cause = {}, {}
    feat_rows = {lab: {"torso": [], "knee": [], "ar": [], "hipdrop": []} for lab in D.PRED5}
    for T in takes:
        if T["status"] != "done" or T["ann_bad"]:
            continue
        t, seg = T["t"], T["seg"]
        seg_t0 = {g: t[seg == g].min() for g in set(seg.tolist())}
        since = t - np.array([seg_t0[g] for g in seg])
        m = T["live"] & (since >= GUARD) & (T["label"] != "")
        for lab, pr in zip(T["label"][m], T["pred"][m]):
            all_lab.setdefault(lab, {}).setdefault(pr, 0)
            all_lab[lab][pr] += 1
        m5 = m & np.isin(T["label"], D.PRED5)
        if not m5.any():
            continue
        view = "측면" if T["scenario"].endswith("_side") else ("정면" if T["scenario"].endswith("_front") else "-")
        key = (T["cat"], T["scenario"], view)
        ps = per_scen.setdefault(key, dict(n=0, ok=0, ok_s=0, unk=0))
        for k in ("pred", "pred_smooth"):
            for lab, pr in zip(T["label"][m5], T[k][m5]):
                pr = pr if pr in PRED_COLS else "NONE"
                conf[k][D.PRED5.index(lab), PRED_COLS.index(pr)] += 1
        lab, pr = T["label"][m5], T["pred"][m5]
        ps["n"] += len(lab)
        ps["ok"] += int((lab == pr).sum())
        ps["ok_s"] += int((lab == T["pred_smooth"][m5]).sum())
        ps["unk"] += int(np.isin(pr, ["UNKNOWN", "NONE"]).sum())
        # 오분류 원인 분리: 사람 미검출 / 관절 부족(판단 보류) / 관절 충분한데 오판(규칙·임계값) / 다리 관절 없는 상태 오판
        core, legs = T["core_ok"][m5], T["legs_ok"][m5]
        for l, p, c, g in zip(lab, pr, core, legs):
            if l == p:
                continue
            if p == "NONE":
                why = "사람 미검출"
            elif p == "UNKNOWN":
                why = "관절 부족으로 판단 보류"
            elif c and g:
                why = "관절 충분 → 규칙·임계값 오판"
            else:
                why = "다리 관절 누락 상태 오판"
            cause.setdefault((l, p, why), 0)
            cause[(l, p, why)] += 1
        for l in D.PRED5:
            mm = lab == l
            if mm.any():
                fr_ = feat_rows[l]
                fr_["torso"] += T["torso_deg"][m5][mm].tolist()
                fr_["knee"] += T["knee"][m5][mm].tolist()
                fr_["ar"] += T["box_ar"][m5][mm].tolist()
                fr_["hipdrop"] += T["hip_drop_n"][m5][mm].tolist()
    return conf, all_lab, per_scen, cause, feat_rows


def prf(cm):
    rows = []
    for i, lab in enumerate(D.PRED5):
        tp = cm[i, i]
        fn = cm[i].sum() - tp
        fp = cm[:, i].sum() - tp
        p = tp / (tp + fp) if tp + fp else np.nan
        r = tp / (tp + fn) if tp + fn else np.nan
        f1 = 2 * p * r / (p + r) if p and r and np.isfinite(p) and np.isfinite(r) else np.nan
        rows.append(dict(label=lab, ko=KO[lab], support=int(cm[i].sum()), precision=p, recall=r, f1=f1,
                         undecided_pct=100 * cm[i, -2:].sum() / max(cm[i].sum(), 1)))
    return rows


# ======================================================================= 4. 그래프
SC_ORDER = ["fall_forward", "fall_left", "fall_right", "fall_backward", "chair_to_floor", "standup_collapse", "push_fall",
            "wall_slide", "fall", "floor_lie", "bed_lie", "floor_sit", "stretching", "pushup_plank", "pick_up", "tie_shoes",
            "plop_sit", "stagger_walk", "wall_lean", "head_hold", "stand_fail", "recover", "lying_side", "lying_toward"]


def plot_timeseries(takes, key, ylabel, fname, title, ylim=None):
    ok = [T for T in takes if T["status"] == "done" and not T["ann_bad"]]
    scen = [s for s in SC_ORDER if any(T["scenario"] == s for T in ok)]
    n = len(scen)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.6), sharex=True, squeeze=False)
    grid = np.arange(-3, 16, 0.1)
    for ax, s in zip(axs.flat, scen):
        g = [T for T in ok if T["scenario"] == s]
        ys = []
        for T in g:
            m = T["live"] & np.isfinite(T[key])
            if m.sum() < 5:
                continue
            ax.plot(T["t"][m], T[key][m], lw=0.6, alpha=0.5, color="tab:red" if T["fall"] else "tab:blue")
            ys.append(np.interp(grid, T["t"][m], T[key][m], left=np.nan, right=np.nan))
        if ys:
            with np.errstate(all="ignore"):
                med = np.nanmedian(np.vstack(ys), 0)
            ax.plot(grid, med, color="k", lw=1.6, label="중앙값")
        ax.axvline(0, color="gray", ls="--", lw=0.8)
        ax.set_title(f"{g[0]['name']} ({s}) n={len(g)}", fontsize=8)
        ax.set_xlim(-3, 16)
        if ylim:
            ax.set_ylim(*ylim)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xlabel("행동 안내 시작 기준 시간 (초)", fontsize=8)
    for ax in axs[:, 0]:
        ax.set_ylabel(ylabel, fontsize=8)
    fig.suptitle(f"{title}\n(빨강=낙상 모사, 파랑=정상·징후·기본 자세, 검정=중앙값, 점선=행동 안내 시작 t=0)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, fname), dpi=90)
    plt.close(fig)


def plot_boxplots(rows, fname):
    feats = [("peak_hip_vy_n", "골반 최대 하강 속도 (몸통길이/초)"), ("hip_drop_final", "마지막 3초 골반 하강량 (몸통길이)"),
             ("torso_final", "마지막 3초 몸통 기울기 (도)"), ("ar_final", "마지막 3초 박스 가로/세로"),
             ("descent_s", "하강 시간 10→90% (초)"), ("low_run_s", "마지막 구간 낮은 자세 최장 지속 (초)")]
    ok = [r for r in rows if r["record_ok"]]
    scen = [s for s in SC_ORDER if any(r["scenario"] == s for r in ok)]
    fig, axs = plt.subplots(len(feats), 1, figsize=(16, 3.0 * len(feats)))
    for ax, (k, lab) in zip(axs, feats):
        data, colors = [], []
        for s in scen:
            x = [r[k] for r in ok if r["scenario"] == s and r[k] != ""]
            data.append(x if x else [np.nan])
            colors.append("tab:red" if any(r["fall"] for r in ok if r["scenario"] == s) else "tab:blue")
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False)
        for p, c in zip(bp["boxes"], colors):
            p.set_facecolor(c)
            p.set_alpha(0.35)
        for i, x in enumerate(data):
            ax.scatter(np.full(len(x), i + 1) + np.random.uniform(-0.15, 0.15, len(x)), x, s=10, color=colors[i], zorder=3)
        ax.set_xticks(range(1, len(scen) + 1))
        ax.set_xticklabels(scen, rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(lab, fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    axs[0].set_title("시나리오별 시도 단위 특징값 분포 (빨강=낙상 모사, 파랑=그 외, 점=개별 시도)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, fname), dpi=90)
    plt.close(fig)


def plot_fall_vs_normal(rows, fname):
    ok = [r for r in rows if r["record_ok"] and r["peak_hip_vy_n"] != "" and r["hip_drop_final"] != ""]
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    groups = [("낙상 모사", lambda r: r["fall"] == 1, "tab:red", "o"),
              ("정상 행동(ADL)", lambda r: r["cat"] == "adl", "tab:blue", "s"),
              ("낙상 전 징후", lambda r: r["cat"] == "prefall", "tab:green", "^"),
              ("기본 자세", lambda r: r["cat"] == "basic" and not r["fall"], "tab:gray", "x")]
    for name, fn, c, mk in groups:
        g = [r for r in ok if fn(r)]
        axs[0].scatter([r["peak_hip_vy_n"] for r in g], [r["hip_drop_final"] for r in g], c=c, marker=mk, label=f"{name} (n={len(g)})", s=28)
        g2 = [r for r in g if r["torso_final"] != ""]
        axs[1].scatter([r["hip_drop_final"] for r in g2], [r["torso_final"] for r in g2], c=c, marker=mk, label=name, s=28)
        g3 = [r for r in g if r["descent_s"] != ""]
        axs[2].scatter([r["descent_s"] for r in g3], [r["peak_hip_vy_n"] for r in g3], c=c, marker=mk, label=name, s=28)
    for r in ok:
        if r["scenario"] in ("floor_lie", "bed_lie", "floor_sit", "stretching", "pushup_plank"):
            axs[0].annotate(r["scenario"], (r["peak_hip_vy_n"], r["hip_drop_final"]), fontsize=6, alpha=0.7)
    axs[0].set_xlabel("골반 최대 하강 속도 (몸통길이/초)")
    axs[0].set_ylabel("마지막 3초 골반 하강량 (몸통길이)")
    axs[0].set_title("하강 속도 vs 최종 하강량")
    axs[1].set_xlabel("마지막 3초 골반 하강량 (몸통길이)")
    axs[1].set_ylabel("마지막 3초 몸통 기울기 (도)")
    axs[1].set_title("최종 하강량 vs 몸통 기울기")
    axs[2].set_xlabel("하강 시간 10→90% (초)")
    axs[2].set_ylabel("골반 최대 하강 속도 (몸통길이/초)")
    axs[2].set_title("하강 시간 vs 하강 속도 (하강량>0.5인 시도)")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("낙상 모사 vs 정상 행동: 시도 단위 특징값 비교 (외형 그룹 4명 · 개발 데이터 · ID는 모두 P01로 저장됨)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, fname), dpi=90)
    plt.close(fig)


def plot_joint_conf(takes, fname):
    labs = ["STAND", "SIT", "SQUAT", "BEND", "LYING", "FLOOR_SIT", "PRONE", "WALK", "TRANSITION", "OTHER"]
    mat_v, mat_c, ns = [], [], []
    for lab in labs:
        V, C = [], []
        for T in takes:
            if T["status"] != "done":
                continue
            m = T["live"] & (T["label"] == lab) & T["person"]
            if m.any():
                V.append(T["kvalid"][m])
                C.append(T["kconf"][m])
        if V:
            V, C = np.vstack(V), np.vstack(C)
            mat_v.append(100 * V.mean(0))
            mat_c.append(np.nanmean(C, 0))
            ns.append(len(V))
        else:
            mat_v.append(np.full(17, np.nan))
            mat_c.append(np.full(17, np.nan))
            ns.append(0)
    mat_v = np.array(mat_v)
    fig, ax = plt.subplots(figsize=(15, 6))
    im = ax.imshow(mat_v, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    for i in range(len(labs)):
        for j in range(17):
            if np.isfinite(mat_v[i, j]):
                ax.text(j, i, f"{mat_v[i, j]:.0f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(17))
    ax.set_xticklabels(D.KP_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels([f"{KO.get(l, l)} (n={n})" for l, n in zip(labs, ns)], fontsize=8)
    fig.colorbar(im, label="유효 검출률 (%) — 신뢰도 ≥ 0.5")
    ax.set_title("구간 라벨(실제 자세 예정값)별 관절 유효 검출률 (사람 검출된 프레임 기준)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, fname), dpi=90)
    plt.close(fig)
    return labs, mat_v, np.array(mat_c), ns


def plot_confusion(cm, fname, title):
    fig, ax = plt.subplots(figsize=(9, 6))
    pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{pct[i, j]:.0f}%\n({cm[i, j]})", ha="center", va="center", fontsize=8,
                    color="white" if pct[i, j] > 60 else "black")
    ax.set_xticks(range(len(PRED_COLS)))
    ax.set_xticklabels([KO[c] for c in PRED_COLS])
    ax.set_yticks(range(len(D.PRED5)))
    ax.set_yticklabels([f"{KO[c]} (n={cm[i].sum()})" for i, c in enumerate(D.PRED5)])
    ax.set_xlabel("기존 알고리즘 판단 (posture.py)")
    ax.set_ylabel("구간 정답 라벨 (타이머 예정값, 구간 시작 1초 제외)")
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, label="행 기준 비율 (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, fname), dpi=90)
    plt.close(fig)


def plot_scen_error(per_scen, fname):
    items = sorted(per_scen.items(), key=lambda kv: -(1 - kv[1]["ok"] / max(kv[1]["n"], 1)))
    names = [f"{k[1]}" + (f" [{k[2]}]" if k[2] != "-" else "") for k, _ in items]
    err = [100 * (1 - v["ok"] / max(v["n"], 1)) for _, v in items]
    unk = [100 * v["unk"] / max(v["n"], 1) for _, v in items]
    fig, ax = plt.subplots(figsize=(12, max(4, 0.32 * len(items))))
    y = np.arange(len(items))
    ax.barh(y, err, color="tab:orange", label="오분류율 (판단 보류 포함)")
    ax.barh(y, unk, color="tab:gray", label="그중 판단 보류·사람없음")
    for i, (_, v) in enumerate(items):
        ax.text(err[i] + 1, i, f"n={v['n']}", va="center", fontsize=7)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("프레임 비율 (%) — 정답 라벨이 5개 자세인 유지 구간만")
    ax.set_title("시나리오(·방향)별 기존 자세 판단 오분류율")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, fname), dpi=90)
    plt.close(fig)


# ======================================================================= 5. 대표 프레임 (행동 확인용)
SKEL = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]


def frame_sheets(takes, rows_by_key):
    import cv2
    out = os.path.join(PLOTS, "frames")
    os.makedirs(out, exist_ok=True)
    by_scen = {}
    for T in takes:
        if T["status"] == "done" and T["subject"] != "SYSTEST":
            by_scen.setdefault(T["scenario"], []).append(T)
    caps = {}
    for scen, g in by_scen.items():
        tiles = []
        for T in g:
            r = rows_by_key[(T["session"], T["si"], T["attempt"])]
            nonprep = T["live"] & (T["seg"] != "prep")
            if not nonprep.any():
                continue
            t = T["t"]
            fm = final_mask(T)
            picks = [("start", np.where(nonprep)[0][0])]
            if r.get("t_peak") not in ("", None):
                picks.append(("peak", int(np.argmin(np.abs(t - r["t_peak"])))))
            if fm.any():
                fi = np.where(fm)[0]
                picks.append(("final", fi[len(fi) * 2 // 3]))
            row = []
            for lab, i in picks:
                vf = int(T["vframe"][i])
                cap = caps.get(T["session"])
                if cap is None:
                    cap = caps[T["session"]] = cv2.VideoCapture(os.path.join(D.REC, T["session"], "raw.mp4"))
                img = None
                if vf > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, vf - 1)
                    ok, img = cap.read()
                    img = img if ok else None
                if img is None:
                    img = np.zeros((480, 640, 3), np.uint8)
                kp = T["kvalid"][i]
                kk = T["kpts"][i]
                for a, b in SKEL:
                    if kp[a] and kp[b]:
                        cv2.line(img, tuple(map(int, kk[a, :2])), tuple(map(int, kk[b, :2])), (0, 255, 0), 2)
                for j in range(17):
                    if kp[j]:
                        cv2.circle(img, tuple(map(int, kk[j, :2])), 3, (0, 0, 255), -1)
                img = cv2.resize(img, (256, 192))
                cv2.rectangle(img, (0, 0), (256, 18), (0, 0, 0), -1)
                cv2.putText(img, f"{lab} t={t[i]:.1f} {T['pred'][i]}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                row.append(img)
            while len(row) < 3:
                row.append(np.zeros((192, 256, 3), np.uint8))
            head = np.zeros((192, 150, 3), np.uint8)
            txt = [T["session"][-15:], f"si{T['si']} att{T['attempt']}", f"round {T['round']}", f"pred@end:",
                   f"{r.get('lying_frac_final', '')}% LYING", f"core {r.get('core_rate_final', '')}%"]
            for j, s in enumerate(txt):
                cv2.putText(head, s, (4, 20 + 22 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            tiles.append(np.hstack([head] + row))
        if tiles:
            cv2.imwrite(os.path.join(out, f"{scen}.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
    for c in caps.values():
        c.release()


# ======================================================================= main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-frames", action="store_true", help="대표 프레임 이미지 생성 생략")
    a = ap.parse_args()
    t_start = time.time()
    os.makedirs(PLOTS, exist_ok=True)
    os.makedirs(D.PRIVATE, exist_ok=True)
    sessions = D.list_sessions()
    print(f"[1] 세션 {len(sessions)}개 전수 조사", flush=True)
    inv = session_inventory(sessions)
    wcsv(os.path.join(OUT, "dataset_summary.csv"), inv)
    print("[2] 시도(take) 구성 + 특징값", flush=True)
    takes = D.build_takes(sessions)
    takes = [T for T in takes if not (T["status"] == "unknown" and set(T["seg"].tolist()) <= {"prep"})]
    rows = [take_row(T) for T in takes]
    rows_by_key = {(r["session"], r["si"], r["attempt"]): r for r in rows}
    fields = list(dict.fromkeys(k for r in rows for k in r))
    wcsv(os.path.join(OUT, "take_features.csv"), rows, fields)
    # 프레임 단위 특징 (비공개 경로)
    fp_path = os.path.join(D.PRIVATE, "frame_features.csv.gz")
    with gzip.open(fp_path, "wt", encoding="utf-8") as fp:
        cols = ["session", "si", "attempt", "scenario", "cls", "seg", "label", "pred", "pred_smooth", "t", "live",
                "torso_deg", "knee_l", "knee_r", "hip_y", "head_y", "hip_drop_n", "head_drop_n", "hip_vy_n", "head_vy_n",
                "torso_len", "box_ar", "box_cx", "box_cy", "box_h", "nvalid"]
        fp.write(",".join(cols) + "\n")
        nrow = 0
        for T in takes:
            n = len(T["t"])
            for i in range(n):
                vals = []
                for c in cols:
                    x = T[c][i] if isinstance(T.get(c), np.ndarray) else T[c]
                    if isinstance(x, (float, np.floating)):
                        vals.append("" if not np.isfinite(x) else f"{x:.4g}")
                    else:
                        vals.append(str(x if not isinstance(x, (bool, np.bool_)) else int(x)))
                fp.write(",".join(vals) + "\n")
            nrow += n
    print(f"    프레임 특징 {nrow}행 → {fp_path}", flush=True)

    # 특징값 통계 (시나리오별, 마지막 구간/동작 구간)
    stats = []
    for scen in [s for s in SC_ORDER if any(T["scenario"] == s for T in takes)]:
        g = [T for T in takes if T["scenario"] == scen and T["status"] == "done"]
        for key, ko in (("torso_deg", "몸통 기울기(도)"), ("knee", "무릎 각도(도)"), ("hip_drop_n", "골반 하강량(몸통길이)"),
                        ("hip_vy_n", "골반 수직속도(몸통길이/초, 아래+)"), ("head_drop_n", "머리 하강량(몸통길이)"),
                        ("head_vy_n", "머리 수직속도(몸통길이/초)"), ("torso_len", "어깨-골반 거리(px)"),
                        ("box_ar", "박스 가로/세로"), ("box_cx", "박스 중심 x(0~1)"), ("box_cy", "박스 중심 y(0~1)"),
                        ("torso_w", "몸통 각속도(도/초)")):
            for part, fn in (("동작구간", lambda T: T["live"] & (T["seg"] != "prep")), ("마지막구간", final_mask)):
                x = np.concatenate([T[key][fn(T)] for T in g]) if g else np.array([])
                st = nanstat(x)
                stats.append(dict(scenario=scen, cls=g[0]["cls"] if g else "", part=part, feature=key, feature_ko=ko, takes=len(g), **st))
    wcsv(os.path.join(OUT, "feature_stats.csv"), stats)

    # 시나리오 비교 (시도 단위 특징 집계)
    comp = []
    for scen in [s for s in SC_ORDER if any(r["scenario"] == s for r in rows)]:
        g = [r for r in rows if r["scenario"] == scen]
        ok = [r for r in g if r["record_ok"]]
        c = dict(scenario=scen, name=g[0]["name"], cat=g[0]["cat"], fall=g[0]["fall"], takes_all=len(g),
                 takes_done=len(ok), takes_pose_ok=sum(r["pose_ok"] for r in ok),
                 redone_or_interrupted=sum(r["status"] in ("redone", "interrupted") for r in g),
                 rounds=len(set(r["round"] for r in ok)))
        for k in ("peak_hip_vy_n", "hip_drop_final", "torso_final", "ar_final", "descent_s", "low_run_s", "lying_frac_final",
                  "unknown_frac_final", "core_rate_final", "full_rate", "recovery_s"):
            x = [r[k] for r in ok if r.get(k, "") != ""]
            st = nanstat(x)
            c[f"{k}_median"] = st["median"]
            c[f"{k}_min"] = st["min"]
            c[f"{k}_max"] = st["max"]
        comp.append(c)
    wcsv(os.path.join(OUT, "scenario_comparison.csv"), comp)

    print("[3] 기존 자세 판단 평가", flush=True)
    conf, all_lab, per_scen, cause, feat_rows = posture_eval(takes)
    cm_rows = []
    for k, cm in conf.items():
        for i, lab in enumerate(D.PRED5):
            cm_rows.append(dict(kind=k, label=lab, **{c: int(cm[i, j]) for j, c in enumerate(PRED_COLS)}))
    wcsv(os.path.join(OUT, "posture_confusion.csv"), cm_rows)
    metr = []
    for k, cm in conf.items():
        for r in prf(cm):
            metr.append(dict(kind=k, **r))
        acc = np.trace(cm) / max(cm.sum(), 1)
        metr.append(dict(kind=k, label="전체정확도", support=int(cm.sum()), precision="", recall=acc, f1="", undecided_pct=100 * cm[:, -2:].sum() / max(cm.sum(), 1)))
    wcsv(os.path.join(OUT, "posture_metrics.csv"), metr)
    al = []
    for lab, d in sorted(all_lab.items()):
        n = sum(d.values())
        al.append(dict(label=lab, ko=KO.get(lab, lab), frames=n, **{c: fnum(100 * d.get(c, 0) / n, 1) for c in PRED_COLS}))
    wcsv(os.path.join(OUT, "posture_by_label_all.csv"), al)
    ps = [dict(cat=k[0], scenario=k[1], view=k[2], frames=v["n"], acc_pct=100 * v["ok"] / max(v["n"], 1),
               acc_smooth_pct=100 * v["ok_s"] / max(v["n"], 1), undecided_pct=100 * v["unk"] / max(v["n"], 1)) for k, v in per_scen.items()]
    wcsv(os.path.join(OUT, "posture_by_scenario.csv"), sorted(ps, key=lambda r: r["acc_pct"]))
    wcsv(os.path.join(OUT, "posture_error_causes.csv"),
         sorted([dict(true=k[0], pred=k[1], cause=k[2], frames=v) for k, v in cause.items()], key=lambda r: -r["frames"]))
    thr = []
    for lab, d in feat_rows.items():
        for k, v in d.items():
            thr.append(dict(label=lab, feature=k, **nanstat(v)))
    wcsv(os.path.join(OUT, "posture_feature_by_label.csv"), thr)

    print("[4] 그래프", flush=True)
    plot_timeseries(takes, "torso_deg", "몸통 기울기 (도)", "01_torso_angle.png", "행동별 몸통 기울기 시간 변화", (0, 95))
    plot_timeseries(takes, "hip_drop_n", "골반 하강량 (몸통길이, 아래+)", "02_hip_height.png", "행동별 골반 높이 변화 (서 있을 때 대비)", (-1, 4))
    plot_timeseries(takes, "hip_vy_n", "골반 수직 속도 (몸통길이/초, 아래+)", "03_hip_velocity.png", "행동별 골반 수직 이동 속도 (±0.2초 국소회귀)", (-4, 6))
    plot_timeseries(takes, "box_ar", "박스 가로/세로", "04_bbox_ratio.png", "행동별 바운딩 박스 가로세로 비율 변화", (0, 3))
    plot_timeseries(takes, "knee", "무릎 각도 (도, 양쪽 평균)", "05_knee_angle.png", "행동별 무릎 각도 변화", (0, 185))
    plot_boxplots(rows, "06_feature_boxplots.png")
    plot_fall_vs_normal(rows, "07_fall_vs_normal.png")
    labs, mat_v, mat_c, ns = plot_joint_conf(takes, "08_joint_visibility.png")
    wcsv(os.path.join(OUT, "joint_visibility.csv"),
         [dict(label=l, ko=KO.get(l, l), frames=n, **{D.KP_NAMES[j]: fnum(mat_v[i, j], 1) for j in range(17)}) for i, (l, n) in enumerate(zip(labs, ns))])
    plot_confusion(conf["pred"], "09_confusion_matrix.png", "기존 자세 판단 Confusion Matrix (현재 프레임 판단 pred)")
    plot_confusion(conf["pred_smooth"], "09b_confusion_matrix_smooth.png", "기존 자세 판단 Confusion Matrix (10프레임 다수결 pred_smooth)")
    plot_scen_error(per_scen, "10_scenario_error_rate.png")

    # 시도 요약 (기록/관절 품질)
    tsum = [{k: r[k] for k in ("session", "round", "subject", "scenario", "name", "cat", "cls", "status", "si", "attempt", "frames",
                               "dur_s", "person_rate", "full_rate", "core_rate_final", "legs_rate_final", "multi_person_rate",
                               "record_ok", "pose_ok", "exclude_reason", "marks")} for r in rows]
    wcsv(os.path.join(OUT, "take_summary.csv"), tsum)

    if not a.no_frames:
        print("[5] 대표 프레임 이미지", flush=True)
        frame_sheets(takes, rows_by_key)
    ru = resource.getrusage(resource.RUSAGE_SELF)
    res = dict(seconds=round(time.time() - t_start, 1), cpu_s=round(ru.ru_utime + ru.ru_stime, 1), max_rss_mb=round(ru.ru_maxrss / 1024),
               sessions=len(sessions), takes=len(rows), frames=int(sum(len(T["t"]) for T in takes)))
    json.dump(res, open(os.path.join(OUT, "run_stats_analyze.json"), "w"), indent=1)
    print("완료", res)


if __name__ == "__main__":
    main()
