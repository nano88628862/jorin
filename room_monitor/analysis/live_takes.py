#!/usr/bin/env python3
"""시나리오 녹화(live_runs/<시각>_<ID>/)를 RF 학습용 시도(take)로 바꾼다 (2026-12-03 추가). train_rf.py 가 불러 쓴다.

시나리오 녹화 keypoints.jsonl 은 데이터 수집 세션과 같은 형식이지만 '실제 동작 구간' 라벨이 없다.
그래서 시나리오 시간표(예정값)로 구간을 나누되, 시각이 몇 초 어긋나도 라벨이 틀리지 않게 경계는 넓게 뺀다.
  낙상 시나리오 (fa, fb, lie_end):  [0, fa-1) = normal(정상, y=0) · [fa-1, fb+1) = transition(쓰러지는 도중, 학습 제외)
                                    · [fb+1, lie_end-1) = after(쓰러진 뒤, train_rf 가 +1초 더 띄우고 y=1) · 그 뒤 = recovery(제외)
  정상 시나리오: 카운트다운 제외 전부 normal(y=0)
  두 번 쓰러지는 S6·S7, 앉은 채 끝나는 S5, 천천히 눕는 장시간 누움 S10, 빈 방 V0 은 쓰지 않는다.
사람 구분: 피험자 ID. 2026-12-03 의 P01 은 데이터 수집 세션과 같은 묶음 'P01_1203'(두 명이 같은 ID 사용 → 한 묶음으로 보수적 검증).
"""
import glob, json, os
import numpy as np

import dataset as D

RUNS = os.path.join(D.ROOT, "live_runs")
# (쓰러지기 시작, 쓰러짐 끝, 누운 상태 끝=일어나기 시작) — run_scenario.py 시간표 기준
FALL_SPEC = {
    "S2": (10, 16, 40), "S3": (10, 16, 48), "S5b": (10, 28, 46), "S7b": (12, 27, 46), "S11": (20, 26, 46),
    "S12": (20, 26, 46), "S13": (20, 34, 50), "S14": (24, 30, 48),
    "A1": (10, 16, 40), "A2": (12, 27, 46), "A3": (10, 28, 46), "A4": (14, 20, 42),
    "B1": (10, 16, 20), "B2": (10, 16, 56), "B3": (10, 16, 26), "B4": (10, 16, 56),
    "C3": (10, 16, 42), "C4": (10, 16, 24),
    "V9": (10, 16, 100), "V10": (10, 16, 100), "V11": (10, 16, 100), "V12": (10, 16, 100), "V13": (10, 16, 100),
    "V14": (10, 16, 66), "V14b": (10, 16, 116),
}
NORMAL = {"S1", "S4", "S4c", "S8", "S9", "A5", "A6", "B5", "B6", "C1", "C2", "C5",
          "V1", "V2", "V3", "V4", "V5", "V6", "V7", "V8"}


def _pid(subject, name):
    if subject == "P01" and name.startswith("20261203"):
        return "P01_1203"
    return subject or ("LIVE_" + name[:8])


def _relabel(fr, sid):
    """시나리오 시각 t(fr['t'])로 seg 를 다시 붙인다. 한 녹화 = 한 시도(si=0, attempt=1)."""
    t = fr["t"].astype(float)
    seg = np.full(len(t), "prep", dtype="U40")
    if sid in FALL_SPEC:
        fa, fb, le = FALL_SPEC[sid]
        seg[(t >= 0) & (t < fa - 1)] = "normal"
        seg[(t >= fa - 1) & (t < fb + 1)] = "transition"
        seg[(t >= fb + 1) & (t < le - 1)] = "after"
        seg[t >= le - 1] = "recovery"
        cls = "FALL"
    else:
        seg[t >= 0] = "normal"
        cls = "NORMAL"
    fr = dict(fr)
    fr["seg"] = seg
    fr["si"] = np.zeros(len(t), dtype=int)
    fr["attempt"] = np.ones(len(t), dtype=int)
    fr["cls"] = np.full(len(t), cls, dtype="U40")
    fr["cat"] = np.full(len(t), "scenario", dtype="U40")
    fr["scenario"] = np.full(len(t), "live_" + sid, dtype="U40")
    return fr


def live_takes(since="", verbose=False):
    """학습에 쓸 시나리오 녹화 시도 목록과 제외 목록."""
    takes, excluded = [], []
    for d in sorted(glob.glob(os.path.join(RUNS, "2026*"))):
        name = os.path.basename(d)
        if name.endswith("_replay") or name < since:
            continue
        sp, kp = os.path.join(d, "summary.json"), os.path.join(d, "keypoints.jsonl")
        if not (os.path.exists(sp) and os.path.exists(kp)):
            continue
        try:
            s = json.load(open(sp))
        except ValueError:
            continue
        sid = s.get("scenario", "")
        if s.get("kind") != "live_recording":
            continue
        if sid not in FALL_SPEC and sid not in NORMAL:
            excluded.append(dict(session=name, reason=f"라벨 규칙 없는 시나리오 {sid} (두 번 낙상·앉은 채 끝·빈 방 등)"))
            continue
        need = FALL_SPEC[sid][2] if sid in FALL_SPEC else 30
        if s.get("stopped_early") and (s.get("duration_s") or 0) < need:
            excluded.append(dict(session=name, reason=f"중간 중단 ({s.get('duration_s')}초)"))
            continue
        sess = dict(name="live_" + name, dir=d, meta=dict(subject=s.get("subject"), split="dev", view="정면", schema=2),
                    summary={}, ann=None, schema=2)
        fr = _relabel(D.load_frames(dict(sess, name=name)), sid)
        orig = D.load_frames
        D.load_frames = lambda _s, use_cache=True, _fr=fr: _fr
        try:
            built = D.build_takes([sess], verbose=False)
        finally:
            D.load_frames = orig
        for T in built:
            T.update(status="done", ann_bad=False, pid=_pid(s.get("subject", ""), name), live_run=True,
                     roi=s.get("floor_roi") or None, live_scenario=sid)
            takes.append(T)
        if verbose:
            print(f"  {name}: {sid} {'낙상' if sid in FALL_SPEC else '정상'} {len(fr['t'])}행", flush=True)
    return takes, excluded
