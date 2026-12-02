"""시나리오 실행 (S1~S10) — pose_stream.py 안에서 동작.

S1~S5  : 사람 수행 실시간 시나리오(기존). live_runs/run_scenario.py 를 그대로 실행한다
         (Jetson 모니터에 안내 창, 판단은 '실제 카메라' 검출 서버). 실행 중 생긴 사건에는 scenario 번호를 붙인다.
R1~R5  : 기존 촬영 데이터 재생(참고용, 2026-12-02 처음엔 S6~S10 이었으나 S6~S10 은 1분 녹화 시나리오로 바뀜).
         + 녹화한 시나리오(live_runs/<시각>_<ID>/)를 같은 방식으로 '다시 검출' 할 수 있다. recordings/ 의 원본 영상(raw.mp4)과 그 프레임의 관절(keypoints.jsonl)을
         원본 촬영 시각 간격 그대로(배속 없음) 재생하면서 v2(fall_detector) 와 v1 에 넣어 실제로 판단한다.
         - 경고를 시간표나 시나리오 이름으로 만들지 않는다. 표시되는 판단은 전부 알고리즘 출력이다.
         - 여러 시도를 이어 붙인 '편집 영상'이다. 각 클립은 서 있는 장면에서 시작·끝나도록 잘랐고,
           경계마다 1초 '편집 경계' 화면을 보여 주며 v2·v1 의 속도·바닥 높이·누움 시간 계산을 끊는다(가짜 급하강 방지).
         - 짧은 누움을 반복·정지시켜 장시간 누움처럼 만들지 않는다. 실제 최장 바닥 누움은 약 19초(30초 단계 상향은 영상 없음).
         - 바닥 영역은 촬영 당시(2026-12-02) 카메라 위치 기준 FLOOR_ROI_1202 를 쓴다(실시간 설정과 별개).
         - 사건은 events.EventManager 로 관제 API 에 보내되 source=replay, test=true, scenario·영상 내 시각을 붙인다.
결과: live_runs/<시각>_<ID>_replay/summary.json, states.csv (영상은 저장하지 않음; 원본은 recordings/ 에 있음)
"""
import csv, glob, json, os, subprocess, sys, threading, time
import cv2
import numpy as np

import fall_detector as F2
import fall_detector_v1 as F1

ROOT = os.path.dirname(os.path.abspath(__file__))
REC = os.path.join(ROOT, "recordings")
RUNS = os.path.join(ROOT, "live_runs")
sys.path.insert(0, os.path.join(ROOT, "analysis"))
sys.path.insert(0, RUNS)
import dataset as DS  # noqa: E402  (keypoints 캐시 로더)
import run_scenario as LIVE  # noqa: E402  (S1~S5 정의)

FLOOR_ROI_1202 = [[45, 318], [470, 300], [475, 345], [640, 420], [640, 480], [0, 480], [0, 405]]
SKEL = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
LVCOL = {"ok": (90, 220, 90), "info": (216, 168, 127), "watch": (63, 210, 255), "warn": (46, 154, 255), "alarm": (99, 77, 255),
         "sensor": (166, 147, 138)}

# ----------------------------------------------------------------------------- S6~S10 정의
# 클립: 세션, 단계 번호(si), 시도 번호(attempt), 시작 규칙, 끝 규칙, 화면 이름, 기대(시나리오 의도)
C = lambda ses, si, att, act, expect, start=("seg", "normal", -1.0), end=("stand_after", 12.0): dict(
    session=ses, si=si, attempt=att, action=act, expect=expect, start=start, end=end)
REPLAY = {
    "R1": dict(name="방향별 낙상 모사", subject="D", session_note="collect_20261202_145801_P01 (낙상 세트, 정면 카메라)",
               purpose="앞·왼쪽·오른쪽·뒤 방향 낙상 모사에서 방향별 검출 차이 확인 (뒤로 넘어짐은 개발 데이터에서 v1 0/4 → v2 2/4)",
               clips=[C("collect_20261202_145801_P01", 0, 2, "앞으로 넘어지기", "FALL", start=("seg", "transition", -2.5)),
                      C("collect_20261202_145801_P01", 1, 1, "왼쪽으로 쓰러지기", "FALL", start=("seg", "transition", -2.5)),
                      C("collect_20261202_145801_P01", 2, 1, "오른쪽으로 쓰러지기", "FALL", start=("seg", "transition", -2.5)),
                      C("collect_20261202_145801_P01", 3, 1, "뒤로 넘어지기", "FALL", start=("seg", "transition", -2.5))]),
    "R2": dict(name="일상생활 중 낙상 모사", subject="B", session_note="collect_20261202_140329_P01 (낙상 세트)",
               purpose="의자에서 바닥으로 이동·일어서다 주저앉기·벽 짚고 주저앉기 등 생활 중 낙상 (결과 자세가 앉음/누움으로 다름)",
               clips=[C("collect_20261202_140329_P01", 4, 3, "의자에서 바닥으로", "FALL", start=("stand_before", "normal", 15.0)),
                      C("collect_20261202_140329_P01", 5, 5, "일어서다 주저앉기", "FALL", start=("seg", "normal", -1.0)),
                      C("collect_20261202_140329_P01", 7, 1, "벽 짚고 주저앉기", "FALL", start=("seg", "transition", -2.5))]),
    "R3": dict(name="정상 행동·오탐 검증", subject="B", session_note="collect_20261202_141236_P01 (정상 행동 세트)",
               purpose="바닥 앉기·물건 줍기·신발끈·스트레칭·플랭크에서 낙상 오경고 여부 (바닥 앉기는 개발 데이터 오경고 사례 포함)",
               clips=[C("collect_20261202_141236_P01", 0, 1, "바닥에 일부러 앉기", "NO_FALL"),
                      C("collect_20261202_141236_P01", 2, 1, "물건 줍기", "NO_FALL", end=("take_end", 0)),
                      C("collect_20261202_141236_P01", 3, 1, "쪼그려 신발끈 묶기", "NO_FALL", end=("take_end", 0)),
                      C("collect_20261202_141236_P01", 6, 1, "스트레칭", "NO_FALL", start=("seg", "action", -1.0)),
                      C("collect_20261202_141236_P01", 7, 1, "팔굽혀펴기·플랭크", "NO_FALL", start=("seg", "transition", -1.0))]),
    "R4": dict(name="불안정 행동 및 자세 변화", subject="C", session_note="collect_20261202_145100_P01 (낙상 전 징후 세트)",
               purpose="비틀거림·일어서다 다시 앉기·벽 짚기·머리 짚기 — 현재 알고리즘은 불안정 행동을 판단하지 않음(근거 데이터 없음). 오경고 없는지와 판단 범위의 한계 확인",
               clips=[C("collect_20261202_145100_P01", 0, 1, "비틀거리며 걷기", "NO_FALL", start=("seg", "action", -1.0), end=("take_end", 0)),
                      C("collect_20261202_145100_P01", 1, 1, "일어서다 다시 앉기", "NO_FALL", start=("seg", "normal", -1.0), end=("take_end", 0)),
                      C("collect_20261202_145100_P01", 2, 1, "벽 짚고 서 있기", "NO_FALL", start=("seg", "action", -1.0), end=("take_end", 0)),
                      C("collect_20261202_145100_P01", 3, 1, "머리 짚고 서 있기", "NO_FALL", start=("seg", "action", -1.0), end=("take_end", 0))]),
    "R5": dict(name="장시간 누움 및 응급관제센터 통합", subject="A", session_note="collect_20261202_132606_P01 (낙상 세트)",
                purpose="쓰러진 뒤 약 17초 바닥 누움(급하강 경로가 놓치고 장시간 누움 10초로 잡히는 실제 사례) → 일어나 정상 복귀 → 새 낙상(새 사건). "
                        "관제센터에서 확인·처리 버튼으로 사건 처리까지 확인. 30초 단계 상향은 실제 영상 없음(추가 촬영 필요)",
                clips=[C("collect_20261202_132606_P01", 1, 1, "왼쪽으로 쓰러진 뒤 오래 누움 → 일어남", "LONG_LIE", start=("seg", "transition", -3.0), end=("stand_after", 15.0)),
                       C("collect_20261202_132606_P01", 2, 2, "오른쪽으로 쓰러짐 → 일어남", "FALL", start=("seg", "transition", -3.0), end=("stand_after", 15.0))]),
}
EXPECT_KO = {"FALL": "낙상 의심 경고", "NO_FALL": "낙상 의심 없음", "LONG_LIE": "장시간 누움 확인 필요(또는 낙상 의심)",
             "REDETECT": "녹화본 다시 검출 (녹화 때 결과와 비교)"}


def recorded_run(dirname):
    """live_runs/<시각>_<ID>/ 녹화본 → 재생 시나리오 정의 (클립 1개, 녹화 당시 바닥 영역 사용)."""
    d = os.path.join(RUNS, os.path.basename(dirname))
    summ = json.load(open(os.path.join(d, "summary.json")))
    if summ.get("kind") != "live_recording" or not os.path.exists(os.path.join(d, "keypoints.jsonl")):
        raise ValueError("관절이 저장된 녹화본이 아님 (S1~S10 녹화 기능으로 만든 폴더만 가능)")
    n = summ["video"]["frames"]
    clip = dict(session=d, si=0, attempt=1, action=f"{summ['scenario']} {summ['name']} 녹화본", expect="REDETECT",
                v_start=1, v_end=n, duration_s=summ["video"].get("real_seconds"), orig_start=summ["started"][11:],
                expect_ko=EXPECT_KO["REDETECT"])
    return dict(id="REC:" + os.path.basename(d), kind="replay", name=f"녹화본 다시 검출 — {summ['scenario']} {summ['name']}",
                subject=summ.get("subject", ""), session_note=os.path.basename(d), purpose="녹화한 영상·관절을 다시 v2·v1 에 넣어 판단",
                clips=[clip], duration_s=clip["duration_s"], edited=False, roi=summ.get("floor_roi"))


def _session(name):
    return {"name": name, "dir": os.path.join(REC, name)}


class _Src:
    """세션 하나의 관절·시각 색인 (캐시)."""
    cache = {}

    @classmethod
    def get(cls, name):
        if name not in cls.cache:
            fr = DS.load_frames(_session(name) if not os.path.isabs(name) else {"name": os.path.basename(name), "dir": name})
            vf = fr["vframe"]
            idx = {int(v): i for i, v in enumerate(vf) if v > 0}
            cap_ts = {}
            base = name if os.path.isabs(name) else os.path.join(REC, name)
            with open(os.path.join(base, "frames.csv")) as fp:
                next(fp)
                for line in fp:
                    a, _, c = line.strip().split(",")
                    cap_ts[int(a)] = float(c)
            summ = json.load(open(os.path.join(base, "summary.json")))
            cls.cache[name] = dict(fr=fr, idx=idx, ts=cap_ts, summary=summ, fps=summ["video"]["measured_fps"],
                                   nvideo=summ["video"]["frames"])
        return cls.cache[name]


def resolve(sid):
    """클립 규칙 → 실제 영상 프레임 구간(vframe) · 길이 · 원본 시각."""
    spec = REPLAY[sid]
    clips = []
    for c in spec["clips"]:
        S = _Src.get(c["session"])
        tk = None
        for st in S["summary"]["steps"]:
            if st["si"] == c["si"]:
                tk = next((t for t in st["takes"] if t["attempt"] == c["attempt"] and t["status"] == "done"), None)
        if tk is None:
            raise ValueError(f"{sid}: 시도 없음 {c}")
        fps, pred, idx = S["fps"], S["fr"]["pred"], S["idx"]
        is_stand = lambda v: v in idx and pred[idx[v]] == "STAND"
        kind, seg, val = c["start"]
        if kind == "seg":
            v0 = int(tk["seg_v"][seg] + val * fps)
        else:  # stand_before: 구간 시작 전 '서기' 1초 연속의 시작점 (최대 val 초 전)
            v0 = int(tk["seg_v"][seg] - fps)
            v = tk["seg_v"][seg]
            run = 0
            while v > tk["seg_v"][seg] - val * fps:
                run = run + 1 if is_stand(v) else 0
                if run >= fps:
                    v0 = v
                    break
                v -= 1
        ek, ev_ = c["end"]
        v1 = tk["vend"]
        if ek == "stand_after":   # 시도가 끝난 뒤 다시 '서기'가 1.5초 이어지는 지점까지 (최대 ev_ 초)
            run, v = 0, tk["vend"]
            while v < min(tk["vend"] + ev_ * fps, S["nvideo"]):
                run = run + 1 if is_stand(v) else 0
                if run >= 1.5 * fps:
                    v1 = v
                    break
                v += 1
            else:
                v1 = int(min(tk["vend"] + ev_ * fps, S["nvideo"]))
        v0 = max(1, v0)
        dur = S["ts"].get(v1, 0) - S["ts"].get(v0, 0)
        clips.append(dict(c, v_start=v0, v_end=v1, duration_s=round(dur, 1),
                          orig_start=time.strftime("%H:%M:%S", time.localtime(S["ts"].get(v0, 0))),
                          seg_v=tk["seg_v"], take_vend=tk["vend"], expect_ko=EXPECT_KO[c["expect"]]))
    total = sum(c["duration_s"] for c in clips) + (len(clips) - 1) * 1.0
    return dict(id=sid, kind="replay", name=spec["name"], subject=spec["subject"], session_note=spec["session_note"],
                purpose=spec["purpose"], clips=clips, duration_s=round(total, 1), edited=len(clips) > 1)


def catalog():
    out = []
    for sid in REPLAY:
        try:
            out.append(resolve(sid))
        except Exception as e:
            out.append(dict(id=sid, kind="replay", name=REPLAY[sid]["name"], error=str(e)))
    return out


# ----------------------------------------------------------------------------- 재생 실행
def _v1_boundary(d):
    d.hist.clear()
    d.last_descent, d.low_since, d.lying_since, d.upright_since, d.missing_since = None, None, None, None, None


class ReplayRun:
    def __init__(self, sc, events, run_id):
        self.sc, self.em, self.run_id = sc, events, run_id
        self.roi = sc["roi"] if "roi" in sc else FLOOR_ROI_1202
        self.det = F2.FallDetector(roi=self.roi)
        self.v1 = F1.FallDetector()
        self.jpg, self.seq, self.cond = None, 0, threading.Condition()
        self.paused, self.stop_flag, self.done = False, False, False
        self.state = dict(status="ready")
        self.log, self.clip_res, self.events_seen = [], [], {}
        self.t_play, self.started = 0.0, time.strftime("%F %T")
        self.th = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.th.start()

    def _emit(self, img):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.cond:
                self.jpg, self.seq = buf.tobytes(), self.seq + 1
                self.cond.notify_all()

    def _wait(self, target_wall):
        while True:
            if self.stop_flag:
                return False
            if self.paused:
                t0 = time.time()
                while self.paused and not self.stop_flag:
                    time.sleep(0.05)
                self.wall0 += time.time() - t0
                target_wall += time.time() - t0
                continue
            dt = target_wall - time.time()
            if dt <= 0:
                return True
            time.sleep(min(dt, 0.05))

    def _run(self):
        sc = self.sc
        self.wall0 = time.time()
        t_virtual0 = 1000.0          # 검출기에 넣는 가상 시각 (클립 사이에 1초 공백 → 누움·속도 시간에 안 들어감)
        play_off = 0.0
        last_log, last_enc = -1.0, 0.0
        for ci, c in enumerate(sc["clips"]):
            S = _Src.get(c["session"])
            cr = dict(clip=ci + 1, action=c["action"], expect=c["expect"], v2_first=None, v2_kind=None, v1_first=None,
                      recovered_at=None, max_lie_s=0.0, states=[])
            self.clip_res.append(cr)
            if ci > 0:   # 편집 경계
                self.det.edit_boundary()
                _v1_boundary(self.v1)
                card = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(card, "EDIT BOUNDARY", (170, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
                cv2.putText(card, f"clip {ci + 1}/{len(sc['clips'])}", (240, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
                self.state = dict(self.state, boundary=True, clip=ci + 1)
                self._emit(card)
                if not self._wait(self.wall0 + play_off + 1.0):
                    break
                play_off += 1.0
                t_virtual0 += 1.0
            cap = cv2.VideoCapture(os.path.join(c["session"] if os.path.isabs(c["session"]) else os.path.join(REC, c["session"]), "raw.mp4"))
            cap.set(cv2.CAP_PROP_POS_FRAMES, c["v_start"] - 1)
            ts0 = S["ts"].get(c["v_start"])
            clip_t = 0.0
            for v in range(c["v_start"], c["v_end"] + 1):
                ok, img = cap.read()
                if not ok:
                    break
                ts = S["ts"].get(v, ts0 + clip_t)
                clip_t = ts - ts0
                if not self._wait(self.wall0 + play_off + clip_t):
                    break
                tv = t_virtual0 + clip_t
                i = S["idx"].get(v)
                fr = S["fr"]
                has = i is not None and bool(np.isfinite(fr["box"][i, 0]))
                k = fr["kpts"][i].tolist() if has else None
                b = fr["box"][i].tolist() if has else None
                pos = (fr["pred"][i] or "NONE") if has else None
                out = self.det.update(tv, k, b, pos)
                o1 = self.v1.update(tv, k, b, pos)
                vt = round(play_off + clip_t, 2)
                meta = dict(scenario=sc["id"], clip=ci + 1, clip_action=c["action"], video_time_s=vt, test=True)
                try:
                    self.em.on_detector(out, snapshot_fn=lambda: self.jpg, source="replay:" + self.run_id, meta=meta)
                except Exception as e:
                    self.state["event_error"] = str(e)[:200]
                inc = out.get("incident")
                if inc and not inc["recovered"] and cr["v2_first"] is None and inc.get("seq") not in self.events_seen:
                    cr["v2_first"], cr["v2_kind"] = round(clip_t, 2), inc["kind"]
                    self.events_seen[inc["seq"]] = ci + 1
                if out["state"] == "RECOVERED" and cr["recovered_at"] is None:
                    cr["recovered_at"] = round(clip_t, 2)
                if o1.get("alarm") and cr["v1_first"] is None:
                    cr["v1_first"] = round(clip_t, 2)
                cr["max_lie_s"] = max(cr["max_lie_s"], out.get("lie_s") or 0.0)
                if not cr["states"] or cr["states"][-1][1] != out["state"]:
                    cr["states"].append([round(clip_t, 1), out["state"]])
                self.t_play = vt
                self.state = dict(status="playing" if not self.paused else "paused", clip=ci + 1, clips=len(sc["clips"]),
                                  action=c["action"], expect=c["expect"], expect_ko=c["expect_ko"], play_s=vt,
                                  total_s=sc["duration_s"], clip_s=round(clip_t, 1), boundary=False,
                                  source=f"{c['session']} v{v}", orig_time=time.strftime("%H:%M:%S", time.localtime(ts)),
                                  v2=_brief(out), v1=dict(state=o1.get("state"), label=F1.label_ko(o1.get("state")),
                                                          reason=o1.get("reason")), posture=pos)
                if vt - last_log >= 0.1:
                    last_log = vt
                    self.log.append(dict(t=vt, clip=ci + 1, v2=out["state"], lie_s=round(out.get("lie_s") or 0, 1),
                                         hip_drop=_r(out.get("hip_drop")), hip_v=_r(out.get("hip_v")), torso=_r(out.get("torso_deg"), 0),
                                         v1=o1.get("state"), posture=pos, inc=(inc or {}).get("kind"), stage=(inc or {}).get("stage")))
                if time.time() - last_enc >= 0.1:
                    last_enc = time.time()
                    self._emit(self._overlay(img, k, b, out, o1, c, ci, vt, ts))
            cap.release()
            play_off += clip_t
            t_virtual0 += clip_t
            if self.stop_flag:
                break
        self.done = True
        self.state = dict(self.state, status="stopped" if self.stop_flag else "finished")
        self.result = self._save()

    def _overlay(self, img, k, b, out, o1, c, ci, vt, ts):
        img = img.copy()
        if self.roi:
            cv2.polylines(img, [np.array(self.roi, np.int32).reshape(-1, 1, 2)], True, (255, 200, 0), 1)
        if k is not None:
            for a, bb in SKEL:
                if k[a][2] >= 0.5 and k[bb][2] >= 0.5:
                    cv2.line(img, (int(k[a][0]), int(k[a][1])), (int(k[bb][0]), int(k[bb][1])), (0, 255, 120), 2)
            for x, y, cf in k:
                if cf >= 0.5:
                    cv2.circle(img, (int(x), int(y)), 3, (0, 80, 255), -1)
        if b is not None:
            cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 220, 255), 2)
        cv2.rectangle(img, (0, 0), (640, 26), (40, 20, 60), -1)
        cv2.putText(img, f"REPLAY (recorded, not live) {self.sc['id']} clip {ci + 1}/{len(self.sc['clips'])}  "
                         f"{vt:5.1f}/{self.sc['duration_s']:.0f}s  orig {time.strftime('%H:%M:%S', time.localtime(ts))}",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1)
        col = LVCOL.get(out.get("level"), (200, 200, 200))
        cv2.rectangle(img, (0, 446), (640, 480), (0, 0, 0), -1)
        lie = out.get("lie_s") or 0
        cv2.putText(img, f"v2: {out['state']}" + (f" lie {lie:.0f}s" if lie >= 1 else "") + f"   v1: {o1.get('state')}",
                    (8, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        return img

    def _save(self):
        d = os.path.join(RUNS, time.strftime("%Y%m%d_%H%M%S_") + self.sc["id"].replace("REC:", "redetect_") + "_replay")
        os.makedirs(d, exist_ok=True)
        evs = [e for e in self.em.list(300) if e.get("source") == "replay" and e.get("scenario") == self.sc["id"]
               and e["created_ts"] >= self.t_wall_start - 1]
        summ = dict(scenario=self.sc["id"], name=self.sc["name"], kind="replay(저장 데이터 재생, 편집 영상)" if self.sc["edited"] else "replay",
                    run_id=self.run_id, started=self.started, finished=time.strftime("%F %T"), stopped_early=self.stop_flag,
                    played_s=round(self.t_play, 1), planned_s=self.sc["duration_s"], algo_v2=F2.VERSION, params_v2=self.det.p,
                    floor_roi=self.roi, source_dirs=sorted({c["session"] for c in self.sc["clips"]}),
                    clips=[dict({k: c[k] for k in ("session", "si", "attempt", "action", "v_start", "v_end", "duration_s", "orig_start", "expect")},
                                result=r) for c, r in zip(self.sc["clips"], self.clip_res)],
                    events=[dict(id=e["id"], kind=e["kind"], stage=e["stage"], clip=e.get("clip"), video_time_s=e.get("video_time_s"),
                                 recovered=e["recovered"], delivery=e["delivery"], admin=e["admin"]["status"]) for e in evs])
        for c, r in zip(summ["clips"], self.clip_res):
            e = c["expect"]
            got = r["v2_kind"]
            c["v2_ok"] = (got is not None) if e in ("FALL", "LONG_LIE") else (got != "FALL")
            c["v1_ok"] = (r["v1_first"] is not None) if e in ("FALL", "LONG_LIE") else (r["v1_first"] is None)
        json.dump(summ, open(os.path.join(d, "summary.json"), "w"), ensure_ascii=False, indent=1, default=float)
        if self.log:
            with open(os.path.join(d, "states.csv"), "w", newline="", encoding="utf-8-sig") as fp:
                w = csv.DictWriter(fp, fieldnames=list(self.log[0].keys()))
                w.writeheader()
                w.writerows(self.log)
        summ["dir"] = d
        return summ


def _r(v, n=2):
    return None if v is None else round(float(v), n)


def _brief(out):
    keep = ("state", "label", "level", "reason", "lie_s", "low_s", "hip_drop", "hip_v", "head_drop", "box_ratio", "torso_deg",
            "posture", "location", "ref_ok", "criteria", "incident", "alarm")
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k in keep}


# ----------------------------------------------------------------------------- 관리자 (한 번에 하나 + 순차 실행)
class Manager:
    def __init__(self, events):
        self.em = events
        self.cur = None          # ReplayRun 또는 dict(kind='live', proc=..., id=..)
        self.queue, self.seq_info = [], None
        self.history = []
        self.lock = threading.Lock()
        self._cat = None
        threading.Thread(target=self._watch, daemon=True).start()

    def catalog(self):
        if self._cat is None:
            self._cat = catalog()
        return self._cat

    def _find(self, sid):
        return next((s for s in self.catalog() if s["id"] == sid), None)

    def busy(self):
        c = self.cur
        if c is None:
            return False
        if isinstance(c, ReplayRun):
            return not c.done
        return c["proc"].poll() is None

    def start(self, sid):
        with self.lock:
            if self.busy():
                return {"ok": False, "msg": "다른 시나리오가 실행 중입니다. 중지 후 시작하세요."}
            if sid.startswith("REC:"):
                try:
                    sc = recorded_run(sid[4:])
                except Exception as e:
                    return {"ok": False, "msg": str(e)}
            else:
                sc = self._find(sid)
            if not sc or sc.get("error"):
                return {"ok": False, "msg": "시나리오 없음" if not sc else sc["error"]}
            run_id = time.strftime("%H%M%S_") + sid
            if sc["kind"] == "replay":
                r = ReplayRun(sc, self.em, run_id)
                r.t_wall_start = time.time()
                self.cur = r
                r.start()
            else:
                env = dict(os.environ, DISPLAY=os.environ.get("DISPLAY", ":0"))
                proc = subprocess.Popen([sys.executable, os.path.join(RUNS, "run_scenario.py"), sid], cwd=ROOT, env=env,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                self.cur = dict(kind="live", id=sid, proc=proc, started=time.time(), name=sc["name"], out=[])
                threading.Thread(target=self._read_live, args=(self.cur,), daemon=True).start()
                self.em.context = {"scenario": sid, "drill": True}
            return {"ok": True, "run_id": run_id, "kind": sc["kind"]}

    def _read_live(self, c):
        for line in c["proc"].stdout:
            c["out"].append(line.rstrip())

    def pause(self, on):
        c = self.cur
        if isinstance(c, ReplayRun) and not c.done:
            c.paused = on
            return {"ok": True}
        return {"ok": False, "msg": "일시정지는 재생 시나리오(S6~S10)만 가능 (S1~S5 는 사람이 수행 중)"}

    def stop(self):
        c = self.cur
        self.queue = []
        if isinstance(c, ReplayRun):
            c.stop_flag = True
        elif c and c["proc"].poll() is None:
            c["proc"].terminate()
        return {"ok": True}

    def restart(self):
        c = self.cur
        sid = c.sc["id"] if isinstance(c, ReplayRun) else (c or {}).get("id")
        if not sid:
            return {"ok": False, "msg": "다시 시작할 시나리오 없음"}
        self.stop()
        for _ in range(50):
            if not self.busy():
                break
            time.sleep(0.1)
        return self.start(sid)

    def sequence(self, ids):
        if self.busy():
            return {"ok": False, "msg": "실행 중인 시나리오를 먼저 중지하세요."}
        ids = [i for i in ids if self._find(i)]
        self.seq_info = dict(ids=ids, started=time.strftime("%F %T"), done=[])
        self.queue = ids[1:]
        return self.start(ids[0]) if ids else {"ok": False, "msg": "목록 비어 있음"}

    def _watch(self):
        last = None
        while True:
            time.sleep(0.5)
            c = self.cur
            if c is None:
                continue
            if not self.busy() and c is not last:
                last = c
                if isinstance(c, ReplayRun):
                    while not hasattr(c, "result"):
                        time.sleep(0.1)
                    self.history.insert(0, _hist_row(c.result))
                    sid = c.sc["id"]
                else:
                    self.em.context = {}
                    sid = c["id"]
                    dirs = sorted(glob.glob(os.path.join(RUNS, f"*_{sid}")), key=os.path.getmtime)
                    res = None
                    if dirs and os.path.getmtime(dirs[-1]) >= c["started"] - 1:
                        try:
                            res = json.load(open(os.path.join(dirs[-1], "summary.json")))
                        except (OSError, ValueError):
                            res = None
                    self.history.insert(0, dict(scenario=sid, kind="live", finished=time.strftime("%F %T"),
                                                result=("통과" if res and res.get("auto_pass") else "실패/미완료") if res else "결과 없음",
                                                detail=" · ".join(("통과 " if x["ok"] else "실패 ") + x["detail"] for x in (res or {}).get("checks", [])),
                                                dir=dirs[-1] if res else None))
                if self.seq_info is not None:
                    self.seq_info["done"].append(sid)
                if self.queue:
                    time.sleep(3)
                    nxt = self.queue.pop(0)
                    self.start(nxt)

    def snapshot(self):
        c = self.cur
        base = dict(busy=self.busy(), queue=list(self.queue), sequence=self.seq_info, history=self.history[:20])
        if isinstance(c, ReplayRun):
            base.update(kind="replay", id=c.sc["id"], name=c.sc["name"], run_id=c.run_id, state=c.state, paused=c.paused,
                        clips=[dict(action=x["action"], expect=x["expect"], duration_s=x["duration_s"]) for x in c.sc["clips"]],
                        clip_results=[dict({k: v for k, v in r.items() if k != "states"}) for r in c.clip_res])
        elif c:
            base.update(kind="live", id=c["id"], name=c["name"], running=c["proc"].poll() is None, log=c["out"][-8:],
                        elapsed=round(time.time() - c["started"], 1))
        return base

    def replay_frame(self, last):
        c = self.cur
        if not isinstance(c, ReplayRun):
            return None, last
        with c.cond:
            c.cond.wait_for(lambda: c.seq > last, timeout=2)
            return c.jpg, c.seq


def _hist_row(res):
    ok2 = sum(c["v2_ok"] for c in res["clips"])
    ok1 = sum(c["v1_ok"] for c in res["clips"])
    return dict(scenario=res["scenario"], kind="replay", finished=res["finished"], stopped_early=res["stopped_early"],
                result=f"v2 기대 일치 {ok2}/{len(res['clips'])} · v1 {ok1}/{len(res['clips'])}",
                detail=" · ".join(f"{c['action']}: v2 {c['result']['v2_kind'] or '없음'}" + (f"@{c['result']['v2_first']}s" if c['result']['v2_first'] is not None else "")
                                  + f" / v1 {'경고' if c['result']['v1_first'] is not None else '없음'}" for c in res["clips"]),
                events=len(res["events"]), dir=res["dir"])
