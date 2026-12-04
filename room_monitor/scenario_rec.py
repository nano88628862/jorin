"""1분 단계 시나리오 녹화 (S1~S10) — pose_stream.py 안에서 동작 (GUI: /live '시나리오' 탭).

[녹화 시작] → 5초 카운트다운 → 시나리오 단계 안내(화면·선택 음성) 60초 → 자동 종료·저장.
저장 위치: live_runs/<시각>_<ID>/
  raw.mp4          카메라 원본 프레임 전부 (얼굴 포함 → *.mp4 는 GitHub 자동 업로드 제외)
  frames.csv       vframe,cam_seq,cap_ts (영상 프레임 ↔ 촬영 시각)
  keypoints.jsonl  검출 프레임마다: 판단 대상 관절·박스, 기존 자세(pred), v2 상태·근거·누움 시간, v1 상태, 단계(step)
                   (recordings/ 와 같은 필드 이름 → analysis/dataset.py 로 그대로 읽힘, 다시 검출 가능)
  states.csv       0.1초 간격 판단 요약 / summary.json  자동 판정(예상 vs 실제), 사건, 알고리즘 버전·임계값 / meta.json
판정은 live_runs/run_scenario.py 의 evaluate() 와 같은 규칙. 사람이 실제로 수행한 녹화만 '실제 시험'이다.
"""
import csv, glob, json, os, subprocess, sys, threading, time
import cv2

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "live_runs")
sys.path.insert(0, RUNS)
import run_scenario as RS  # noqa: E402  (S1~S10 정의·판정)

COUNTDOWN = 5.0


class Recorder:
    def __init__(self, events, fall_version="", params_fn=None, cam_fps_fn=None, roi_fn=None):
        self.roi_fn = roi_fn or (lambda: None)
        self.em, self.version = events, fall_version
        self.params_fn = params_fn or (lambda: {})
        self.cam_fps_fn = cam_fps_fn or (lambda: 30.0)
        self.lock = threading.Lock()
        self.cur = None
        self.queue, self.seq_ids = [], None
        self.last_result = None
        self.follower = None       # Jetson 모니터 안내 창 프로세스 (run_scenario.py --follow)

    def show_window(self):
        """처음 S1~S5 때와 같은 전체 화면 안내 창을 Jetson 모니터(DISPLAY :0)에 띄운다 (이미 떠 있으면 그대로)."""
        if self.follower and self.follower.poll() is None:
            return True
        try:
            env = dict(os.environ, DISPLAY=os.environ.get("DISPLAY") or ":0")
            self.follower = subprocess.Popen([sys.executable, os.path.join(RUNS, "run_scenario.py"), "--follow"], cwd=ROOT, env=env,
                                             stdout=subprocess.DEVNULL, stderr=open(os.path.join(RUNS, "follow_window.log"), "a"))
            return True
        except Exception:
            return False

    # ------------------------------------------------------------------ 제어
    def start(self, sid, subject="", note="", window=True):
        with self.lock:
            if self.cur:
                return {"ok": False, "msg": "녹화 중입니다. 중지 후 시작하세요."}
            sc = RS.SCENARIOS.get(sid)
            if not sc:
                return {"ok": False, "msg": "시나리오 없음"}
            d = os.path.join(RUNS, time.strftime("%Y%m%d_%H%M%S_") + sid)
            os.makedirs(d, exist_ok=True)
            now = time.time()
            self.cur = dict(id=sid, sc=sc, dir=d, subject=str(subject)[:40], note=str(note)[:300], t_start=now + COUNTDOWN,
                            started=time.strftime("%F %T"), total=sc["steps"][-1][1], vw=None, vframe=0, seq2v={},
                            fcsv=open(os.path.join(d, "frames.csv"), "w"), kp=open(os.path.join(d, "keypoints.jsonl"), "w"),
                            log=[], last_log=-9.0, paused=False, pause_t=None, paused_total=0.0, nframes=0, ndet=0,
                            first_ts=None, last_ts=None, stop_reason=None, roi=self.roi_fn(), params=dict(self.params_fn()))
            self.cur["fcsv"].write("vframe,cam_seq,cap_ts\n")
            self.em.context = {"scenario": sid, "drill": True, "subject": self.cur["subject"]}
            win = self.show_window() if window else False
            return {"ok": True, "dir": os.path.basename(d), "window": win}

    def pause(self, on):
        with self.lock:
            c = self.cur
            if not c:
                return {"ok": False, "msg": "녹화 중 아님"}
            if on and not c["paused"]:
                c["paused"], c["pause_t"] = True, time.time()
            elif not on and c["paused"]:
                c["paused_total"] += time.time() - c["pause_t"]
                c["paused"], c["pause_t"] = False, None
            return {"ok": True, "paused": c["paused"]}

    def stop(self, reason="사용자 중지"):
        self.queue = []
        with self.lock:
            c = self.cur
            if not c:
                return {"ok": False, "msg": "녹화 중 아님"}
            c["stop_reason"] = reason
            self.cur = None
        threading.Thread(target=self._finish, args=(c,), daemon=True).start()
        return {"ok": True}

    def restart(self):
        c = self.cur
        if not c:
            return {"ok": False, "msg": "녹화 중 아님"}
        sid, subj, note = c["id"], c["subject"], c["note"]
        self.stop("처음부터 다시 (이 녹화는 중단본으로 저장)")
        time.sleep(0.3)
        return self.start(sid, subj, note)

    def sequence(self, ids, subject="", note="", gap=10.0, window=True):
        ids = [i for i in ids if i in RS.SCENARIOS]
        if not ids:
            return {"ok": False, "msg": "목록 비어 있음"}
        r = self.start(ids[0], subject, note, window=window)
        if r["ok"]:
            self.seq_ids = dict(ids=ids, done=[], subject=subject, note=note, gap=gap, window=window)
            self.queue = ids[1:]
        return r

    def _elapsed(self, c, now):
        p = c["paused_total"] + ((now - c["pause_t"]) if c["paused"] else 0.0)
        return now - c["t_start"] - p

    # ------------------------------------------------------------------ 카메라 프레임 (Grabber 스레드)
    def on_frame(self, f, seq, ts):
        c = self.cur
        if not c:
            return
        with self.lock:
            if self.cur is not c:
                return
            if c["vw"] is None:
                fps = self.cam_fps_fn() or 30.0
                fps = fps if 5 < fps < 61 else 30.0
                c["vw"] = cv2.VideoWriter(os.path.join(c["dir"], "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                          (f.shape[1], f.shape[0]))
                c["container_fps"] = round(fps, 2)
            c["vw"].write(f)
            c["vframe"] += 1
            c["seq2v"][seq] = c["vframe"]
            c["fcsv"].write(f"{c['vframe']},{seq},{ts:.4f}\n")
            c["nframes"] += 1
            c["first_ts"] = c["first_ts"] or ts
            c["last_ts"] = ts

    # ------------------------------------------------------------------ 검출 결과 (Detector 스레드)
    def on_detect(self, seq, ts, persons, main, raw, smooth, fo, f1o, infer_ms):
        c = self.cur
        if not c:
            return
        finish = False
        with self.lock:
            if self.cur is not c:
                return
            t = self._elapsed(c, ts)
            sc = c["sc"]
            step_i = next((i for i, (a, b, _) in enumerate(sc["steps"]) if a <= t < b), None)
            phase = "pause" if c["paused"] else ("countdown" if t < 0 else "scenario")
            row = dict(frame=c["ndet"] + 1, vframe=c["seq2v"].get(seq), cam_seq=seq, ts=round(ts, 4), t=round(t, 3),
                       si=0, attempt=1, step=c["id"], scenario=c["id"], cat="scenario", cls="SCENARIO", round=1,
                       seg=f"step{step_i + 1}" if step_i is not None else ("countdown" if t < 0 else "end"), phase=phase,
                       label=None, cue=sc["steps"][step_i][2] if step_i is not None else None, pred=raw,
                       pred_smooth=smooth, act=0, full=None, infer_ms=round(infer_ms, 1), main=0 if main is not None else None,
                       persons=[persons[main]] if main is not None else [], nperson=len(persons),
                       v2=dict(state=fo.get("state"), lie_s=fo.get("lie_s"), low_s=fo.get("low_s"), hip_drop=fo.get("hip_drop"),
                               hip_v=fo.get("hip_v"), head_drop=fo.get("head_drop"), box_ratio=fo.get("box_ratio"),
                               reason=fo.get("reason"), incident=fo.get("incident"), vital=fo.get("vital")),
                       v1=dict(state=f1o.get("state"), reason=f1o.get("reason")))
            c["kp"].write(json.dumps(row, ensure_ascii=False, default=float) + "\n")
            c["ndet"] += 1
            if t >= 0 and not c["paused"] and t - c["last_log"] >= 0.1:
                c["last_log"] = t
                inc = fo.get("incident") or {}
                c["log"].append(dict(t=round(t, 2), step=step_i + 1 if step_i is not None else "", state=fo.get("state", ""),
                                     label=fo.get("label", ""), reason=(fo.get("reason") or "")[:200], lie_s=fo.get("lie_s"),
                                     hip_drop=fo.get("hip_drop"), hip_v=fo.get("hip_v"), torso=fo.get("torso_deg"),
                                     posture_old=raw, v1=f1o.get("state"), persons=len(persons), inc_kind=inc.get("kind"),
                                     inc_stage=inc.get("stage"), cam_ok=True,
                                     vital=(fo.get("vital") or {}).get("status"), vital_dev=(fo.get("vital") or {}).get("breath_dev_med")))
            if t >= c["total"]:
                finish = True
                self.cur = None
                c["stop_reason"] = None
        if finish:
            threading.Thread(target=self._finish, args=(c,), daemon=True).start()

    # ------------------------------------------------------------------ 저장·판정
    def _finish(self, c):
        with self.lock:
            if c.get("vw") is not None:
                c["vw"].release()
            c["fcsv"].close()
            c["kp"].close()
        if self.em.context.get("scenario") == c["id"]:
            self.em.context = {}
        sc = c["sc"]
        log = c["log"]
        checks = RS.evaluate(sc["expect"], log) if log else []
        seq = []
        for r in log:
            if not seq or seq[-1][1] != r["state"]:
                seq.append((r["t"], r["state"]))
        evs = [e for e in self.em.list(300) if e.get("scenario") == c["id"] and not e.get("source", "camera").startswith("replay")
               and e["created_ts"] >= c["t_start"] - COUNTDOWN - 1]
        real_s = (c["last_ts"] - c["first_ts"]) if c["first_ts"] and c["last_ts"] else 0
        measured = (c["nframes"] - 1) / real_s if real_s > 0 else None
        played = log[-1]["t"] if log else 0.0
        summ = dict(schema=2, scenario=c["id"], name=sc["name"], kind="live_recording", subject=c["subject"], note=c["note"],
                    started=c["started"], finished=time.strftime("%F %T"), planned_s=c["total"], duration_s=round(played, 1),
                    stopped_early=c["stop_reason"] is not None, stop_reason=c["stop_reason"],
                    auto_pass=bool(checks) and all(x["ok"] for x in checks) and c["stop_reason"] is None,
                    checks=checks, state_sequence=seq, first_fall_s=next((r["t"] for r in log if r["state"] == "FALL"), None),
                    max_lie_s=max([r["lie_s"] or 0 for r in log] or [0]), max_persons=max([r["persons"] for r in log] or [0]),
                    events=[dict(id=e["id"], kind=e["kind"], stage=e["stage"], recovered=e["recovered"], admin=e["admin"]["status"],
                                 delivery=e["delivery"]) for e in evs],
                    algo_v2=self.version, params_v2=c["params"], floor_roi=c["roi"], steps=sc["steps"], expect=sc["expect"],
                    video=dict(file="raw.mp4", frames=c["nframes"], container_fps=c.get("container_fps"),
                               measured_fps=round(measured, 3) if measured else None, real_seconds=round(real_s, 2)),
                    keypoint_rows=c["ndet"],
                    note2="자동 판정은 단계 시간표 구간과 실제 판단 상태 비교. 수행자가 안내와 다르게 움직였다면 raw.mp4 를 보고 판단")
        json.dump(summ, open(os.path.join(c["dir"], "summary.json"), "w"), ensure_ascii=False, indent=1, default=float)
        json.dump(dict(schema=2, subject=c["subject"], note=c["note"], scenario=c["id"], started=c["started"], plan="scenario",
                       split="dev", view="정면", kind="live_recording",
                       camera_ctrl=(getattr(self, "cam_ctrl_fn", None) or (lambda: None))()),
                  open(os.path.join(c["dir"], "meta.json"), "w"), ensure_ascii=False, indent=1)
        if log:
            with open(os.path.join(c["dir"], "states.csv"), "w", newline="", encoding="utf-8-sig") as fp:
                w = csv.DictWriter(fp, fieldnames=list(log[0].keys()))
                w.writeheader()
                w.writerows(log)
        summ["dir"] = os.path.basename(c["dir"])
        self.last_result = summ
        if self.seq_ids is not None:
            self.seq_ids["done"].append(c["id"])
        if self.queue and c["stop_reason"] is None:
            nxt = self.queue.pop(0)
            time.sleep(self.seq_ids.get("gap", 10.0) if self.seq_ids else 10.0)
            self.start(nxt, self.seq_ids["subject"] if self.seq_ids else "", self.seq_ids["note"] if self.seq_ids else "",
                       window=self.seq_ids.get("window", True) if self.seq_ids else True)

    # ------------------------------------------------------------------ 화면용
    def snapshot(self):
        c = self.cur
        base = dict(active=bool(c), queue=list(self.queue), sequence=self.seq_ids, last=self.last_result)
        if not c:
            return base
        now = time.time()
        t = self._elapsed(c, now)
        sc = c["sc"]
        i = next((k for k, (a, b, _) in enumerate(sc["steps"]) if a <= t < b), None)
        base.update(id=c["id"], name=sc["name"], dir=os.path.basename(c["dir"]), t=round(t, 1), total=c["total"],
                    paused=c["paused"], phase="countdown" if t < 0 else "scenario", countdown=round(-t, 1) if t < 0 else 0,
                    step=i + 1 if i is not None else None, steps=len(sc["steps"]),
                    cue=sc["steps"][i][2] if i is not None else (sc["steps"][0][2] if t < 0 else ""),
                    step_left=round(sc["steps"][i][1] - t, 1) if i is not None else None,
                    next=sc["steps"][i + 1][2] if i is not None and i + 1 < len(sc["steps"]) else None,
                    frames=c["nframes"], subject=c["subject"])
        return base


def _run_dirs():
    """S·V(바이탈, 2026-12-03)·A·B·C(추가 촬영 요청, 2026-12-03) 녹화 폴더. _replay 는 제외하지 않음(목록에서 거름)."""
    out = []
    for pre in ("S", "V", "A", "B", "C"):
        out += glob.glob(os.path.join(RUNS, f"2026*_{pre}*"))
    return out


def run_counts():
    """시나리오별 완료 횟수 (끝까지 녹화된 것만, 중단·_replay 제외). 자동 판정 통과 수도 함께."""
    cnt = {}
    for d in _run_dirs():
        if d.endswith("_replay"):
            continue
        try:
            s = json.load(open(os.path.join(d, "summary.json")))
        except (OSError, ValueError):
            continue
        if s.get("stopped_early") or s.get("kind") != "live_recording":
            continue
        c = cnt.setdefault(s.get("scenario"), dict(done=0, passed=0))
        c["done"] += 1
        c["passed"] += 1 if s.get("auto_pass") else 0
    return cnt


def list_runs(n=40):
    rows = []
    for d in sorted(_run_dirs(), key=os.path.basename, reverse=True)[:n]:
        p = os.path.join(d, "summary.json")
        if not os.path.exists(p):
            continue
        try:
            s = json.load(open(p))
        except ValueError:
            continue
        rows.append(dict(dir=os.path.basename(d), scenario=s.get("scenario"), name=s.get("name"), started=s.get("started"),
                         kind=s.get("kind", "live(구버전 run_scenario)" if "replay" not in d else "replay"),
                         auto_pass=s.get("auto_pass"), stopped_early=s.get("stopped_early"), subject=s.get("subject", ""),
                         checks=[(c["ok"], c["detail"]) for c in s.get("checks", [])],
                         has_video=os.path.exists(os.path.join(d, "raw.mp4")),
                         has_keypoints=os.path.exists(os.path.join(d, "keypoints.jsonl")),
                         events=len(s.get("events", [])), algo=s.get("algo_v2", "")))
    return rows
