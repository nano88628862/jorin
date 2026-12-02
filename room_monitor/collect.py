"""데이터 수집 세션: 시나리오별 안내(준비 → 구간들) + 원본 영상 / 관절 / 라벨 저장.

저장 위치: recordings/collect_<시각>_<피험자>/   (schema 2, 2026-12-02~)
  raw.mp4          카메라 원본. 카메라 프레임을 '한 번씩 전부' 저장 (검출 속도와 무관, 중복 없음)
                   컨테이너 FPS = 실측 카메라 FPS. 끝난 뒤 실측과 3% 넘게 다르면 실측 FPS로 다시 써서 시간을 맞춘다.
  frames.csv       vframe,cam_seq,cap_ts   영상 프레임 번호(1부터) ↔ 카메라 순번 ↔ 실제 촬영 시각(epoch)
  keypoints.jsonl  검출한 프레임마다 한 줄 (영상 프레임은 vframe 으로 연결, raw.mp4 의 0-based 인덱스 = vframe-1)
                   - 식별: frame(처리 순번), vframe, cam_seq, ts(촬영 시각), t(세션 시작 기준 초)
                   - 시나리오: si(단계 순번), step=scenario(시나리오 ID), cat, cls, round, attempt, seg, phase
                   - 라벨 분리: cls(시나리오 분류) / label(구간 실제 자세, 타이머 기준 예정값) /
                                pred(AI 판단, 현재 프레임) / pred_smooth(AI 판단, 10프레임 다수결) /
                                act(촬영자가 M 키로 표시한 실제 동작 구간 안이면 1)
                   - 측정: box, torso_deg, knee_deg, hip[x,y], hip_v[vx,vy](px/s), hip_vn(몸통길이/s, 아래로 +),
                           kp_valid(17자리 0/1), full, cam_ok, infer_ms, radar(null: 미연결)
                   - persons: 검출된 모든 사람의 box/conf/kpts([x,y,conf]×17), main = 판단 대상 인덱스
                   label 은 준비(prep)·일시정지 구간에서 null
  events.jsonl     prep/seg/hold/step_done/redo/back/skip/pause/resume/act_start/act_end/flag/camera_lost/... 기록
  meta.json        피험자 ID, 촬영 방향, 데이터 구분(dev/test), 계획, 모델, 임계값, 레이더 상태, 시나리오 정의
  summary.json     단계별 시도(take) 기록, 검출 통계, 품질 경고, 영상 시간 검증 결과
  annotations.json (검토 화면에서 저장) 실제 동작 구간 수정, 의도적 가림 시험, 재촬영 필요 표시
다시 찍기(redo/back)를 하면 같은 단계의 attempt 번호가 올라가고 이전 시도도 지우지 않는다.
분석 시 summary.json 의 takes 중 status=done 인 시도를 쓴다.
"""
import collections, glob, json, os, shutil, threading, time
import cv2
import scenarios

# 기존 기본 자세 프로토콜 (그대로 유지, scenarios.py 의 '기본 자세'가 이것을 사용)
# kind: static = 자세 유지(정답 라벨과 1차 판단을 비교), action = 동작(쓰러짐/일어나기)
PROTOCOL = [
    dict(id="stand_front", label="STAND", kind="static", name="서기", view="정면", prep=7, hold=10,
         guide="카메라에서 2~3미터 떨어져, 카메라를 보고 편하게 서세요."),
    dict(id="stand_side", label="STAND", kind="static", name="서기", view="옆면", prep=6, hold=10,
         guide="옆으로 돌아서, 몸 옆면이 카메라를 향하게 서세요."),
    dict(id="sit_front", label="SIT", kind="static", name="의자에 앉기", view="정면", prep=8, hold=10,
         guide="의자를 화면 가운데 두고, 카메라를 보고 앉으세요."),
    dict(id="sit_side", label="SIT", kind="static", name="의자에 앉기", view="옆면", prep=8, hold=10,
         guide="의자를 옆으로 돌려, 옆모습이 보이게 앉으세요."),
    dict(id="squat_front", label="SQUAT", kind="static", name="쪼그려 앉기", view="정면", prep=7, hold=8,
         guide="일어나서 의자를 치우고, 카메라를 보고 쪼그려 앉으세요."),
    dict(id="squat_side", label="SQUAT", kind="static", name="쪼그려 앉기", view="옆면", prep=7, hold=8,
         guide="옆으로 돌아서 쪼그려 앉으세요."),
    dict(id="bend_front", label="BEND", kind="static", name="허리 숙이기", view="정면", prep=7, hold=6,
         guide="무릎을 편 채, 바닥의 물건을 줍듯 허리를 숙이세요."),
    dict(id="bend_side", label="BEND", kind="static", name="허리 숙이기", view="옆면", prep=7, hold=6,
         guide="옆으로 돌아서, 무릎을 편 채 허리를 숙이세요."),
    dict(id="lying_side", label="LYING", kind="static", name="눕기", view="가로로 나란히", prep=10, hold=10,
         guide="매트 위에, 몸이 화면 가로 방향이 되도록 천장을 보고 누우세요."),
    dict(id="lying_toward", label="LYING", kind="static", name="눕기", view="머리가 카메라 쪽", prep=10, hold=10,
         guide="머리가 카메라 쪽을 향하도록 누우세요."),
    dict(id="recover", label="RECOVER", kind="action", name="정상 복귀", view="누운 상태에서", prep=6, hold=8,
         guide="누운 채로 기다리다가, 시작 신호가 나면 천천히 일어나 서세요."),
    dict(id="fall", label="FALL", kind="action", name="쓰러짐 재현", view="매트 위", prep=8, hold=12,
         guide="매트 앞에 서세요. 시작 신호가 나면 무릎을 꿇고 매트 위로 옆으로 천천히 쓰러진 뒤, 움직이지 마세요."),
]

KP_THR = 0.5
VIEWS = ("정면", "측면", "대각선")
SPLITS = {"dev": "개발용", "test": "최종 검증용"}
TARGETS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cfg", "collect_targets.json")

# 품질 기준 (경고만 하고 데이터는 지우지 않는다)
Q = dict(person_pct=80, full_pct=50, lying_vis_pct=70, min_proc_fps=15, video_ratio=0.8)


def framing(kp, box, w=640, h=480):
    """전신이 화면 안에 들어왔는지 점검 (데이터 품질용)."""
    seen = lambda *ix: any(kp[i][2] >= KP_THR for i in ix)
    parts = {"머리": seen(0, 1, 2, 3, 4), "어깨": seen(5, 6), "골반": seen(11, 12),
             "무릎": seen(13, 14), "발목": seen(15, 16)}
    edge = box[0] < 3 or box[1] < 3 or box[2] > w - 3 or box[3] > h - 3
    return {"parts": parts, "edge": edge, "full": all(parts.values()) and not edge,
            "vis": sum(p[2] >= KP_THR for p in kp)}


def load_targets():
    try:
        with open(TARGETS_FILE) as fp:
            t = json.load(fp)
        return {"per_scenario": max(1, int(t.get("per_scenario", 5)))}
    except (OSError, ValueError):
        return {"per_scenario": 5}


def save_targets(per_scenario):
    t = {"per_scenario": max(1, min(int(per_scenario), 100))}
    os.makedirs(os.path.dirname(TARGETS_FILE), exist_ok=True)
    with open(TARGETS_FILE, "w") as fp:
        json.dump(t, fp)
    return t


def _new_stat():
    return dict(status="todo", attempts=0, history=[])


class Session:
    def __init__(self, base="recordings"):
        self.base = base
        self.lock = threading.RLock()   # 세션 상태 (검출 스레드 / HTTP 요청)
        self.vlock = threading.Lock()   # 영상 기록 (카메라 스레드)
        self.active, self.paused, self.result = False, False, None
        self.steps, self.stats = [], []
        self.vw, self.vn = None, 0
        self.cam_ok, self.pause_reason, self.last_take = True, "", None
        self.fixing = {}

    # ================= 제어 =================
    def start(self, subject="", note="", rounds=1, meta=None, plan="basic", ids=None, view="정면",
              split="dev", cam_fps=30.0, auto_pause_low=True):
        with self.lock:
            if self.active:
                return {"ok": False, "msg": "이미 수집 중입니다"}
            try:
                base_steps = scenarios.build_plan(plan, ids)
            except ValueError as e:
                return {"ok": False, "msg": str(e)}
            os.makedirs(self.base, exist_ok=True)
            free_gb = shutil.disk_usage(self.base).free / 1e9
            if free_gb < 1.0:
                return {"ok": False, "msg": f"저장 공간 부족 ({free_gb:.1f}GB 남음)"}
            subj = "".join(c for c in subject if c.isalnum() or c in "-_")[:20] or "anon"
            rounds = max(1, min(int(rounds or 1), 10))
            view = view if view in VIEWS else "정면"
            split = split if split in SPLITS else "dev"
            self.dir = os.path.join(self.base, time.strftime("collect_%Y%m%d_%H%M%S_") + subj)
            os.makedirs(self.dir, exist_ok=True)
            steps = []
            for r in range(rounds):
                for s in base_steps:
                    st = dict(s, round=r + 1)
                    if s["cat"] != "basic":
                        st["view"] = view
                    steps.append(st)
            self.steps, self.stats = steps, [_new_stat() for _ in steps]
            self.subject, self.view, self.split, self.plan = subj, view, split, plan
            self.auto_pause_low = bool(auto_pause_low)
            self.meta = dict(schema=2, subject=subj, note=note, rounds=rounds, plan=plan, ids=ids or [],
                             view=view, split=split, split_name=SPLITS[split], started=time.strftime("%F %T"),
                             postures=scenarios.POSTURES, quality_rules=Q, protocol=self.steps, **(meta or {}))
            self._write_json("meta.json", self.meta)
            self.kp = open(os.path.join(self.dir, "keypoints.jsonl"), "w")
            self.ev = open(os.path.join(self.dir, "events.jsonl"), "w")
            self.fcsv = open(os.path.join(self.dir, "frames.csv"), "w")
            self.fcsv.write("vframe,cam_seq,cap_ts\n")
            with self.vlock:
                self.vw, self.vn, self.vmap = None, 0, collections.OrderedDict()
                self.v_fps, self.v_first, self.v_last = float(cam_fps or 30.0), None, None
            self.save = {"video_ok": None, "video_frames": 0, "kp_rows": 0, "err": None}
            self.n, self.t0, self.last_rec = 0, time.time(), None
            self.active, self.paused, self.result, self.pause_reason, self.last_take = True, False, None, "", None
            self._enter(0, 0)
            return {"ok": True, "dir": self.dir, "steps": len(self.steps)}

    def pause(self, reason="수동"):
        with self.lock:
            if self.active and not self.paused:
                self.left, self.paused, self.pause_reason = max(0.0, self.phase_end - time.time()), True, reason
                self._event("pause", reason=reason)

    def resume(self):
        with self.lock:
            if self.active and self.paused:
                if not self.cam_ok:
                    return {"ok": False, "msg": "카메라가 아직 연결되지 않았습니다"}
                self.phase_end, self.paused, self.pause_reason = time.time() + self.left, False, ""
                self._event("resume")
        return {"ok": True}

    def redo(self):
        """현재 단계 다시 찍기."""
        with self.lock:
            if self.active:
                self._close_take("redone")
                self._event("redo", step=self.i)
                self.paused, self.pause_reason = False, ""
                self._enter(self.i, 0)

    def back(self):
        """이전 단계(직전 촬영) 다시 찍기."""
        with self.lock:
            if self.active and self.i > 0:
                self._close_take("interrupted")
                if self.stats[self.i]["status"] == "doing":
                    self.stats[self.i]["status"] = "todo"
                self._event("back", step=self.i)
                self.paused, self.pause_reason = False, ""
                self._enter(self.i - 1, 0)

    def skip(self):
        with self.lock:
            if self.active:
                self._close_take("skipped")
                self.stats[self.i]["status"] = "skipped"
                self._event("skip", step=self.i)
                self.paused, self.pause_reason = False, ""
                self._next()

    def stop(self):
        with self.lock:
            if self.active:
                self._finish("중단")

    def mark(self):
        """촬영자가 실제 동작 시작/끝을 표시 (토글)."""
        with self.lock:
            if not self.active:
                return {"ok": False}
            c = self.cur
            if c["open_mark"] is None:
                c["open_mark"] = self.vn
                self._event("act_start", step=self.i)
            else:
                c["marks"].append([c["open_mark"], self.vn])
                c["open_mark"] = None
                self._event("act_end", step=self.i)
            return {"ok": True, "open": c["open_mark"] is not None, "marks": len(c["marks"])}

    def flag(self, kind):
        """occlusion: 의도적 가림/검출 실패 시험으로 분류 (토글)."""
        with self.lock:
            if not self.active or kind != "occlusion":
                return {"ok": False}
            self.cur["occlusion_test"] = not self.cur["occlusion_test"]
            self._event("flag", step=self.i, kind=kind, value=self.cur["occlusion_test"])
            return {"ok": True, "value": self.cur["occlusion_test"]}

    def camera(self, ok):
        """검출 스레드가 매 루프 호출. 끊기면 자동 일시정지하고, 돌아와도 촬영자가 계속을 눌러야 재개."""
        with self.lock:
            if ok == self.cam_ok:
                return
            self.cam_ok = ok
            if not self.active:
                return
            if not ok:
                self.cur["cam_lost"] += 1
                self._event("camera_lost", step=self.i)
                self.pause("카메라 끊김")
            else:
                self._event("camera_back", step=self.i)

    # ================= 내부 =================
    def _write_json(self, name, obj):
        tmp = os.path.join(self.dir, name + ".tmp")
        with open(tmp, "w") as fp:
            json.dump(obj, fp, ensure_ascii=False, indent=1)
        os.replace(tmp, os.path.join(self.dir, name))

    def _event(self, kind, **kw):
        try:
            self.ev.write(json.dumps(dict(t=round(time.time() - self.t0, 3), ts=round(time.time(), 3), frame=self.n,
                                          vframe=self.vn, kind=kind, **kw), ensure_ascii=False) + "\n")
            self.ev.flush()
        except (OSError, ValueError) as e:
            self.save["err"] = f"events 저장 실패: {e}"

    def _enter(self, i, k):
        self.i, self.k = i, k
        s, st = self.steps[i], self.stats[i]
        seg = s["segs"][k]
        if k == 0:  # 새 시도 시작
            st["status"], st["attempts"] = "doing", st["attempts"] + 1
            self.cur = dict(attempt=st["attempts"], vstart=self.vn + 1, frames=0, person=0, full=0, cmp=0, match=0,
                            lying=0, lying_vis=0, kp_missing=0, active_s=0.0, cam_lost=0, marks=[], open_mark=None,
                            occlusion_test=False, seg_v={}, prep_frames=0, started=time.strftime("%T"))
        self.cur["seg_v"][seg["seg"]] = self.vn + 1
        self.phase, self.phase_total = seg["seg"], seg["dur"]
        self.phase_end = time.time() + seg["dur"]
        kind = "prep" if k == 0 else ("hold" if seg["seg"] == "hold" else "seg")
        self._event(kind, step=i, id=s["id"], seg=seg["seg"], label=seg["label"], attempt=st["attempts"])

    def _next(self):
        if self.i + 1 < len(self.steps):
            self._enter(self.i + 1, 0)
            lt = self.last_take
            if lt and lt["quality"] == "low" and self.auto_pause_low:
                self.pause("직전 촬영 품질 경고")
        else:
            self._finish("완료")

    def _tick(self):
        if not self.active or self.paused or time.time() < self.phase_end:
            return
        if self.k + 1 < len(self.steps[self.i]["segs"]):
            self._enter(self.i, self.k + 1)
        else:
            self._close_take("done")
            self.stats[self.i]["status"] = "done"
            self._event("step_done", step=self.i, quality=self.last_take["quality"])
            self._next()

    def _quality(self, s, c):
        f, w = c["frames"], []
        pct = lambda a, b: round(100 * a / b) if b else None
        person, full = pct(c["person"], f), pct(c["full"], f)
        lying = pct(c["lying_vis"], c["lying"])
        fps = round(f / c["active_s"], 1) if c["active_s"] > 0 else None
        planned = sum(x["dur"] for x in s["segs"][1:])
        vframes = max(0, c["vend"] - c["vseg1"] + 1) if c.get("vseg1") else 0
        if f == 0:
            w.append("기록된 프레임 없음")
        else:
            if person < Q["person_pct"]:
                w.append(f"사람 검출률 {person}% (기준 {Q['person_pct']}%)")
            if full < Q["full_pct"] and s["cls"] != "POST":
                w.append(f"전신이 화면에 다 안 들어옴 {full}% (기준 {Q['full_pct']}%)")
            if lying is not None and lying < Q["lying_vis_pct"]:
                w.append(f"누운 자세에서 어깨·골반 검출 {lying}% (기준 {Q['lying_vis_pct']}%)")
            if fps is not None and fps < Q["min_proc_fps"]:
                w.append(f"검출 처리 속도 {fps}fps (기준 {Q['min_proc_fps']}fps)")
        if c["cam_lost"]:
            w.append(f"카메라 끊김 {c['cam_lost']}회")
        if vframes < Q["video_ratio"] * self.v_fps * planned and c["cam_lost"] == 0 and planned > 0 and f:
            w.append(f"영상 프레임 부족 {vframes}/{round(self.v_fps * planned)}")
        if self.save["err"]:
            w.append("저장 오류: " + self.save["err"])
        need_mark = s["cat"] != "basic" and any(x["seg"] in ("transition", "action") for x in s["segs"])
        info = ["실제 동작 구간 미표시 (검토 화면에서 표시 가능)"] if need_mark and not c["marks"] else []
        q = "occlusion_test" if c["occlusion_test"] else ("low" if w else "ok")
        return dict(quality=q, warnings=w, info=info, person_pct=person, full_pct=full, lying_vis_pct=lying,
                    match_pct=pct(c["match"], c["cmp"]), proc_fps=fps, vframes=vframes)

    def _close_take(self, status):
        """현재 시도를 기록으로 남긴다 (본 구간 프레임이 있을 때만)."""
        c, s, st = self.cur, self.steps[self.i], self.stats[self.i]
        if c.get("closed"):
            return
        if status != "done" and c["frames"] == 0:
            c["closed"] = True
            return
        if c["open_mark"] is not None:
            c["marks"].append([c["open_mark"], self.vn])
            c["open_mark"] = None
        c["vend"] = self.vn
        c["vseg1"] = c["seg_v"].get(s["segs"][1]["seg"]) if len(s["segs"]) > 1 else None
        q = self._quality(s, c)
        take = dict(attempt=c["attempt"], status=status, started=c["started"], vstart=c["vstart"], vend=c["vend"],
                    seg_v=c["seg_v"], frames=c["frames"], marks=c["marks"], occlusion_test=c["occlusion_test"],
                    cam_lost=c["cam_lost"], **q)
        st["history"].append(take)
        c["closed"] = True
        self.last_take = dict(take, si=self.i, id=s["id"], name=s["name"])

    def _summary(self):
        rows = []
        for idx, (s, st) in enumerate(zip(self.steps, self.stats)):
            done = [t for t in st["history"] if t["status"] == "done"]
            last = done[-1] if done else (st["history"][-1] if st["history"] else {})
            seg_main = next((x["label"] for x in s["segs"][1:] if x["label"]), None)
            rows.append(dict(si=idx, id=s["id"], cat=s["cat"], cls=s["cls"], round=s["round"], name=s["name"],
                             view=s.get("view", ""), label=seg_main if s["cat"] != "basic" else s["segs"][1]["label"],
                             kind=s.get("kind", "scenario"), status=st["status"], attempts=st["attempts"],
                             done_takes=len(done), frames=last.get("frames", 0),
                             person_pct=last.get("person_pct"), full_pct=last.get("full_pct"),
                             match_pct=last.get("match_pct") if s.get("kind", "static") == "static" or s["cat"] != "basic" else None,
                             quality=last.get("quality"), warnings=last.get("warnings", []), takes=st["history"]))
        return rows

    def _finish(self, why):
        if getattr(self, "cur", None) and self.stats[self.i]["status"] == "doing":
            self._close_take("stopped")
        self._event("stop", why=why)
        self.active, self.paused = False, False
        with self.vlock:
            if self.vw is not None:
                self.vw.release()
            vinfo = dict(file="raw.mp4", frames=self.vn, container_fps=round(self.v_fps, 3))
            if self.vn > 1 and self.v_first and self.v_last > self.v_first:
                real = self.v_last - self.v_first
                meas = (self.vn - 1) / real
                vinfo.update(real_seconds=round(real, 2), measured_fps=round(meas, 3),
                             video_seconds=round(self.vn / self.v_fps, 2))
                vinfo["fix"] = "needed" if abs(meas - self.v_fps) / self.v_fps > 0.03 else "not_needed"
            self.vw = None
        for fp in (self.kp, self.ev, self.fcsv):
            try:
                fp.close()
            except OSError:
                pass
        res = dict(schema=2, dir=self.dir, why=why, subject=self.subject, view=self.view, split=self.split,
                   plan=self.plan, frames=self.n, seconds=round(time.time() - self.t0, 1), video=vinfo,
                   save=self.save, steps=self._summary())
        self._write_json("summary.json", res)
        self.result = res
        if vinfo.get("fix") == "needed":
            d = self.dir
            self.fixing[d] = "running"
            threading.Thread(target=self._fix_video, args=(d, vinfo["measured_fps"]), daemon=True).start()

    def _fix_video(self, d, fps):
        """실측 FPS로 영상을 다시 써서 재생 시간 = 실제 시간이 되게 한다 (프레임 수·순서 동일)."""
        src, tmp = os.path.join(d, "raw.mp4"), os.path.join(d, "raw.fixing.mp4")
        try:
            cap = cv2.VideoCapture(src)
            n0 = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            n = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                vw.write(f); n += 1
            cap.release(); vw.release()
            chk = cv2.VideoCapture(tmp)
            n1, f1 = int(chk.get(cv2.CAP_PROP_FRAME_COUNT)), chk.get(cv2.CAP_PROP_FPS)
            chk.release()
            if n1 != n0 or n != n0:
                raise RuntimeError(f"프레임 수 불일치 {n0}→{n1}")
            os.replace(tmp, src)
            state = dict(fix="done", container_fps=round(f1, 3), video_seconds=round(n1 / f1, 2))
        except Exception as e:  # 실패해도 원본 영상은 그대로 남는다
            if os.path.exists(tmp):
                os.remove(tmp)
            state = dict(fix=f"failed: {e}")
        self.fixing[d] = state["fix"]
        p = os.path.join(d, "summary.json")
        try:
            with self.lock:
                with open(p) as fp:
                    sm = json.load(fp)
                sm["video"].update(state)
                with open(p + ".tmp", "w") as fp:
                    json.dump(sm, fp, ensure_ascii=False, indent=1)
                os.replace(p + ".tmp", p)
                if self.result and self.result.get("dir") == d:
                    self.result["video"].update(state)
        except (OSError, ValueError):
            pass

    # ========== 카메라 프레임 (카메라 스레드에서 매 프레임 호출) ==========
    def on_cam_frame(self, frame, seq, ts):
        if not self.active:
            return
        with self.vlock:
            if not self.active:
                return
            try:
                if self.vw is None:
                    h, w = frame.shape[:2]
                    self.vw = cv2.VideoWriter(os.path.join(self.dir, "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                              self.v_fps, (w, h))
                    self.save["video_ok"] = self.vw.isOpened()
                    if not self.save["video_ok"]:
                        self.save["err"] = "영상 파일을 열 수 없음"
                if self.save["video_ok"]:
                    self.vw.write(frame)
                self.vn += 1
                self.vmap[seq] = self.vn
                while len(self.vmap) > 300:
                    self.vmap.popitem(last=False)
                self.fcsv.write(f"{self.vn},{seq},{ts:.4f}\n")
                if self.vn % 30 == 0:
                    self.fcsv.flush()
                self.v_first = self.v_first or ts
                self.v_last = ts
                self.save["video_frames"] = self.vn
            except Exception as e:
                self.save["err"] = f"영상 저장 실패: {e}"

    # ========== 검출 결과 기록 (검출 스레드에서 매 프레임 호출) ==========
    def record(self, persons, main, pred, fr, x):
        """x: cam_seq, cap_ts, pred_smooth, feat, hip, hip_v, hip_vn, kp_valid, cam_ok, infer_ms"""
        with self.lock:
            self._tick()
            if not self.active:
                return
            self.n += 1
            s, st, c = self.steps[self.i], self.stats[self.i], self.cur
            seg = s["segs"][self.k]
            live = self.k > 0 and not self.paused
            feat = x.get("feat") or {}
            row = {"frame": self.n, "vframe": self.vmap.get(x["cam_seq"]), "cam_seq": x["cam_seq"],
                   "ts": round(x["cap_ts"], 4), "t": round(x["cap_ts"] - self.t0, 3),
                   "si": self.i, "step": s["id"], "scenario": s["id"], "cat": s["cat"], "cls": s["cls"],
                   "round": s["round"], "attempt": st["attempts"], "seg": seg["seg"],
                   "phase": "pause" if self.paused else seg["seg"],
                   "label": seg["label"] if live else None, "pred": pred, "pred_smooth": x.get("pred_smooth"),
                   "act": int(c["open_mark"] is not None), "full": fr.get("full"),
                   "box": persons[main]["box"] if main is not None else None,
                   "torso_deg": feat.get("torso_deg"), "knee_deg": feat.get("knee_deg"),
                   "hip": x.get("hip"), "hip_v": x.get("hip_v"), "hip_vn": x.get("hip_vn"),
                   "kp_valid": x.get("kp_valid"), "cam_ok": x.get("cam_ok", True), "infer_ms": x.get("infer_ms"),
                   "radar": None, "main": main, "persons": persons}
            try:
                self.kp.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.save["kp_rows"] = self.n
                if self.n % 30 == 0:
                    self.kp.flush()
            except (OSError, ValueError) as e:
                self.save["err"] = f"keypoints 저장 실패: {e}"
            if not live:
                c["prep_frames"] += self.k == 0
                self.last_rec = None
                return
            now = x["cap_ts"]
            if self.last_rec is not None:
                c["active_s"] += min(now - self.last_rec, 0.5)
            self.last_rec = now
            c["frames"] += 1
            c["person"] += main is not None
            c["full"] += bool(fr.get("full"))
            if main is not None:
                c["kp_missing"] += 17 - str(x.get("kp_valid") or "").count("1")
            if seg["label"] in scenarios.PRED_LABELS:
                c["cmp"] += 1
                c["match"] += pred == seg["label"]
            if seg["label"] == "LYING":
                c["lying"] += 1
                kv = x.get("kp_valid") or "0" * 17
                c["lying_vis"] += (kv[5] == "1" or kv[6] == "1") and (kv[11] == "1" or kv[12] == "1")

    # ================= 화면용 상태 =================
    def snapshot(self):
        with self.lock:
            self._tick()
            base = {"fixing": {os.path.basename(k): v for k, v in self.fixing.items()}}
            if not self.active:
                return dict(base, active=False, result=self.result, protocol=PROTOCOL, last_take=self.last_take)
            s, c = self.steps[self.i], self.cur
            seg = s["segs"][self.k]
            nseg = s["segs"][self.k + 1] if self.k + 1 < len(s["segs"]) else None
            nxt = self.steps[self.i + 1] if self.i + 1 < len(self.steps) else None
            rem = self.left if self.paused else max(0.0, self.phase_end - time.time())
            pct = lambda a, b: round(100 * a / b) if b else None
            return dict(base, active=True, paused=self.paused, pause_reason=self.pause_reason, dir=self.dir,
                        subject=self.subject, view=self.view, split=self.split, plan=self.plan,
                        index=self.i, total=len(self.steps), seg_index=self.k, seg_total=len(s["segs"]),
                        step={k: v for k, v in s.items() if k != "segs"},
                        segs=[[x["seg"], x["dur"], x["label"]] for x in s["segs"]],
                        seg=seg, next_seg=nseg, phase=self.phase, remaining=round(rem, 2), phase_total=self.phase_total,
                        attempt=self.stats[self.i]["attempts"], frames=self.n, elapsed=round(time.time() - self.t0, 1),
                        next={"name": nxt["name"], "view": nxt.get("view", "")} if nxt else None,
                        live={"frames": c["frames"], "person_pct": pct(c["person"], c["frames"]),
                              "full_pct": pct(c["full"], c["frames"]), "match_pct": pct(c["match"], c["cmp"]),
                              "marking": c["open_mark"] is not None, "marks": len(c["marks"]),
                              "occlusion_test": c["occlusion_test"]},
                        save=dict(self.save), cam_ok=self.cam_ok, last_take=self.last_take, steps=self._summary())


# ================= 진행률 집계 =================
def _done_takes(summary_row):
    takes = summary_row.get("takes")
    if takes is None:   # schema 1 (기존 데이터)
        return [{"quality": None}] if summary_row.get("status") == "done" else []
    return [t for t in takes if t.get("status") == "done"]


def progress(base, split, per_scenario, live=None):
    """recordings/*/summary.json + 진행 중 세션을 합쳐 시나리오별 완료 횟수를 센다."""
    ann_bad = {}
    rows = {s["id"]: dict(id=s["id"], name=s["name"], cat=s["cat"], done=0, low=0, subjects={}) for s in scenarios.SCENARIOS}
    sums = []
    for p in sorted(glob.glob(os.path.join(base, "*", "summary.json"))):
        try:
            with open(p) as fp:
                sums.append(json.load(fp))
        except (OSError, ValueError):
            continue
    if live:
        sums.append(live)
    for sm in sums:
        if sm.get("split", "dev") != split:
            continue
        d = os.path.basename(sm.get("dir", "")) if sm.get("dir") else ""
        if d not in ann_bad:
            ann_bad[d] = set()
            try:
                with open(os.path.join(base, d, "annotations.json")) as fp:
                    for k, v in json.load(fp).get("takes", {}).items():
                        if v.get("bad"):
                            ann_bad[d].add(k)
            except (OSError, ValueError):
                pass
        subj = sm.get("subject", "?")
        for r in sm.get("steps", []):
            if r.get("id") not in rows:
                continue
            for t in _done_takes(r):
                if f"{r.get('si')}:{t.get('attempt')}" in ann_bad[d]:
                    continue
                x = rows[r["id"]]
                x["done"] += 1
                x["low"] += t.get("quality") == "low"
                x["subjects"][subj] = x["subjects"].get(subj, 0) + 1
    out = list(rows.values())
    total = per_scenario * len(out)
    got = sum(min(x["done"], per_scenario) for x in out)
    return dict(split=split, per_scenario=per_scenario, total=total, done=got,
                pct=round(100 * got / total, 1) if total else 0, rows=out)
