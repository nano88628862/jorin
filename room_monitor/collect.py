"""데이터 수집 세션: 안내 프로토콜(자세별 준비→유지) + 원본 영상 / 관절 / 정답 라벨 저장.

저장 위치: recordings/collect_<시각>_<피험자>/
  raw.mp4          카메라 원본 (keypoints.jsonl 의 frame 번호와 1:1)
  keypoints.jsonl  프레임마다 {frame, t, step, round, attempt, phase, label, pred, full, main, persons}
                   label 은 '유지(hold)' 구간에서만 정답이 들어가고, 준비·일시정지 구간은 null
  events.jsonl     prep/hold/step_done/redo/back/skip/pause/resume/stop 기록
  meta.json        피험자, 메모, 프로토콜, 모델, 임계값
  summary.json     단계별 프레임 수 / 사람 검출률 / 전신 비율 / 1차 판단 일치율
다시하기(redo)를 누르면 같은 step 의 attempt 번호가 올라간다. 분석 시 step 별 마지막 attempt 만 쓰면 된다.
"""
import json, os, threading, time
import cv2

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


def framing(kp, box, w=640, h=480):
    """전신이 화면 안에 들어왔는지 점검 (데이터 품질용)."""
    seen = lambda *ix: any(kp[i][2] >= KP_THR for i in ix)
    parts = {"머리": seen(0, 1, 2, 3, 4), "어깨": seen(5, 6), "골반": seen(11, 12),
             "무릎": seen(13, 14), "발목": seen(15, 16)}
    edge = box[0] < 3 or box[1] < 3 or box[2] > w - 3 or box[3] > h - 3
    return {"parts": parts, "edge": edge, "full": all(parts.values()) and not edge,
            "vis": sum(p[2] >= KP_THR for p in kp)}


class Session:
    def __init__(self, base="recordings"):
        self.base = base
        self.lock = threading.RLock()
        self.active, self.paused, self.result = False, False, None
        self.steps, self.stats = [], []

    # ---------- 제어 ----------
    def start(self, subject="", note="", rounds=1, meta=None):
        with self.lock:
            if self.active:
                return {"ok": False, "msg": "이미 수집 중입니다"}
            subj = "".join(c for c in subject if c.isalnum() or c in "-_")[:20] or "anon"
            rounds = max(1, min(int(rounds or 1), 5))
            self.dir = os.path.join(self.base, time.strftime("collect_%Y%m%d_%H%M%S_") + subj)
            os.makedirs(self.dir, exist_ok=True)
            self.steps = [dict(s, round=r + 1) for r in range(rounds) for s in PROTOCOL]
            self.stats = [dict(status="todo", attempts=0, frames=0, person=0, full=0, match=0) for _ in self.steps]
            with open(os.path.join(self.dir, "meta.json"), "w") as fp:
                json.dump(dict(subject=subj, note=note, rounds=rounds, started=time.strftime("%F %T"),
                               protocol=self.steps, **(meta or {})), fp, ensure_ascii=False, indent=1)
            self.kp = open(os.path.join(self.dir, "keypoints.jsonl"), "w")
            self.ev = open(os.path.join(self.dir, "events.jsonl"), "w")
            self.vw, self.n, self.t0, self.subject = None, 0, time.time(), subj
            self.active, self.paused, self.result = True, False, None
            self._enter(0, "prep")
            return {"ok": True, "dir": self.dir}

    def pause(self):
        with self.lock:
            if self.active and not self.paused:
                self.left, self.paused = max(0.0, self.phase_end - time.time()), True
                self._event("pause")

    def resume(self):
        with self.lock:
            if self.active and self.paused:
                self.phase_end, self.paused = time.time() + self.left, False
                self._event("resume")

    def redo(self):
        with self.lock:
            if self.active:
                self._event("redo", step=self.i, attempt=self.stats[self.i]["attempts"])
                self.paused = False
                self._enter(self.i, "prep")

    def back(self):
        with self.lock:
            if self.active and self.i > 0:
                if self.stats[self.i]["status"] == "doing":
                    self.stats[self.i]["status"] = "todo"
                self._event("back", step=self.i)
                self.paused = False
                self._enter(self.i - 1, "prep")

    def skip(self):
        with self.lock:
            if self.active:
                self.stats[self.i]["status"] = "skipped"
                self._event("skip", step=self.i)
                self.paused = False
                self._next()

    def stop(self):
        with self.lock:
            if self.active:
                self._finish("중단")

    # ---------- 내부 ----------
    def _event(self, kind, **kw):
        self.ev.write(json.dumps(dict(t=round(time.time() - self.t0, 3), frame=self.n, kind=kind, **kw),
                                 ensure_ascii=False) + "\n")
        self.ev.flush()

    def _enter(self, i, phase):
        self.i, self.phase = i, phase
        s, st = self.steps[i], self.stats[i]
        if phase == "prep":
            st.update(status="doing", attempts=st["attempts"] + 1, frames=0, person=0, full=0, match=0)
        self.phase_total = s["prep"] if phase == "prep" else s["hold"]
        self.phase_end = time.time() + self.phase_total
        self._event(phase, step=i, id=s["id"], attempt=st["attempts"])

    def _next(self):
        if self.i + 1 < len(self.steps):
            self._enter(self.i + 1, "prep")
        else:
            self._finish("완료")

    def _tick(self):
        if not self.active or self.paused or time.time() < self.phase_end:
            return
        if self.phase == "prep":
            self._enter(self.i, "hold")
        else:
            self.stats[self.i]["status"] = "done"
            self._event("step_done", step=self.i)
            self._next()

    def _summary(self):
        rows = []
        for s, st in zip(self.steps, self.stats):
            f = st["frames"]
            rows.append(dict(id=s["id"], round=s["round"], name=s["name"], view=s["view"], label=s["label"],
                             kind=s["kind"], status=st["status"], attempts=st["attempts"], frames=f,
                             person_pct=round(100 * st["person"] / f) if f else None,
                             full_pct=round(100 * st["full"] / f) if f else None,
                             match_pct=round(100 * st["match"] / f) if f and s["kind"] == "static" else None))
        return rows

    def _finish(self, why):
        self._event("stop", why=why)
        self.active, self.paused = False, False
        if self.vw is not None:
            self.vw.release()
        self.kp.close(); self.ev.close()
        res = dict(dir=self.dir, why=why, frames=self.n, seconds=round(time.time() - self.t0, 1),
                   steps=self._summary())
        with open(os.path.join(self.dir, "summary.json"), "w") as fp:
            json.dump(res, fp, ensure_ascii=False, indent=1)
        self.result = res

    # ---------- 프레임 기록 (검출 스레드에서 매 프레임 호출) ----------
    def record(self, frame, persons, main, pred, fr):
        with self.lock:
            self._tick()
            if not self.active:
                return
            if self.vw is None:
                h, w = frame.shape[:2]
                self.vw = cv2.VideoWriter(os.path.join(self.dir, "raw.mp4"),
                                          cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
            self.vw.write(frame)
            self.n += 1
            s, st = self.steps[self.i], self.stats[self.i]
            hold = self.phase == "hold" and not self.paused
            self.kp.write(json.dumps({
                "frame": self.n, "t": round(time.time() - self.t0, 3), "step": s["id"], "round": s["round"],
                "attempt": st["attempts"], "phase": "pause" if self.paused else self.phase,
                "label": s["label"] if hold else None, "pred": pred, "full": fr.get("full"),
                "main": main, "persons": persons}) + "\n")
            if hold:
                st["frames"] += 1
                st["person"] += main is not None
                st["full"] += bool(fr.get("full"))
                st["match"] += pred == s["label"]

    # ---------- 화면용 상태 ----------
    def snapshot(self):
        with self.lock:
            self._tick()
            if not self.active:
                return {"active": False, "result": self.result, "protocol": PROTOCOL}
            s = self.steps[self.i]
            nxt = self.steps[self.i + 1] if self.i + 1 < len(self.steps) else None
            rem = self.left if self.paused else max(0.0, self.phase_end - time.time())
            return {"active": True, "paused": self.paused, "dir": self.dir, "subject": self.subject,
                    "index": self.i, "total": len(self.steps), "step": s, "phase": self.phase,
                    "remaining": round(rem, 2), "phase_total": self.phase_total,
                    "attempt": self.stats[self.i]["attempts"], "frames": self.n,
                    "elapsed": round(time.time() - self.t0, 1),
                    "next": {"name": nxt["name"], "view": nxt["view"]} if nxt else None,
                    "steps": self._summary()}
