"""실시간 테스트 기록 (웹 화면 '실시간 테스트' 모드).
사용자가 테스트 항목을 고르고 [시작] → 행동 → (선택) [바닥 닿음] → [종료] 하면,
그 동안의 개선 알고리즘 상태 변화·첫 경고 시각·판단 근거를 live_tests/live_tests.jsonl 에 한 줄로 저장한다.
영상·관절 좌표는 저장하지 않는다 (상태·시각·수치 요약만).
예상 결과는 2026-12-02 중간 분석(개발 데이터, 피험자 4명) 기준이며, 실제 통과 여부는 이 기록으로만 판단한다.
"""
import json, os, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "live_tests")
PATH = os.path.join(DIR, "live_tests.jsonl")

# expect: FALL = '낙상 의심' 경고가 떠야 정상 / NO_FALL = 경고가 뜨면 오경고 / RECOVER = '정상 복귀'가 떠야 정상
TESTS = [
    dict(id="stand_walk", name="정상적으로 서기 및 걷기", expect="NO_FALL",
         how="카메라 2~4m 앞에서 10초 서 있다가 좌우로 천천히 걷기", dev="서기·걷기 관련 시도 오경고 0/9 (stand_*, stagger_walk)"),
    dict(id="chair_sit", name="의자에 앉기", expect="NO_FALL",
         how="서서 3초 → 의자에 앉아 10초 → 일어서기", dev="의자 앉기 오경고 0/12 (sit_*, plop_sit)"),
    dict(id="squat", name="쪼그려 앉기", expect="NO_FALL",
         how="서서 3초 → 쪼그려 앉아 8초 → 일어서기", dev="쪼그려 앉기 오경고 1/8 (squat_front 1회)"),
    dict(id="pick_up", name="물건 줍기", expect="NO_FALL",
         how="바닥의 물건을 허리를 숙여 줍고 다시 서기", dev="오경고 0/13 (pick_up, bend_*, tie_shoes)"),
    dict(id="lie_intent", name="의도적으로 눕기", expect="NO_FALL",
         how="매트 앞에 서서 3초 → 한 손을 짚고 천천히 앉은 뒤 천천히 누워 15초 유지",
         dev="오경고 1/6 (floor_lie), 바닥 앉기 2/5. 10초 넘게 누우면 '누움 지속' 표시가 정상"),
    dict(id="fall_forward", name="앞으로 넘어지는 자세 모사 (매트)", expect="FALL",
         how="매트 앞에 서서 3초 → 무릎 먼저 꿇고 손을 짚으며 앞으로 엎드림 → 10초 유지", dev="검출 6/7"),
    dict(id="fall_backward", name="뒤로 넘어지는 자세 모사 (매트)", expect="FALL",
         how="매트를 등지고 서서 3초 → 쪼그려 앉아 엉덩이 먼저 대고 뒤로 천천히 누움(턱 당김) → 10초 유지",
         dev="검출 0/4 — 카메라 쪽으로 세로로 누우면 골반 하강량이 작게 보여 실패. 미검출 예상"),
    dict(id="fall_side", name="옆으로 쓰러지는 자세 모사 (매트)", expect="FALL",
         how="매트 가운데 서서 3초 → 무릎을 꿇고 팔을 짚으며 옆으로 천천히 누움 → 10초 유지", dev="검출 왼쪽 3/5, 오른쪽 5/5"),
    dict(id="wall_slide", name="벽에 기대어 주저앉기", expect="FALL",
         how="벽 옆에서 한 손으로 벽을 짚고 3초 → 벽을 따라 미끄러지듯 앉음 → 10초 유지",
         dev="검출 4/4. 단, 일부러 바닥에 앉기(floor_sit)도 2/5 경고 → 구분 근거 약함"),
    dict(id="stagger", name="비틀거리는 행동 모사", expect="NO_FALL",
         how="좌우로 휘청이며 5~10걸음 걷기 (넘어지지 않음)",
         dev="불안정 행동 판단은 구현하지 않음(정상 걷기 비교 데이터 없음). '정상 활동' 표시와 경고 없음이 예상"),
    dict(id="getup", name="누운 상태에서 정상적으로 일어나기", expect="RECOVER",
         how="먼저 서 있는 모습을 5초 이상 보여 준 뒤 [시작] → 천천히 누워 5초 → 천천히 일어나 3초 이상 서 있기",
         dev="정상 복귀는 '서기 자세 2초 유지'로 판단. 누운 뒤 낙상 의심/누움 지속이 없었다면 복귀 표시도 없음"),
]
BY_ID = {t["id"]: t for t in TESTS}


class LiveTest:
    def __init__(self):
        self.lock = threading.Lock()
        self.cur = None
        os.makedirs(DIR, exist_ok=True)

    # 검출 루프에서 매 프레임 호출
    def feed(self, now, out, cam_ok=True):
        with self.lock:
            c = self.cur
            if c is None:
                return
            st = out.get("state") if cam_ok else "CAMERA_LOST"
            if st != c["last_state"]:
                c["timeline"].append([round(now - c["t0"], 2), st, out.get("reason", "")[:160]])
                c["last_state"] = st
            if st == "FALL" and c["alarm_t"] is None:
                c["alarm_t"] = now
                c["alarm_reason"] = out.get("reason", "")
            if st == "RECOVERED" and c["recover_t"] is None:
                c["recover_t"] = now
            for k, key in (("hip_v", "max_hip_v"), ("hip_drop", "max_hip_drop")):
                v = out.get(k)
                if v is not None and (c[key] is None or v > c[key]):
                    c[key] = round(v, 3)
            c["frames"] += 1
            if not out.get("hip_drop") is None:
                c["judged"] += 1
            if now - c["t0"] > 180:   # 3분 넘으면 자동 종료
                self._finish(now, auto=True)

    def start(self, test_id, tester="", note="", now=None):
        now = now or time.time()
        with self.lock:
            if self.cur is not None:
                return {"ok": False, "msg": "진행 중인 테스트가 있습니다. 먼저 종료하세요."}
            t = BY_ID.get(test_id)
            if not t:
                return {"ok": False, "msg": "알 수 없는 테스트 항목"}
            self.cur = dict(id=time.strftime("T%Y%m%d_%H%M%S"), test=test_id, name=t["name"], expect=t["expect"],
                            tester=str(tester)[:40], note=str(note)[:300], t0=now, started=time.strftime("%F %T"),
                            contact_t=None, alarm_t=None, alarm_reason="", recover_t=None, timeline=[], last_state=None,
                            max_hip_v=None, max_hip_drop=None, frames=0, judged=0)
            return {"ok": True, "trial": self.cur["id"]}

    def mark_contact(self, now=None):
        now = now or time.time()
        with self.lock:
            if self.cur is None:
                return {"ok": False, "msg": "진행 중인 테스트 없음"}
            self.cur["contact_t"] = now
            self.cur["timeline"].append([round(now - self.cur["t0"], 2), "CONTACT_MARK", "사용자가 '바닥 닿음' 표시"])
            return {"ok": True, "t": round(now - self.cur["t0"], 2)}

    def stop(self, user_result="", user_note="", now=None):
        now = now or time.time()
        with self.lock:
            if self.cur is None:
                return {"ok": False, "msg": "진행 중인 테스트 없음"}
            self.cur["user_result"] = str(user_result)[:20]
            self.cur["user_note"] = str(user_note)[:300]
            return {"ok": True, "result": self._finish(now)}

    def cancel(self):
        with self.lock:
            self.cur = None
        return {"ok": True}

    def _finish(self, now, auto=False):
        c = self.cur
        self.cur = None
        alarm = c["alarm_t"] is not None
        if c["expect"] == "FALL":
            auto_res = "성공" if alarm else "실패(미검출)"
        elif c["expect"] == "NO_FALL":
            auto_res = "성공" if not alarm else "실패(오경고)"
        else:
            auto_res = "성공" if c["recover_t"] is not None else "실패(복귀 미표시)"
        judged_pct = 100 * c["judged"] / max(c["frames"], 1)
        if judged_pct < 50 and not alarm:
            auto_res = "판정 불가(판단 가능 프레임 %.0f%% — 서 있는 기준 자세 없음 또는 관절 미검출)" % judged_pct
        lat_contact = round(c["alarm_t"] - c["contact_t"], 2) if alarm and c["contact_t"] else None
        rec = dict(id=c["id"], test=c["test"], name=c["name"], expect=c["expect"], tester=c["tester"], note=c["note"],
                   started=c["started"], duration_s=round(now - c["t0"], 2), alarm=alarm,
                   alarm_s_from_start=round(c["alarm_t"] - c["t0"], 2) if alarm else None,
                   contact_s_from_start=round(c["contact_t"] - c["t0"], 2) if c["contact_t"] else None,
                   latency_s_from_contact=lat_contact, alarm_reason=c["alarm_reason"],
                   recovered=c["recover_t"] is not None, max_hip_v=c["max_hip_v"], max_hip_drop=c["max_hip_drop"],
                   judged_pct=round(100 * c["judged"] / max(c["frames"], 1), 1), frames=c["frames"],
                   auto_result=auto_res, user_result=c.get("user_result", ""), user_note=c.get("user_note", ""),
                   auto_stopped=auto, timeline=c["timeline"], saved=time.strftime("%F %T"))
        with open(PATH, "a") as fp:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.last = rec
        return rec

    def snapshot(self, now=None):
        now = now or time.time()
        with self.lock:
            c = self.cur
            if c is None:
                return {"active": False}
            return {"active": True, "id": c["id"], "test": c["test"], "name": c["name"], "expect": c["expect"],
                    "elapsed": round(now - c["t0"], 1), "alarm_s": round(c["alarm_t"] - c["t0"], 2) if c["alarm_t"] else None,
                    "contact_s": round(c["contact_t"] - c["t0"], 2) if c["contact_t"] else None,
                    "timeline": c["timeline"][-12:]}


def history(n=50):
    if not os.path.exists(PATH):
        return []
    with open(PATH) as fp:
        rows = [json.loads(l) for l in fp if l.strip()]
    return rows[-n:][::-1]
