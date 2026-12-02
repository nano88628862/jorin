"""실시간 테스트 기록 (웹 /live '실시간 테스트' 탭). v2: 낙상 의심·장시간 누움·관제센터 전달까지 기록.
사용자가 항목을 고르고 [시작] → 행동 → (선택) [바닥 닿음] → [종료] 하면 live_tests/live_tests.jsonl 에 한 줄 저장.
영상·관절 좌표는 저장하지 않는다(상태·시각·수치 요약만). 사람이 실제로 수행한 시험만 기록되며,
연동 점검용 '시험 이벤트'(events.create_test)는 이벤트 기록에 test=true 로 따로 남는다.
판정 기준(expect)
  FALL      : 시험 중 '낙상 의심(FALL)' 사건이 나야 성공
  NO_ALARM  : 낙상 의심·장시간 누움 사건이 하나도 없어야 성공
  LONG_LIE  : '장시간 누움 확인 필요' 이상(또는 낙상 의심)이 나야 성공 (낙상 의심으로 난 경우 메모)
  WATCH     : '바닥 누움 감시'는 보여야 하고 사건은 없어야 성공
  ESCALATE  : 사건이 '미확인 경고 단계 상향(2단계)'까지 올라가야 성공
  RECOVER   : 사건 발생 후 '정상 자세 복귀'가 표시되어야 성공
지연: 센서 = 바닥 닿음 표시(C)→사건 발생, 관제 = 사건 발생→관제센터 수신 확인(pull received 또는 push 2xx).
"""
import json, os, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "live_tests")
PATH = os.path.join(DIR, "live_tests.jsonl")

T = lambda i, n, e, how, dev="", grp="정상 행동": dict(id=i, name=n, expect=e, how=how, dev=dev, group=grp)
TESTS = [
    T("stand", "정상적으로 서기", "NO_ALARM", "카메라 2~4m 앞에서 15초 서 있기", "서기 오경고 0/9"),
    T("walk", "걷기", "NO_ALARM", "화면 안에서 좌우로 10초 걷기", "정상 걷기 데이터 없음(미검증)"),
    T("chair_sit", "의자에 앉기", "NO_ALARM", "서서 3초 → 의자에 앉아 10초 → 일어서기", "오경고 0/12"),
    T("pick_up", "물건 줍기", "NO_ALARM", "바닥의 물건을 허리를 숙여 줍고 다시 서기", "오경고 0/13"),
    T("squat", "쪼그려 앉기", "NO_ALARM", "서서 3초 → 쪼그려 앉아 8초 → 일어서기", "오경고 1/8"),
    T("bed_lie", "침대·소파(의자 위)에 눕기", "NO_ALARM", "의자 여러 개를 붙인 곳(바닥 영역 밖)에 15초 눕기",
      "바닥 영역을 지정했을 때만 구분 가능. 지정 안 하면 '위치 미확인'으로 확인 필요가 날 수 있음"),
    T("floor_brief", "바닥에 잠깐 누웠다가 일어나기", "NO_ALARM", "천천히 눕고 5초 뒤 천천히 일어나기",
      "5초는 장시간 누움(10초) 기준 미만. 3초 넘으면 '바닥 누움 감시' 표시는 정상"),
    T("fall_forward", "앞으로 넘어지는 자세 (매트)", "FALL", "서서 5초 → 무릎 먼저 꿇고 손 짚고 엎드림 → 10초 유지", "", "낙상 모사"),
    T("fall_backward", "뒤로 넘어지는 자세 (매트)", "FALL", "매트를 등지고 서서 5초 → 쪼그려 엉덩이 먼저, 턱 당기고 뒤로 누움 → 10초", "", "낙상 모사"),
    T("fall_left", "왼쪽으로 쓰러지는 자세 (매트)", "FALL", "서서 5초 → 무릎 꿇고 왼팔 짚으며 왼쪽으로 누움 → 10초", "", "낙상 모사"),
    T("fall_right", "오른쪽으로 쓰러지는 자세 (매트)", "FALL", "서서 5초 → 무릎 꿇고 오른팔 짚으며 오른쪽으로 누움 → 10초", "", "낙상 모사"),
    T("chair_floor", "의자에서 바닥으로 이동 (매트)", "FALL", "의자에 앉아 5초 → 옆으로 미끄러지듯 매트로 내려와 누움 → 10초", "", "낙상 모사"),
    T("wall_slide", "벽 짚고 주저앉기", "FALL", "벽 짚고 서서 5초 → 3~5초에 걸쳐 주저앉음 → 10초", "일부러 바닥 앉기도 경고가 날 수 있음", "낙상 모사"),
    T("slow_lie", "천천히 누운 상태로 전환", "LONG_LIE", "서서 5초 → 10초에 걸쳐 아주 천천히 바닥에 누움 → 15초 유지",
      "급하강이 없으면 낙상 의심은 안 나고, 10초 누움에서 장시간 누움 확인 필요가 나야 함", "장시간 누움"),
    T("lie_3", "바닥에 3초 누워 있기", "WATCH", "천천히 누워 4~5초 뒤 일어나기", "3초 넘으면 '바닥 누움 감시'만 표시", "장시간 누움"),
    T("lie_10", "바닥에 10초 누워 있기", "LONG_LIE", "천천히 누워 12초 유지 후 일어나기", "", "장시간 누움"),
    T("lie_30", "바닥에 30초 이상 누워 있기", "ESCALATE", "천천히 누워 35초 유지 후 일어나기", "30초에 2단계 상향", "장시간 누움"),
    T("start_lying", "프로그램 시작부터 누워 있기", "LONG_LIE", "누운 상태에서 서버 재시작(또는 카메라 가림 해제) → 15초 유지",
      "서 있는 기준이 없으므로 바닥 영역 지정이 있어야 '바닥'으로 판단. 없으면 '위치 미확인'", "장시간 누움"),
    T("getup", "누운 상태에서 일어나기", "RECOVER", "바닥에 12초 이상 누워 사건 발생 → 일어나 3초 서 있기", "서기 2초 유지 시 정상 복귀", "장시간 누움"),
    T("lie_occluded", "장시간 누움 중 관절 일부 가려짐", "LONG_LIE", "누운 채 담요·의자로 하반신 일부를 가림 → 15초",
      "어깨·골반이 가려지면 시간은 멈춤(누움 시간에 넣지 않음). 사건이 이미 났다면 유지", "장시간 누움"),
]
BY_ID = {t["id"]: t for t in TESTS}


class LiveTest:
    def __init__(self, events=None, version_fn=None):
        self.lock = threading.Lock()
        self.cur, self.last = None, None
        self.events = events
        self.version_fn = version_fn or (lambda: ({}, ""))
        os.makedirs(DIR, exist_ok=True)

    def feed(self, now, out, cam_ok=True):
        with self.lock:
            c = self.cur
            if c is None:
                return
            st = out.get("state") if cam_ok else "CAMERA_ERROR"
            if st != c["last_state"]:
                c["timeline"].append([round(now - c["t0"], 2), st, (out.get("reason") or "")[:160]])
                c["last_state"] = st
            inc = out.get("incident") or {}
            seq = inc.get("seq")
            if seq is not None and seq not in c["seqs_before"] and not inc.get("recovered"):
                c["incidents"].setdefault(seq, dict(kind=inc["kind"], t=now, reason=inc.get("reason", ""), stage=1))
                c["incidents"][seq]["stage"] = max(c["incidents"][seq]["stage"], inc.get("stage", 1))
            if st == "RECOVERED" and c["recover_t"] is None and c["incidents"]:
                c["recover_t"] = now
            if st == "LIE_WATCH":
                c["watch"] = True
            for k, key in (("hip_v", "max_hip_v"), ("hip_drop", "max_hip_drop"), ("lie_s", "max_lie_s")):
                v = out.get(k)
                if v is not None and (c[key] is None or v > c[key]):
                    c[key] = round(v, 3)
            c["frames"] += 1
            c["judged"] += st not in ("INIT", "UNKNOWN", "NO_PERSON", "CAMERA_ERROR")
            if now - c["t0"] > 300:
                self._finish(now, auto=True)

    def start(self, test_id, tester="", note="", now=None, seqs_before=()):
        now = now or time.time()
        with self.lock:
            if self.cur is not None:
                return {"ok": False, "msg": "진행 중인 테스트가 있습니다. 먼저 종료하세요."}
            t = BY_ID.get(test_id)
            if not t:
                return {"ok": False, "msg": "알 수 없는 테스트 항목"}
            self.cur = dict(id=time.strftime("T%Y%m%d_%H%M%S"), test=test_id, name=t["name"], expect=t["expect"], group=t["group"],
                            tester=str(tester)[:40], note=str(note)[:300], t0=now, started=time.strftime("%F %T"),
                            contact_t=None, recover_t=None, timeline=[], last_state=None, incidents={},
                            seqs_before=set(seqs_before), watch=False, max_hip_v=None, max_hip_drop=None, max_lie_s=None,
                            frames=0, judged=0)
            return {"ok": True, "trial": self.cur["id"]}

    def mark_contact(self, now=None):
        now = now or time.time()
        with self.lock:
            if self.cur is None:
                return {"ok": False, "msg": "진행 중인 테스트 없음"}
            self.cur["contact_t"] = now
            self.cur["timeline"].append([round(now - self.cur["t0"], 2), "CONTACT_MARK", "사용자 '바닥 닿음' 표시"])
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
        incs = sorted(c["incidents"].values(), key=lambda x: x["t"])
        first = incs[0] if incs else None
        kinds = [x["kind"] for x in incs]
        fall = "FALL" in kinds
        anyinc = bool(incs)
        stage2 = any(x["stage"] >= 2 for x in incs)
        e = c["expect"]
        if e == "FALL":
            res, why = ("성공", "") if fall else ("실패", "낙상 의심 미발생" + (" (장시간 누움만 발생)" if anyinc else ""))
        elif e == "NO_ALARM":
            res, why = ("성공", "") if not anyinc else ("실패", "오경고: " + ",".join(kinds))
        elif e == "LONG_LIE":
            res, why = ("성공", "낙상 의심으로 먼저 경고됨" if fall else "") if anyinc else ("실패", "장시간 누움 사건 미발생")
        elif e == "WATCH":
            res, why = ("성공", "") if c["watch"] and not anyinc else ("실패", ("사건 발생: " + ",".join(kinds)) if anyinc else "누움 감시 미표시")
        elif e == "ESCALATE":
            res, why = ("성공", "") if stage2 else ("실패", "2단계 상향 미발생")
        else:  # RECOVER
            res, why = ("성공", "") if anyinc and c["recover_t"] else ("실패", "사건 미발생" if not anyinc else "정상 복귀 미표시")
        if c["frames"] and c["judged"] / c["frames"] < 0.5:
            why += " · 판단 가능 프레임 50% 미만(사람·관절 미검출 많음)"
        # 관제센터 전달 (이벤트 기록에서 시험 시간 안에 생성된 것)
        evs = []
        if self.events:
            evs = [ev for ev in self.events.list(200) if not ev.get("test") and c["t0"] - 1 <= ev["created_ts"] <= now + 1]
            evs.sort(key=lambda ev: ev["created_ts"])
        ev0 = evs[0] if evs else None
        recv_ts = None
        if ev0:
            ts = [x for x in (ev0["delivery"]["pull"].get("received_ts"), ev0["delivery"]["push"].get("delivered_ts")) if x]
            recv_ts = min(ts) if ts else None
        params, version = self.version_fn()
        rec = dict(id=c["id"], test=c["test"], name=c["name"], group=c["group"], expect=e, subject=c["tester"], note=c["note"],
                   started=c["started"], duration_s=round(now - c["t0"], 2), result=res, fail_reason=why, auto_stopped=auto,
                   incidents=[dict(kind=x["kind"], stage=x["stage"], s_from_start=round(x["t"] - c["t0"], 2), reason=x["reason"]) for x in incs],
                   first_kind=first["kind"] if first else None,
                   alarm_s_from_start=round(first["t"] - c["t0"], 2) if first else None,
                   contact_s_from_start=round(c["contact_t"] - c["t0"], 2) if c["contact_t"] else None,
                   sensor_latency_s=round(first["t"] - c["contact_t"], 2) if first and c["contact_t"] and first["t"] >= c["contact_t"] else None,
                   event_id=ev0["id"] if ev0 else None, events_created=len(evs), duplicate_events=max(0, len(evs) - len(incs)),
                   delivered=bool(recv_ts), control_latency_s=round(recv_ts - ev0["created_ts"], 2) if recv_ts else None,
                   recovered=c["recover_t"] is not None, lie_watch_seen=c["watch"], max_hip_v=c["max_hip_v"],
                   max_hip_drop=c["max_hip_drop"], max_lie_s=c["max_lie_s"],
                   judged_pct=round(100 * c["judged"] / max(c["frames"], 1), 1), frames=c["frames"],
                   user_result=c.get("user_result", ""), user_note=c.get("user_note", ""), algo_version=version, params=params,
                   timeline=c["timeline"], saved=time.strftime("%F %T"))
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
            incs = sorted(c["incidents"].values(), key=lambda x: x["t"])
            return {"active": True, "id": c["id"], "test": c["test"], "name": c["name"], "expect": c["expect"],
                    "elapsed": round(now - c["t0"], 1), "alarm_s": round(incs[0]["t"] - c["t0"], 2) if incs else None,
                    "alarm_kind": incs[0]["kind"] if incs else None,
                    "contact_s": round(c["contact_t"] - c["t0"], 2) if c["contact_t"] else None,
                    "timeline": c["timeline"][-12:]}


def history(n=50):
    if not os.path.exists(PATH):
        return []
    rows = []
    with open(PATH) as fp:
        for l in fp:
            if l.strip():
                try:
                    rows.append(json.loads(l))
                except ValueError:
                    pass
    return rows[-n:][::-1]
