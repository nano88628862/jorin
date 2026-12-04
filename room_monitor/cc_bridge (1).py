"""room_monitor ↔ 응급관제센터(노트북 server.py) 중계. 팀원 파일은 건드리지 않고 기존 API만 사용한다.

젯슨에서 pose_stream.py(검출 모드, 127.0.0.1:8080)와 함께 실행한다. 표준 라이브러리만 사용.

  젯슨 events.py ──SSE /api/events/stream──▶ cc_bridge ──POST /api/ingest/room_monitor──▶ 관제센터
     (사건 생성·단계 상향·정상 복귀·카메라 끊김)            (+ 생성 시 스냅샷 첨부, 수신 확인 회신)
  젯슨 /state ──────────────────────────────▶ cc_bridge ──POST /api/heartbeat (2초)──────▶ 관제센터 기기 현황
  관제센터 처리(확인·출동·종료·오탐) ◀──SSE /api/stream── cc_bridge ──POST /api/events/<id>/action──▶ 젯슨 events.py

관제센터 주소: --cc 로 주거나, 비우면 cfg/control_center.json 의 control_center_url 을 쓴다(/live 설정 탭에서 수정 가능).
젯슨 영상 서버는 127.0.0.1 에만 열려 있으므로 이 프로그램도 반드시 젯슨 위에서 실행한다(포트 개방 불필요).
이 연동은 시제품이며 119 등 외부 기관에 자동 신고하지 않는다.

실행:  .venv/bin/python cc_bridge.py --cc http://172.20.177.47:8000
"""
import argparse, base64, json, os, threading, time, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "cfg", "control_center.json")
POSTURE_KO = {"STAND": "서기", "SIT": "앉기", "SQUAT": "쪼그려 앉기", "BEND": "허리 숙이기",
              "LYING": "눕기", "UNKNOWN": "판단 보류", "NONE": "사람 없음"}
CC_TO_JETSON = {"ACKED": "acknowledged", "DISPATCHED": "responding", "RESOLVED": "resolved", "FALSE_ALARM": "false_alarm"}
BY = "관제센터"

ap = argparse.ArgumentParser(description="room_monitor ↔ 응급관제센터 중계")
ap.add_argument("--cc", default="", help="관제센터 주소 (예: http://172.20.177.47:8000). 비우면 cfg/control_center.json")
ap.add_argument("--local", default="http://127.0.0.1:8080", help="pose_stream.py 주소")
ap.add_argument("--device", default="room-101", help="관제센터 devices.json 의 기기 ID")
ap.add_argument("--api-key", default="", help="관제센터 --api-key 를 쓴 경우")
ap.add_argument("--interval", type=float, default=2.0, help="하트비트 간격(초)")
ap.add_argument("--include-old", action="store_true",
                help="중계를 켜기 전에 생긴(아직 열려 있는) 사건도 관제센터로 보냄. 기본은 켠 뒤 생긴 사건만")
a = ap.parse_args()


def log(*m):
    print(time.strftime("[%H:%M:%S]"), *m, flush=True)


def cc_url():
    if a.cc:
        return a.cc.rstrip("/")
    try:
        with open(CFG) as fp:
            return (json.load(fp).get("control_center_url") or "").rstrip("/")
    except (OSError, ValueError):
        return ""


def http(method, url, body=None, timeout=3.0, headers=None):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    req = urllib.request.Request(url, data=data, method=method, headers=dict(headers or {}))
    if data is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return raw


def cc_post(path, body):
    base = cc_url()
    if not base:
        raise RuntimeError("관제센터 주소 없음 (--cc 또는 cfg/control_center.json 의 control_center_url)")
    h = {"X-API-Key": a.api_key} if a.api_key else None
    return json.loads(http("POST", base + path, body, timeout=5.0, headers=h) or b"{}")


def local_json(path, method="GET", body=None):
    return json.loads(http(method, a.local + path, body, timeout=3.0) or b"{}")


def sse(url, timeout=40):
    """SSE 'data:' 줄을 하나씩 돌려준다. 연결이 끊기면 예외."""
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept": "text/event-stream"}),
                                timeout=timeout) as r:
        buf = []
        while True:
            line = r.readline()
            if not line:
                raise ConnectionError("스트림 종료")
            line = line.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("data:"):
                buf.append(line[5:].lstrip())
            elif line == "" and buf:
                yield "\n".join(buf)
                buf = []


# ---------------------------------------------------------------- 1) 젯슨 사건 → 관제센터
forwarded = set()              # 이번 실행에서 관제센터가 받은 사건 id
pending = {}                   # 전송 실패해서 다시 보낼 사건 id → 최신 사건 JSON
lock = threading.Lock()


START = time.time()


def is_old(ev):
    return not a.include_old and (ev.get("created_ts") or 0) < START and ev["id"] not in forwarded


def forward(ev, change):
    eid = ev["id"]
    if is_old(ev):   # 중계 켜기 전 사건(조원 테스트 등)은 기본으로 보내지 않음
        return
    body = {"device_id": a.device, "change": change, "event": ev}
    if eid not in forwarded and ev.get("snapshot"):
        try:   # 관제센터가 처음 받을 때만 스냅샷 첨부 (젯슨 로컬 API에서 읽음)
            jpg = http("GET", a.local + "/api/events/%s/snapshot.jpg" % eid, timeout=3.0)
            body["snapshot_b64"] = base64.b64encode(jpg).decode()
        except Exception as e:
            log("스냅샷 읽기 실패:", eid, e)
    try:
        r = cc_post("/api/ingest/room_monitor", body)
        if not r.get("ok"):
            raise RuntimeError(r.get("error"))
    except Exception as e:
        with lock:
            pending[eid] = ev
        log("관제센터 전송 실패 (재시도 예정):", eid, change, "-", e)
        return
    with lock:
        pending.pop(eid, None)
        first = eid not in forwarded
        forwarded.add(eid)
    if first:
        log("관제센터 전달:", eid, ev.get("kind_ko", ev.get("kind")), "단계", ev.get("stage"))
        try:   # 젯슨 화면에 '관제센터 수신 확인' 표시
            local_json("/api/events/%s/received" % eid, "POST", {"by": BY})
        except Exception:
            pass
    elif change not in ("received", "lie_time"):
        log("관제센터 갱신:", eid, change)


def local_events_loop():
    backoff = 1
    while True:
        try:
            # (재)연결 시 열려 있는 사건을 먼저 맞춰 둔다 (끊긴 동안 생긴 사건·변경 복구)
            for ev in local_json("/api/events?open=1&n=50").get("events", []):
                forward(ev, "sync")
            log("젯슨 사건 스트림 연결:", a.local)
            backoff = 1
            for data in sse(a.local + "/api/events/stream"):
                msg = json.loads(data)
                if msg.get("event"):
                    forward(msg["event"], msg.get("change", ""))
        except Exception as e:
            log("젯슨 사건 스트림 끊김 (pose_stream.py 실행 중인지 확인):", type(e).__name__, e)
        time.sleep(backoff)
        backoff = min(backoff * 2, 10)


def retry_loop():
    while True:
        time.sleep(5)
        with lock:
            items = list(pending.items())
        for eid, ev in items:
            forward(ev, "retry")


# ---------------------------------------------------------------- 2) 하트비트 (기기 현황)
def heartbeat_loop():
    was_ok = None
    while True:
        try:
            st = local_json("/state")
            fall = st.get("fall") or {}
            pred = st.get("pred") or {}
            label = pred.get("label") if pred.get("persons") else "NONE"
            cur = ((st.get("events") or {}).get("current") or {})
            vital = (cur.get("vital") or {}) if cur.get("source", "camera") == "camera" else {}

            def num(v):
                try:
                    return int(round(float(v)))
                except (TypeError, ValueError):
                    return None
            status = {"detector": "on", "camera_ok": bool(st.get("cam_ok")), "fps": st.get("fps"),
                      "person_state": POSTURE_KO.get(label, label), "fall_state": fall.get("label"),
                      "alarm": bool(fall.get("alarm")),
                      # 레이더 바이탈은 낙상 사건이 열려 있을 때만 측정됨 (vital_watch.py)
                      "hr": num(vital.get("hr_raw")), "br": num(vital.get("br_raw")),
                      "vital_status": vital.get("status_ko")}
        except Exception:
            status = {"detector": "off", "camera_ok": False}
        try:
            cc_post("/api/heartbeat", {"device_id": a.device, "timestamp": time.time(), "status": status})
            if was_ok is not True:
                log("관제센터 연결됨:", cc_url())
            was_ok = True
        except Exception as e:
            if was_ok is not False:
                log("관제센터 연결 실패 (재시도 중):", cc_url() or "(주소 없음)", "-", e)
            was_ok = False
        time.sleep(a.interval)


# ---------------------------------------------------------------- 3) 관제센터 처리 → 젯슨
synced = {}   # 사건 id → 젯슨에 반영한 관제센터 상태


def sync_back(e):
    eid, st = e.get("id", ""), e.get("status")
    if not eid.startswith("EVT-") or e.get("device_id") != a.device or eid not in forwarded:
        return
    act = CC_TO_JETSON.get(st)
    if not act or synced.get(eid) == st:
        return
    note = ("%s 출동" % e["unit"]) if st == "DISPATCHED" and e.get("unit") else ""
    try:
        r = local_json("/api/events/%s/action" % eid, "POST", {"action": act, "by": BY, "note": note})
        synced[eid] = st
        if r.get("ok"):
            log("젯슨에 처리 반영:", eid, act)
    except Exception as ex:
        log("젯슨 처리 반영 실패 (다음 변경 때 재시도):", eid, act, "-", ex)


def cc_stream_loop():
    backoff = 1
    while True:
        base = cc_url()
        try:
            if not base:
                raise RuntimeError("관제센터 주소 없음")
            st = json.loads(http("GET", base + "/api/state", timeout=5.0))
            for e in st.get("events", []):
                sync_back(e)
            backoff = 1
            for data in sse(base + "/api/stream"):
                msg = json.loads(data)
                if msg.get("kind") == "event":
                    sync_back(msg["data"])
        except Exception:
            pass   # 연결 실패는 하트비트 쪽에서 한 번만 출력
        time.sleep(backoff)
        backoff = min(backoff * 2, 10)


if __name__ == "__main__":
    log("cc_bridge 시작 · 젯슨:", a.local, "· 관제센터:", cc_url() or "(주소 없음)", "· 기기:", a.device,
        "· 대상:", "열린 사건 전부" if a.include_old else "지금부터 생기는 사건")
    for fn in (local_events_loop, retry_loop, heartbeat_loop, cc_stream_loop):
        threading.Thread(target=fn, daemon=True).start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        log("종료")
