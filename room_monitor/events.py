"""사건(이벤트) 관리 + 응급관제센터 전달. pose_stream.py 안에서 동작한다(별도 서버 없음).

사건 단위:
  fall_detector 의 incident(seq) 하나 = 이벤트 하나.
  새 incident → 이벤트 생성(스냅샷 저장) / 단계 상승·누움 시간·센서 상태 → 같은 이벤트 갱신 /
  관리자 처리 완료(resolved)·오경고(false_alarm) → 종료. 정상 복귀는 센서 상태만 바꾸고 이벤트는 남긴다.
전달(두 경로, 둘 다 실제 응답을 받아야 '성공'):
  1) pull: 관제센터 화면이 GET /api/events 또는 /api/events/stream(SSE)으로 받아 가고 POST /api/events/<id>/received 로 수신 확인
  2) push(webhook, 선택): cfg/control_center.json 의 webhook_url 로 POST. HTTP 2xx 응답일 때만 성공.
     실패하면 events/ 에 남겨 두고 2·5·10·30·60초 간격으로 최대 5회 재시도(프로그램 재시작 후에도 이어서).
저장: events/events.json (현재 목록), events/events_log.jsonl (모든 변경 기록), events/snapshots/<id>.jpg (얼굴 포함 가능)
      events/ 폴더는 GitHub 자동 업로드에서 제외한다(scripts/git_autosync.sh).
이 관제 연동은 시제품이며 119 등 외부 기관에 자동 신고하지 않는다.
"""
import json, os, queue, threading, time, urllib.request, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(HERE, "events")
SNAP = os.path.join(DIR, "snapshots")
CFG = os.path.join(HERE, "cfg", "control_center.json")
KIND_KO = {"FALL": "낙상 의심", "LONG_LIE": "장시간 바닥 누움 확인 필요", "TEST": "시험 이벤트"}
QUIET = ("lie_time", "vital_time")   # 값만 바뀐 갱신: 화면(SSE)에는 보내고 webhook 은 보내지 않음
# 단계: 1 = 사건 발생, 2 = 미확인 경고 단계 상향(누움 30초), 3 = 낙상 후 호흡 약함 의심(레이더, vital_watch.py)
#       3단계가 되면 emergency=true, headline="응급상황 발생 …", kind_ko="응급상황 (…)" 로 바꿔 관제센터 화면에 그대로 보이게 한다
ADMIN_KO = {"new": "미확인", "acknowledged": "확인함", "responding": "대응 중", "resolved": "처리 완료", "false_alarm": "오경고 처리"}
RETRY = [2, 5, 10, 30, 60]
DEFAULT_CFG = {"camera_id": "room1-cam1", "camera_name": "1인실 카메라", "webhook_url": "", "control_center_url": ""}


def load_cfg():
    try:
        with open(CFG) as fp:
            return dict(DEFAULT_CFG, **json.load(fp))
    except (OSError, ValueError):
        return dict(DEFAULT_CFG)


def save_cfg(c):
    c = {k: str(c.get(k, DEFAULT_CFG[k]))[:300] for k in DEFAULT_CFG}
    os.makedirs(os.path.dirname(CFG), exist_ok=True)
    with open(CFG + ".tmp", "w") as fp:
        json.dump(c, fp, ensure_ascii=False, indent=1)
    os.replace(CFG + ".tmp", CFG)
    return c


class EventManager:
    def __init__(self, algo_version="", params_fn=None):
        os.makedirs(SNAP, exist_ok=True)
        self.lock = threading.RLock()
        self.cfg = load_cfg()
        self.algo_version, self.params_fn = algo_version, params_fn or (lambda: {})
        self.events = self._load()
        self.by_seq = {}           # detector incident seq → event id (이번 실행에서)
        self.subs = []             # SSE 구독 큐
        self.last_save = 0.0
        self.cam_lost_logged = False
        self.wake = threading.Event()
        self.context = {}          # 사람 수행 시나리오(S1~S5) 실행 중이면 {'scenario': 'S2', 'drill': True}
        threading.Thread(target=self._push_loop, daemon=True).start()

    # ------------------------------------------------------------------ 저장
    def _load(self):
        try:
            with open(os.path.join(DIR, "events.json")) as fp:
                return {e["id"]: e for e in json.load(fp)}
        except (OSError, ValueError):
            return {}

    def _save(self, force=False):
        now = time.time()
        if not force and now - self.last_save < 1.0:
            return
        self.last_save = now
        path = os.path.join(DIR, "events.json")
        with open(path + ".tmp", "w") as fp:
            json.dump(sorted(self.events.values(), key=lambda e: e["created_ts"]), fp, ensure_ascii=False, indent=1)
        os.replace(path + ".tmp", path)

    def _log(self, ev, change):
        with open(os.path.join(DIR, "events_log.jsonl"), "a") as fp:
            fp.write(json.dumps(dict(t=time.strftime("%F %T"), ts=round(time.time(), 3), id=ev["id"], change=change,
                                     admin=ev["admin"]["status"], stage=ev["stage"], sensor=ev["sensor_status"]),
                                ensure_ascii=False) + "\n")

    def _publish(self, ev, change):
        ev["rev"] = ev.get("rev", 0) + 1
        ev["updated"] = time.strftime("%F %T")
        ev["updated_ts"] = round(time.time(), 3)
        self._log(ev, change)
        self._save(force=change not in QUIET)
        msg = json.dumps(dict(change=change, event=self.public(ev)), ensure_ascii=False)
        for q in list(self.subs):
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass
        if self.cfg.get("webhook_url") and change not in QUIET:
            ev["delivery"]["push"].update(status="pending", next_try=time.time(), attempts=0)   # 변경 내용마다 새로 전달
            self.wake.set()

    def public(self, ev):
        return {k: v for k, v in ev.items() if not k.startswith("_")}

    # ------------------------------------------------------------------ 검출 결과 반영 (검출 루프에서 매 프레임)
    def on_detector(self, out, snapshot_fn=None, cam_ok=True, source="camera", meta=None):
        """source: 'camera'(실제 카메라) 또는 'replay:<실행ID>'(저장 데이터 재생). meta: 시나리오 번호·클립·영상 내 시각."""
        inc = out.get("incident")
        meta = dict(meta or {})
        if source == "camera" and self.context:
            meta = dict(self.context, **meta)
        with self.lock:
            if not cam_ok:
                for ev in self._open_events(source):
                    if ev["sensor_status"] != "camera_lost":
                        ev["sensor_status"] = "camera_lost"
                        ev["sensor_note"] = "경고 상태에서 카메라 연결 끊김 — 현재 상황 확인 불가"
                        self._publish(ev, "camera_lost")
                return
            for ev in self._open_events(source):
                if ev["sensor_status"] == "camera_lost":
                    ev["sensor_status"] = "recovered" if ev["recovered"] else "active"
                    ev["sensor_note"] = "카메라 다시 연결됨"
                    self._publish(ev, "camera_restored")
            if not inc:
                return
            eid = self.by_seq.get((source, inc["seq"]))
            if eid is None:
                ev = self._create(inc, out, snapshot_fn, source=source, meta=meta)
                self.by_seq[(source, inc["seq"])] = ev["id"]
                return
            ev = self.events.get(eid)
            if ev is None or ev["admin"]["status"] in ("resolved", "false_alarm"):
                return
            if inc["stage"] > ev["stage"]:
                ev.update(stage=inc["stage"], stage_reason=inc.get("stage_reason", ""), escalated=time.strftime("%F %T"))
                self._metrics(ev, out)
                self._publish(ev, "escalated")
            if meta.get("video_time_s") is not None:
                ev["video_time_last_s"] = meta["video_time_s"]
            if bool(inc.get("cleared")) != bool(ev.get("vital_cleared")) and not inc["recovered"]:   # v2.4 호흡 정상 → 경고 해제/복귀
                if inc.get("cleared"):
                    ev.update(vital_cleared=True, vital_cleared_at=time.strftime("%F %T"), sensor_status="cleared_vital",
                              sensor_note=inc.get("cleared_reason", "레이더 호흡 신호 정상 → 경고 해제"))
                    self._publish(ev, "vital_cleared")
                else:
                    ev.update(vital_cleared=False, sensor_status="active", sensor_note=inc.get("stage_reason", "경고 해제 취소 — 다시 확인 필요"))
                    self._publish(ev, "vital_uncleared")
            if inc["recovered"] and not ev["recovered"]:
                ev.update(recovered=True, recovered_at=time.strftime("%F %T"), sensor_status="recovered",
                          sensor_note="서기 자세 유지 → 정상 자세 복귀 (사건 처리는 관리자 확인 필요)")
                self._publish(ev, "recovered")
            elif not inc["recovered"] and out.get("lie_s", 0) > ev.get("lie_s", 0) + 0.9:
                self._metrics(ev, out)
                self._publish(ev, "lie_time")

    # ------------------------------------------------------------------ 레이더 바이탈 (vital_watch.py 결과, 실제 카메라 사건만)
    VITAL_NOTIFY = ("WEAK", "RECOVERED", "NO_TARGET", "RADAR_OFF", "NORMAL")   # 이 상태로 바뀔 때 관제센터에 갱신 전달

    def on_vital(self, vs, out):
        inc = (out or {}).get("incident")
        if not inc or not vs or vs.get("status") == "IDLE":
            return
        with self.lock:
            eid = self.by_seq.get(("camera", inc["seq"]))
            ev = self.events.get(eid) if eid else None
            if ev is None or ev["admin"]["status"] in ("resolved", "false_alarm"):
                return
            prev = (ev.get("vital") or {}).get("status")
            keep = ("status", "status_ko", "level", "breath_dev_med", "baseline", "threshold", "low_s", "alerted",
                    "alert_after_s", "br_raw", "hr_raw", "reason", "note")
            ev["vital"] = dict({k: vs.get(k) for k in keep}, updated=time.strftime("%F %T"))
            st = vs["status"]
            if st == "WEAK" and not ev.get("vital_alert"):
                ev.update(emergency=True, headline="응급상황 발생 — 낙상 후 호흡 약함 의심 (즉시 확인 필요)",
                          kind_ko_orig=ev.get("kind_ko"), kind_ko="응급상황 (" + str(ev.get("kind_ko")) + " + 호흡 약함 의심)")
                ev.update(vital_alert=True, vital_alert_at=time.strftime("%F %T"), stage=max(ev["stage"], 3),
                          stage_reason="낙상 후 호흡 약함 의심 (레이더) — " + vs.get("reason", ""), escalated=time.strftime("%F %T"))
                self._publish(ev, "vital_alert")
            elif st != prev and st in self.VITAL_NOTIFY:
                self._publish(ev, "vital_status")
            elif time.time() - ev.get("_vital_pub", 0) >= 5.0:
                ev["_vital_pub"] = time.time()
                self._publish(ev, "vital_time")

    def _open_events(self, source=None):
        return [e for e in self.events.values() if e["admin"]["status"] not in ("resolved", "false_alarm")
                and (source is None or e.get("source", "camera") == source)]

    def _metrics(self, ev, out):
        r = lambda v, d=2: None if v is None else round(float(v), d)
        ev.update(lie_s=r(out.get("lie_s"), 1), torso_deg=r(out.get("torso_deg"), 0), hip_v=r(out.get("hip_v")),
                  hip_drop=r(out.get("hip_drop")), posture=out.get("posture"), location=out.get("location"))

    def _create(self, inc, out, snapshot_fn, kind=None, test=False, source="camera", meta=None):
        now = time.time()
        eid = time.strftime("EVT-%Y%m%d-%H%M%S-", time.localtime(now)) + uuid.uuid4().hex[:4]
        kind = kind or inc["kind"]
        ev = dict(id=eid, test=test, created=time.strftime("%F %T", time.localtime(now)), created_ts=round(now, 3),
                  sensor_ts=round(inc.get("t0", now), 3), camera_id=self.cfg["camera_id"], camera_name=self.cfg["camera_name"],
                  kind=kind, kind_ko=KIND_KO.get(kind, kind), stage=inc.get("stage", 1), state=out.get("state"),
                  state_ko=out.get("label"), reason=inc.get("reason", ""), sensor_status="active", sensor_note="",
                  recovered=False, algo_version=self.algo_version, params=self.params_fn(), snapshot=None,
                  delivery=dict(pull=dict(status="waiting", received_at=None, received_ts=None, by=None),
                                push=dict(status="disabled" if not self.cfg.get("webhook_url") else "pending",
                                          attempts=0, last_error=None, delivered_at=None, delivered_ts=None, next_try=now)),
                  admin=dict(status="new", status_ko=ADMIN_KO["new"], history=[]),
                  source="replay" if source.startswith("replay") else source,
                  source_ko={"camera": "실제 카메라", "replay": "저장 데이터 재생(시나리오)"}.get(source.split(":")[0], source),
                  scenario=(meta or {}).get("scenario"), clip=(meta or {}).get("clip"),
                  video_time_s=(meta or {}).get("video_time_s"), drill=bool((meta or {}).get("drill")))
        ev["test"] = bool(test or source.startswith("replay") or (meta or {}).get("test"))
        self._metrics(ev, out)
        if snapshot_fn:
            try:
                jpg = snapshot_fn()
                if jpg:
                    with open(os.path.join(SNAP, eid + ".jpg"), "wb") as fp:
                        fp.write(jpg)
                    ev["snapshot"] = eid + ".jpg"
            except Exception as e:  # 스냅샷 실패해도 이벤트는 만든다
                ev["snapshot_error"] = str(e)[:200]
        self.events[eid] = ev
        self._publish(ev, "created")
        return ev

    def create_test(self, note="", snapshot_fn=None):
        """관제 연동 점검용 시험 이벤트 (사람 동작 시험과 구분해서 test=True 로 기록)."""
        with self.lock:
            inc = dict(seq=-1, kind="TEST", stage=1, t0=time.time(), reason="시험 이벤트 (연동 점검) " + str(note)[:100])
            ev = self._create(inc, {"state": "TEST", "label": "시험"}, snapshot_fn, kind="TEST", test=True)
            return self.public(ev)

    # ------------------------------------------------------------------ 관제센터 쪽 동작
    def received(self, eid, by="control-center"):
        with self.lock:
            ev = self.events.get(eid)
            if not ev:
                return {"ok": False, "msg": "이벤트 없음"}
            d = ev["delivery"]["pull"]
            if d["status"] != "received":
                d.update(status="received", received_at=time.strftime("%F %T"), received_ts=round(time.time(), 3), by=str(by)[:40])
                self._publish(ev, "received")
            return {"ok": True}

    def action(self, eid, act, by="관리자", note=""):
        if act not in ("acknowledged", "responding", "resolved", "false_alarm"):
            return {"ok": False, "msg": "알 수 없는 처리"}
        with self.lock:
            ev = self.events.get(eid)
            if not ev:
                return {"ok": False, "msg": "이벤트 없음"}
            if ev["admin"]["status"] in ("resolved", "false_alarm"):
                return {"ok": False, "msg": "이미 종료된 이벤트"}
            ev["admin"]["status"], ev["admin"]["status_ko"] = act, ADMIN_KO[act]
            ev["admin"]["history"].append(dict(t=time.strftime("%F %T"), action=act, by=str(by)[:40], note=str(note)[:200]))
            if ev["delivery"]["pull"]["status"] != "received":   # 관리자가 조작했다면 화면에 도착한 것
                ev["delivery"]["pull"].update(status="received", received_at=time.strftime("%F %T"),
                                              received_ts=round(time.time(), 3), by=str(by)[:40])
            self._publish(ev, act)
            return {"ok": True, "event": self.public(ev)}

    def list(self, n=100, open_only=False):
        with self.lock:
            evs = sorted(self.events.values(), key=lambda e: -e["created_ts"])
            if open_only:
                evs = [e for e in evs if e["admin"]["status"] not in ("resolved", "false_alarm")]
            return [self.public(e) for e in evs[:n]]

    def summary(self):
        with self.lock:
            op = self._open_events()
            cur = max(op, key=lambda e: e["created_ts"]) if op else None
            return dict(open=len(op), unconfirmed=sum(1 for e in op if e["admin"]["status"] == "new"),
                        current=self.public(cur) if cur else None, webhook=bool(self.cfg.get("webhook_url")),
                        subscribers=len(self.subs), control_center_url=self.cfg.get("control_center_url", ""))

    def subscribe(self):
        q = queue.Queue(maxsize=200)
        with self.lock:
            self.subs.append(q)
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.subs:
                self.subs.remove(q)

    def set_cfg(self, body):
        with self.lock:
            self.cfg = save_cfg(dict(self.cfg, **{k: v for k, v in body.items() if k in DEFAULT_CFG}))
            return self.cfg

    # ------------------------------------------------------------------ push(webhook) 재시도
    def _push_loop(self):
        while True:
            self.wake.wait(timeout=1.0)
            self.wake.clear()
            url = self.cfg.get("webhook_url")
            if not url:
                continue
            with self.lock:
                due = [e for e in self.events.values() if e["delivery"]["push"]["status"] in ("pending", "retrying")
                       and e["delivery"]["push"].get("next_try", 0) <= time.time()]
                payloads = [(e["id"], json.dumps(self.public(e), ensure_ascii=False).encode()) for e in due]
            for eid, body in payloads:
                err = None
                try:
                    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=3) as r:
                        ok = 200 <= r.status < 300
                        if not ok:
                            err = f"HTTP {r.status}"
                except Exception as e:
                    ok, err = False, f"{type(e).__name__}: {e}"[:200]
                with self.lock:
                    ev = self.events.get(eid)
                    if not ev:
                        continue
                    d = ev["delivery"]["push"]
                    d["attempts"] += 1
                    if ok:
                        d.update(status="delivered", delivered_at=time.strftime("%F %T"), delivered_ts=round(time.time(), 3),
                                 last_error=None)
                    elif d["attempts"] >= len(RETRY):
                        d.update(status="failed", last_error=err)
                    else:
                        d.update(status="retrying", last_error=err, next_try=time.time() + RETRY[d["attempts"] - 1])
                    self._log(ev, "push_" + d["status"])
                    self._save(force=True)
