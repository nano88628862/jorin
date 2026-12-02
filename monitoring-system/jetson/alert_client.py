# -*- coding: utf-8 -*-
"""
젯슨 → 관제 서버 전송 모듈

- 외부 패키지 없이 표준 라이브러리만 사용 (Jetson Nano 기본 Python 3.6 호환)
- send_event() 는 큐에 넣고 바로 리턴 → YOLO/레이더 루프가 네트워크 때문에 멈추지 않음
- 전송 실패한 이벤트는 파일에 저장해 두고, 연결이 돌아오면 자동 재전송
- 같은 이벤트가 두 번 가도 서버가 event_id 로 중복을 걸러냄
- 하트비트 스레드가 주기적으로 기기 상태(심박/호흡/자세 등)를 보냄
- 같은 종류 이벤트는 cooldown 동안 한 번만 보냄 (알람 폭탄 방지)

사용법:
    from alert_client import AlertClient
    client = AlertClient("http://172.20.177.47:8000", device_id="room-101")
    client.start()
    client.update_status(hr=72, br=16, person_state="standing", camera_ok=True, radar_ok=True, fps=12.3)
    client.send_event("FALL", level="CRITICAL", confidence=0.91, vitals={"hr": 95, "br": 22}, snapshot=frame)
    client.stop()
"""
import base64
import json
import logging
import os
import threading
import time
import uuid

try:  # Python 3
    from urllib.request import Request, urlopen
    from urllib.error import URLError, HTTPError
except ImportError:  # pragma: no cover
    raise

log = logging.getLogger("alert_client")


class AlertClient(object):
    def __init__(self, server_url, device_id, api_key=None, heartbeat_interval=2.0,
                 cooldown_sec=30.0, timeout=3.0, queue_file="pending_events.jsonl",
                 snapshot_width=640, snapshot_quality=70):
        self.server_url = server_url.rstrip("/")
        self.device_id = device_id
        self.api_key = api_key
        self.heartbeat_interval = heartbeat_interval
        self.cooldown_sec = cooldown_sec
        self.timeout = timeout
        self.queue_file = queue_file
        self.snapshot_width = snapshot_width
        self.snapshot_quality = snapshot_quality

        self._status = {}
        self._status_lock = threading.Lock()
        self._pending = []                 # 아직 서버가 받지 못한 이벤트
        self._pending_lock = threading.Lock()
        self._wake = threading.Event()     # 새 이벤트가 들어오면 전송 스레드를 깨움
        self._stop = threading.Event()
        self._last_sent = {}               # 이벤트 종류별 마지막 발생 시각 (쿨다운)
        self._online = None
        self._threads = []
        self._load_pending()

    # ------------------------------------------------------------ 공개 API
    def start(self):
        for target in (self._sender_loop, self._heartbeat_loop):
            t = threading.Thread(target=target)
            t.daemon = True
            t.start()
            self._threads.append(t)
        log.info("AlertClient 시작: %s (%s)", self.server_url, self.device_id)
        return self

    def stop(self):
        self._stop.set()
        self._wake.set()

    def update_status(self, **kwargs):
        """하트비트에 실어 보낼 최신 상태. 예: hr, br, person_state, camera_ok, radar_ok, fps"""
        with self._status_lock:
            self._status.update(kwargs)

    def send_event(self, event_type, level="CRITICAL", confidence=None, vitals=None,
                   message=None, snapshot=None, force=False):
        """
        event_type: "FALL" | "VITAL_ABNORMAL" | "NO_MOTION" | "MANUAL" ...
        level:      "CRITICAL" | "WARNING" | "INFO"
        snapshot:   JPEG/PNG bytes, 또는 OpenCV 프레임(numpy 배열), 또는 None
        반환: event_id (쿨다운으로 무시되면 None)
        """
        now = time.time()
        key = event_type
        if not force and now - self._last_sent.get(key, 0) < self.cooldown_sec:
            log.debug("쿨다운 중이라 무시: %s", event_type)
            return None
        self._last_sent[key] = now

        event = {
            "event_id": str(uuid.uuid4()),
            "device_id": self.device_id,
            "type": event_type,
            "level": level,
            "confidence": None if confidence is None else float(confidence),
            "vitals": vitals,
            "message": message,
            "timestamp": now,
        }
        snap = self._encode_snapshot(snapshot)
        if snap:
            event["snapshot_b64"], event["snapshot_format"] = snap

        with self._pending_lock:
            self._pending.append(event)
            self._save_pending()
        self._wake.set()
        log.info("이벤트 대기열 추가: %s (%s)", event_type, event["event_id"][:8])
        return event["event_id"]

    @property
    def online(self):
        return bool(self._online)

    # ------------------------------------------------------------ 내부: 전송
    def _post(self, path, payload):
        body = json.dumps(payload).encode("utf-8")
        req = Request(self.server_url + path, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("X-API-Key", self.api_key)
        resp = urlopen(req, timeout=self.timeout)
        try:
            return json.loads(resp.read().decode("utf-8"))
        finally:
            resp.close()

    def _set_online(self, ok):
        if ok != self._online:
            if ok:
                log.info("서버 연결됨: %s", self.server_url)
            else:
                log.warning("서버 연결 실패: %s (재시도 중)", self.server_url)
            self._online = ok

    def _sender_loop(self):
        backoff = 1.0
        while not self._stop.is_set():
            with self._pending_lock:
                event = self._pending[0] if self._pending else None
            if event is None:
                self._wake.wait(1.0)
                self._wake.clear()
                continue
            try:
                self._post("/api/events", event)
                with self._pending_lock:
                    if self._pending and self._pending[0] is event:
                        self._pending.pop(0)
                    self._save_pending()
                self._set_online(True)
                log.info("이벤트 전송 완료: %s (%s)", event["type"], event["event_id"][:8])
                backoff = 1.0
            except HTTPError as e:
                if 400 <= e.code < 500 and e.code != 401:
                    # 서버가 형식 오류로 거부한 이벤트는 계속 재시도해도 소용없으니 버림
                    log.error("서버가 이벤트를 거부함 (%s), 폐기: %s", e.code, event["event_id"][:8])
                    with self._pending_lock:
                        if self._pending and self._pending[0] is event:
                            self._pending.pop(0)
                        self._save_pending()
                else:
                    self._set_online(False)
                    self._stop.wait(backoff)
                    backoff = min(backoff * 2, 10.0)
            except (URLError, OSError, ValueError):
                self._set_online(False)
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 10.0)

    def _heartbeat_loop(self):
        while not self._stop.is_set():
            with self._status_lock:
                status = dict(self._status)
            with self._pending_lock:
                status["pending_events"] = len(self._pending)
            try:
                self._post("/api/heartbeat", {
                    "device_id": self.device_id,
                    "timestamp": time.time(),
                    "status": status,
                })
                self._set_online(True)
                self._wake.set()  # 연결 복구되면 밀린 이벤트 바로 전송
            except Exception:
                self._set_online(False)
            self._stop.wait(self.heartbeat_interval)

    # ------------------------------------------------------------ 내부: 저장/인코딩
    def _save_pending(self):
        if not self.queue_file:
            return
        try:
            tmp = self.queue_file + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                for e in self._pending:
                    f.write(json.dumps(e) + "\n")
            os.replace(tmp, self.queue_file)
        except OSError as e:
            log.warning("대기열 저장 실패: %s", e)

    def _load_pending(self):
        if not self.queue_file or not os.path.exists(self.queue_file):
            return
        try:
            with open(self.queue_file, encoding="utf-8") as f:
                self._pending = [json.loads(line) for line in f if line.strip()]
            if self._pending:
                log.info("이전에 못 보낸 이벤트 %d건 복구", len(self._pending))
        except (OSError, ValueError) as e:
            log.warning("대기열 복구 실패: %s", e)
            self._pending = []

    def _encode_snapshot(self, snapshot):
        """bytes 는 그대로, numpy 프레임은 OpenCV 로 JPEG 인코딩."""
        if snapshot is None:
            return None
        if isinstance(snapshot, (bytes, bytearray)):
            fmt = "png" if bytes(snapshot[:8]) == b"\x89PNG\r\n\x1a\n" else "jpg"
            return base64.b64encode(bytes(snapshot)).decode("ascii"), fmt
        try:
            import cv2
            frame = snapshot
            h, w = frame.shape[:2]
            if w > self.snapshot_width:
                scale = float(self.snapshot_width) / w
                frame = cv2.resize(frame, (self.snapshot_width, int(h * scale)))
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.snapshot_quality])
            if ok:
                return base64.b64encode(buf.tobytes()).decode("ascii"), "jpg"
        except Exception as e:
            log.warning("스냅샷 인코딩 실패: %s", e)
        return None
