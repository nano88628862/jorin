#!/usr/bin/env python3
"""검출모드 + 데이터 수집 서버.
YOLO Pose → 1차 자세 판단(posture.py) → 수집 세션 기록(collect.py) → 브라우저 화면(web/detect.html).
127.0.0.1에만 바인딩한다.
  젯슨:   scripts/cam.sh start detect   (또는 .venv/bin/python pose_stream.py)
  브라우저: http://localhost:8080  (노트북은 VS Code 포트 전달 또는 ssh -L 8080:127.0.0.1:8080)
엔드포인트: / (화면), /state (JSON), /stream (미리보기 MJPEG), /snapshot.jpg, /health,
           POST /api/{start,pause,resume,redo,back,skip,stop}
"""
import argparse, json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
from ultralytics import YOLO
import posture, collect

HERE = os.path.dirname(os.path.abspath(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("--dev", default="/dev/video0")
ap.add_argument("--model", default="models/yolo11s-pose.pt")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.5)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--quality", type=int, default=55, help="미리보기 JPEG 품질")
ap.add_argument("--stream-fps", type=float, default=8, help="미리보기 전송 FPS 상한 (판단·녹화는 매 프레임)")
ap.add_argument("--stream-width", type=int, default=480, help="미리보기 가로 크기, 0이면 원본")
a = ap.parse_args()


class Grabber:
    """카메라를 별도 스레드에서 읽어 최신 프레임만 유지."""

    def __init__(self):
        for _ in range(16):
            self.cap = cv2.VideoCapture(a.dev, cv2.CAP_V4L2)
            if self.cap.isOpened():
                break
            self.cap.release(); time.sleep(0.5)
        else:
            raise SystemExit(f"카메라를 열 수 없음: {a.dev}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.frame, self.seq, self.last_ok = None, 0, 0.0
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.05); continue
            with self.cond:
                self.frame, self.seq, self.last_ok = f, self.seq + 1, time.time()
                self.cond.notify_all()

    def next(self, last):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > last, timeout=2)
            return self.frame, self.seq


class Detector:
    """매 프레임: 추론 → 자세 판단 → 수집 기록. 미리보기 JPEG는 낮은 FPS로만 생성."""

    def __init__(self, grabber, session):
        self.g, self.sess = grabber, session
        self.model = YOLO(a.model, task="pose")
        self.jpg, self.seq, self.fps, self.infer_ms = None, 0, 0.0, 0.0
        self.smooth, self.last_enc = posture.Smoother(10), 0.0
        self.state = {"label": "NONE", "raw": "NONE", "why": "starting", "feat": {}, "framing": None, "persons": 0}
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        seq, t_prev = 0, time.time()
        while True:
            f, seq = self.g.next(seq)
            if f is None:
                continue
            r = self.model.predict(f, imgsz=a.imgsz, conf=a.conf, device=0, verbose=False)[0]
            now = time.time()
            inst = 1.0 / max(now - t_prev, 1e-6)
            self.fps = 0.9 * self.fps + 0.1 * inst if self.fps else inst
            self.infer_ms, t_prev = sum(r.speed.values()), now

            persons, main, raw, why, feat, fr = [], None, "NONE", "no person", {}, {}
            if r.keypoints is not None and len(r.keypoints):
                boxes, bconf = r.boxes.xyxy.tolist(), r.boxes.conf.tolist()
                kxy, kcf = r.keypoints.xy.tolist(), r.keypoints.conf.tolist()
                for i in range(len(boxes)):
                    persons.append({"box": [round(v, 1) for v in boxes[i]], "conf": round(bconf[i], 3),
                                    "kpts": [[round(x, 1), round(y, 1), round(c, 3)]
                                             for (x, y), c in zip(kxy[i], kcf[i])]})
                main = posture.pick_main(boxes, bconf)
                kp, box = persons[main]["kpts"], boxes[main]
                feat = posture.features(kp, box)
                raw, why = posture.classify(feat)
                fr = collect.framing(kp, box, f.shape[1], f.shape[0])
            label = self.smooth(raw)
            self.state = {"label": label, "raw": raw, "why": why, "persons": len(persons), "framing": fr or None,
                          "feat": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in feat.items()}}

            self.sess.record(f, persons, main, raw, fr)

            if now - self.last_enc < 1.0 / a.stream_fps:
                continue
            self.last_enc = now
            out = r.plot(boxes=False, conf=False)
            if main is not None:
                b = [int(v) for v in persons[main]["box"]]
                cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), (0, 220, 255), 3)
            if self.sess.active:
                cv2.circle(out, (out.shape[1] - 24, 24), 10, (0, 0, 255), -1)
            if a.stream_width and out.shape[1] > a.stream_width:
                out = cv2.resize(out, (a.stream_width, out.shape[0] * a.stream_width // out.shape[1]),
                                 interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            if ok:
                with self.cond:
                    self.jpg, self.seq = buf.tobytes(), self.seq + 1
                    self.cond.notify_all()

    def next(self, last):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > last, timeout=2)
            return self.jpg, self.seq


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode())

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            with open(os.path.join(HERE, "web", "detect.html"), "rb") as fp:  # 매 요청마다 읽음(수정 즉시 반영)
                self._send(200, "text/html; charset=utf-8", fp.read())
        elif p == "/state":
            self._json({"fps": round(det.fps, 1), "infer_ms": round(det.infer_ms), "cam_ok": time.time() - g.last_ok < 2,
                        "pred": det.state, "labels": posture.LABEL_KO, "session": sess.snapshot()})
        elif p == "/health":
            alive = time.time() - g.last_ok < 2 and det.jpg is not None
            self._send(200 if alive else 503, "text/plain",
                       f"{'ok' if alive else 'stale'} mode=detect fps={det.fps:.1f} persons={det.state['persons']} "
                       f"posture={det.state['label']} rec={'on' if sess.active else 'off'}\n".encode())
        elif p == "/snapshot.jpg":
            jpg, _ = det.next(0)
            self._send(200, "image/jpeg", jpg) if jpg else self._send(503, "text/plain", b"no frame\n")
        elif p == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            try:
                while True:
                    jpg, seq = det.next(seq)
                    if jpg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self._send(404, "text/plain", b"not found\n")

    def do_POST(self):
        p = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        except ValueError:
            body = {}
        if p == "/api/start":
            meta = {"model": a.model, "imgsz": a.imgsz, "conf": a.conf, "thresholds": posture.T}
            self._json(sess.start(str(body.get("subject", "")), str(body.get("note", ""))[:500],
                                  body.get("rounds", 1), meta))
        elif p in ("/api/pause", "/api/resume", "/api/redo", "/api/back", "/api/skip", "/api/stop"):
            getattr(sess, p.rsplit("/", 1)[1])()
            self._json({"ok": True})
        else:
            self._json({"ok": False, "msg": "not found"}, 404)


try:
    srv = ThreadingHTTPServer((a.host, a.port), H)
except OSError as e:
    raise SystemExit(f"포트 {a.host}:{a.port} 사용 불가 (이미 실행 중?): {e}")
srv.daemon_threads = True
sess = collect.Session(os.path.join(HERE, "recordings"))
g = Grabber()
det = Detector(g, sess)
print(f"detect+collect mode: {a.model} on http://{a.host}:{a.port}/", flush=True)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    sess.stop()
    g.cap.release()
