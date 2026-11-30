#!/usr/bin/env python3
"""USB 카메라 MJPEG 스트리밍 (노트북 브라우저에서 보기용).
camera_viewer.py(젯슨 모니터 imshow)와 별개. 기본적으로 127.0.0.1에만 바인딩하므로
학교 Wi-Fi에는 노출되지 않고, 노트북에서는 SSH 포트 포워딩으로 접속한다.
  젯슨:   .venv/bin/python camera_stream.py   (보통은 scripts/cam.sh start 사용)
  노트북: ssh -N -L 8080:127.0.0.1:8080 capstone-jetson  →  http://localhost:8080
엔드포인트: /  (뷰어 페이지), /stream (MJPEG), /snapshot.jpg, /health
"""
import argparse, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--dev", default="/dev/video0")
ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--height", type=int, default=720)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--quality", type=int, default=75, help="JPEG 품질")
ap.add_argument("--max-fps", type=float, default=15, help="스트림 전송 FPS 상한 (Wi-Fi 대역폭 절약)")
a = ap.parse_args()


class Grabber:
    """카메라를 별도 스레드에서 읽어 최신 프레임의 JPEG만 유지."""

    def __init__(self):
        for _ in range(5):  # camera_viewer.py와 같이 간헐적 open 실패 대비 재시도
            self.cap = cv2.VideoCapture(a.dev, cv2.CAP_V4L2)
            if self.cap.isOpened():
                break
            self.cap.release(); time.sleep(0.5)
        else:
            raise SystemExit(f"카메라를 열 수 없음: {a.dev}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.jpg, self.seq, self.fps, self.last_ok = None, 0, 0.0, 0.0
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        n, t0, last_enc = 0, time.time(), 0.0
        while True:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.05); continue
            now = time.time()
            self.last_ok = now
            n += 1
            if now - t0 >= 1.0:
                self.fps, n, t0 = n / (now - t0), 0, now
            if now - last_enc < 1.0 / a.max_fps:
                continue
            last_enc = now
            h, w = f.shape[:2]
            cv2.putText(f, f"{w}x{h} cam {self.fps:.1f}fps  {time.strftime('%H:%M:%S')}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            if ok:
                with self.cond:
                    self.jpg, self.seq = buf.tobytes(), self.seq + 1
                    self.cond.notify_all()

    def next(self, last):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > last, timeout=2)
            return self.jpg, self.seq


PAGE = b"""<!doctype html><meta charset=utf-8><title>room_monitor camera</title>
<style>body{margin:0;background:#111;color:#ddd;font:14px sans-serif;text-align:center}
img{max-width:100vw;max-height:92vh}</style>
<p>room_monitor camera stream (/stream) &middot; <a style=color:#8cf href=/snapshot.jpg>snapshot</a></p>
<img src=/stream>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # 요청마다 로그 남기지 않음

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            self._send(200, "text/html; charset=utf-8", PAGE)
        elif p == "/health":
            alive = time.time() - g.last_ok < 2
            self._send(200 if alive else 503, "text/plain",
                       f"{'ok' if alive else 'stale'} cam_fps={g.fps:.1f}\n".encode())
        elif p == "/snapshot.jpg":
            jpg, _ = g.next(0)
            if jpg is None:
                self._send(503, "text/plain", b"no frame\n")
            else:
                self._send(200, "image/jpeg", jpg)
        elif p == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            try:
                while True:
                    jpg, seq = g.next(seq)
                    if jpg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        else:
            self._send(404, "text/plain", b"not found\n")


# 포트를 먼저 잡아서 중복 실행이면 카메라를 열기 전에 종료
try:
    srv = ThreadingHTTPServer((a.host, a.port), H)
except OSError as e:
    raise SystemExit(f"포트 {a.host}:{a.port} 사용 불가 (이미 실행 중?): {e}")
srv.daemon_threads = True
g = Grabber()
print(f"streaming {a.dev} {a.width}x{a.height} on http://{a.host}:{a.port}/", flush=True)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    g.cap.release()
