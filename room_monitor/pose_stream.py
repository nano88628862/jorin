#!/usr/bin/env python3
"""검출모드 + 데이터 수집 서버.
YOLO Pose → 1차 자세 판단(posture.py) → 수집 세션 기록(collect.py) → 브라우저 화면(web/detect.html).
127.0.0.1에만 바인딩한다.
  젯슨:   scripts/cam.sh start detect   (또는 .venv/bin/python pose_stream.py)
  브라우저: http://localhost:8080  (노트북은 VS Code 포트 전달 또는 ssh -L 8080:127.0.0.1:8080)
          http://localhost:8080/review  (촬영 후 실제 동작 구간 수정)
모델: --model auto(기본) = models/yolo11s-pose.engine(TensorRT FP16) 시험 실행 → 실패하면 models/yolo11s-pose.pt
엔드포인트: / (화면), /review, /state (JSON), /stream (미리보기 MJPEG), /snapshot.jpg, /health,
           GET  /api/catalog, /api/progress?split=, /api/sessions, /api/session?dir=, /frame.jpg?dir=&v=
           POST /api/{start,pause,resume,redo,back,skip,stop,mark,flag,targets,annotate}
2026-12-02 추가: /live (기존 자세·개선 낙상 판단·비교·실시간 테스트 화면), GET /api/test/{catalog,history},
           POST /api/test/{start,mark,stop,cancel}. 개선 판단은 fall_detector.py, 테스트 기록은 live_test.py.
2026-12-02 v2: fall_detector v2(급하강 + 장시간 바닥 누움, 사건 단위) · v1 비교 계산 · 사건/관제 연동(events.py)
           GET  /api/fall/config, /api/events[?open=1&n=], /api/events/stream (SSE), /api/events/<id>/snapshot.jpg, /api/control/config
           POST /api/fall/params, /api/fall/reset, /api/floor_roi, /api/events/<id>/received, /api/events/<id>/action,
                /api/events/test, /api/control/config
           시나리오: GET /api/scenarios, /api/scenario/state, /replay/stream · POST /api/scenario/{start,pause,stop,restart,sequence}
           기존 자세 판단·데이터 수집 기록 형식은 바꾸지 않았다.
"""
import argparse, glob, json, os, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
import numpy as np
from ultralytics import YOLO
import posture, collect, scenarios
import fall_detector, fall_detector_v1, live_test, events   # 개선 판단 v2 + v1(비교) + 테스트 기록 + 사건/관제 연동
import scenario_player   # R1~R5 기존 촬영 데이터 재생 + 녹화본 다시 검출
import scenario_rec      # S1~S10 1분 단계 시나리오 녹화 (원본 영상·관절·판단 저장)
import vital_watch       # 낙상 사건 중 레이더 호흡 신호 추적 (2026-12-03)
import queue
import cam_ctrl   # 2026-12-04: 카메라 줌·팬·틸트 (v4l2-ctl)
import radar as radar_mod   # 2026-12-03: IWR6843ISK Vital Signs + People Tracking 수신

_HERE0 = os.path.dirname(os.path.abspath(__file__))
FALL_CFG = os.path.join(_HERE0, "cfg", "fall_params.json")
ROI_CFG = os.path.join(_HERE0, "cfg", "floor_roi.json")


def _load_json(path, default):
    try:
        with open(path) as fp:
            return json.load(fp)
    except (OSError, ValueError):
        return default


def _save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)


def _rnd(d):
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.path.join(HERE, "recordings")

ap = argparse.ArgumentParser()
ap.add_argument("--dev", default="/dev/video0")
ap.add_argument("--model", default="auto", help="auto | 모델 경로 (.engine / .pt)")
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--conf", type=float, default=0.5)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8080)
ap.add_argument("--quality", type=int, default=55, help="미리보기 JPEG 품질")
ap.add_argument("--stream-fps", type=float, default=8, help="미리보기 전송 FPS 상한 (판단·녹화는 매 프레임)")
ap.add_argument("--radar", default="on", choices=["on", "off"], help="레이더 수신 (기본 on)")
ap.add_argument("--radar-cfg", default=radar_mod.DEFAULT_CFG, help="레이더가 멈춰 있을 때 보낼 cfg")
ap.add_argument("--stream-width", type=int, default=480, help="미리보기 가로 크기, 0이면 원본")
ap.add_argument("--size", default=os.environ.get("CAM_SIZE", "640x480"),
                help="카메라 해상도 WxH (기본 640x480, 4:3). 864x480(16:9) 은 가로 화각이 1.33배 넓다 "
                     "(2026-12-04 실측: 4:3 모드는 센서 좌우 12.5%씩 잘림). 예전 방식은 --size 640x480 또는 CAM_SIZE=640x480")
a = ap.parse_args()
try:
    REQ_W, REQ_H = (int(v) for v in a.size.lower().split("x"))
except ValueError:
    raise SystemExit(f"--size 형식 오류: {a.size} (예: 864x480)")


def sensor_frac(w, h):
    """이 해상도가 C920 센서 가로 중 몇 %를 쓰는지. 16:9 계열=1.0, 4:3 계열=0.75 (2026-12-04 실측)."""
    return 1.0 if w / h > 1.5 else 0.75


def convert_roi(pts, src, dst):
    """바닥 영역 좌표를 다른 해상도로 변환 (화면 가운데 기준, 센서 사용 범위 반영). 실측 대비 오차 약 3px."""
    (sw, sh), (dw, dh) = src, dst
    fs, fd = sensor_frac(sw, sh), sensor_frac(dw, dh)
    out = []
    for x, y in pts:
        u = 0.5 + (x / sw - 0.5) * fs / fd          # 대상 화면 가로 비율
        out.append([round(min(dw - 1, max(0, u * dw)), 1), round(min(dh - 1, max(0, y / sh * dh)), 1)])
    return out


def load_model():
    """엔진 우선 → 시험 추론 실패 시 .pt 로 복구. (모델, 경로, 시도 기록) 반환."""
    if a.model == "auto":
        cands = ["models/yolo11s-pose.engine", "models/yolo11s-pose.pt"]
    else:
        cands = [a.model] + (["models/yolo11s-pose.pt"] if a.model != "models/yolo11s-pose.pt" else [])
    tried = []
    dummy = np.zeros((REQ_H, REQ_W, 3), np.uint8)
    for path in cands:
        p = os.path.join(HERE, path)
        if not os.path.exists(p):
            tried.append({"model": path, "ok": False, "err": "파일 없음"}); continue
        for attempt in range(2):   # 부팅 직후 CUDA 메모리 할당 실패가 있어 한 번 더 시도
            try:
                m = YOLO(p, task="pose")
                for _ in range(3):
                    r = m.predict(dummy, imgsz=a.imgsz, conf=a.conf, device=0, verbose=False)[0]
                assert r.keypoints is not None
                tried.append({"model": path, "ok": True})
                print(f"모델 사용: {path}", flush=True)
                return m, path, tried
            except Exception as e:
                tried.append({"model": path, "ok": False, "err": f"{type(e).__name__}: {e}"[:300]})
                print(f"모델 실패 ({path}, 시도 {attempt + 1}): {e}", flush=True)
                time.sleep(2)
    raise SystemExit(f"사용 가능한 모델이 없음: {tried}")


ROI_NOTE = ""


def load_roi(size):
    """cfg/floor_roi.json 을 읽고, 저장된 해상도가 지금과 다르면 변환해서 쓴다 (파일은 바꾸지 않음)."""
    global ROI_NOTE
    c = _load_json(ROI_CFG, {})
    pts = c.get("points") or None
    if not pts:
        return None
    try:
        src = tuple(int(v) for v in str(c.get("frame", "640x480")).split("x"))
    except ValueError:
        src = (640, 480)
    if src != tuple(size):
        pts = convert_roi(pts, src, size)
        ROI_NOTE = (f"바닥 영역은 {src[0]}x{src[1]} 화면에서 지정한 것을 {size[0]}x{size[1]} 로 자동 변환한 것입니다. "
                    "새로 보이는 좌우 가장자리는 영역에 포함되지 않으니 설정 탭에서 다시 지정하세요.")
        print("바닥 영역 변환:", ROI_NOTE, flush=True)
    return pts


def _backup_roi():
    if os.path.exists(ROI_CFG):
        import shutil
        shutil.copy2(ROI_CFG, ROI_CFG + time.strftime(".bak.%Y%m%d_%H%M%S"))


class Grabber:
    """카메라를 별도 스레드에서 읽어 최신 프레임만 유지. 끊기면 다시 연결한다.
    수집 중이면 모든 카메라 프레임을 세션 영상에 한 번씩 기록한다 (on_frame)."""

    def __init__(self, on_frame=None):
        self.on_frame = on_frame
        self.frame, self.seq, self.ts, self.last_ok, self.fps = None, 0, 0.0, 0.0, 0.0
        self.reconnects, self.cond = 0, threading.Condition()
        self._open(first=True)
        threading.Thread(target=self._loop, daemon=True).start()

    def _open(self, first=False):
        for _ in range(16 if first else 2):
            self.cap = cv2.VideoCapture(a.dev, cv2.CAP_V4L2)
            if self.cap.isOpened():
                break
            self.cap.release(); time.sleep(0.5)
        else:
            if first:
                raise SystemExit(f"카메라를 열 수 없음: {a.dev}")
            return False
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQ_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQ_H)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if self.size != (REQ_W, REQ_H):
            print(f"경고: 카메라가 {REQ_W}x{REQ_H} 대신 {self.size[0]}x{self.size[1]} 로 열림", flush=True)
        return True

    def _loop(self):
        last_try = 0.0
        while True:
            ok, f = self.cap.read() if self.cap is not None else (False, None)
            now = time.time()
            if not ok:
                if now - self.last_ok > 2 and now - last_try > 3:   # 2초 이상 끊기면 3초마다 재연결
                    last_try = now
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    if self._open():
                        self.reconnects += 1
                        print(f"카메라 재연결 ({self.reconnects})", flush=True)
                time.sleep(0.05)
                continue
            if self.last_ok and now - self.last_ok < 1:
                inst = 1.0 / max(now - self.last_ok, 1e-3)
                self.fps = 0.95 * self.fps + 0.05 * inst if self.fps else inst
            seq = self.seq + 1
            if self.on_frame:
                self.on_frame(f, seq, now)   # 영상 기록이 검출보다 먼저 (vframe 대응 보장)
            with self.cond:
                self.frame, self.seq, self.ts, self.last_ok = f, seq, now, now
                self.cond.notify_all()

    def next(self, last):
        """새 프레임이 있으면 (frame, seq, ts), 2초 안에 없으면 (None, last, None). 같은 프레임을 두 번 주지 않는다."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.seq > last, timeout=2):
                return None, last, None
            return self.frame, self.seq, self.ts


class Detector:
    """매 프레임: 추론 → 자세 판단 → 수집 기록. 미리보기 JPEG는 낮은 FPS로만 생성."""

    def __init__(self, grabber, session, model, model_path):
        self.g, self.sess, self.model, self.model_path = grabber, session, model, model_path
        self.jpg, self.seq, self.fps, self.infer_ms = None, 0, 0.0, 0.0
        self.smooth, self.last_enc = posture.Smoother(10), 0.0
        self.prev_hip = None
        roi = load_roi(grabber.size)
        import fall_rf
        self.rf_model, self.rf_active = fall_rf.load_active()   # cfg/fall_model.json (enabled 일 때만), 없으면 v2 만
        self.fall = fall_detector.FallDetector(roi=roi, rf=self.rf_model, combine=self.rf_active.get("combine") if self.rf_model else None,
                                               **{k: v for k, v in _load_json(FALL_CFG, {}).items()
                                                  if k in fall_detector.DEFAULTS})   # 개선 판단 v2 (+ 실시간 RF 선택)
        self.fall_v1 = fall_detector_v1.FallDetector()   # 비교용 v1 (같은 입력)
        self.fall_out = {"state": "INIT", "label": fall_detector.label_ko("INIT"), "reason": "시작 중", "cam_lost": False,
                         "level": "info"}
        self.fall_v1_out = {}
        self.state = {"label": "NONE", "raw": "NONE", "why": "starting", "feat": {}, "framing": None, "persons": 0}
        self.cond = threading.Condition()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        seq, t_prev = 0, time.time()
        while True:
            f, seq, cap_ts = self.g.next(seq)
            cam_ok = f is not None
            self.sess.camera(cam_ok)
            if not cam_ok:
                self.state = dict(self.state, why="camera lost")
                fo = self.fall.update(time.time(), None, None, None, cam_ok=False)
                self.fall_out = dict(_rnd(fo), cam_lost=True, reason="카메라 프레임 수신 끊김 (재연결 시도 중)")
                ev.on_detector(fo, cam_ok=False)
                lt.feed(time.time(), fo, cam_ok=False)
                continue
            r = self.model.predict(f, imgsz=a.imgsz, conf=a.conf, device=0, verbose=False)[0]
            now = time.time()
            inst = 1.0 / max(now - t_prev, 1e-6)
            self.fps = 0.9 * self.fps + 0.1 * inst if self.fps else inst
            self.infer_ms, t_prev = sum(r.speed.values()), now

            persons, main, raw, why, feat, fr = [], None, "NONE", "no person", {}, {}
            hip = hip_v = hip_vn = kp_valid = None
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
                kp_valid = "".join("1" if p[2] >= posture.KP_THR else "0" for p in kp)
                h = posture._mid(kp, posture.LHIP, posture.RHIP)
                if h is not None:
                    hip = [round(h[0], 1), round(h[1], 1)]
                    if self.prev_hip and 0 < cap_ts - self.prev_hip[2] < 0.5:
                        dt = cap_ts - self.prev_hip[2]
                        hip_v = [round((h[0] - self.prev_hip[0]) / dt, 1), round((h[1] - self.prev_hip[1]) / dt, 1)]
                        if feat.get("torso_len"):
                            hip_vn = round(hip_v[1] / feat["torso_len"], 3)
                    self.prev_hip = (h[0], h[1], cap_ts)
                else:
                    self.prev_hip = None
            else:
                self.prev_hip = None
            if rad:
                rad.on_cam(cap_ts, hip[0] if hip else None)   # 카메라↔레이더 시간차 측정용
            label = self.smooth(raw)
            self.state = {"label": label, "raw": raw, "why": why, "persons": len(persons), "framing": fr or None,
                          "hip_vn": hip_vn,
                          "feat": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in feat.items()}}

            # ---- 개선 판단 (fall_detector): 기존 판단 결과(raw)를 자세 입력으로 그대로 사용
            mk = persons[main]["kpts"] if main is not None else None
            mb = persons[main]["box"] if main is not None else None
            fo = self.fall.update(cap_ts, mk, mb, raw if main is not None else None)
            self.fall_out = dict(_rnd(fo), cam_lost=False)
            f1o = self.fall_v1.update(cap_ts, mk, mb, raw if main is not None else None)
            self.fall_v1_out = dict(_rnd(f1o), label=fall_detector_v1.label_ko(f1o["state"]))
            try:
                ev.on_detector(fo, snapshot_fn=lambda: self.jpg, cam_ok=True)
            except Exception as e:   # 관제 연동 오류가 검출을 멈추지 않게
                self.fall_out["event_error"] = str(e)[:200]
            try:   # 낙상 사건 중 레이더 바이탈 추적 → 호흡 약함 의심이면 같은 관제 사건을 3단계로
                vs = vwatch.update(cap_ts, fo, rad)
                self.fall_out["vital"] = vs
                self.fall.vital_status = vs.get("status")   # v2.4: 장시간 누움 + 호흡 정상이면 다음 프레임부터 경고 해제
                fo = dict(fo, vital=vs)
                ev.on_vital(vs, fo)
            except Exception as e:
                self.fall_out["vital_error"] = str(e)[:200]
            lt.feed(cap_ts, fo)
            srec.on_detect(seq, cap_ts, persons, main, raw, label, fo, f1o, self.infer_ms)

            self.sess.record(persons, main, raw, fr, dict(
                cam_seq=seq, cap_ts=cap_ts, pred_smooth=label, feat=self.state["feat"], hip=hip, hip_v=hip_v,
                hip_vn=hip_vn, kp_valid=kp_valid, cam_ok=True, infer_ms=round(self.infer_ms, 1)))

            if now - self.last_enc < 1.0 / a.stream_fps:
                continue
            self.last_enc = now
            out = r.plot(boxes=False, conf=False)
            if main is not None:
                b = [int(v) for v in persons[main]["box"]]
                cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), (0, 220, 255), 3)
            if self.sess.active:
                cv2.circle(out, (out.shape[1] - 24, 24), 10, (0, 0, 255), -1)
            if self.fall.roi:
                pts = np.array(self.fall.roi, np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [pts], True, (255, 200, 0), 2)
            fs = self.fall_out.get("state", "")
            col = {"alarm": (40, 40, 255), "warn": (0, 140, 255), "watch": (0, 220, 255), "ok": (90, 220, 90),
                   "sensor": (160, 160, 160)}.get(self.fall_out.get("level"), (200, 200, 200))
            cv2.rectangle(out, (0, out.shape[0] - 34), (out.shape[1], out.shape[0]), (0, 0, 0), -1)
            lie = self.fall_out.get("lie_s") or 0
            cv2.putText(out, f"v2: {fs}" + (f" lie {lie:.0f}s" if lie >= 1 else "") + f"  posture: {raw}", (8, out.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, col, 2)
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


# ================= 검토(review)용: 저장된 세션 읽기 =================
_cache, _cache_lock = {}, threading.Lock()
SKEL = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (0, 1), (0, 2), (1, 3), (2, 4)]


def rec_dir(name):
    """recordings 바로 아래 폴더 이름만 허용 (경로 조작 방지)."""
    name = os.path.basename(str(name or ""))
    d = os.path.join(REC, name)
    return d if name and os.path.isdir(d) else None


def load_session(d):
    """keypoints.jsonl 을 읽어 시도(take)별 영상 구간과 vframe→행 색인을 만든다 (mtime 기준 캐시)."""
    kp = os.path.join(d, "keypoints.jsonl")
    mt = os.path.getmtime(kp) if os.path.exists(kp) else 0
    with _cache_lock:
        c = _cache.get(d)
        if c and c["mt"] == mt:
            return c
    rows, takes = {}, {}
    if os.path.exists(kp):
        with open(kp) as fp:
            for line in fp:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                v = r.get("vframe") or (r.get("frame") if "vframe" not in r else None)  # schema1: frame = 영상 번호
                if v is None:
                    continue
                rows[v] = r
                key = f"{r.get('si', r.get('step'))}:{r.get('attempt')}"
                t = takes.setdefault(key, {"key": key, "si": r.get("si"), "step": r.get("step"), "cat": r.get("cat", "basic"),
                                           "round": r.get("round"), "attempt": r.get("attempt"), "vstart": v, "vend": v,
                                           "segs": {}})
                t["vend"] = v
                t["segs"].setdefault(r.get("seg") or r.get("phase"), v)
    meta = summ = ann = {}
    for name in ("meta.json", "summary.json", "annotations.json"):
        try:
            with open(os.path.join(d, name)) as fp:
                obj = json.load(fp)
        except (OSError, ValueError):
            obj = {}
        if name == "meta.json":
            meta = obj
        elif name == "summary.json":
            summ = obj
        else:
            ann = obj
    # summary 의 시도 정보(상태, 품질, 표시한 동작 구간) 합치기
    for srow in summ.get("steps", []):
        for t in srow.get("takes", []):
            key = f"{srow.get('si')}:{t.get('attempt')}"
            if key in takes:
                takes[key].update(status=t.get("status"), quality=t.get("quality"), warnings=t.get("warnings"),
                                  marks=t.get("marks"), name=srow.get("name"), occlusion_test=t.get("occlusion_test"))
    for t in takes.values():
        t.setdefault("name", t["step"])
        t["ann"] = (ann.get("takes") or {}).get(t["key"])
    c = {"mt": mt, "rows": rows, "takes": sorted(takes.values(), key=lambda t: t["vstart"]), "meta": meta,
         "summary": {k: v for k, v in summ.items() if k != "steps"}, "cap": None, "lock": threading.Lock()}
    with _cache_lock:
        old = _cache.get(d)
        if old and old.get("cap") is not None:
            old["cap"].release()
        _cache[d] = c
    return c


def frame_jpg(d, v):
    c = load_session(d)
    with c["lock"]:
        if c["cap"] is None:
            c["cap"] = cv2.VideoCapture(os.path.join(d, "raw.mp4"))
        cap = c["cap"]
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, v - 1))
        ok, img = cap.read()
    if not ok:
        return None
    r = c["rows"].get(v)
    if r and r.get("main") is not None and r.get("persons"):
        k = r["persons"][r["main"]]["kpts"]
        for i, j in SKEL:
            if k[i][2] >= 0.5 and k[j][2] >= 0.5:
                cv2.line(img, (int(k[i][0]), int(k[i][1])), (int(k[j][0]), int(k[j][1])), (0, 220, 255), 2)
        for x, y, cf in k:
            if cf >= 0.5:
                cv2.circle(img, (int(x), int(y)), 3, (0, 255, 0), -1)
    txt = f"v{v}"
    if r:
        txt += f"  {r.get('step')} [{r.get('phase')}] label={r.get('label')} pred={r.get('pred')}" + (" ACT" if r.get("act") else "")
    else:
        txt += "  (no keypoints row)"
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else None


def list_sessions():
    out = []
    for d in sorted(glob.glob(os.path.join(REC, "*/")), reverse=True):
        name = os.path.basename(d.rstrip("/"))
        info = {"dir": name, "has_video": os.path.exists(os.path.join(d, "raw.mp4"))}
        for fn in ("meta.json", "summary.json"):
            try:
                with open(os.path.join(d, fn)) as fp:
                    o = json.load(fp)
                if fn == "meta.json":
                    info.update(subject=o.get("subject"), split=o.get("split", "dev"), plan=o.get("plan", "basic"),
                                view=o.get("view"), started=o.get("started"), schema=o.get("schema", 1))
                else:
                    info.update(why=o.get("why"), seconds=o.get("seconds"), video=o.get("video"))
            except (OSError, ValueError):
                pass
        info["active"] = sess.active and os.path.abspath(getattr(sess, "dir", "")) == os.path.abspath(d.rstrip("/"))
        out.append(info)
    return out


def save_annotation(body):
    d = rec_dir(body.get("dir"))
    if not d:
        return {"ok": False, "msg": "세션 폴더 없음"}
    if sess.active and os.path.abspath(sess.dir) == os.path.abspath(d):
        return {"ok": False, "msg": "촬영 중인 세션은 끝난 뒤 수정하세요"}
    key = str(body.get("key", ""))[:40]
    act = []
    for p in body.get("act", [])[:20]:
        try:
            s, e = int(p[0]), int(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if s > 0 and e >= s:
            act.append([s, e])
    path = os.path.join(d, "annotations.json")
    try:
        with open(path) as fp:
            ann = json.load(fp)
    except (OSError, ValueError):
        ann = {"takes": {}, "history": []}
    rec = {"act": act, "occlusion_test": bool(body.get("occlusion_test")), "bad": bool(body.get("bad")),
           "note": str(body.get("note", ""))[:300], "updated": time.strftime("%F %T")}
    ann.setdefault("takes", {})[key] = rec
    ann.setdefault("history", []).append(dict(rec, key=key))
    with open(path + ".tmp", "w") as fp:
        json.dump(ann, fp, ensure_ascii=False, indent=1)
    os.replace(path + ".tmp", path)
    with _cache_lock:
        _cache.pop(d, None)
    return {"ok": True, "saved": rec}


_prog = {"t": 0, "key": None, "val": None}


def get_progress(split):
    key = (split, collect.load_targets()["per_scenario"])
    if _prog["key"] == key and time.time() - _prog["t"] < 3:
        return _prog["val"]
    snap = sess.snapshot()
    live = {"dir": snap.get("dir"), "split": snap.get("split"), "subject": snap.get("subject"),
            "steps": snap.get("steps")} if snap.get("active") else None
    val = collect.progress(REC, split, key[1], live)
    _prog.update(t=time.time(), key=key, val=val)
    return val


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

    def _page(self, name):
        with open(os.path.join(HERE, "web", name), "rb") as fp:  # 매 요청마다 읽음(수정 즉시 반영)
            self._send(200, "text/html; charset=utf-8", fp.read())

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        p, q = u.path, {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        if p == "/":
            self._page("detect.html")
        elif p == "/review":
            self._page("review.html")
        elif p == "/live":
            self._page("live.html")
        elif p == "/api/test/catalog":
            self._json({"tests": live_test.TESTS, "params": det.fall.p, "states": fall_detector.STATES,
                        "version": fall_detector.VERSION})
        elif p == "/api/rec/catalog":
            cnt = scenario_rec.run_counts()
            self._json({"scenarios": [dict(id=k, name=v["name"], place=v["place"], duration_s=v["steps"][-1][1],
                                           group=v.get("group", ""), target=v.get("target"),
                                           done=cnt.get(k, {}).get("done", 0), passed=cnt.get(k, {}).get("passed", 0),
                                           steps=[dict(t0=a, t1=b, cue=c) for a, b, c in v["steps"]],
                                           expect=[dict(kind=k2, t0=a, t1=b, desc=d) for k2, a, b, d in v["expect"]])
                                      for k, v in scenario_rec.RS.SCENARIOS.items()]})
        elif p == "/api/rec/state":
            self._json(srec.snapshot())
        elif p == "/api/rec/runs":
            self._json({"runs": scenario_rec.list_runs(int(q.get("n", "40")))})
        elif p == "/api/scenarios":
            self._json({"scenarios": scen.catalog()})
        elif p == "/api/scenario/state":
            self._json(scen.snapshot())
        elif p == "/replay/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = 0
            try:
                while True:
                    jpg, seq = scen.replay_frame(seq)
                    if jpg is None:
                        time.sleep(0.3)
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass
        elif p == "/api/fall/config":
            self._json({"version": fall_detector.VERSION, "params": det.fall.p, "defaults": fall_detector.DEFAULTS,
                        "roi": det.fall.roi, "states": fall_detector.STATES, "levels": fall_detector.LEVEL,
                        "frame": list(g.size), "roi_note": ROI_NOTE})
        elif p == "/api/control/config":
            self._json(ev.cfg)
        elif p == "/api/events":
            self._json({"events": ev.list(int(q.get("n", "100")), q.get("open") == "1"), "summary": ev.summary()})
        elif p == "/api/events/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            sq = ev.subscribe()
            try:
                self.wfile.write(("data: " + json.dumps({"change": "hello", "summary": ev.summary()}, ensure_ascii=False)
                                  + "\n\n").encode())
                self.wfile.flush()
                while True:
                    try:
                        msg = sq.get(timeout=15)
                        self.wfile.write(("data: " + msg + "\n\n").encode())
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                ev.unsubscribe(sq)
        elif p.startswith("/api/events/") and p.endswith("/snapshot.jpg"):
            eid = os.path.basename(p[len("/api/events/"):-len("/snapshot.jpg")])
            path = os.path.join(events.SNAP, eid + ".jpg")
            if os.path.exists(path):
                with open(path, "rb") as fp:
                    self._send(200, "image/jpeg", fp.read())
            else:
                self._send(404, "text/plain", b"no snapshot\n")
        elif p == "/radar":
            self._page("radar.html")
        elif p == "/api/radar/state":
            self._json(dict(rad.state(), vital_watch=det.fall_out.get("vital")) if rad else {"status": "꺼짐(--radar off)"})
        elif p == "/api/radar/ping":
            self._json({"t": time.time()})
        elif p == "/api/radar/stream":   # 레이더 프레임마다(약 11Hz) 1건
            if not rad:
                return self._json({"ok": False, "msg": "radar off"}, 404)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = rad.seq
            try:
                while True:
                    last = rad.wait(last, timeout=2.0)   # 2초간 새 프레임이 없어도 상태를 보냄(끊김 표시용)
                    self.wfile.write(("data: " + json.dumps(rad.frame_msg(), ensure_ascii=False) + "\n\n").encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        elif p == "/api/camera/ctrl":
            self._json(dict(cam_ctrl.get(a.dev), locked=_rec_busy()))
        elif p == "/api/test/history":
            self._json({"rows": live_test.history(int(q.get("n", "30")))})
        elif p == "/state":
            self._json({"fps": round(det.fps, 1), "infer_ms": round(det.infer_ms), "cam_ok": time.time() - g.last_ok < 2,
                        "cam_fps": round(g.fps, 1), "cam_reconnects": g.reconnects, "frame": list(g.size),
                        "model": {"path": model_path, "engine": model_path.endswith(".engine"), "tried": model_tried},
                        "radar": radar_summary(), "pred": det.state, "labels": dict(posture.LABEL_KO, **scenarios.POSTURES),
                        "session": sess.snapshot(), "fall": det.fall_out, "fall_params": det.fall.p,
                        "fall_v1": det.fall_v1_out, "fall_version": fall_detector.VERSION + (
                            " + " + det.rf_active.get("version", "RF") if det.rf_model else " (RF 미사용)"),
                        "rf": {"enabled": bool(det.rf_model), "model": det.rf_active.get("model"), "combine": det.rf_active.get("combine"),
                               "reason": det.rf_active.get("reason")}, "roi": det.fall.roi,
                        "events": ev.summary(), "live_test": lt.snapshot()})
        elif p == "/health":
            alive = time.time() - g.last_ok < 2 and det.jpg is not None
            self._send(200 if alive else 503, "text/plain",
                       f"{'ok' if alive else 'stale'} mode=detect fps={det.fps:.1f} persons={det.state['persons']} "
                       f"posture={det.state['label']} rec={'on' if sess.active else 'off'} "
                       f"model={os.path.basename(model_path)} fall={det.fall_out.get('state')} "
                       f"vital={(det.fall_out.get('vital') or {}).get('status', '-')} "
                       f"{rad.health() if rad else 'radar=disabled'}\n".encode())
        elif p == "/api/catalog":
            self._json({"catalog": scenarios.catalog(), "categories": scenarios.CATEGORIES, "views": collect.VIEWS,
                        "splits": collect.SPLITS, "postures": scenarios.POSTURES, "targets": collect.load_targets()})
        elif p == "/api/progress":
            self._json(get_progress(q.get("split", "dev")))
        elif p == "/api/sessions":
            self._json({"sessions": list_sessions()})
        elif p == "/api/session":
            d = rec_dir(q.get("dir"))
            if not d:
                return self._json({"ok": False, "msg": "세션 폴더 없음"}, 404)
            c = load_session(d)
            self._json({"ok": True, "dir": os.path.basename(d), "meta": {k: v for k, v in c["meta"].items() if k != "protocol"},
                        "summary": c["summary"], "takes": c["takes"], "nframes": max(c["rows"]) if c["rows"] else 0})
        elif p == "/frame.jpg":
            d = rec_dir(q.get("dir"))
            try:
                v = int(q.get("v", "1"))
            except ValueError:
                v = 1
            jpg = frame_jpg(d, v) if d else None
            self._send(200, "image/jpeg", jpg) if jpg else self._send(404, "text/plain", b"no frame\n")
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
            meta = {"model": model_path, "model_tried": model_tried, "imgsz": a.imgsz, "conf": a.conf,
                    "thresholds": posture.T, "camera": {"dev": a.dev, "size": "%dx%d" % g.size, "sensor_width_frac": sensor_frac(*g.size), "fps_measured": round(g.fps, 2),
                               "ctrl": cam_ctrl.values(a.dev)},
                    "radar": radar_summary()}
            self._json(sess.start(str(body.get("subject", "")), str(body.get("note", ""))[:500], body.get("rounds", 1),
                                  meta, plan=str(body.get("plan", "basic")), ids=body.get("ids") or None,
                                  view=str(body.get("view", "정면")), split=str(body.get("split", "dev")),
                                  cam_fps=round(g.fps, 2) if g.fps > 5 else 30.0,
                                  auto_pause_low=body.get("auto_pause_low", True)))
        elif p in ("/api/pause", "/api/redo", "/api/back", "/api/skip", "/api/stop"):
            getattr(sess, p.rsplit("/", 1)[1])()
            self._json({"ok": True})
        elif p == "/api/resume":
            self._json(sess.resume() or {"ok": True})
        elif p == "/api/mark":
            self._json(sess.mark())
        elif p == "/api/flag":
            self._json(sess.flag(str(body.get("kind", ""))))
        elif p == "/api/targets":
            try:
                self._json({"ok": True, "targets": collect.save_targets(body.get("per_scenario", 5))})
            except (TypeError, ValueError):
                self._json({"ok": False, "msg": "숫자를 입력하세요"}, 400)
        elif p == "/api/annotate":
            self._json(save_annotation(body))
        elif p == "/api/test/start":
            inc = det.fall.incident
            before = [inc["seq"]] if inc else []
            self._json(lt.start(str(body.get("test", "")), body.get("tester", ""), body.get("note", ""), seqs_before=before))
        elif p == "/api/camera/ctrl":
            if _rec_busy():
                return self._json({"ok": False, "msg": "촬영·녹화 중에는 줌을 바꿀 수 없습니다 (영상 좌표 기준이 바뀜)"})
            self._json(cam_ctrl.set_(a.dev, **{k: body.get(k) for k in ("zoom", "pan", "tilt")}))
        elif p == "/api/rec/start":
            if sess.active:
                return self._json({"ok": False, "msg": "데이터 수집 촬영 중에는 시나리오 녹화를 시작할 수 없습니다"})
            self._json(srec.start(str(body.get("id", "")), body.get("subject", ""), body.get("note", ""),
                                  window=bool(body.get("window", True))))
        elif p == "/api/rec/stop":
            self._json(srec.stop())
        elif p == "/api/rec/pause":
            self._json(srec.pause(bool(body.get("on", True))))
        elif p == "/api/rec/restart":
            self._json(srec.restart())
        elif p == "/api/rec/sequence":
            if sess.active:
                return self._json({"ok": False, "msg": "데이터 수집 촬영 중에는 시나리오 녹화를 시작할 수 없습니다"})
            self._json(srec.sequence([str(x) for x in body.get("ids", [])][:60], body.get("subject", ""), body.get("note", ""),
                                     float(body.get("gap", 10)), window=bool(body.get("window", True))))
        elif p == "/api/scenario/start":
            if sess.active and str(body.get("id", "")) in ("S1", "S2", "S3", "S4", "S5"):
                return self._json({"ok": False, "msg": "데이터 수집 촬영 중에는 사람 수행 시나리오를 시작할 수 없습니다"})
            self._json(scen.start(str(body.get("id", ""))))
        elif p == "/api/scenario/pause":
            self._json(scen.pause(bool(body.get("on", True))))
        elif p == "/api/scenario/stop":
            self._json(scen.stop())
        elif p == "/api/scenario/restart":
            self._json(scen.restart())
        elif p == "/api/scenario/sequence":
            ids = [str(x) for x in body.get("ids", [])][:10]
            if sess.active and any(i in ("S1", "S2", "S3", "S4", "S5") for i in ids):
                return self._json({"ok": False, "msg": "데이터 수집 촬영 중에는 사람 수행 시나리오를 포함할 수 없습니다"})
            self._json(scen.sequence(ids))
        elif p == "/api/fall/params":
            det.fall.set_params(**{k: v for k, v in body.items() if k in fall_detector.DEFAULTS})
            _save_json(FALL_CFG, {k: det.fall.p[k] for k in fall_detector.DEFAULTS if det.fall.p[k] != fall_detector.DEFAULTS[k]})
            self._json({"ok": True, "params": det.fall.p})
        elif p == "/api/fall/reset":
            det.fall.reset()
            self._json({"ok": True, "msg": "판단 상태 초기화 (기준 자세·타이머). 사건 기록은 유지"})
        elif p == "/api/floor_roi":
            pts = body.get("points") or []
            try:
                W, H = g.size
                pts = [[max(0, min(W - 1, float(x))), max(0, min(H - 1, float(y)))] for x, y in pts][:20]
            except (TypeError, ValueError):
                return self._json({"ok": False, "msg": "좌표 형식 오류"}, 400)
            if pts and len(pts) < 3:
                return self._json({"ok": False, "msg": "점이 3개 이상 필요"}, 400)
            det.fall.roi = pts or None
            globals()["ROI_NOTE"] = ""   # 지금 해상도로 새로 지정했으므로 변환 안내 해제
            _backup_roi()
            _save_json(ROI_CFG, {"points": pts, "updated": time.strftime("%F %T"), "frame": "%dx%d" % g.size})
            self._json({"ok": True, "roi": det.fall.roi})
        elif p == "/api/events/test":
            self._json({"ok": True, "event": ev.create_test(body.get("note", ""), snapshot_fn=lambda: det.jpg)})
        elif p == "/api/control/config":
            self._json({"ok": True, "cfg": ev.set_cfg(body)})
        elif p.startswith("/api/events/") and p.endswith("/received"):
            self._json(ev.received(p.split("/")[3], body.get("by", "control-center")))
        elif p.startswith("/api/events/") and p.endswith("/action"):
            self._json(ev.action(p.split("/")[3], str(body.get("action", "")), body.get("by", "관리자"), body.get("note", "")))
        elif p in ("/api/radar/rec/start", "/api/radar/rec/stop", "/api/radar/rec/mark") and not rad:
            self._json({"ok": False, "msg": "radar off"}, 404)
        elif p == "/api/radar/rec/start" and rad.rec and rad.rec.get("dir"):
            self._json({"ok": False, "msg": "시나리오 녹화·데이터 수집 중 — 레이더는 이미 그 폴더에 저장 중"})
        elif p == "/api/radar/rec/start":
            self._json(rad.rec_start(str(body.get("scenario", "V"))[:20], str(body.get("subject", ""))[:30],
                                     str(body.get("note", ""))[:300]))
        elif p == "/api/radar/rec/stop":
            self._json({"ok": True, "summary": rad.rec_stop()})
        elif p == "/api/radar/rec/mark":
            self._json(rad.rec_mark(str(body.get("kind", "mark")), body.get("t"), body.get("value"), body.get("label", "")))
        elif p == "/api/radar/sync":
            self._json(rad.sync_start(body.get("sec", 20)) if rad else {"ok": False, "msg": "radar off"})
        elif p == "/api/test/mark":
            self._json(lt.mark_contact())
        elif p == "/api/test/stop":
            self._json(lt.stop(body.get("user_result", ""), body.get("user_note", "")))
        elif p == "/api/test/cancel":
            self._json(lt.cancel())
        else:
            self._json({"ok": False, "msg": "not found"}, 404)


# 레이더 (2026-12-03): 실시간 수신·화면(/radar) 표시. 수집 세션 저장은 아직 안 함(recorded=False).
rad = radar_mod.Radar(cfg=a.radar_cfg) if a.radar == "on" else None
vwatch = vital_watch.VitalWatch(vital_watch.load_params())


def radar_summary():
    return rad.summary() if rad else {"status": "꺼짐(--radar off)", "recorded": False}


try:
    srv = ThreadingHTTPServer((a.host, a.port), H)
except OSError as e:
    raise SystemExit(f"포트 {a.host}:{a.port} 사용 불가 (이미 실행 중?): {e}")
srv.daemon_threads = True
model, model_path, model_tried = load_model()
sess = collect.Session(REC)
ev = events.EventManager(algo_version=fall_detector.VERSION, params_fn=lambda: dict(det.fall.p))
lt = live_test.LiveTest(events=ev, version_fn=lambda: (dict(det.fall.p), fall_detector.VERSION))
scen = scenario_player.Manager(ev)
srec = scenario_rec.Recorder(ev, fall_detector.VERSION, params_fn=lambda: dict(det.fall.p), cam_fps_fn=lambda: g.fps,
                             roi_fn=lambda: det.fall.roi)


srec.cam_ctrl_fn = lambda: cam_ctrl.values(a.dev)   # 시나리오 녹화 meta.json 에 줌 값 기록


def _rec_busy():
    """데이터 수집 촬영 또는 시나리오 녹화 중이면 True (이때는 줌 변경 금지)."""
    return bool(sess.active or srec.cur)


def _on_cam_frame(f, seq, ts):   # 카메라 프레임: 데이터 수집 세션 + 시나리오 녹화
    sess.on_cam_frame(f, seq, ts)
    srec.on_frame(f, seq, ts)
g = Grabber(on_frame=_on_cam_frame)
det = Detector(g, sess, model, model_path)
if rad:   # 레이더 테스트 기록에 카메라 판단 상태를 같이 남김
    rad.extra_fn = lambda: {"persons": det.state.get("persons"), "posture": det.state.get("label"),
                            "fall": det.fall_out.get("state"), "lie_s": det.fall_out.get("lie_s"),
                            "cam_ok": time.time() - g.last_ok < 2}


def _radar_follow():
    """시나리오 녹화(live_runs/) 또는 데이터 수집(recordings/collect_*) 이 켜지면 레이더도 같은 폴더 radar.jsonl 에 저장."""
    while True:
        time.sleep(0.3)
        try:
            c = srec.cur
            if c:
                want = (c["dir"], c["id"], c.get("subject", ""), c.get("t_start"))
            elif sess.active and getattr(sess, "dir", None):
                want = (sess.dir, "collect", getattr(sess, "subject", ""), None)
            else:
                want = None
            have = rad.rec["dir"] if rad.rec else None
            if (want[0] if want else None) != have:
                if rad.rec and rad.rec.get("dir"):
                    rad.rec_stop()
                if want:
                    rad.rec_start(want[1], want[2], dir=want[0], t0=want[3])
        except Exception as e:
            print("radar follow 오류:", e, flush=True)


if rad:
    threading.Thread(target=_radar_follow, daemon=True, name="radar-follow").start()
print(f"detect+collect mode: {model_path} on http://{a.host}:{a.port}/", flush=True)
try:
    srv.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    sess.stop()
    g.cap.release()
