#!/usr/bin/env python3
"""IWR6843ISK + TI Vital Signs with People Tracking 펌웨어 수신 모듈 (2026-12-03).

포트: CP2105 ttyUSB0 = CLI(115200), ttyUSB1 = 데이터(921600). cfg 기본값: cfg/vital_signs_ISK_2m.cfg (TI Radar Toolbox 4.30 원본).
동작:
  1) 데이터 포트를 1.5초 듣는다. 프레임이 이미 오면 그대로 받는다 (실행 중 sensorStop 은 보드를 멈추게 하므로 cfg 를 다시 보내지 않음).
  2) 안 오면 CLI 응답을 확인하고 cfg 를 보낸다. 명령 하나라도 실패하면 sensorStart 를 보내지 않는다.
  3) 3초 이상 프레임이 없으면 '끊김' → 1)부터 다시. CLI 도 무응답이면 '보드 무응답(전원 재투입 필요)'.
TLV (프레임 헤더 40B = magic8 + version,totalLen,platform,frameNum,cpuCycles,numPts,numTLV,subFrame):
  1010 트랙: tid(u32) + pos3 vel3 acc3 + ec16 + g + conf = 112B/명 (좌표는 sensorPosition 적용된 실내 좌표)
  1011 점→트랙 번호(u8, 이전 프레임 점 기준) · 1021 재실(u32)
  1020 압축 점구름: 단위 5f(elev, azim, doppler, range, snr) + 점마다 int8 elev, int8 azim, int16 doppler, u16 range, u16 snr
  1040 바이탈(136B, '<2H33f'): id, rangeBin, breathDeviation, heartRate, breathRate, heartWaveform[15], breathWaveform[15]
       (TI 시각화 도구 파서와 같은 배치로 추정 — 크기 136B 일치, 실측 값 HR 57/BR 18 로 확인. TI 공식 문서는 NDA)
지연 측정:
  - 도착 지터: t_recv - frameNum*T 의 최소값 대비 추가 지연 (T 는 최근 프레임으로 추정한 실제 주기)
  - UART 전송 시간: 패킷 바이트 * 10 / 921600
  - 카메라↔레이더 시간차: sync_start(초) 동안 카메라 골반 x(픽셀)와 레이더 트랙 x(m)를 모아 속도 상호상관으로 시간차 추정
"""
import collections, glob, json, math, os, struct, threading, time

try:
    import serial
except ImportError:   # pyserial 없으면 레이더만 비활성 (서버는 계속 동작)
    serial = None

MAGIC = bytes([2, 1, 4, 3, 6, 5, 8, 7])
HDR = struct.Struct("<8sIIIIIIII")
VS = struct.Struct("<2H33f")
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG = os.path.join(HERE, "cfg", "vital_signs_ISK_2m_h1.cfg")   # TI 원본 2m cfg + 설치 높이 1m
TEST_DIR = os.path.join(HERE, "recordings", "radar_tests")   # 생체 데이터 → recordings/ 아래 (GitHub 업로드 제외)


def parse_cfg(path):
    """cfg 에서 화면 표시·시간 계산에 필요한 값만 읽는다."""
    info = {"file": os.path.basename(path), "frame_ms": None, "sensor": [2.0, 0.0, 15.0], "box": None,
            "vs_refresh": None, "vs_window": None}
    try:
        for line in open(path):
            w = line.split()
            if not w or w[0].startswith("%"):
                continue
            try:
                if w[0] == "frameCfg":
                    info["frame_ms"] = float(w[5])
                elif w[0] == "sensorPosition":
                    info["sensor"] = [float(v) for v in w[1:4]]
                elif w[0] == "boundaryBox":
                    info["box"] = [float(v) for v in w[1:7]]
                elif w[0] == "vitalsign":
                    info["vs_refresh"], info["vs_window"] = int(w[1]), int(w[2])
            except (IndexError, ValueError):
                pass
    except OSError:
        pass
    return info


def _r(v, n=3):
    return None if v is None else round(v, n)


class Radar:
    def __init__(self, cli=None, data=None, cfg=DEFAULT_CFG, wave_sec=40, trend_n=240):
        self.cli_p, self.data_p, self.cfg_path = cli, data, cfg
        self.cfg = parse_cfg(cfg)
        self.status, self.detail, self.connected = "시작 중", "", False
        self.cfg_sent = None            # 이 서버가 cfg 를 보낸 시각 (None: 이미 동작 중이던 보드를 그대로 사용)
        self.lock, self.cond = threading.Lock(), threading.Condition()
        self.seq = 0                    # 새 프레임마다 +1 (SSE 대기용)
        self.frame = None               # 최근 프레임 요약
        self.vitals, self.vs_seq = None, 0
        T = (self.cfg["frame_ms"] or 90) / 1000
        nwave = int(wave_sec / T)
        self.wave = collections.deque(maxlen=nwave)       # (t, breath, heart)
        self.trend = collections.deque(maxlen=trend_n)    # (t, br, hr, dev)
        self.arr = collections.deque(maxlen=300)          # (t_recv, frameNum, nbytes) 지연·주기 계산
        self.dropped, self.frames, self.reopens = 0, 0, 0
        self.last_fn = None
        self.cam = collections.deque(maxlen=60 * 40)      # (t, hip_x px) 카메라
        self.rtrk = collections.deque(maxlen=60 * 15)     # (t, x m) 레이더 트랙
        self.sync = None
        self.rec, self.rec_last, self.extra_fn, self._last_extra = None, None, None, 0.0   # 테스트 기록, 카메라 판단 상태 제공 함수
        self._stop = False
        threading.Thread(target=self._run, daemon=True, name="radar").start()

    # ------------------------------------------------------------ 포트·설정
    def _ports(self):
        if self.cli_p and self.data_p:
            return self.cli_p, self.data_p
        for pat in ("/dev/serial/by-id/*CP2105*", "/dev/ttyUSB*", "/dev/ttyACM*"):
            ps = sorted(glob.glob(pat))
            if len(ps) >= 2:
                return ps[0], ps[1]
        return None, None

    def _set(self, status, detail="", connected=None):
        self.status, self.detail = status, detail
        if connected is not None:
            self.connected = connected

    def _cli_cmd(self, cli, line, wait=1.5):
        cli.reset_input_buffer()
        cli.write((line + "\n").encode())
        resp, t0 = "", time.time()
        while time.time() - t0 < wait:
            resp += cli.read(cli.in_waiting or 1).decode(errors="ignore")
            if "Done" in resp or "Error" in resp or "not recognized" in resp or (not line and "/>" in resp):
                break
        return resp

    def _send_cfg(self, cli):
        lines = [l.strip() for l in open(self.cfg_path) if l.strip() and not l.strip().startswith("%")]
        for i, line in enumerate(lines):
            self._set("설정 전송 중", f"{i + 1}/{len(lines)} {line.split()[0]}")
            resp = self._cli_cmd(cli, line, wait=3.0 if line.startswith("sensorStart") else 1.5)
            if "Done" not in resp:
                return f"'{line}' 실패: {resp.strip()[-120:]!r}"
        self.cfg_sent = time.time()
        return None

    def _listen(self, data, sec):
        t0, buf = time.time(), b""
        while time.time() - t0 < sec:
            buf += data.read(data.in_waiting or 1)
            if MAGIC in buf:
                return True
        return False

    def _run(self):
        if serial is None:
            self._set("pyserial 없음", ".venv 에 pyserial 설치 필요", False)
            return
        while not self._stop:
            cli_p, data_p = self._ports()
            if not data_p:
                self._set("미연결", "레이더 시리얼 포트 없음 (USB 확인)", False)
                time.sleep(3)
                continue
            cli = data = None
            try:
                data = serial.Serial(data_p, 921600, timeout=0.05)
                data.reset_input_buffer()
                self._set("확인 중", "데이터 포트 수신 확인")
                if not self._listen(data, 1.5):
                    cli = serial.Serial(cli_p, 115200, timeout=0.1)
                    if "/>" not in self._cli_cmd(cli, "", wait=1.5):
                        self._set("보드 무응답", "CLI 응답 없음 — 레이더 5V 전원을 뺐다 꽂아 주세요", False)
                        cli.close(); data.close()
                        time.sleep(5)
                        continue
                    data.reset_input_buffer()
                    err = self._send_cfg(cli)
                    if err:
                        self._set("설정 실패", err + " — sensorStart 보내지 않음", False)
                        cli.close(); data.close()
                        time.sleep(10)
                        continue
                    cli.close(); cli = None
                self._set("수신 중", ("cfg 전송: " if self.cfg_sent else "이미 동작 중인 보드 사용 (cfg 확인 불가): ")
                          + self.cfg["file"], True)
                self._read_loop(data)
            except Exception as e:   # 포트 분리·권한 등
                self._set("오류", f"{type(e).__name__}: {e}"[:200], False)
                time.sleep(3)
            finally:
                for s in (cli, data):
                    try:
                        s and s.close()
                    except Exception:
                        pass
            self.reopens += 1

    def _read_loop(self, data):
        buf, last_frame = b"", time.time()
        while not self._stop:
            chunk = data.read(data.in_waiting or 1)
            now = time.time()
            if chunk:
                buf += chunk
            elif now - last_frame > 3:
                self._set("끊김", "3초 이상 프레임 없음 — 다시 연결", False)
                return
            while True:
                i = buf.find(MAGIC)
                if i < 0:
                    buf = buf[-7:]
                    break
                buf = buf[i:]
                if len(buf) < HDR.size:
                    break
                _, ver, tot, plat, fn, cyc, npts, ntlv, _ = HDR.unpack_from(buf)
                if tot > 65536 or tot < HDR.size:   # 깨진 헤더
                    buf = buf[8:]
                    continue
                if len(buf) < tot:
                    break
                pkt, buf = buf[:tot], buf[tot:]
                last_frame = now
                try:
                    self._on_frame(now, fn, npts, ntlv, pkt)
                except Exception as e:
                    self.detail = f"프레임 해석 오류: {e}"[:200]

    # ------------------------------------------------------------ 해석
    def _points(self, p):
        if len(p) < 20:
            return []
        ue, ua, ud, ur, us = struct.unpack_from("<5f", p, 0)
        h, _, tilt = self.cfg["sensor"]
        ct, st = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
        out = []
        for k in range((len(p) - 20) // 8):
            e, az, d, r, s = struct.unpack_from("<2bh2H", p, 20 + 8 * k)
            el, a, rr = e * ue, az * ua, r * ur
            x, y, z = rr * math.cos(el) * math.sin(a), rr * math.cos(el) * math.cos(a), rr * math.sin(el)
            yw, zw = y * ct + z * st, h + z * ct - y * st      # 아래로 tilt 도 기울임 보정 + 설치 높이
            out.append([round(x, 2), round(yw, 2), round(zw, 2), round(d * ud, 2), round(s * us, 1)])
        return out

    def _on_frame(self, now, fn, npts, ntlv, pkt):
        off, tl = HDR.size, {}
        for _ in range(ntlv):
            if off + 8 > len(pkt):
                break
            t, ln = struct.unpack_from("<II", pkt, off)
            tl[t] = pkt[off + 8: off + 8 + ln]
            off += 8 + ln
        tracks = []
        p = tl.get(1010, b"")
        for k in range(len(p) // 112):
            v = struct.unpack_from("<I9f", p, 112 * k)
            conf = struct.unpack_from("<f", p, 112 * k + 108)[0]
            tracks.append({"id": v[0], "pos": [round(c, 2) for c in v[1:4]], "vel": [round(c, 2) for c in v[4:7]],
                           "conf": round(conf, 2)})
        presence = struct.unpack_from("<I", tl[1021])[0] if len(tl.get(1021, b"")) >= 4 else None
        pts = self._points(tl.get(1020, b""))
        with self.lock:
            if self.last_fn is not None and fn > self.last_fn + 1:
                self.dropped += fn - self.last_fn - 1
            if self.last_fn is not None and fn < self.last_fn:   # 보드 재시작
                self.arr.clear()
            self.last_fn = fn
            self.frames += 1
            self.arr.append((now, fn, len(pkt)))
            if tracks:
                self.rtrk.append((now, tracks[0]["pos"][0]))
            vs_new = None
            if len(tl.get(1040, b"")) >= VS.size:
                v = VS.unpack_from(tl[1040])
                hw, bw = v[5:20], v[20:35]
                n = len(bw)
                T = self._period()
                prev = self.vitals["t"] if self.vitals else None
                if prev and 0.5 < now - prev < 3:   # 실측: 15개 샘플이 16프레임마다 옴 → 갱신 간격에 맞춰 이어 붙임
                    T = (now - prev) / n
                for k in range(n):
                    self.wave.append((now - (n - 1 - k) * T, bw[k], hw[k]))
                vs_new = {"t": now, "fn": fn, "id": v[0], "range_bin": v[1], "breath_dev": v[2], "hr": v[3], "br": v[4],
                          "breath_wave": [round(x, 4) for x in bw], "heart_wave": [round(x, 4) for x in hw],
                          "dt": T}
                self.trend.append((now, v[4], v[3], v[2]))
                self.vitals = vs_new
                self.vs_seq += 1
            self.frame = {"t": now, "fn": fn, "npts": npts, "bytes": len(pkt), "tlv": sorted(tl), "tracks": tracks,
                          "presence": presence, "points": pts}
        if self.rec:
            self._rec_frame(now)
        with self.cond:
            self.seq += 1
            self.cond.notify_all()

    # ------------------------------------------------------------ 지연·통계
    def _period(self):
        a = self.arr
        if len(a) >= 10 and a[-1][1] > a[0][1]:
            return (a[-1][0] - a[0][0]) / (a[-1][1] - a[0][1])
        return (self.cfg["frame_ms"] or 90) / 1000

    def latency(self):
        with self.lock:
            a = list(self.arr)
        if len(a) < 10:
            return None
        T = (a[-1][0] - a[0][0]) / max(a[-1][1] - a[0][1], 1)
        off = [t - fn * T for t, fn, _ in a]
        base = min(off)
        extra = sorted((o - base) * 1000 for o in off)
        gaps = [(a[i][0] - a[i - 1][0]) * 1000 for i in range(1, len(a))]
        q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]
        nb = sum(b for _, _, b in a) / len(a)
        return {"period_ms": round(T * 1000, 1), "cfg_ms": self.cfg["frame_ms"], "fps": round(1 / T, 2) if T else None,
                "jitter_p50_ms": round(q(extra, .5), 1), "jitter_p95_ms": round(q(extra, .95), 1),
                "jitter_max_ms": round(extra[-1], 1), "gap_max_ms": round(max(gaps), 1),
                "uart_ms": round(nb * 10 / 921600 * 1000, 2), "bytes_avg": round(nb), "n": len(a),
                "age_ms": round((time.time() - a[-1][0]) * 1000), "dropped": self.dropped}

    def vital_timing(self):
        """펌웨어 바이탈 계산 자체의 시간 특성 (cfg 기준)."""
        T = (self.cfg["frame_ms"] or 90) / 1000
        r, w = self.cfg["vs_refresh"], self.cfg["vs_window"]
        with self.lock:
            tr = [t for t, *_ in self.trend]
        upd = [(tr[i] - tr[i - 1]) for i in range(1, len(tr))][-20:]
        return {"refresh_frames": r, "window_frames": w, "refresh_s": round(r * T, 2) if r else None,
                "window_s": round(w * T, 1) if w else None,
                "update_measured_s": round(sorted(upd)[len(upd) // 2], 2) if upd else None}

    # ------------------------------------------------------------ 카메라↔레이더 시간차
    def on_cam(self, t, hip_x):
        if hip_x is not None:
            self.cam.append((t, hip_x))

    def sync_start(self, sec=20):
        sec = max(8, min(60, float(sec)))
        self.sync = {"start": time.time(), "sec": sec, "result": None}
        return self.sync

    def _sync_compute(self):
        import numpy as np
        s = self.sync
        t0, t1 = s["start"], s["start"] + s["sec"]
        cam = [(t, x) for t, x in list(self.cam) if t0 <= t <= t1]
        rad = [(t, x) for t, x in list(self.rtrk) if t0 <= t <= t1]
        if len(cam) < 50 or len(rad) < 30:
            return {"ok": False, "msg": f"자료 부족 (카메라 {len(cam)}개, 레이더 트랙 {len(rad)}개) — 두 센서 모두 사람이 잡혀야 합니다"}
        fs = 50.0
        a, b = max(cam[0][0], rad[0][0]), min(cam[-1][0], rad[-1][0])
        if b - a < 5:
            return {"ok": False, "msg": "두 센서가 동시에 사람을 잡은 구간이 5초 미만"}
        g = np.arange(a, b, 1 / fs)
        ci = np.interp(g, *zip(*cam))
        ri = np.interp(g, *zip(*rad))
        k = int(fs * 0.3)   # 0.3초 이동평균 후 속도
        sm = lambda x: np.convolve(x, np.ones(k) / k, mode="same")
        cv, rv = np.gradient(sm(ci)), np.gradient(sm(ri))
        cv, rv = (cv - cv.mean()) / (cv.std() + 1e-9), (rv - rv.mean()) / (rv.std() + 1e-9)
        best = (0, 0.0)
        L = int(fs * 1.5)
        for lag in range(-L, L + 1):    # lag>0: 레이더가 카메라보다 늦음
            if lag >= 0:
                c = np.mean(cv[:len(cv) - lag] * rv[lag:])
            else:
                c = np.mean(cv[-lag:] * rv[:len(rv) + lag])
            if abs(c) > abs(best[1]):
                best = (lag, c)
        lag_ms, corr = best[0] / fs * 1000, float(best[1])
        return {"ok": abs(corr) >= 0.5, "lag_ms": round(lag_ms), "corr": round(corr, 2), "overlap_s": round(b - a, 1),
                "n_cam": len(cam), "n_radar": len(rad),
                "msg": ("레이더가 카메라보다 %d ms 늦음" % lag_ms if lag_ms > 0 else "레이더가 카메라보다 %d ms 빠름" % -lag_ms)
                + ("" if abs(corr) >= 0.5 else " (상관 낮음 — 좌우로 크게 걸으며 다시 측정)")}

    def sync_state(self):
        s = self.sync
        if not s:
            return None
        left = s["start"] + s["sec"] - time.time()
        if left > 0:
            return {"running": True, "left_s": round(left, 1), "sec": s["sec"]}
        if s["result"] is None:
            try:
                s["result"] = self._sync_compute()
            except Exception as e:
                s["result"] = {"ok": False, "msg": f"계산 오류: {e}"}
        return {"running": False, "sec": s["sec"], "at": s["start"], **s["result"]}

    # ------------------------------------------------------------ 테스트 기록 (recordings/radar_tests/*.jsonl)
    def _w(self, obj):
        r = self.rec
        if r:
            r["f"].write(json.dumps(obj, ensure_ascii=False) + "\n")
            r["f"].flush()

    def _rec_frame(self, now):
        with self.lock:
            f, v = self.frame, self.vitals
        if not f:
            return
        self._w({"type": "frame", "t": round(now, 3), "fn": f["fn"], "npts": f["npts"], "presence": f["presence"],
                 "tracks": f["tracks"]})
        if v and v["t"] == now:
            self._w(dict(v, type="vitals", t=round(now, 3)))
            self.rec["n_vs"] += 1
        if self.extra_fn and now - self._last_extra >= 0.5:   # 카메라 판단 상태 0.5초마다
            self._last_extra = now
            try:
                self._w(dict(self.extra_fn(), type="camera", t=round(now, 3)))
            except Exception:
                pass

    def rec_start(self, scenario, subject="", note="", dir=None, t0=None):
        """dir 을 주면 그 녹화 폴더의 radar.jsonl 에 저장 (시나리오 녹화·데이터 수집과 함께). t0 = 시나리오 0초 시각."""
        self.rec_stop()
        if dir:
            path = os.path.join(dir, "radar.jsonl")
        else:
            os.makedirs(TEST_DIR, exist_ok=True)
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in f"{scenario}_{subject}".strip("_"))[:60]
            path = os.path.join(TEST_DIR, time.strftime("%Y%m%d_%H%M%S_") + safe + ".jsonl")
        now = time.time()
        self.rec = {"f": open(path, "a"), "path": path, "dir": dir, "t0": t0 or now, "opened": now, "scenario": scenario,
                    "subject": subject, "n_vs": 0, "taps": [], "marks": []}
        self._w({"type": "meta", "t": round(now, 3), "t0": round(self.rec["t0"], 3), "scenario": scenario, "subject": subject,
                 "note": note, "cfg": self.cfg, "cfg_sent": self.cfg_sent, "status": self.status, "connected": self.connected,
                 "fields": "t = time.time() (카메라 cap_ts 와 같은 시계). vitals: br 호흡/분, hr 심박/분, breath_dev, *_wave 15샘플(dt 간격, 마지막이 t)"})
        return self.rec_state()

    def rec_mark(self, kind, t=None, value=None, label=""):
        if not self.rec:
            return {"ok": False, "msg": "기록 중 아님"}
        t = float(t) if t else time.time()
        m = {"type": kind if kind in ("tap", "mark") else "mark", "t": round(t, 3), "label": str(label)[:100], "value": value}
        self._w(m)
        (self.rec["taps"] if m["type"] == "tap" else self.rec["marks"]).append(m)
        return {"ok": True}

    def rec_stop(self):
        r = self.rec
        if not r:
            return None
        res = self.rec_summary()
        self._w(dict(res, type="summary", t=round(time.time(), 3)))
        self.rec = None
        r["f"].close()
        if r["dir"]:
            try:
                json.dump(res, open(os.path.join(r["dir"], "radar_summary.json"), "w"), ensure_ascii=False, indent=1)
            except OSError:
                pass
        self.rec_last = res
        return res

    def rec_summary(self):
        r = self.rec
        t0 = r["t0"]
        with self.lock:
            tr = [x for x in self.trend if x[0] >= t0]
        steady = [x for x in tr if x[0] >= t0 + 30]   # 계산 창(27초)이 이번 시험 자료로 채워진 뒤
        med = lambda xs: round(sorted(xs)[len(xs) // 2], 1) if xs else None
        tp = [m["t"] for m in r["taps"]]
        iv = sorted(tp[i] - tp[i - 1] for i in range(1, len(tp)) if 1 < tp[i] - tp[i - 1] < 20)
        return {"scenario": r["scenario"], "subject": r["subject"], "file": os.path.relpath(r["path"], HERE),
                "dur_s": round(time.time() - t0, 1), "n_vitals": r["n_vs"], "n_taps": len(tp), "radar_connected": self.connected,
                "dropped_total": self.dropped,
                "br_med": med([x[1] for x in tr]), "hr_med": med([x[2] for x in tr]),
                "br_med_after30s": med([x[1] for x in steady]), "hr_med_after30s": med([x[2] for x in steady]),
                "tap_br": round(60 / iv[len(iv) // 2], 1) if iv else None,
                "marks": [{"t": round(m["t"] - t0, 1), "label": m["label"], "value": m["value"]} for m in r["marks"]]}

    def rec_state(self):
        if not self.rec:
            return {"active": False}
        return dict(self.rec_summary(), active=True)

    # ------------------------------------------------------------ 외부 제공
    def wait(self, last, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > last, timeout=timeout)
            return self.seq

    def summary(self):
        """/state 의 radar 항목 (detect.html 이 status 를 표시)."""
        v, f = self.vitals, self.frame
        fresh = f is not None and time.time() - f["t"] < 2
        st = self.status if not (self.connected and fresh) else "수신 중"
        out = {"status": st, "detail": self.detail, "connected": self.connected and fresh, "recorded": False}
        if v and time.time() - v["t"] < 10:
            out.update(br=_r(v["br"], 1), hr=_r(v["hr"], 1), breath_dev=_r(v["breath_dev"], 4))
            out["status"] = f"{st} · 호흡 {v['br']:.0f} 심박 {v['hr']:.0f}"
        if f:
            out.update(persons=len(f["tracks"]), presence=f["presence"])
        return out

    def health(self):
        f, v = self.frame, self.vitals
        if not f or time.time() - f["t"] > 2:
            return f"radar={'off' if not self.connected else 'stale'}"
        s = f"radar=ok rfps={1000 / max(self._period() * 1000, 1):.1f}"
        if v and time.time() - v["t"] < 10:
            s += f" br={v['br']:.1f} hr={v['hr']:.1f}"
        return s

    def frame_msg(self):
        with self.lock:
            f, v = self.frame, self.vitals
            return {"srv_t": time.time(), "frame": f, "vitals": v, "vs_seq": self.vs_seq, "status": self.status,
                    "detail": self.detail, "connected": self.connected}

    def state(self):
        with self.lock:
            wave = [[round(t, 3), round(b, 4), round(h, 4)] for t, b, h in self.wave]
            trend = [[round(t, 2), round(br, 2), round(hr, 2), round(d, 4)] for t, br, hr, d in self.trend]
        return dict(self.frame_msg(), wave=wave, trend=trend, latency=self.latency(), vital_timing=self.vital_timing(),
                    cfg=self.cfg, cfg_sent=self.cfg_sent, rec=self.rec_state(), rec_last=self.rec_last, frames=self.frames, reopens=self.reopens, sync=self.sync_state())


if __name__ == "__main__":   # 단독 시험: .venv/bin/python radar.py (서버가 꺼져 있을 때만 — 포트는 한 프로세스만)
    r = Radar()
    try:
        while True:
            time.sleep(2)
            s = r.state()
            v, lat = s["vitals"], s["latency"]
            print(r.status, "|", r.detail, "|", r.health(), "|",
                  json.dumps({k: lat[k] for k in ("fps", "jitter_p95_ms", "dropped")} if lat else None),
                  "| tracks", len(s["frame"]["tracks"]) if s["frame"] else "-", flush=True)
    except KeyboardInterrupt:
        pass
