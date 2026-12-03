"""낙상 사건 이후 레이더 바이탈(호흡) 추적 — 시제품 (2026-12-03).

흐름: 카메라 낙상 판단(fall_detector)이 사건(FALL·LONG_LIE)을 열면 → 이 모듈이 그 사건 동안 레이더 호흡 신호를 따라간다
      → 호흡 신호가 일정 시간 약하게 유지되면 '호흡 약함 의심'(WEAK) → events.py 가 같은 관제 사건을 3단계로 올려 관제센터에 전달.

쓰는 값: 레이더 펌웨어 TLV 1040 의 breath_dev(호흡 신호 세기). 호흡수(br)·심박(hr) 숫자는 쓰지 않는다
  (2026-12-03 강의실 시험: 빈 방에서도 값이 나오고, 숨을 참아도 6~25회/분이 계속 나오며, 실제 호흡의 약 절반으로 나옴).
판단 (기본값은 cfg/vital_params.json 으로 바꿀 수 있음):
  1) 레이더가 사람을 추적 중이어야 함 (최근 track_win 초 프레임 중 track_frac 이상에 트랙). 아니면 '레이더 대상 없음'(확인 불가, 경고 아님).
  2) 사건 시작 후 settle_s 초 동안은 판단하지 않음 — 쓰러진 직후 큰 움직임 때문에 정상 호흡이어도 세기가 0 근처로 떨어지는 경우가 있었음
     (V6·V9 녹화: 눕거나 쓰러진 뒤 3~25초). 펌웨어 호흡 세기는 실제보다 약 5~10초 늦게 반응한다.
  3) 기준선 = 사건 시작 후 base_from~base_to 초의 세기 중앙값(본인 기준). 기준선 샘플이 부족하면 절대 기준만 사용.
  4) 최근 win_s 초 세기 중앙값 < min(abs_thr, rel × 기준선) 이 hold_s 초 이상 → WEAK.
     WEAK 이후 중앙값 ≥ 기준 × recover_ratio 가 되면 '호흡 신호 회복'(사건 기록·경고 이력은 유지).
v2 (2026-12-03 저녁, 기본값): 판단 신호를 원본 호흡 파형(breath_wave) 최근 4초 표준편차로 바꿈 (signal='wave').
  기준 = min(0.06, 0.35 × 본인 기준선), 5초 유지(2026-12-03 밤 3→5초: 숨 멈춤 약 15초에 감지, 중간 14.5초), 안정 대기 15초(기준선 3~15초).
  재검증: 숨 참기 시작 후 10~20초(중간 12.5초)에 감지, 숨 참기 없는 누움 녹화 오경고 0 (v1 세기 방식: 8~25초, 오경고 1).
  레이더 펌웨어 자체 지연이 약 8~10초라 이보다 빨리 잡을 수는 없다.
근거: live_runs/ 의 V5·V6·V9·V10 녹화를 analysis/eval_vital.py 로 다시 돌려 확인 (숨 참기 녹화 5개, 정상 호흡 누움 녹화 소수).
      데이터가 적어 시험용 기준이다. 실제 무호흡 진단이 아니다.
"""
import json, os, statistics, time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "cfg", "vital_params.json")
DEFAULTS = dict(enabled=True, settle_s=15.0, base_from=3.0, base_to=15.0, win_s=10.0, abs_thr=0.025, rel=0.5,
                hold_s=5.0, recover_ratio=1.5, track_win=3.0, track_frac=0.5, no_target_s=10.0, min_win_n=3, min_base_n=4,
                # signal: 'dev' = 펌웨어 호흡 세기(breath_dev) 중앙값 / 'wave' = 원본 호흡 파형(breath_wave) 최근 wave_win 초 표준편차
                #         / 'both' = 둘 다 약해야 함 / 'either' = 하나라도 약하면
                signal="wave", wave_win=4.0, wave_abs=0.06, wave_rel=0.35)
STATUS_KO = {"IDLE": "대기 (낙상 사건 없음)", "RADAR_OFF": "레이더 연결 안 됨 — 바이탈 확인 불가",
             "NO_TARGET": "레이더가 사람을 찾지 못함 — 바이탈 확인 불가", "SETTLING": "낙상 직후 안정 대기",
             "WATCHING": "호흡 신호 약해짐 — 지켜보는 중", "NORMAL": "호흡 신호 있음",
             "WEAK": "호흡 약함 의심", "RECOVERED": "호흡 신호 회복 (경고 이력 유지)"}
LEVEL = {"IDLE": "info", "RADAR_OFF": "sensor", "NO_TARGET": "sensor", "SETTLING": "watch", "WATCHING": "watch",
         "NORMAL": "ok", "WEAK": "alarm", "RECOVERED": "warn"}


def _frange(a, b, step):
    out, x = [], a
    while x <= b:
        out.append(x)
        x += step
    return out


def load_params():
    p = dict(DEFAULTS)
    try:
        p.update({k: v for k, v in json.load(open(CFG)).items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    return p


class VitalWatch:
    def __init__(self, params=None):
        self.p = dict(DEFAULTS, **(params or {}))
        self.trk = deque()      # (t, 트랙 있음 0/1)
        self.dev = deque()      # (t, breath_dev, br, hr)
        self.wave = deque()     # (t, 호흡 파형 샘플) — 펌웨어가 1.44초마다 15샘플씩 보냄
        self.last_fn = self.last_vfn = None
        self._reset(None)

    def _reset(self, inc):
        self.seq = inc["seq"] if inc else None
        self.t0 = inc["t0"] if inc else None
        self.ref, self.lie_start = self.t0, None      # 안정 대기·기준선 기준 시각 (사건 시작 또는 새 누움 시작)
        self.base, self.wbase, self.base_done = None, None, False
        self.low_since, self.alerted, self.alert_t = None, False, None
        self.status, self.since = "IDLE", None
        self.no_trk_since = None

    # ---- 입력 (실시간: rad 객체에서 읽음 / 재생: feed_* 직접 호출)
    def feed_frame(self, t, has_track):
        self.trk.append((t, 1 if has_track else 0))

    def feed_vitals(self, t, dev, br=None, hr=None, wave=None, dt=None):
        self.dev.append((t, float(dev), br, hr))
        if wave:
            dt = dt or 0.096
            n = len(wave)
            for i, w in enumerate(wave):   # 마지막 샘플 시각 = t
                ts = t - (n - 1 - i) * dt
                if not self.wave or ts > self.wave[-1][0]:
                    self.wave.append((ts, float(w)))

    def _pull(self, rad):
        f, v = rad.frame, rad.vitals
        if f and f.get("fn") != self.last_fn:
            self.last_fn = f.get("fn")
            self.feed_frame(f["t"], bool(f.get("tracks")))
        if v and v.get("fn") != self.last_vfn:
            self.last_vfn = v.get("fn")
            self.feed_vitals(v["t"], v["breath_dev"], v.get("br"), v.get("hr"), v.get("breath_wave"), v.get("dt"))

    def update(self, now, fo, rad=None, connected=None):
        if rad is not None:
            self._pull(rad)
            if connected is None:
                connected = bool(rad.connected and rad.frame and now - rad.frame["t"] < 2.0)
        while self.trk and self.trk[0][0] < now - 300:
            self.trk.popleft()
        while self.dev and self.dev[0][0] < now - 300:
            self.dev.popleft()
        while self.wave and self.wave[0][0] < now - 300:
            self.wave.popleft()
        fo = fo or {}
        return self.step(now, fo.get("incident"), bool(connected), fo.get("lie_s"))

    def step(self, now, inc, connected, lie_s=None):
        """lie_s: 카메라 판단의 바닥 누움 시간. 누움이 새로 시작되면 안정 대기·기준선을 그 시점부터 다시 잰다
        (사건이 열린 채 다시 눕는 경우 — 눕는 동작 직후 세기가 떨어지는 것을 호흡 약함으로 오인하지 않게)."""
        p = self.p
        active = bool(inc) and not inc.get("recovered") and p["enabled"]
        if not active:
            if self.seq is not None:
                self._reset(None)
            return self._out(now, "IDLE")
        if inc["seq"] != self.seq:
            self._reset(inc)
        if lie_s and lie_s > 0:
            ls = now - lie_s
            if ls > self.ref + 1.0 and (self.lie_start is None or ls > self.lie_start + 1.0):
                self.ref, self.base, self.base_done, self.low_since = ls, None, False, None   # 새 누움 → 다시 안정 대기
            self.lie_start = ls
        else:
            self.lie_start = None
        el = now - self.ref
        if not connected:
            return self._set(now, "RADAR_OFF", el)
        tw = [h for t, h in self.trk if now - p["track_win"] <= t <= now]
        track_ok = bool(tw) and sum(tw) / len(tw) >= p["track_frac"]
        if not track_ok:
            self.no_trk_since = self.no_trk_since or now
            if now - self.no_trk_since >= p["no_target_s"]:
                self.low_since = None
                return self._set(now, "NO_TARGET", el)
        else:
            self.no_trk_since = None
        if el < p["settle_s"]:
            return self._set(now, "SETTLING", el)
        sig = p["signal"]
        if not self.base_done:
            b = [d for t, d, _, _ in self.dev if self.ref + p["base_from"] <= t <= self.ref + p["base_to"]]
            self.base = statistics.median(b) if len(b) >= p["min_base_n"] else None
            bw = [self._wstd(t) for t in _frange(self.ref + p["base_from"] + p["wave_win"], self.ref + p["base_to"], 1.0)]
            bw = [x for x in bw if x is not None]
            self.wbase = statistics.median(bw) if len(bw) >= p["min_base_n"] else None
            self.base_done = True
        w = [d for t, d, _, _ in self.dev if now - p["win_s"] <= t <= now]
        ws = self._wstd(now)
        need_dev, need_wave = sig in ("dev", "both", "either"), sig in ("wave", "both", "either")
        if (need_dev and len(w) < p["min_win_n"] and sig != "either") or (need_wave and ws is None and sig != "either") \
                or (sig == "either" and len(w) < p["min_win_n"] and ws is None):
            return self._set(now, self.status if self.status in ("WEAK", "RECOVERED", "NORMAL", "WATCHING") else "SETTLING", el)
        med = statistics.median(w) if w else None
        thr = p["abs_thr"] if self.base is None else min(p["abs_thr"], p["rel"] * self.base)
        wthr = p["wave_abs"] if self.wbase is None else min(p["wave_abs"], p["wave_rel"] * self.wbase)
        self.med, self.thr, self.ws, self.wthr = med, thr, ws, wthr
        lo_d = med is not None and med < thr
        lo_w = ws is not None and ws < wthr
        low = {"dev": lo_d, "wave": lo_w, "both": lo_d and lo_w, "either": lo_d or lo_w}[sig]
        hi_d = med is not None and med >= thr * p["recover_ratio"]
        hi_w = ws is not None and ws >= wthr * p["recover_ratio"]
        high = {"dev": hi_d, "wave": hi_w, "both": hi_d or hi_w, "either": hi_d and hi_w}[sig]
        if low:
            self.low_since = self.low_since or now
            if now - self.low_since >= p["hold_s"]:
                if not self.alerted:
                    self.alerted, self.alert_t = True, now
                return self._set(now, "WEAK", el)
            return self._set(now, "WEAK" if self.status == "WEAK" else "WATCHING", el)
        self.low_since = None
        if self.status == "WEAK" and not high:
            return self._set(now, "WEAK", el)          # 기준을 막 넘은 정도면 경고 유지 (깜빡임 방지)
        return self._set(now, "RECOVERED" if self.alerted else "NORMAL", el)

    def _wstd(self, now):
        """최근 wave_win 초 원본 호흡 파형의 표준편차 (샘플이 창의 절반 미만이면 None)."""
        win = self.p["wave_win"]
        xs = [w for t, w in self.wave if now - win < t <= now]
        if len(xs) < max(5, int(win / 0.096 * 0.5)):
            return None
        m = sum(xs) / len(xs)
        return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5

    def _set(self, now, st, el):
        if st != self.status:
            self.status, self.since = st, now
        return self._out(now, st, el)

    def _out(self, now, st, el=None):
        last = self.dev[-1] if self.dev else None
        r = lambda v, n=4: None if v is None else round(float(v), n)
        o = dict(status=st, status_ko=STATUS_KO[st], level=LEVEL[st], incident_seq=self.seq,
                 since_s=r(now - self.since, 1) if self.since else None, elapsed_s=r(el, 1) if el is not None else None,
                 breath_dev_med=r(getattr(self, "med", None)) if st not in ("IDLE",) else None,
                 baseline=r(self.base), threshold=r(getattr(self, "thr", None)) if self.base_done else None,
                 signal=self.p["signal"], wave_std=r(getattr(self, "ws", None)) if st not in ("IDLE",) else None,
                 wave_baseline=r(getattr(self, "wbase", None)), wave_threshold=r(getattr(self, "wthr", None)) if self.base_done else None,
                 low_s=r(now - self.low_since, 1) if self.low_since else 0.0, alerted=self.alerted,
                 emergency=bool(self.alerted and st != "IDLE"),   # 낙상 사건 중 호흡 약함 경고가 한 번이라도 났으면 사건이 끝날 때까지 응급상황
                 alert_after_s=r(self.alert_t - self.t0, 1) if self.alert_t and self.t0 else None,
                 br_raw=r(last[2], 1) if last and last[2] is not None else None,
                 hr_raw=r(last[3], 1) if last and last[3] is not None else None,
                 note="호흡수·심박 숫자는 참고값(신뢰 낮음). 판단은 호흡 파형 크기(signal=wave) 또는 세기로만 함")
        if st == "SETTLING" and el is not None:
            o["status_ko"] = f"낙상 직후 안정 대기 ({max(0, self.p['settle_s'] - el):.0f}초 후 판단 시작)"
        if st == "WEAK":
            o["reason"] = (f"레이더 호흡 파형 크기 {o['wave_std']} (기준 {o['wave_threshold']}) · 호흡 세기 {o['breath_dev_med']} (기준 {o['threshold']})"
                           f" — 약한 상태 {self.p['hold_s']:.0f}초 이상")
        if st == "IDLE":
            self.med = self.thr = self.ws = self.wthr = None
        return o
