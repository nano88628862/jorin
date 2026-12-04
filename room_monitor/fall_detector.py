"""낙상 판단 v2: 두 경로(급하강 / 장시간 바닥 누움) + 사건(incident) 단위 상태 머신.
실시간(pose_stream.py)과 오프라인 평가(analysis/optimize_v2.py)가 같은 코드를 쓴다. v1 은 fall_detector_v1.py 에 보존.

입력: 매 프레임 판단 대상 1명의 키포인트 17×[x,y,conf], 박스 [x1,y1,x2,y2], 촬영 시각(초), 기존 자세 판단(posture.py).
속도·지속시간은 모두 '과거 프레임'과 실제 시각만 쓴다(미래 프레임 사용 없음).

[경로 A] 급하강 낙상 의심 (서 있는 기준 자세 필요)
  기준: 최근 5초 '서 있는' 프레임의 골반 y·머리 y·몸통 길이 S·박스 높이 중앙값
  hip_drop = (골반 y - 기준) / S,  head_drop = (머리 y - 기준) / S,  box_ratio = 박스 높이 / 기준 박스 높이
  hip_v    = 최근 0.4초 골반 y 국소회귀 기울기 / S  (몸통길이/초, 아래로 +)
  바닥 높이(low): 진입 = hip_drop ≥ low_drop  또는  (hip_drop ≥ alt_hip · head_drop ≥ alt_head · box_ratio ≤ alt_box)
                  해제 = 위 조건이 low_hyst 만큼 여유를 두고도 깨질 때 (기준 근처 깜빡임 방지)
  낙상 의심: 바닥 높이 구간 시작 전 window 초 ~ 구간 중에 hip_v ≥ v_fall 급하강 + 바닥 높이 관측 누적 dwell 초
[경로 B] 장시간 바닥 누움 확인 필요 (기준 자세 없이도 가능)
  누운 모양: 기존 자세 LYING 또는 몸통 ≥ lie_torso 또는 (기준 있음 · box_ratio ≤ lie_box · head_drop ≥ alt_head)
  바닥 위치: 바닥 영역(ROI) 안에 골반이 있음 > (ROI 없을 때) 기준 대비 hip_drop ≥ lie_drop > 둘 다 불가 = 위치 미확인
  관측 누적 lie_watch 초 → 바닥 누움 감시, lie_long 초 → 장시간 누움 확인 필요, lie_escalate 초 → 미확인 경고 단계 상향
시간: 연속 프레임 간격이 gap_max 초 이하일 때만 누적(카메라 끊김·프레임 누락은 누움 시간에 넣지 않음).
      관절이 잠시 끊기면 타이머 일시정지, grace 초 넘게 끊기면 타이머 초기화. 단 이미 경고(사건)가 났으면 사건은 유지.
사건: 한 번에 하나. 경로 A 가 먼저 나면 FALL, B 가 먼저 나면 LONG_LIE. 같은 사건 안에서는 단계만 올림(중복 생성 없음).
      서기 자세가 recover 초 유지되면 '정상 복귀'로 센서 상태만 바꾸고 사건 기록은 지우지 않는다(처리 완료는 관제센터에서).
확률·신뢰도 수치는 만들지 않는다. 불안정 행동(비틀거림)은 근거 데이터가 없어 판단하지 않는다.
"""
import math
from collections import deque

import posture
try:
    import fall_rf
except Exception:   # RF 모듈이 없어도 v2 상태 머신은 동작
    fall_rf = None

VERSION = "v2.6"  # v2.6: 낙상 의심(FALL)도 바닥 누움 30초 + 레이더 호흡 정상이면 경고 해제 / v2.5: 상체 세운 앉은 자세 10초 → 정상 복귀 / v2.4: 장시간 누움 + 레이더 호흡 정상 30초 → 경고 해제(LIE_OK) / v2.3: 누움 경로를 '가만히 누운 시간' 기준으로 (뒤척이면 경고 안 함, 10분 체류는 확인) / v2.2: 연속 하강
_V22 = "v2.2"  # v2.2: 연속 하강 조건(정상 눕기 오경고 감소) + 위치 미확인 누움 측정 / v2.1: 복귀 판정 개선
_OLD_VERSION = "v2.1"  # v2.1: 정상 복귀 판정에서 골반 높이 기준 서기 인정 (낙상 판단 조건은 v2.0 과 같음)
DEFAULTS = dict(
    kp_thr=0.5,
    # 경로 A (analysis/optimize_v2.py 4,212조합 탐색 → dev 최고·4겹 중 3겹 동일 선택. 히스테리시스·디바운스는 오경고 증가로 0)
    v_fall=0.8, low_drop=1.0, low_hyst=0.0, alt_hip=0.4, alt_head=1.2, alt_box=0.45,
    dwell=3.0, window=3.0,
    # v2.2 연속 하강 조건: 급하강이 바닥 높이 시작 cont_gap 초 이내였거나, 바닥 높이 진입 순간(-1~+0.5초) 하강 속도 ≥ cont_v
    # → 앉았다 멈춘 뒤 천천히 눕는 경우는 FALL 대신 장시간 누움(경로 B)로 확인. cont_gap ≤ 0 이면 조건 끔(v2.1 과 같음)
    cont_gap=1.5, cont_v=0.5,
    # 경로 B (초기 제안값, GUI 에서 수정 가능)
    lie_watch=3.0, lie_long=10.0, lie_escalate=30.0, lie_torso=60.0, lie_box=0.45, lie_drop=0.6,
    alert_unknown_location=True,
    # v2.3 움직임: 0.5초 창 관절 이동량(몸통길이/초) ≥ act_thr 이면 '뒤척임'. 누움 경고는 뒤척임 없이 가만히 누운 시간으로 판단.
    # 뒤척여도 바닥 체류(관측) ≥ lie_floor_max 초면 확인 요청 (일어나지 못하는 낙상자 대비)
    act_thr=0.8, lie_floor_max=600.0,
    # 공통
    recover=2.0, unknown_after=1.0, gap_max=0.5, grace=5.0, ref_max_age=120.0, change_v=0.5,
    # v2.4 (2026-12-03): 장시간 누움(LONG_LIE) 사건에서 바닥 누움 vital_clear_s 초 이상 + 레이더 호흡 신호 정상(vital_watch NORMAL)이면
    # 경고 해제(LIE_OK). 사건은 열어 둔 채라 레이더 호흡 감시는 계속되고, 호흡 약함·레이더 대상 없음이 되면 경고로 되돌린다.
    # v2.6(2026-12-04): 급하강 낙상 의심(FALL)도 같은 조건으로 해제(사용자 결정: 빠른 정상 눕기 오경고 대응). vital_status 없으면(재생·학습) 해제 없음.
    vital_clear=True, vital_clear_s=30.0,
    # v2.5 (2026-12-03 밤): 앉은 자세 복귀 — 상체를 세우고(몸통 기울기 < sit_torso°) 누운 모양이 아닌 상태가 sit_recover_s 초 이어지면
    # 바닥·의자 어디서든 '정상 복귀(앉은 자세)'. 서기 복귀(recover 초)보다 길게 잡아 주저앉은 뒤 잠깐 상체를 든 것만으로 풀리지 않게 함.
    sit_recover=True, sit_recover_s=10.0, sit_torso=35.0,
)
STATES = {
    "INIT": "기준 자세 대기", "NORMAL": "정상 활동", "CHANGE": "자세 변화 감지", "DESCENT": "급하강 감지",
    "LIE_WATCH": "바닥 누움 감시", "FALL": "낙상 의심", "LONG_LIE": "장시간 누움 확인 필요",
    "ESCALATED": "미확인 경고 단계 상향", "RECOVERED": "정상 자세 복귀", "UNKNOWN": "판단 불가",
    "NO_PERSON": "사람 미검출", "CAMERA_ERROR": "카메라 연결 오류",
    "LIE_OK": "바닥 누움 · 호흡 정상 (경고 해제)",
}
LEVEL = {  # GUI 색상 단계
    "NORMAL": "ok", "RECOVERED": "ok", "INIT": "info", "CHANGE": "watch", "DESCENT": "watch", "LIE_WATCH": "watch",
    "LONG_LIE": "warn", "ESCALATED": "alarm", "FALL": "alarm", "UNKNOWN": "sensor", "NO_PERSON": "sensor",
    "CAMERA_ERROR": "sensor", "LIE_OK": "ok",
}
NOSE, LEYE, REYE, LEAR, REAR, LSH, RSH = 0, 1, 2, 3, 4, 5, 6
LHIP, RHIP, LKNE, RKNE, LANK, RANK = 11, 12, 13, 14, 15, 16


def _mid(k, i, j, thr):
    pts = [k[x] for x in (i, j) if k[x][2] >= thr]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def _head(k, thr):
    if k[NOSE][2] >= thr:
        return k[NOSE][1]
    ys = [k[i][1] for i in (LEYE, REYE, LEAR, REAR) if k[i][2] >= thr]
    return sum(ys) / len(ys) if ys else None


def _knee(k, thr):
    out = []
    for h, kk, a in ((LHIP, LKNE, LANK), (RHIP, RKNE, RANK)):
        if min(k[h][2], k[kk][2], k[a][2]) >= thr:
            v1 = (k[h][0] - k[kk][0], k[h][1] - k[kk][1])
            v2 = (k[a][0] - k[kk][0], k[a][1] - k[kk][1])
            n = math.hypot(*v1) * math.hypot(*v2)
            if n > 1e-6:
                out.append(math.degrees(math.acos(max(-1, min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / n)))))
    return sum(out) / len(out) if out else None


def in_poly(x, y, poly):
    inside, n = False, len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1:
            inside = not inside
    return inside


class FallDetector:
    def __init__(self, roi=None, rf=None, combine=None, **params):
        self.p = dict(DEFAULTS, **params)
        self.roi = roi  # [[x,y],...] 영상 좌표 (640×480 기준) 또는 None
        # 실시간 Random Forest (fall_rf.py, 선택). combine: {"mode": rescue|filter|both, theta, dwell, rv, theta_f}
        self.rf, self.combine = rf, dict(combine or {})
        self.reset()

    def set_params(self, **kw):
        for k, v in kw.items():
            if k in DEFAULTS:
                self.p[k] = type(DEFAULTS[k])(v)

    def reset(self):
        self.state, self.since, self.reason = "INIT", None, "시작 중"
        self.hist = deque()
        self.vhist = deque()          # (t, hip_v) 최근 6초 — 연속 하강 조건용
        self.up = deque()
        self.ref = None               # dict(hip, head, S, box, t)
        self.in_low = False
        self.low_start = None         # 바닥 높이 구간 시작 시각
        self.low_s = 0.0              # 바닥 높이 관측 누적
        self.last_descent = None
        self.peak_v = 0.0
        self.lie_s = 0.0              # 경로 B 바닥 누움 관측 누적 (움직임과 무관)
        self.still_s = 0.0            # v2.3 가만히 누운 시간 (뒤척임 때 0)
        self.vital_status = None      # v2.4 레이더 바이탈 추적 상태 (pose_stream 이 매 프레임 넣어 줌, 없으면 None)
        self.prev_k, self.mwin, self.last_act_t, self.n_act = None, [0.0, 0.0], None, 0
        self.lie_off_t = None
        self.upright_s = 0.0
        self.sit_s = 0.0              # v2.5 상체 세운 앉은 자세 지속 시간
        self.last_t = None            # 직전 '판단 가능' 프레임 시각
        self.last_seen = None         # 직전 관절 프레임 시각 (사람·관절 끊김 처리)
        self.missing_since = None
        self.incident = None          # dict(kind, stage, t0, reason, recovered, recovered_t)
        self.incident_seq = 0
        self.change_until = 0.0
        self.last = {}
        self.win = fall_rf.Window() if (fall_rf and self.rf) else None
        self.nwin, self.rf_vote, self.rf_pos_since = 0, float("nan"), None

    def edit_boundary(self):
        """편집 영상 경계(저장 데이터 재생): 경계를 넘는 속도·바닥 높이·누움 시간 계산을 끊는다.
        진행 중인 사건과 서 있는 기준은 유지한다 (경계에서 가짜 급하강·가짜 누움 지속이 생기지 않게)."""
        self.hist.clear()
        self.last_descent, self.peak_v = None, 0.0
        self.in_low, self.low_start, self.low_s = False, None, 0.0
        self.lie_s, self.lie_off_t, self.upright_s, self.sit_s = 0.0, None, 0.0, 0.0
        self.still_s, self.prev_k, self.mwin, self.n_act = 0.0, None, [0.0, 0.0], 0
        self.last_t, self.missing_since, self.change_until = None, None, 0.0
        if self.win:
            self.win.reset()
        self.rf_pos_since = None

    # ------------------------------------------------------------------ 사건
    def _open(self, kind, t, reason, stage=1):
        if self.incident and not self.incident["recovered"]:
            return
        self.incident_seq += 1
        self.incident = dict(seq=self.incident_seq, kind=kind, stage=stage, t0=t, reason=reason, recovered=False,
                             recovered_t=None, lie_s=self.lie_s)

    def _stage(self, stage, t, reason):
        if self.incident and not self.incident["recovered"] and stage > self.incident["stage"]:
            self.incident.update(stage=stage, stage_t=t, stage_reason=reason)

    # ------------------------------------------------------------------ 매 프레임
    def update(self, t, kpts, box, posture_label=None, cam_ok=True):
        p, thr = self.p, self.p["kp_thr"]
        out = dict(t=t, version=VERSION, posture=posture_label, torso_deg=None, knee_deg=None, hip_v=None,
                   hip_drop=None, head_drop=None, box_ratio=None, low_s=round(self.low_s, 2), lie_s=round(self.lie_s, 2),
                   ref_ok=self.ref is not None, location=None, criteria={})
        if not cam_ok:
            self._set("CAMERA_ERROR", t, "카메라 프레임 수신 끊김")
            return self._finish(out)
        person = kpts is not None and box is not None
        sh = hp = None
        if person:
            if posture_label is None:
                posture_label = posture.classify(posture.features(kpts, box))[0]
                out["posture"] = posture_label
            sh, hp = _mid(kpts, LSH, RSH, thr), _mid(kpts, LHIP, RHIP, thr)
            out["knee_deg"] = _knee(kpts, thr)
        if not (person and sh is not None and hp is not None):
            if self.missing_since is None:
                self.missing_since = t
            gap = t - self.missing_since
            if gap > p["grace"] and not self._active():
                self.lie_s, self.low_s, self.in_low, self.low_start = 0.0, 0.0, False, None
            if gap >= p["unknown_after"]:
                st = "NO_PERSON" if not person else "UNKNOWN"
                why = "사람 미검출" if not person else "어깨·골반 관절 미검출"
                if self._active():
                    self.reason = f"{STATES[self.incident_state()]} 유지 중 — {why} {gap:.1f}초 (경고는 해제하지 않음)"
                    self.state = self.incident_state()
                else:
                    self._set(st, t, f"{why} {gap:.1f}초")
            out["missing_s"] = round(gap, 1)
            return self._finish(out)
        self.missing_since = None
        dt = (t - self.last_t) if self.last_t is not None else 0.0
        counted = 0.0 < dt <= p["gap_max"]
        self.last_t = t
        dx, dy = hp[0] - sh[0], hp[1] - sh[1]
        L = math.hypot(dx, dy)
        torso = math.degrees(math.atan2(abs(dx), abs(dy))) if L >= 5 else None
        head = _head(kpts, thr)
        bh = box[3] - box[1]
        out["torso_deg"] = torso
        # 골반 속도 (과거 0.4초)
        self.hist.append((t, hp[1]))
        while self.hist and t - self.hist[0][0] > 0.4:
            self.hist.popleft()
        vy = self._slope()
        # 서 있는 기준 갱신
        stable = vy is None or self.ref is None or abs(vy) < 0.5 * self.ref["S"]
        if posture_label == "STAND" and torso is not None and torso < 25 and L >= 5 and stable:
            self.up.append((t, hp[1], head, L, bh))
        while self.up and t - self.up[0][0] > 5.0:
            self.up.popleft()
        if len(self.up) >= 10:
            med = lambda i: sorted(u[i] for u in self.up if u[i] is not None)
            hs, he, Ls, bs = med(1), med(2), med(3), med(4)
            self.ref = dict(hip=hs[len(hs) // 2], head=he[len(he) // 2] if he else None, S=Ls[len(Ls) // 2],
                            box=bs[len(bs) // 2], t=t)
        ref = self.ref if (self.ref and t - self.ref["t"] <= p["ref_max_age"]) else None
        out["ref_ok"] = ref is not None
        hip_v = hip_drop = head_drop = box_ratio = None
        if ref:
            S = ref["S"]
            hip_v = vy / S if vy is not None else None
            hip_drop = (hp[1] - ref["hip"]) / S
            head_drop = (head - ref["head"]) / S if head is not None and ref["head"] is not None else None
            box_ratio = bh / ref["box"] if ref["box"] else None
        out.update(hip_v=hip_v, hip_drop=hip_drop, head_drop=head_drop, box_ratio=box_ratio)
        # ---------------- 경로 A: 바닥 높이(히스테리시스) + 급하강
        def lowcond(margin):
            if hip_drop is None:
                return False
            if hip_drop >= p["low_drop"] - margin:
                return True
            return (hip_drop >= p["alt_hip"] - margin and head_drop is not None and head_drop >= p["alt_head"] - margin
                    and box_ratio is not None and box_ratio <= p["alt_box"] + margin)
        was_low = self.in_low
        self.in_low = lowcond(p["low_hyst"]) if was_low else lowcond(0.0)
        if self.in_low and not was_low:
            self.low_start, self.low_s = t, 0.0
        elif not self.in_low:
            self.low_start, self.low_s = None, 0.0
        elif counted:
            self.low_s += dt
        self.vhist.append((t, hip_v))
        while self.vhist and t - self.vhist[0][0] > 6.0:
            self.vhist.popleft()
        if hip_v is not None and hip_v >= p["v_fall"]:
            fresh = self.last_descent is None or t - self.last_descent > p["window"] + p["dwell"] + 2
            self.peak_v = hip_v if fresh else max(self.peak_v, hip_v)
            self.last_descent = t
        descent_ok = (self.in_low and self.last_descent is not None and self.low_start is not None
                      and self.last_descent >= self.low_start - p["window"])
        # 연속 하강: 급하강과 바닥 높이 진입이 한 동작으로 이어졌는가 (과거·현재 프레임만 사용)
        cont_ok, entry_v, gap = True, None, None
        if descent_ok and p["cont_gap"] > 0:
            ls = self.low_start
            gap = ls - self.last_descent
            vs = [v for (tt, v) in self.vhist if ls - 1.0 <= tt <= ls + 0.5 and v is not None]
            entry_v = max(vs) if vs else None
            cont_ok = gap <= p["cont_gap"] or (entry_v is not None and entry_v >= p["cont_v"])
        if hip_v is not None and hip_v >= p["change_v"]:
            self.change_until = t + 1.0
        # ---------------- 경로 B: 바닥 누움
        lying_like = (posture_label == "LYING" or (torso is not None and torso >= p["lie_torso"])
                      or (ref is not None and box_ratio is not None and box_ratio <= p["lie_box"]
                          and head_drop is not None and head_drop >= p["alt_head"]))
        if self.roi and len(self.roi) >= 3:
            loc = "바닥 영역" if in_poly(hp[0], hp[1], self.roi) else "바닥 영역 밖"
            floor = loc == "바닥 영역"
        elif ref is not None and hip_drop is not None and hip_drop >= p["lie_drop"]:
            floor, loc = True, "기준 높이 대비 바닥"
        elif ref is not None and hip_drop is not None:
            # 카메라에서 멀리 누우면 바닥이어도 골반이 높게 보여 높이만으로는 바닥/침대를 구분할 수 없다 (v2.2)
            loc, floor = "위치 미확인 (바닥 영역 지정 필요)", bool(p["alert_unknown_location"])
        else:
            loc, floor = "위치 미확인", bool(p["alert_unknown_location"])
        out["location"] = loc
        lie_now = lying_like and floor
        # ---------------- v2.3 움직임(뒤척임) — 관절 이동량 / 몸통 길이, 0.5초 창
        Sn = (ref["S"] if ref else (L if L and L >= 5 else None))
        if self.prev_k is not None and counted and Sn:
            d = [math.hypot(kpts[j][0] - self.prev_k[j][0], kpts[j][1] - self.prev_k[j][1])
                 for j in range(17) if kpts[j][2] >= thr and self.prev_k[j][2] >= thr]
            if d:
                self.mwin[0] += sum(d) / len(d)
                self.mwin[1] += dt
        self.prev_k = kpts
        moved = False
        if self.mwin[1] >= 0.5:
            sp = self.mwin[0] / self.mwin[1] / Sn if Sn else 0.0
            moved = sp >= p["act_thr"]
            out["motion"] = round(sp, 2)
            self.mwin = [0.0, 0.0]
            if moved:
                self.last_act_t = t
                self.n_act += 1
        if lie_now:
            self.lie_off_t = None
            if counted:
                self.lie_s += dt
                self.still_s = 0.0 if moved else self.still_s + dt
        else:
            self.lie_off_t = self.lie_off_t if self.lie_off_t is not None else t
            if t - self.lie_off_t > 1.0:   # 1초 넘게 누운 모양·바닥 조건이 깨지면 초기화
                self.lie_s, self.still_s, self.n_act = 0.0, 0.0, 0
        # 정상 복귀 판정용 서기 유지
        # 서기 판정: 자세 판단 STAND, 또는 (위에서 내려다보는 카메라에서 서 있어도 SIT 로 자주 오판되므로)
        # 골반이 서 있을 때 높이 근처(하강량 < 0.3)이고 몸통이 곧으면 서 있는 것으로 본다 (정상 복귀 판정용, 2026-12-03)
        upright = (not self.in_low and (torso is None or torso < 30)
                   and (posture_label == "STAND" or (hip_drop is not None and hip_drop < 0.3 and posture_label in ("SIT", "STAND"))))
        self.upright_s = (self.upright_s + (dt if counted else 0.0)) if upright else 0.0
        seated = torso is not None and torso < p["sit_torso"] and not lying_like
        self.sit_s = (self.sit_s + (dt if counted else 0.0)) if seated else 0.0
        recent_act = self.last_act_t is not None and t - self.last_act_t <= 10.0
        out.update(low_s=round(self.low_s, 2), lie_s=round(self.lie_s, 2), still_s=round(self.still_s, 2),
                   activity=dict(recent=recent_act, events=self.n_act, since_s=None if self.last_act_t is None else round(t - self.last_act_t, 1)))
        crit = dict(
            ref=dict(ok=ref is not None, txt="서 있는 기준 자세 확보" if ref else "기준 자세 없음 (경로 A 판단 불가)"),
            descent=dict(ok=bool(self.last_descent and self.low_start and self.last_descent >= self.low_start - p["window"]),
                         val=None if hip_v is None else round(hip_v, 2), thr=p["v_fall"],
                         txt=f"급하강 ≥ {p['v_fall']} 몸통/초 (최근 최대 {self.peak_v:.2f})"),
            low=dict(ok=self.in_low, val=None if hip_drop is None else round(hip_drop, 2), thr=p["low_drop"],
                     txt=f"바닥 높이: 골반 하강 ≥ {p['low_drop']} 또는 골반 ≥ {p['alt_hip']}·머리 ≥ {p['alt_head']}·박스 ≤ {p['alt_box']}"),
            dwell=dict(ok=self.low_s >= p["dwell"], val=round(self.low_s, 1), thr=p["dwell"], txt=f"바닥 높이 유지 ≥ {p['dwell']}초"),
            lying=dict(ok=lying_like, txt="누운 모양 (자세 LYING·몸통 기울기·박스 축소)"),
            floor=dict(ok=floor, txt=loc),
            lie=dict(ok=self.still_s >= p["lie_long"], val=round(self.still_s, 1), thr=p["lie_long"],
                     txt=f"가만히 누운 시간 {p['lie_watch']}/{p['lie_long']}/{p['lie_escalate']}초 (뒤척이면 0으로) · 바닥 체류 {self.lie_s:.0f}초"),
            motion=dict(ok=not recent_act, txt="최근 10초 뒤척임 " + ("있음 → 경고 보류" if recent_act else "없음")
                        + f" (0.5초 이동 ≥ {p['act_thr']} 몸통/초, 누적 {self.n_act}회)"),
        )
        out["criteria"] = crit
        # ---------------- 실시간 RF (최근 창 특징, 3프레임마다 판단) — 오프라인 학습(analysis/train_rf.py)과 같은 순서·간격
        rf_ok_filter, rf_rescue = True, False
        if self.win is not None and (hip_drop is not None or torso is not None):
            x = self.win.update(t, out, kpts, box)
            if self.nwin % 3 == 0:
                self.rf_vote = self.rf.vote(x)
            self.nwin += 1
            cb = self.combine
            v = self.rf_vote
            fallish = v == v and v >= cb.get("theta", 0.5)
            out["rf"] = dict(label="낙상형" if (v == v and v >= 0.5) else "정상형", mode=cb.get("mode"),
                             version=(getattr(self.rf, "meta", {}) or {}).get("version"))
            if cb.get("mode") in ("filter", "both"):
                rf_ok_filter = v == v and v >= cb.get("theta_f", 0.5)
            if cb.get("mode") in ("rescue", "both"):
                if fallish:
                    self.rf_pos_since = t if self.rf_pos_since is None else self.rf_pos_since
                    rv = cb.get("rv", 0.0)
                    rf_rescue = (t - self.rf_pos_since >= cb.get("dwell", 2.0)) and (rv == 0 or (x[7] == x[7] and x[7] >= rv))
                elif v == v:
                    self.rf_pos_since = None
            crit["rf"] = dict(ok=bool(fallish), txt=f"RF 창 판단: {out['rf']['label']} (결합 {cb.get('mode')}, 확률 아님)")
        # ---------------- 사건·상태
        sit_ok = p["sit_recover"] and self.sit_s >= p["sit_recover_s"]
        if self._active() and (self.upright_s >= p["recover"] or sit_ok):
            self.incident.update(recovered=True, recovered_t=t, recovered_by="stand" if self.upright_s >= p["recover"] else "sit")
            self._set("RECOVERED", t, (f"서기 자세 {self.upright_s:.1f}초 유지" if self.upright_s >= p["recover"] else
                                       f"상체를 세운 앉은 자세 {self.sit_s:.0f}초 유지") + " → 정상 자세 복귀 (사건 기록은 유지, 처리 완료는 관제센터)")
            self.last_descent, self.lie_s, self.still_s, self.n_act = None, 0.0, 0.0, 0
            return self._finish(out)
        crit["continuous"] = dict(ok=bool(cont_ok), val=None if gap is None else round(gap, 2), thr=p["cont_gap"],
                                  txt=f"연속 하강: 급하강→바닥 높이 간격 ≤ {p['cont_gap']}초 또는 진입 속도 ≥ {p['cont_v']}"
                                      + ("" if entry_v is None else f" (진입 속도 {entry_v:.2f})"))
        out["transition"] = dict(gap=None if gap is None else round(gap, 2), entry_v=None if entry_v is None else round(entry_v, 2),
                                 continuous=bool(cont_ok))
        if descent_ok and self.low_s >= p["dwell"] and rf_ok_filter and cont_ok:
            self._open("FALL", t, f"급하강 {self.peak_v:.2f}몸통/초(≥{p['v_fall']}) 후 바닥 높이(골반 하강 {hip_drop:.2f}) {self.low_s:.1f}초 유지"
                       + (" · RF 동의" if self.win is not None and self.combine.get("mode") in ("filter", "both") else ""))
        elif rf_rescue:
            self._open("FALL", t, f"RF 창 판단 '낙상형' {self.combine.get('dwell', 2.0):.0f}초 이상 지속 (상태 머신 급하강 조건은 미충족)")
        if self.still_s >= p["lie_long"]:
            self._open("LONG_LIE", t, f"급하강 없이 바닥에 가만히 누움 {self.still_s:.0f}초 ({loc})")
        elif self.lie_s >= p["lie_floor_max"]:
            self._open("LONG_LIE", t, f"뒤척임은 있으나 바닥 체류 {self.lie_s / 60:.0f}분 ({loc}) — 일어나지 못하는지 확인")
        inc_kind = self.incident["kind"] if self._active() else None
        if inc_kind in ("LONG_LIE", "FALL") and p["vital_clear"]:   # v2.6: 낙상 의심도 30초 누움 + 호흡 정상이면 해제
            vs = self.vital_status
            if not self.incident.get("cleared") and vs == "NORMAL" and self.lie_s >= p["vital_clear_s"]:
                self.incident.update(cleared=True, cleared_t=t, cleared_reason=
                    f"바닥 누움 {self.lie_s:.0f}초 · 레이더 호흡 신호 정상 → 경고 해제 (레이더 호흡 감시는 계속)")
            elif self.incident.get("cleared") and vs not in ("NORMAL", "WATCHING", "SETTLING"):
                self.incident.update(cleared=False, uncleared_t=t, cleared_reason="")
                self.incident["stage_reason"] = f"경고 해제 후 레이더 상태 {vs} → 다시 확인 필요"
        if inc_kind == "FALL" and self.lie_s >= p["lie_escalate"] and not self.incident.get("cleared"):
            self._stage(2, t, f"낙상 의심 후 바닥 누움 {self.lie_s:.0f}초 지속 (≥{p['lie_escalate']}초)")
        elif inc_kind == "LONG_LIE" and self.still_s >= p["lie_escalate"] and not self.incident.get("cleared"):
            self._stage(2, t, f"가만히 누움 {self.still_s:.0f}초 지속 (≥{p['lie_escalate']}초)")
        if self._active():
            st = self.incident_state()
            why = (self.incident.get("cleared_reason", "") if st == "LIE_OK" else
                   self.incident["reason"] if st != "ESCALATED" else self.incident.get("stage_reason", ""))
            self._set(st, t, why + (f" · 현재 바닥 누움 {self.lie_s:.1f}초" if self.lie_s else ""))
        elif descent_ok and not cont_ok and self.low_s >= p["dwell"]:
            self._set("LIE_WATCH" if self.lie_s >= p["lie_watch"] else "CHANGE", t,
                      f"급하강 {gap:.1f}초 뒤 멈췄다가 천천히 바닥 높이로 전환 (진입 속도 {0 if entry_v is None else entry_v:.2f}) → 낙상 의심 아님, 바닥 누움 시간으로 확인")
        elif descent_ok:
            self._set("DESCENT", t, f"급하강 후 바닥 높이 {self.low_s:.1f}초 (낙상 의심 기준 {p['dwell']}초)")
        elif self.lie_s >= p["lie_watch"] and recent_act:
            self._set("LIE_WATCH", t, f"바닥 누움 (움직임 있음) {self.lie_s:.0f}초 — 뒤척임이 있어 경고하지 않음 ({loc})")
        elif self.still_s >= p["lie_watch"]:
            self._set("LIE_WATCH", t, f"바닥에 가만히 누움 {self.still_s:.1f}초 ({loc}) — {p['lie_long']}초 넘으면 확인 필요")
        elif self.state == "RECOVERED" and t - (self.since or t) < 5.0:
            pass
        elif ref is None and not lie_now:
            self._set("INIT", t, "서 있는 기준 자세 대기 (서 있는 모습 1초 이상 필요) — 바닥 누움 판단은 " + loc)
        elif t < self.change_until or (self.in_low and not descent_ok):
            self._set("CHANGE", t, f"자세 변화 (골반 하강 {0 if hip_drop is None else hip_drop:.2f}, 속도 {0 if hip_v is None else hip_v:.2f})")
        else:
            self._set("NORMAL", t, "낙상·누움 조건 없음")
        return self._finish(out)

    # ------------------------------------------------------------------ 보조
    def _active(self):
        return self.incident is not None and not self.incident["recovered"]

    def incident_state(self):
        if not self._active():
            return None
        if self.incident.get("cleared"):
            return "LIE_OK"
        if self.incident["stage"] >= 2:
            return "ESCALATED"
        return "FALL" if self.incident["kind"] == "FALL" else "LONG_LIE"

    def _set(self, st, t, reason):
        if st != self.state:
            self.state, self.since = st, t
        self.reason = reason

    def _finish(self, out):
        out.update(state=self.state, label=STATES[self.state], level=LEVEL[self.state], reason=self.reason,
                   alarm=self.state in ("FALL", "LONG_LIE", "ESCALATED"),
                   incident=dict(self.incident) if self.incident else None)
        self.last = out
        return out

    def _slope(self):
        h = self.hist
        if len(h) < 4 or h[-1][0] - h[0][0] < 0.15:
            return None
        n = len(h)
        mt = sum(a for a, _ in h) / n
        my = sum(b for _, b in h) / n
        den = sum((a - mt) ** 2 for a, _ in h)
        if den <= 0:
            return None
        return sum((a - mt) * (b - my) for a, b in h) / den


def label_ko(state):
    return STATES.get(state, state)
