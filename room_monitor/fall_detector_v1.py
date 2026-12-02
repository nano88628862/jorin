# v1 (2026-12-02 중간 분석 선정 상태 머신) — 비교용으로 보존. 실시간 기본은 fall_detector.py (v2).
"""개선 판단 알고리즘: 시간 기반 상태 머신 (규칙 기반). 실시간(pose_stream.py)과 오프라인 평가(analysis/)가 같은 코드를 쓴다.

입력: 매 프레임 판단 대상 1명의 키포인트(17×[x,y,conf]), 박스, 촬영 시각(초).
판단 근거(2026-12-02 중간 분석, 피험자 4명·개발 데이터):
  - 골반 하강량  hip_drop = (현재 골반 y - 최근 '서 있을 때' 골반 y) / 서 있을 때 몸통 길이   (아래로 +)
  - 골반 하강 속도 hip_v  = 최근 0.4초 국소회귀 기울기 / 서 있을 때 몸통 길이 (몸통길이/초)
  - 바닥 높이 상태 low    = hip_drop ≥ low_drop
  - 낙상 의심: 최근 window 초 안에 hip_v ≥ v_fall 인 '급하강'이 있었고, 바닥 높이 상태가 dwell 초 이상 연속
  - 누움 지속: 급하강 없이 바닥 높이 + 누운 자세가 lying_long 초 이상 (정보 표시, 낙상 경고 아님)
  - 정상 복귀: 경고/누움 상태에서 서기 자세 + 바닥 높이 아님이 recover 초 이상
  - 판단 불가: 사람 미검출 또는 어깨·골반 미검출이 unknown_after 초 이상
불안정 행동(비틀거림 등)은 현재 데이터로 구분 근거가 확인되지 않아 판단하지 않는다(상태 없음, 미검증 표시).
확률·신뢰도 수치는 만들지 않는다.
"""
import math
from collections import deque

import posture

# 기본값 = 중간 분석 선정값 (analysis/intermediate_report.md 5장). 바꾸면 그 근거를 보고서에 남길 것.
DEFAULTS = dict(
    kp_thr=0.5,        # 관절 신뢰도 임계값
    v_fall=0.8,        # 급하강 판정 골반 하강 속도 (몸통길이/초)        탐색 0.6~1.6
    low_drop=0.9,      # 바닥 높이 판정 골반 하강량 (몸통길이)            탐색 0.4~1.0
    dwell=2.0,         # 급하강 후 바닥 높이 연속 유지 시간 (초) → 낙상 의심  탐색 0.5~4
    window=2.0,        # 급하강과 바닥 높이 진입 사이 허용 간격 (초)        탐색 2~5 (탐색 범위 하한)
    lying_long=10.0,   # 급하강 없는 누움 지속 표시 기준 (초)
    recover=2.0,       # 정상 복귀 판정 서기 유지 시간 (초)
    unknown_after=1.0, # 판단 불가 표시까지 관절 미검출 지속 시간 (초)
    ref_max_age=120.0, # 서 있을 때 기준값 유효 시간 (초)
)

STATES = {
    "NORMAL": "정상 활동", "DESCENT": "급하강 감지 (확인 중)", "FALL": "낙상 의심",
    "LYING_LONG": "누움 지속", "RECOVERED": "정상 복귀", "UNKNOWN": "판단 불가", "INIT": "기준 자세 대기",
}
LSH, RSH, LHIP, RHIP, LKNE, RKNE, LANK, RANK = 5, 6, 11, 12, 13, 14, 15, 16


def _mid(k, i, j, thr):
    pts = [k[x] for x in (i, j) if k[x][2] >= thr]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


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


class FallDetector:
    def __init__(self, **params):
        self.p = dict(DEFAULTS, **params)
        self.reset()

    def reset(self):
        self.state, self.since = "INIT", None
        self.hist = deque()          # (t, hip_y) 최근 0.4초
        self.up = deque()            # 서 있을 때 (t, hip_y, torso_len) 최근 5초
        self.ref = None              # (hip_y, torso_len, t)
        self.last_descent = None     # 마지막 급하강 시각
        self.low_since = None
        self.lying_since = None
        self.upright_since = None
        self.missing_since = None
        self.alarm_t = None          # 이번 사건 경고 시각 (복귀 시 해제)
        self.events = []             # (t, kind, detail)
        self.last = {}
        self.reason = ""
        self._peak_v = 0.0

    # ---------------------------------------------------------------- 매 프레임
    def update(self, t, kpts, box, posture_label=None):
        """t: 초(촬영 시각), kpts: 17×[x,y,conf] 또는 None, box: [x1,y1,x2,y2] 또는 None.
        posture_label: 기존 posture.py 판단 (없으면 여기서 계산)."""
        p = self.p
        thr = p["kp_thr"]
        out = dict(t=t, posture=posture_label, torso_deg=None, knee_deg=None, hip_v=None, hip_drop=None,
                   lying_s=0.0, low_s=0.0, reason="")
        sh = hp = None
        if kpts is not None and box is not None:
            if posture_label is None:
                posture_label = posture.classify(posture.features(kpts, box))[0]
                out["posture"] = posture_label
            sh, hp = _mid(kpts, LSH, RSH, thr), _mid(kpts, LHIP, RHIP, thr)
            out["knee_deg"] = _knee(kpts, thr)
        core = sh is not None and hp is not None
        if not core:
            if self.missing_since is None:
                self.missing_since = t
            if t - self.missing_since >= p["unknown_after"] and self.state not in ("FALL",):
                # 경고 중에는 가림이 생겨도 경고를 유지 (가려진 채 쓰러져 있을 수 있음)
                self._set("UNKNOWN", t, "사람 또는 어깨·골반 미검출 %.1f초" % (t - self.missing_since))
            out.update(state=self.state, reason=self.reason if self.state != "UNKNOWN" else
                       "사람 또는 어깨·골반 미검출", alarm=self.state == "FALL")
            self.last = out
            return out
        self.missing_since = None
        dx, dy = hp[0] - sh[0], hp[1] - sh[1]
        L = math.hypot(dx, dy)
        torso = math.degrees(math.atan2(abs(dx), abs(dy))) if L >= 5 else None
        out["torso_deg"] = torso
        # 골반 y 이력 (속도)
        self.hist.append((t, hp[1]))
        while self.hist and t - self.hist[0][0] > 0.4:
            self.hist.popleft()
        vy = self._slope()
        # 서 있을 때 기준값 갱신 (서기 판단 + 몸통 곧음 + 거의 정지)
        if posture_label == "STAND" and torso is not None and torso < 25 and L >= 5 and (vy is None or self.ref is None or abs(vy) < 0.5 * self.ref[1]):
            self.up.append((t, hp[1], L))
        while self.up and t - self.up[0][0] > 5.0:
            self.up.popleft()
        if len(self.up) >= 10:
            ys = sorted(u[1] for u in self.up)
            Ls = sorted(u[2] for u in self.up)
            self.ref = (ys[len(ys) // 2], Ls[len(Ls) // 2], t)
        if self.ref is None or t - self.ref[2] > p["ref_max_age"]:
            self._set("INIT" if self.ref is None else "UNKNOWN", t, "서 있는 기준 자세가 아직 없음" if self.ref is None else "기준 자세가 오래됨")
            out.update(state=self.state, reason=self.reason, alarm=False)
            self.last = out
            return out
        S = self.ref[1]
        hip_v = vy / S if vy is not None else None
        hip_drop = (hp[1] - self.ref[0]) / S
        out["hip_v"], out["hip_drop"] = hip_v, hip_drop
        if hip_v is not None and hip_v >= p["v_fall"]:
            fresh = self.last_descent is None or t - self.last_descent > p["window"]
            self._peak_v = hip_v if fresh else max(self._peak_v, hip_v)
            self.last_descent = t
        low = hip_drop >= p["low_drop"]
        if low:
            self.low_since = self.low_since if self.low_since is not None else t
        else:
            self.low_since = None
        lying = posture_label == "LYING"
        self.lying_since = (self.lying_since if self.lying_since is not None else t) if (lying and low) else None
        upright = posture_label == "STAND" and not low
        self.upright_since = (self.upright_since if self.upright_since is not None else t) if upright else None
        low_s = t - self.low_since if self.low_since is not None else 0.0
        lying_s = t - self.lying_since if self.lying_since is not None else 0.0
        out["low_s"], out["lying_s"] = low_s, lying_s
        recent_descent = self.last_descent is not None and self.low_since is not None and \
            self.last_descent >= self.low_since - p["window"]
        # ---- 상태 전이
        st = self.state
        if st in ("FALL", "LYING_LONG", "DESCENT") and self.upright_since is not None and t - self.upright_since >= p["recover"]:
            self._set("RECOVERED", t, "서기 자세 %.1f초 유지 → 정상 복귀" % (t - self.upright_since))
            self.alarm_t = None
            self.last_descent = None
            self.events.append((t, "RECOVERED", ""))
        elif st == "FALL":
            self.reason = ("낙상 의심 유지 (바닥 높이 %.1f초)" % low_s) if low else "낙상 의심 유지 (정상 복귀 확인 전)"
        elif recent_descent and low_s >= p["dwell"]:
            self._set("FALL", t, "급하강 %.2f몸통/초(기준 %.2f) 후 바닥 높이(골반 하강 %.2f, 기준 %.2f) %.1f초 유지" % (
                self._peak_v, p["v_fall"], hip_drop, p["low_drop"], low_s))
            self.alarm_t = t
            self.events.append((t, "FALL", self.reason))
        elif recent_descent and low:
            self._set("DESCENT", t, "급하강 후 바닥 높이 %.1f초 (낙상 의심 기준 %.1f초)" % (low_s, p["dwell"]))
        elif lying_s >= p["lying_long"]:
            if st != "LYING_LONG":
                self.events.append((t, "LYING_LONG", ""))
            self._set("LYING_LONG", t, "급하강 없이 바닥 높이에서 누운 자세 %.0f초" % lying_s)
        elif st == "LYING_LONG" and low:
            self.reason = "누움 지속 (바닥 높이 %.0f초)" % low_s
        elif st == "RECOVERED" and t - self.since < 5.0:
            pass
        else:
            self._set("NORMAL", t, "낙상 조건 없음 (골반 하강 %.2f, 하강 속도 %s)" % (
                hip_drop, "-" if hip_v is None else "%.2f" % hip_v))
        out.update(state=self.state, reason=self.reason, alarm=self.state == "FALL")
        self.last = out
        return out

    def _set(self, st, t, reason):
        if st != self.state:
            self.state, self.since = st, t
        self.reason = reason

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
