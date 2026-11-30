"""1차 자세 판단 (규칙 기반, YOLO Pose 17관절 → STAND/SIT/SQUAT/BEND/LYING/UNKNOWN).

이미지 좌표(y는 아래로 증가) 기준 특징값:
  torso_deg  어깨중점→골반중점 선이 수직에서 벌어진 각도 (0=곧게 섬, 90=수평)
  knee_deg   골반-무릎-발목 각도 (180=다리 펴짐, 90=직각으로 굽힘)
  thigh_r    (무릎y - 골반y) / 몸통길이  : 서면 ~1, 의자에 앉으면 작아짐(허벅지가 카메라 쪽/수평)
  hipank_r   (발목y - 골반y) / 몸통길이  : 서면 ~1.7, 의자 ~1, 쪼그려 앉으면 작아짐
  head_low   코가 어깨보다 아래 (앞으로 숙임/누움 단서)
  box_ar     박스 가로/세로
임계값은 아직 일반값이며, 라벨 녹화 후 조정 예정.
"""
import math
from collections import Counter, deque

KP_THR = 0.5
NOSE, LSH, RSH, LHIP, RHIP, LKNE, RKNE, LANK, RANK = 0, 5, 6, 11, 12, 13, 14, 15, 16

# 임계값 (한곳에 모아 두고 나중에 튜닝)
T = dict(
    lying_torso=60,     # 몸통이 이 각도 이상 누우면 LYING
    lying_ar=1.3,       # 박스가 이만큼 가로로 길고
    lying_ar_torso=40,  #   몸통도 이 각도 이상이면 LYING
    bend_torso=35,      # 몸통 기울기 이 이상 + 다리 펴짐 → BEND
    leg_straight=145,   # 무릎각 이 이상이면 다리 펴짐
    knee_bent=115,      # 무릎각 이 이하이면 굽힘
    thigh_stand=0.6,    # thigh_r 이 이상이면 허벅지가 수직(서 있음)
    hipank_squat=0.75,  # hipank_r 이 이하이면 엉덩이가 발목 가까이(쪼그려 앉기)
    squat_lean=12,      # 발목이 가려졌을 때: 허벅지 접힘 + 몸통이 이만큼 앞으로 기울면 SQUAT 추정
)                       #   (녹화본: 의자 앉기 1~4°, 쪼그려 앉기 15~19°)

LABEL_KO = {"STAND": "서기", "SIT": "앉기", "SQUAT": "쪼그려 앉기", "BEND": "허리 숙이기",
            "LYING": "눕기", "UNKNOWN": "판단 보류"}


def _mid(k, i, j):
    """두 관절 중 보이는 것들의 평균. 둘 다 안 보이면 None."""
    pts = [k[x][:2] for x in (i, j) if k[x][2] >= KP_THR]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def _angle(a, b, c):
    """b에서 a, c로 가는 두 벡터 사이 각도(도)."""
    v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    n = math.hypot(*v1) * math.hypot(*v2)
    if n < 1e-6:
        return None
    return math.degrees(math.acos(max(-1, min(1, (v1[0] * v2[0] + v1[1] * v2[1]) / n))))


def features(kpts, box):
    """kpts: [[x,y,conf]*17], box: [x1,y1,x2,y2] → 특징값 dict."""
    k = kpts
    sh, hp = _mid(k, LSH, RSH), _mid(k, LHIP, RHIP)
    kn, an = _mid(k, LKNE, RKNE), _mid(k, LANK, RANK)
    f = {"vis": sum(p[2] >= KP_THR for p in k),
         "box_ar": (box[2] - box[0]) / max(box[3] - box[1], 1e-6)}
    if sh is None or hp is None:
        return f
    dx, dy = hp[0] - sh[0], hp[1] - sh[1]
    L = math.hypot(dx, dy)
    if L < 5:
        return f
    f["torso_deg"] = math.degrees(math.atan2(abs(dx), abs(dy)))
    f["torso_len"] = L
    knees = []
    for h, kk, aa in ((LHIP, LKNE, LANK), (RHIP, RKNE, RANK)):
        if min(k[h][2], k[kk][2], k[aa][2]) >= KP_THR:
            ang = _angle(k[h][:2], k[kk][:2], k[aa][:2])
            if ang is not None:
                knees.append(ang)
    if knees:
        f["knee_deg"] = sum(knees) / len(knees)
    if kn is not None:
        f["thigh_r"] = (kn[1] - hp[1]) / L
    if an is not None:
        f["hipank_r"] = (an[1] - hp[1]) / L
    if k[NOSE][2] >= KP_THR:
        f["head_low"] = k[NOSE][1] > sh[1] + 0.15 * L
    return f


def classify(f):
    """특징값 → (라벨, 근거 문자열)."""
    if "torso_deg" not in f:
        return "UNKNOWN", "shoulder/hip not visible"
    td, ar = f["torso_deg"], f["box_ar"]
    knee, thigh, hipank = f.get("knee_deg"), f.get("thigh_r"), f.get("hipank_r")

    if td >= T["lying_torso"]:
        return "LYING", f"torso {td:.0f}>={T['lying_torso']}"
    if ar >= T["lying_ar"] and td >= T["lying_ar_torso"]:
        return "LYING", f"box_ar {ar:.2f} & torso {td:.0f}"

    legs_straight = (knee is not None and knee >= T["leg_straight"]) or \
                    (knee is None and thigh is not None and thigh >= T["thigh_stand"])
    if td >= T["bend_torso"] and legs_straight:
        return "BEND", f"torso {td:.0f} & legs straight"
    if f.get("head_low") and legs_straight:
        return "BEND", "head below shoulders & legs straight"

    if hipank is not None and hipank <= T["hipank_squat"] and (knee is None or knee <= T["knee_bent"]):
        return "SQUAT", f"hip-ankle {hipank:.2f}<={T['hipank_squat']}"
    if hipank is None and thigh is not None and thigh < T["thigh_stand"] and td >= T["squat_lean"]:
        return "SQUAT", f"(est) thigh {thigh:.2f} & lean {td:.0f}, ankles hidden"
    if thigh is not None and thigh < T["thigh_stand"]:
        return "SIT", f"thigh {thigh:.2f}<{T['thigh_stand']}"
    if knee is not None and knee <= T["knee_bent"]:
        return "SIT", f"knee {knee:.0f}<={T['knee_bent']}"
    if legs_straight:
        return "STAND", f"torso {td:.0f} & legs straight"
    if thigh is None and knee is None:
        return "UNKNOWN", "legs not visible"
    return "STAND", "default (upright torso)"


class Smoother:
    """최근 n프레임 다수결로 깜빡임 억제 (본격적인 시간 안정화는 6단계에서)."""

    def __init__(self, n=10):
        self.q = deque(maxlen=n)

    def __call__(self, label):
        self.q.append(label)
        return Counter(self.q).most_common(1)[0][0]


def pick_main(boxes, confs):
    """판단 대상: 박스 면적이 가장 큰 사람 (추적 ID 고정은 다음 단계)."""
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    return max(range(len(boxes)), key=lambda i: areas[i]) if boxes else None
