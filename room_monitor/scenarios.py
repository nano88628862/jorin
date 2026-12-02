"""촬영 시나리오 정의 (collect.py에서 사용).

라벨은 세 가지로 분리해서 저장한다.
  scenario  : 시나리오 ID (예: fall_left)        → 이 촬영이 '무엇을 모사했는가'
  cls       : 시나리오 분류 (FALL/ADL/PREFALL/POST/BASIC)
  label     : 구간별 '실제 자세' 라벨 (STAND/SIT/LYING/TRANSITION ...) → 타이머 기준의 예정값
  pred      : AI(posture.py) 판단값                → 별도 필드
구간 시간은 안내용 타이머일 뿐이다. 실제 동작이 언제 일어났는지는 촬영자가 표시(M 키)하거나
검토 화면(/review)에서 나중에 수정한 annotations.json 을 기준으로 삼는다.

안전: 실제 낙상·충격·실신·호흡 억제를 유도하지 않는다. 모든 전환 동작은 매트 위에서 천천히,
무릎이나 손을 먼저 짚는 통제된 방식으로 한다.
"""

# 실제 자세 라벨 (구간 정답). posture.py가 판단하는 것은 앞의 5개뿐이다.
POSTURES = {
    "STAND": "서기", "SIT": "의자 앉기", "SQUAT": "쪼그려 앉기", "BEND": "허리 숙이기", "LYING": "눕기",
    "FLOOR_SIT": "바닥 앉기", "PRONE": "엎드림/플랭크", "WALK": "걷기", "TRANSITION": "자세 전환 중",
    "OTHER": "기타 동작",
}
PRED_LABELS = {"STAND", "SIT", "SQUAT", "BEND", "LYING"}   # 자동판단 일치율을 계산할 수 있는 라벨

CATEGORIES = {
    "basic":   {"name": "기본 자세",          "cls": "BASIC"},
    "fall":    {"name": "낙상 모사",          "cls": "FALL"},
    "adl":     {"name": "정상 행동·오탐 검증", "cls": "ADL"},
    "prefall": {"name": "낙상 전 징후",        "cls": "PREFALL"},
    "post":    {"name": "낙상 이후·레이더 시험", "cls": "POST"},
}

MAT = "반드시 매트 위에서, 무릎이나 손을 먼저 짚고 천천히 하세요. 세게 넘어지지 마세요."


def _s(id, cat, name, guide, segs, prep=8, safety=""):
    """segs: [(구간이름, 초, 실제자세라벨, 화면/음성 안내)]"""
    return dict(id=id, cat=cat, cls=CATEGORIES[cat]["cls"], name=name, guide=guide, safety=safety,
                segs=[dict(seg="prep", dur=prep, label=None, cue=guide)] +
                     [dict(seg=a, dur=b, label=c, cue=d) for a, b, c, d in segs])


# ---- A. 낙상 모사: 정상 자세 유지 → 안전한 자세 전환 → 누운(주저앉은) 상태 유지 (20~25초)
FALL = [
    _s("fall_forward", "fall", "앞으로 넘어지기", "매트 앞에 카메라를 보고 서세요.",
       [("normal", 5, "STAND", "그대로 서 있으세요"),
        ("transition", 6, "TRANSITION", "무릎을 꿇고 손을 짚으며 앞으로 천천히 엎드리세요"),
        ("after", 10, "LYING", "엎드린 채 움직이지 마세요")], safety=MAT),
    _s("fall_left", "fall", "왼쪽으로 쓰러지기", "매트 가운데에 서세요.",
       [("normal", 5, "STAND", "그대로 서 있으세요"),
        ("transition", 6, "TRANSITION", "무릎을 꿇고 왼쪽 팔을 짚으며 왼쪽으로 천천히 누우세요"),
        ("after", 10, "LYING", "누운 채 움직이지 마세요")], safety=MAT),
    _s("fall_right", "fall", "오른쪽으로 쓰러지기", "매트 가운데에 서세요.",
       [("normal", 5, "STAND", "그대로 서 있으세요"),
        ("transition", 6, "TRANSITION", "무릎을 꿇고 오른쪽 팔을 짚으며 오른쪽으로 천천히 누우세요"),
        ("after", 10, "LYING", "누운 채 움직이지 마세요")], safety=MAT),
    _s("fall_backward", "fall", "뒤로 넘어지기", "매트 앞쪽 끝에 매트를 등지고 서세요.",
       [("normal", 5, "STAND", "그대로 서 있으세요"),
        ("transition", 6, "TRANSITION", "쪼그려 앉아 엉덩이를 먼저 대고, 뒤로 천천히 누우세요"),
        ("after", 10, "LYING", "누운 채 움직이지 마세요")], safety=MAT + " 머리를 바닥에 부딪히지 않게 턱을 당기세요."),
    _s("chair_to_floor", "fall", "의자에서 바닥으로", "매트 옆 의자에 앉으세요.",
       [("normal", 5, "SIT", "의자에 앉아 있으세요"),
        ("transition", 6, "TRANSITION", "의자에서 미끄러지듯 천천히 매트로 내려가세요"),
        ("after", 10, "LYING", "매트 위에 누운 채 움직이지 마세요")], safety=MAT),
    _s("standup_collapse", "fall", "일어서다 주저앉기", "매트 위 의자에 앉으세요.",
       [("normal", 4, "SIT", "의자에 앉아 있으세요"),
        ("transition", 7, "TRANSITION", "일어서다가 힘이 빠진 듯 천천히 매트에 주저앉으세요"),
        ("after", 10, "FLOOR_SIT", "바닥에 앉은 채 움직이지 마세요")], safety=MAT),
    _s("push_fall", "fall", "외부 충격 모사", "매트 가운데에 서세요. 실제로 밀지 않습니다.",
       [("normal", 5, "STAND", "그대로 서 있으세요"),
        ("transition", 6, "TRANSITION", "밀린 듯 한 발을 옆으로 딛고, 무릎을 꿇으며 천천히 옆으로 누우세요"),
        ("after", 10, "LYING", "누운 채 움직이지 마세요")], safety=MAT + " 다른 사람이 실제로 밀거나 당기지 않습니다."),
    _s("wall_slide", "fall", "벽 짚고 주저앉기", "벽 옆, 매트 위에 서서 한 손으로 벽을 짚으세요.",
       [("normal", 5, "STAND", "벽을 짚고 서 있으세요"),
        ("transition", 6, "TRANSITION", "벽을 짚은 채 천천히 미끄러지며 주저앉으세요"),
        ("after", 10, "FLOOR_SIT", "바닥에 앉은 채 움직이지 마세요")], safety=MAT),
    # 2026-12-02 추가 (새 버전): 주저앉은 뒤 쓰러져 누움까지. 기존 standup_collapse·wall_slide(앉은 채 끝)는 그대로 유지·비교용.
    _s("standup_collapse_to_lying", "fall", "일어서다 주저앉은 뒤 쓰러짐", "매트 위(또는 매트 바로 옆) 의자에 앉으세요.",
       [("normal", 4, "SIT", "의자에 앉아 있으세요"),
        ("transition", 6, "TRANSITION", "일어서려다 균형을 잃은 듯 손을 짚으며 매트에 털썩 주저앉으세요"),
        ("sit", 3, "FLOOR_SIT", "주저앉은 채 잠깐 있으세요"),
        ("transition2", 5, "TRANSITION", "그대로 옆이나 뒤로 천천히 쓰러져 누우세요 (뒤로는 턱을 당기세요)"),
        ("after", 10, "LYING", "누운 채 움직이지 마세요")], prep=10, safety=MAT + " 털썩 앉을 때도 손을 먼저 짚고 엉덩이로 천천히."),
    _s("wall_slide_to_lying", "fall", "벽 짚고 주저앉은 뒤 쓰러짐", "벽 옆, 매트 위에 서서 한 손으로 벽을 짚으세요.",
       [("normal", 5, "STAND", "벽을 짚고 서 있으세요"),
        ("transition", 6, "TRANSITION", "벽을 짚은 채 무릎을 굽히며 매트에 털썩 주저앉으세요"),
        ("sit", 3, "FLOOR_SIT", "주저앉은 채 잠깐 있으세요"),
        ("transition2", 4, "TRANSITION", "옆으로 천천히 쓰러져 누우세요"),
        ("after", 10, "LYING", "누운 채 움직이지 마세요")], safety=MAT),
]

# ---- B. 정상 행동 · 오탐 검증 (10~20초)
ADL = [
    _s("floor_sit", "adl", "바닥에 일부러 앉기", "매트 위에 서세요.",
       [("normal", 3, "STAND", "서 있으세요"), ("transition", 4, "TRANSITION", "편하게 바닥에 앉으세요"),
        ("after", 8, "FLOOR_SIT", "앉은 채 편하게 계세요")], prep=6),
    _s("floor_lie", "adl", "바닥에 일부러 눕기", "매트 위에 서세요.",
       [("normal", 3, "STAND", "서 있으세요"), ("transition", 5, "TRANSITION", "앉았다가 편하게 누우세요"),
        ("after", 8, "LYING", "편하게 누워 계세요")], prep=6),
    _s("pick_up", "adl", "물건 줍기", "바닥에 작은 물건을 두고 그 앞에 서세요.",
       [("normal", 3, "STAND", "서 있으세요"), ("action", 5, "BEND", "허리를 숙여 물건을 주우세요"),
        ("after", 4, "STAND", "물건을 들고 서 있으세요")], prep=6),
    _s("tie_shoes", "adl", "쪼그려 신발끈 묶기", "카메라를 보고 서세요.",
       [("normal", 3, "STAND", "서 있으세요"), ("action", 10, "SQUAT", "쪼그려 앉아 신발끈을 묶으세요"),
        ("after", 3, "STAND", "일어나 서세요")], prep=6),
    _s("plop_sit", "adl", "의자에 털썩 앉기", "의자 앞에 서세요.",
       [("normal", 4, "STAND", "서 있으세요"), ("transition", 2, "TRANSITION", "의자에 털썩 앉으세요"),
        ("after", 6, "SIT", "앉은 채 계세요")], prep=6, safety="의자가 뒤로 밀리지 않는지 확인하세요."),
    _s("bed_lie", "adl", "침대·소파에 눕기", "침대나 소파(없으면 붙인 의자) 옆에 서세요.",
       [("normal", 3, "STAND", "서 있으세요"), ("transition", 4, "TRANSITION", "침대나 소파에 앉았다가 누우세요"),
        ("after", 8, "LYING", "편하게 누워 계세요")], prep=8),
    _s("stretching", "adl", "스트레칭", "매트 위에 서세요.",
       [("action", 15, "OTHER", "팔 뻗기, 허리 돌리기, 다리 스트레칭을 자유롭게 하세요")], prep=6),
    _s("pushup_plank", "adl", "팔굽혀펴기·플랭크", "매트 위에 서세요.",
       [("transition", 4, "TRANSITION", "매트에 엎드려 자세를 잡으세요"),
        ("action", 12, "PRONE", "팔굽혀펴기 몇 번 후 플랭크를 유지하세요")], prep=6),
]

# ---- C. 낙상 전 징후 모사 (15~20초)
PREFALL = [
    _s("stagger_walk", "prefall", "비틀거리며 걷기", "화면 한쪽 끝에 서세요.",
       [("action", 16, "WALK", "어지러운 듯 천천히 비틀거리며 화면을 가로질러 걸으세요")], prep=6,
       safety="실제로 넘어지지 않게, 주변에 부딪힐 물건이 없는지 확인하세요."),
    _s("stand_fail", "prefall", "일어서다 다시 앉기", "의자에 앉으세요.",
       [("normal", 4, "SIT", "앉아 있으세요"),
        ("action", 8, "TRANSITION", "일어서려다 힘이 빠진 듯 다시 앉으세요. 두 번 반복하세요"),
        ("after", 4, "SIT", "앉은 채 계세요")], prep=6),
    _s("wall_lean", "prefall", "벽 짚고 서 있기", "벽 옆에 서세요.",
       [("action", 16, "STAND", "어지러운 듯 한 손으로 벽을 짚고 서 계세요")], prep=6),
    _s("head_hold", "prefall", "머리 짚고 서 있기", "카메라를 보고 서세요.",
       [("action", 16, "STAND", "어지러운 듯 한 손으로 머리를 짚고 서 계세요")], prep=6),
]

# ---- D. 낙상 이후 · 레이더 시험 (30초 / 60초)
POST = [
    _s("lying_move", "post", "누운 상태에서 움직이기", "매트 위에 누우세요.",
       [("action", 30, "LYING", "누운 채로 팔다리를 조금씩 움직이고 몸을 뒤척이세요")], prep=10),
    _s("lying_getup", "post", "누운 상태에서 일어나기", "매트 위에 누우세요.",
       [("before", 10, "LYING", "누운 채 기다리세요"),
        ("transition", 10, "TRANSITION", "천천히 옆으로 돌아 무릎을 짚고 일어나세요"),
        ("after", 10, "STAND", "서 계세요")], prep=10),
    _s("breathe_30", "post", "정상 호흡 30초 눕기", "매트 위에 천장을 보고 누우세요.",
       [("action", 30, "LYING", "평소처럼 편하게 숨 쉬며 가만히 누워 계세요")], prep=10,
       safety="숨을 참거나 일부러 호흡을 바꾸지 마세요."),
    _s("breathe_60", "post", "정상 호흡 60초 눕기", "매트 위에 천장을 보고 누우세요.",
       [("action", 60, "LYING", "평소처럼 편하게 숨 쉬며 가만히 누워 계세요")], prep=10,
       safety="숨을 참거나 일부러 호흡을 바꾸지 마세요."),
]


def _basic():
    """기존 collect.PROTOCOL(12단계)을 같은 형식으로 변환. 구간 이름 prep/hold는 기존과 동일."""
    import collect
    out = []
    for p in collect.PROTOCOL:
        out.append(dict(id=p["id"], cat="basic", cls="BASIC", name=p["name"], view=p["view"], guide=p["guide"],
                        safety=MAT if p["id"] in ("fall", "recover", "lying_side", "lying_toward") else "",
                        kind=p["kind"],
                        segs=[dict(seg="prep", dur=p["prep"], label=None, cue=p["guide"]),
                              dict(seg="hold", dur=p["hold"], label=p["label"],
                                   cue="지금 시작" if p["kind"] == "action" else "그대로 유지하세요")]))
    return out


SCENARIOS = FALL + ADL + PREFALL + POST            # 목표 집계 대상 26개 (2026-12-02: 주저앉은 뒤 쓰러짐 2개 추가)
BY_ID = {s["id"]: s for s in SCENARIOS}
assert len(SCENARIOS) == 26 and len(BY_ID) == 26


def catalog():
    """화면 표시용 목록."""
    rows = []
    for s in _basic() + SCENARIOS:
        rows.append(dict(id=s["id"], cat=s["cat"], cls=s["cls"], name=s["name"],
                         dur=sum(x["dur"] for x in s["segs"] if x["seg"] != "prep"),
                         prep=s["segs"][0]["dur"], counted=s["cat"] != "basic",
                         segs=[[x["seg"], x["dur"], x["label"]] for x in s["segs"][1:]]))
    return rows


def build_plan(plan, ids=None):
    """plan: basic | fall | adl | prefall | post | all | pick (ids 지정)."""
    if plan == "basic":
        return _basic()
    if plan in ("fall", "adl", "prefall", "post"):
        return [s for s in SCENARIOS if s["cat"] == plan]
    if plan == "all":
        return list(SCENARIOS)
    if plan == "pick":
        pool = {s["id"]: s for s in _basic() + SCENARIOS}
        out = [pool[i] for i in (ids or []) if i in pool]
        if out:
            return out
    raise ValueError(f"알 수 없는 촬영 계획: {plan} {ids or ''}")
