"""실시간 Random Forest (슬라이딩 윈도우) — 낙상 판단 v2 상태 머신의 보조 판단.

특징값은 매 프레임 '지금까지'의 신호만으로 계산한다(최근 2~5초, 미래 프레임 없음).
입력 신호는 fall_detector.FallDetector 의 출력(기준 자세 대비 골반·머리 하강, 박스 비율, 속도, 자세, 바닥 높이·누움 시간)
+ 관절 신뢰도·박스 가로세로비. 오프라인 학습(analysis/train_rf.py)과 실시간(pose_stream.py)이 이 파일을 같이 쓴다.
모델: numpy 로 구현한 Random Forest (scikit-learn 미설치, 환경 변경 금지). 트리를 JSON 으로 저장(models/fall_rf_*.json).
출력은 '낙상형 창'인지에 대한 트리 투표 비율이며 낙상 발생 확률이 아니다(화면에는 판단 결과만 표시).
"""
import json, math, os
from collections import deque

import numpy as np

FEATURES = ["hip_drop", "head_drop", "box_ratio", "torso", "lying", "sit_like", "max_v2", "max_v5",
            "drop_rise3", "torso_rise2", "low_s", "lie_s", "since_desc", "kconf", "box_ar", "knee"]
HERE = os.path.dirname(os.path.abspath(__file__))
ACTIVE = os.path.join(HERE, "cfg", "fall_model.json")   # {"model": "models/fall_rf_XXXX.json", "enabled": true, ...}


class Window:
    """최근 신호 버퍼 → 특징 벡터. update() 는 매 프레임(관절 있는 프레임) 호출."""

    def __init__(self):
        self.h = deque()      # (t, hip_v, hip_drop, torso)
        self.last_desc = None

    def reset(self):
        self.h.clear()
        self.last_desc = None

    def update(self, t, out, kpts=None, box=None):
        hv, hd, td = out.get("hip_v"), out.get("hip_drop"), out.get("torso_deg")
        self.h.append((t, hv, hd, td))
        while self.h and t - self.h[0][0] > 5.0:
            self.h.popleft()
        if hv is not None and hv >= 0.8:
            self.last_desc = t
        nan = float("nan")
        f = lambda v: nan if v is None else float(v)
        win = lambda s: [x for x in self.h if t - x[0] <= s]
        mx = lambda xs: max(xs) if xs else nan
        mn = lambda xs: min(xs) if xs else nan
        v2 = [x[1] for x in win(2.0) if x[1] is not None]
        v5 = [x[1] for x in self.h if x[1] is not None]
        d3 = [x[2] for x in win(3.0) if x[2] is not None]
        t2 = [x[3] for x in win(2.0) if x[3] is not None]
        kconf = nan
        if kpts is not None:
            kconf = sum(p[2] for p in kpts) / len(kpts)
        ar = nan
        if box is not None and box[3] - box[1] > 1:
            ar = (box[2] - box[0]) / (box[3] - box[1])
        pos = out.get("posture")
        return [f(hd), f(out.get("head_drop")), f(out.get("box_ratio")), f(td), 1.0 if pos == "LYING" else 0.0,
                1.0 if pos in ("SIT", "SQUAT") else 0.0, mx(v2), mx(v5),
                (f(hd) - mn(d3)) if d3 and hd is not None else nan, (f(td) - mn(t2)) if t2 and td is not None else nan,
                f(out.get("low_s")), min(f(out.get("lie_s")) if out.get("lie_s") is not None else 0.0, 30.0),
                min(t - self.last_desc, 30.0) if self.last_desc is not None else 30.0, kconf, ar, f(out.get("knee_deg"))]


# ------------------------------------------------------------------ Random Forest (numpy)
def _gini(y, w):
    s = w.sum()
    if s <= 0:
        return 0.0
    p = (w * y).sum() / s
    return 2 * p * (1 - p)


def _build(X, y, w, depth, md, ml, mf, rng):
    if depth >= md or len(y) < 2 * ml or y.min() == y.max():
        return float((w * y).sum() / max(w.sum(), 1e-9))
    best = None
    for j in rng.choice(X.shape[1], mf, replace=False):
        xs = X[:, j]
        for thr in np.unique(np.percentile(xs, np.linspace(5, 95, 13))):
            L = xs <= thr
            nl, nr = L.sum(), (~L).sum()
            if nl < ml or nr < ml:
                continue
            g = (w[L].sum() * _gini(y[L], w[L]) + w[~L].sum() * _gini(y[~L], w[~L])) / w.sum()
            if best is None or g < best[0]:
                best = (g, int(j), float(thr), L)
    if best is None:
        return float((w * y).sum() / max(w.sum(), 1e-9))
    _, j, thr, L = best
    return [j, thr, _build(X[L], y[L], w[L], depth + 1, md, ml, mf, rng), _build(X[~L], y[~L], w[~L], depth + 1, md, ml, mf, rng)]


class RF:
    def __init__(self, n_trees=100, max_depth=6, min_leaf=5, balanced=True, seed=0):
        self.cfg = dict(n_trees=n_trees, max_depth=max_depth, min_leaf=min_leaf, balanced=balanced, seed=seed)
        self.trees, self.med = [], None

    def fit(self, X, y):
        rng = np.random.default_rng(self.cfg["seed"])
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.med = np.nanmedian(X, 0)
        self.med = np.where(np.isfinite(self.med), self.med, 0.0)
        X = np.where(np.isfinite(X), X, self.med)
        w = np.ones(len(y))
        if self.cfg["balanced"] and 0 < y.sum() < len(y):   # 클래스 불균형 보정 (양·음성 총 가중치 같게)
            w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        mf = max(1, int(math.sqrt(X.shape[1])))
        self.trees = []
        for _ in range(self.cfg["n_trees"]):
            b = rng.integers(0, len(y), len(y))
            self.trees.append(_build(X[b], y[b], w[b], 0, self.cfg["max_depth"], self.cfg["min_leaf"], mf, rng))
        return self

    def vote(self, x):
        """한 샘플의 트리 투표 비율(0~1). 확률로 해석하지 않는다."""
        x = [v if (v == v and v is not None) else m for v, m in zip(x, self.med)]
        s = 0.0
        for node in self.trees:
            while isinstance(node, list):
                node = node[2] if x[node[0]] <= node[1] else node[3]
            s += node
        return s / len(self.trees)

    def votes(self, X):
        return np.array([self.vote(list(r)) for r in np.asarray(X, float)])

    def to_json(self, meta):
        return dict(meta, features=FEATURES, cfg=self.cfg, median=[float(v) for v in self.med], trees=self.trees)

    @classmethod
    def from_json(cls, d):
        m = cls(**{k: d["cfg"][k] for k in ("n_trees", "max_depth", "min_leaf", "balanced", "seed")})
        assert d["features"] == FEATURES, "특징 목록이 다른 모델"
        m.trees, m.med = d["trees"], np.array(d["median"], float)
        m.meta = {k: v for k, v in d.items() if k not in ("trees", "median")}
        return m


def load_active():
    """cfg/fall_model.json 이 가리키는 모델 (enabled 일 때만). 없으면 None → v2 상태 머신만 사용."""
    try:
        a = json.load(open(ACTIVE))
        if not a.get("enabled"):
            return None, a
        m = RF.from_json(json.load(open(os.path.join(HERE, a["model"]))))
        return m, a
    except (OSError, ValueError, KeyError, AssertionError):
        return None, {}
