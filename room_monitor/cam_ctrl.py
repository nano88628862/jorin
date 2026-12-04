"""카메라 줌·팬·틸트 제어 (2026-12-04 추가). C920 디지털 줌: zoom_absolute 100~500 (1~5배).
서버가 카메라를 잡고 있어도 동작하도록 v4l2-ctl 로 설정한다 (UVC 제어는 스트리밍 중에도 가능).
pan/tilt 는 디지털 줌으로 잘린 영역을 옮기는 것이라 zoom=100 일 때는 화면이 바뀌지 않는다.
주의: 줌을 바꾸면 화면 픽셀 좌표가 바뀌므로 바닥 영역(ROI)·키포인트 크기 기준이 달라진다.
"""
import re, subprocess

CTRLS = {"zoom": "zoom_absolute", "pan": "pan_absolute", "tilt": "tilt_absolute"}
_RE = re.compile(r"^\s*(\w+)\s+0x[0-9a-f]+\s+\(int\)\s*:\s*min=(-?\d+) max=(-?\d+) step=(\d+) default=(-?\d+) value=(-?\d+)")


def get(dev):
    """{'zoom': {'value','min','max','step','default'}, ...}. 실패하면 {'error': ...}."""
    try:
        out = subprocess.run(["v4l2-ctl", "-d", dev, "--list-ctrls"], capture_output=True, text=True, timeout=3).stdout
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    found = {}
    for line in out.splitlines():
        m = _RE.match(line)
        if m:
            found[m.group(1)] = dict(zip(("min", "max", "step", "default", "value"), map(int, m.groups()[1:])))
    res = {k: found[v] for k, v in CTRLS.items() if v in found}
    return res or {"error": "줌 제어를 지원하지 않는 카메라"}


def set_(dev, **vals):
    """vals: zoom/pan/tilt 정수. 범위·step 에 맞춰 보정한 뒤 설정하고, 실제 값을 다시 읽어 돌려준다."""
    cur = get(dev)
    if "error" in cur:
        return {"ok": False, "msg": cur["error"]}
    args = []
    for k, v in vals.items():
        if k not in cur or v is None:
            continue
        c = cur[k]
        v = max(c["min"], min(c["max"], int(round(float(v)))))
        if c["step"] > 1:
            v = c["min"] + round((v - c["min"]) / c["step"]) * c["step"]
        args.append(f"{CTRLS[k]}={v}")
    if not args:
        return {"ok": False, "msg": "바꿀 값이 없음"}
    r = subprocess.run(["v4l2-ctl", "-d", dev, "-c", ",".join(args)], capture_output=True, text=True, timeout=3)
    if r.returncode:
        return {"ok": False, "msg": (r.stderr or r.stdout).strip()[:300]}
    return {"ok": True, "ctrl": get(dev)}


def values(dev):
    """meta 기록용 간단한 값: {'zoom': 100, 'pan': 0, 'tilt': 0} (실패 시 None)."""
    c = get(dev)
    return None if "error" in c else {k: v["value"] for k, v in c.items()}
