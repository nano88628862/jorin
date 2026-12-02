# -*- coding: utf-8 -*-
"""
가상 젯슨 시뮬레이터 — 젯슨 없이 노트북/조원 PC에서 관제 시스템 전체를 테스트.

실제 젯슨과 '똑같은' AlertClient 를 사용하므로, 여기서 되면 젯슨에서도 된다.

실행:
    python tools/simulate_device.py                          (같은 PC 서버, room-101)
    python tools/simulate_device.py --server http://172.20.177.47:8000 --device room-102
"""
import argparse
import logging
import os
import random
import struct
import sys
import threading
import time
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "jetson"))
from alert_client import AlertClient  # noqa: E402


# ---------------------------------------------------------------- 가짜 스냅샷 (PNG, 표준 라이브러리만)
def make_png(fallen):
    w, h = 320, 240
    px = [[(28, 32, 40)] * w for _ in range(h)]

    def rect(x0, y0, x1, y1, c):
        for y in range(max(0, y0), min(h, y1)):
            row = px[y]
            for x in range(max(0, x0), min(w, x1)):
                row[x] = c

    rect(0, 170, w, h, (60, 52, 44))            # 바닥
    rect(220, 120, 310, 175, (90, 110, 140))    # 침대
    skin, shirt, pants = (230, 190, 160), (200, 70, 70), (50, 70, 120)
    if fallen:   # 바닥에 누운 사람
        rect(60, 172, 76, 188, skin)
        rect(76, 174, 130, 188, shirt)
        rect(130, 176, 175, 188, pants)
        box = (52, 164, 184, 196)
    else:        # 서 있는 사람
        rect(112, 60, 128, 78, skin)
        rect(106, 78, 134, 125, shirt)
        rect(108, 125, 132, 172, pants)
        box = (100, 54, 140, 176)
    g = (60, 220, 90)  # YOLO 바운딩박스 흉내
    x0, y0, x1, y1 = box
    rect(x0, y0, x1, y0 + 2, g); rect(x0, y1 - 2, x1, y1, g)
    rect(x0, y0, x0 + 2, y1, g); rect(x1 - 2, y0, x1, y1, g)

    raw = b"".join(b"\x00" + bytes(c for p in row for c in p) for row in px)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


# ---------------------------------------------------------------- 가상 센서 상태
class FakeSensors(object):
    def __init__(self):
        self.mode = "normal"   # normal | fallen | vital
        self.lock = threading.Lock()

    def read(self):
        with self.lock:
            mode = self.mode
        if mode == "fallen":
            return dict(hr=random.randint(98, 112), br=random.randint(22, 28), person_state="fallen")
        if mode == "vital":
            return dict(hr=random.randint(32, 38), br=random.randint(0, 3), person_state="lying")
        return dict(hr=random.randint(66, 78), br=random.randint(13, 18),
                    person_state=random.choice(["standing", "standing", "sitting"]))


def make_client(args):
    return AlertClient(args.server, args.device, api_key=args.api_key, cooldown_sec=3,
                       queue_file="sim_pending_%s.jsonl" % args.device).start()


def status_loop(state):
    while not state["quit"]:
        c = state["client"]
        if c is not None:
            s = state["sensors"].read()
            c.update_status(camera_ok=True, radar_ok=True, fps=round(random.uniform(11, 14), 1), **s)
        time.sleep(1)


def fire(state, etype):
    c, sensors = state["client"], state["sensors"]
    if c is None:
        print("  (연결 끊긴 상태 — 이벤트는 대기열에 쌓였다가 재연결 시 전송됨)")
        c = state["paused_client"]
    if etype == "FALL":
        with sensors.lock:
            sensors.mode = "fallen"
        s = sensors.read()
        c.send_event("FALL", "CRITICAL", confidence=round(random.uniform(0.82, 0.97), 2),
                     vitals={"hr": s["hr"], "br": s["br"]}, message="카메라 쓰러짐 3초 지속",
                     snapshot=make_png(True), force=True)
    elif etype == "VITAL_ABNORMAL":
        with sensors.lock:
            sensors.mode = "vital"
        s = sensors.read()
        c.send_event("VITAL_ABNORMAL", "CRITICAL", vitals={"hr": s["hr"], "br": s["br"]},
                     message="호흡 %d회/분 · 심박 %dbpm, 10초 지속" % (s["br"], s["hr"]),
                     snapshot=make_png(True), force=True)
    elif etype == "NO_MOTION":
        c.send_event("NO_MOTION", "WARNING", message="5분간 움직임 없음", force=True)
    elif etype == "MANUAL":
        c.send_event("MANUAL", "CRITICAL", message="거주자 비상버튼 호출", snapshot=make_png(False), force=True)


MENU = """
---------------- 가상 기기 [{dev}] ----------------
 1  낙상 발생          2  바이탈 이상 (호흡 정지)
 3  장시간 무동작      4  수동 비상호출
 n  정상 상태로 복귀
 d  연결 끊기 (기기 오프라인 테스트)   c  다시 연결
 q  종료
---------------------------------------------------"""


def interactive(state, args):
    print(MENU.format(dev=args.device))
    while True:
        try:
            cmd = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            cmd = "q"
        if cmd == "1":
            fire(state, "FALL"); print("  낙상 이벤트 전송")
        elif cmd == "2":
            fire(state, "VITAL_ABNORMAL"); print("  바이탈 이상 이벤트 전송")
        elif cmd == "3":
            fire(state, "NO_MOTION"); print("  무동작 이벤트 전송")
        elif cmd == "4":
            fire(state, "MANUAL"); print("  수동 호출 전송")
        elif cmd == "n":
            with state["sensors"].lock:
                state["sensors"].mode = "normal"
            print("  정상 상태")
        elif cmd == "d" and state["client"] is not None:
            state["client"].stop()
            state["paused_client"], state["client"] = state["client"], None
            print("  하트비트 중지 — 약 15초 뒤 대시보드에 '기기 연결 끊김' 알람")
        elif cmd == "c" and state["client"] is None:
            state["client"] = make_client(args)
            print("  재연결")
        elif cmd == "q":
            break
        elif cmd:
            print(MENU.format(dev=args.device))


def auto(state, seconds):
    """비대화형 테스트: 정상 → 낙상 → 정상 → 바이탈 이상."""
    plan = [(3, "FALL"), (8, "VITAL_ABNORMAL")]
    t0 = time.time()
    for at, etype in plan:
        time.sleep(max(0, at - (time.time() - t0)))
        fire(state, etype)
        print("auto: %s 전송" % etype, flush=True)
    time.sleep(max(0, seconds - (time.time() - t0)))


def main():
    ap = argparse.ArgumentParser(description="가상 젯슨 시뮬레이터")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--device", default="room-101")
    ap.add_argument("--api-key")
    ap.add_argument("--auto", type=int, metavar="SEC", help="자동 시나리오 실행 후 SEC초 뒤 종료")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    state = {"client": make_client(args), "paused_client": None, "sensors": FakeSensors(), "quit": False}
    t = threading.Thread(target=status_loop, args=(state,))
    t.daemon = True
    t.start()
    try:
        if args.auto:
            auto(state, args.auto)
        else:
            interactive(state, args)
    finally:
        state["quit"] = True
        if state["client"]:
            state["client"].stop()


if __name__ == "__main__":
    main()
