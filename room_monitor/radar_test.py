#!/usr/bin/env python3
"""IWR6843ISK 연결 테스트: CLI 포트로 cfg 전송 → 데이터 포트에서 매직워드/프레임 번호 확인.
사용: python3 radar_test.py [--cli PORT] [--data PORT] [--cfg FILE] [--frames N]
"""
import argparse, glob, struct, sys, time
import serial

MAGIC = bytes([0x02, 0x01, 0x04, 0x03, 0x06, 0x05, 0x08, 0x07])
HDR = struct.Struct("<8sIIIIIIII")  # magic, version, totalLen, platform, frameNum, cpuCycles, numObj, numTLV, subFrame


def autodetect():
    # ISK 단독(CP2105): ttyUSB0=CLI(Enhanced), ttyUSB1=Data / ICBOOST(XDS110): ttyACM0=CLI, ttyACM1=Data
    for pat in ("/dev/ttyUSB*", "/dev/ttyACM*"):
        ports = sorted(glob.glob(pat))
        if len(ports) >= 2:
            return ports[0], ports[1]
    sys.exit("레이더 시리얼 포트 2개를 찾지 못했습니다 (/dev/ttyUSB*, /dev/ttyACM*). 케이블/전원 확인.")


def send_cfg(cli, path):
    """cfg 전송. 하나라도 실패하면 sensorStart를 보내지 않고 False 반환 (보드 멈춤 방지)."""
    failed = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        if line.startswith("sensorStart") and failed:
            print(f"\n실패한 명령 {len(failed)}개 → sensorStart 보내지 않음 (보드 멈춤 방지)")
            return False
        cli.write((line + "\n").encode())
        time.sleep(0.03)
        resp = cli.read(cli.in_waiting or 1).decode(errors="ignore")
        t0 = time.time()
        while "Done" not in resp and "Error" not in resp and time.time() - t0 < 1.0:
            resp += cli.read(cli.in_waiting or 1).decode(errors="ignore")
        bad = "Error" in resp or "not recognized" in resp
        status = "ERR" if bad else ("OK " if "Done" in resp else "?? ")
        if bad:
            failed.append(line)
        print(f"[{status}] {line}" + ("" if status == "OK " else f"   <- {resp.strip()!r}"))
    return not failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli"); ap.add_argument("--data")
    ap.add_argument("--cfg", default="cfg/iwr6843isk_oob_3d.cfg")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=10.0)
    a = ap.parse_args()
    cli_p, data_p = (a.cli, a.data) if a.cli and a.data else autodetect()
    print(f"CLI={cli_p} (115200)  DATA={data_p} (921600)")

    cli = serial.Serial(cli_p, 115200, timeout=0.1)
    data = serial.Serial(data_p, 921600, timeout=0.1)
    data.reset_input_buffer()
    if not send_cfg(cli, a.cfg):
        sys.exit(2)

    buf, got, t0 = b"", 0, time.time()
    while got < a.frames and time.time() - t0 < a.timeout:
        buf += data.read(4096)
        while True:
            i = buf.find(MAGIC)
            if i < 0:
                buf = buf[-7:]; break
            buf = buf[i:]
            if len(buf) < HDR.size:
                break
            _, ver, tot, plat, fn, _, nobj, ntlv, _ = HDR.unpack_from(buf)
            if len(buf) < tot:
                break
            got += 1
            types, tracks, off = [], [], HDR.size
            for _ in range(ntlv):
                if off + 8 > tot:
                    break
                t, ln = struct.unpack_from("<II", buf, off)
                types.append(t)
                if t == 1010:  # 3D People Tracking 트랙 리스트: tid + pos/vel/acc(9f) + ec(16f) + g + conf = 112B
                    for k in range((ln) // 112):
                        tid, x, y, z, vx, vy, vz = struct.unpack_from("<I6f", buf, off + 8 + k * 112)
                        tracks.append(f"id{tid}({x:+.2f},{y:.2f},{z:.2f})m v={(vx*vx+vy*vy+vz*vz)**0.5:.2f}")
                off += 8 + ln
            print(f"magic OK  frame={fn:6d}  len={tot:5d}  pts={nobj:3d}  tlv={types}" + (f"  tracks: {' '.join(tracks)}" if tracks else ""))
            buf = buf[tot:]
    # 주의: 이 People Tracking 펌웨어는 실행 중 sensorStop을 받으면 멈춤 → 보내지 않음.
    # 설정을 바꾸려면 보드 리셋(NRST) 후 cfg를 다시 보낼 것.
    print(f"\n수신 프레임 {got}개" + ("" if got else " — 데이터 포트에 패킷 없음 (포트 순서/펌웨어/cfg 확인)"))
    sys.exit(0 if got else 1)


if __name__ == "__main__":
    main()
