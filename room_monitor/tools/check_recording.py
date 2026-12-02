#!/usr/bin/env python3
"""수집 데이터 품질 검사 (읽기 전용, 아무것도 수정하지 않음).
사용: .venv/bin/python tools/check_recording.py recordings/<폴더> [--json]
검사: 영상 재생 가능 여부, 영상 프레임 ↔ 관절 행 대응, 중복 프레임, 실제 시간 ↔ 영상 시간,
      누운 자세 어깨·골반 검출률, 키포인트 누락률, 카메라 끊김 이벤트
"""
import json, os, sys
import cv2


def check(d):
    out, warn = {"dir": d}, []
    kp_path, vid = os.path.join(d, "keypoints.jsonl"), os.path.join(d, "raw.mp4")
    # ---- 영상
    cap = cv2.VideoCapture(vid)
    vn, vfps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    dec = []
    for idx in (0, vn // 2, max(vn - 1, 0)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, _ = cap.read()
        dec.append(bool(ok))
    cap.release()
    out["video"] = {"frames": vn, "fps": round(vfps, 3), "seconds": round(vn / vfps, 2) if vfps else None,
                    "decode_first_mid_last": dec}
    if not all(dec):
        warn.append("영상 일부 프레임을 읽을 수 없음")
    # ---- 관절
    rows = []
    with open(kp_path) as fp:
        for ln, line in enumerate(fp, 1):
            try:
                rows.append(json.loads(line))
            except ValueError:
                warn.append(f"keypoints.jsonl {ln}행 깨짐")
    schema = 2 if rows and "vframe" in rows[0] else 1
    out["schema"], out["kp_rows"] = schema, len(rows)
    if schema == 2:
        vfs = [r["vframe"] for r in rows if r.get("vframe")]
        seqs = [r["cam_seq"] for r in rows]
        out["kp_without_vframe"] = len(rows) - len(vfs)
        out["dup_vframe"] = len(vfs) - len(set(vfs))
        out["dup_cam_seq"] = len(seqs) - len(set(seqs))
        out["vframe_monotonic"] = all(b > a for a, b in zip(vfs, vfs[1:]))
        out["vframe_max_le_video"] = (max(vfs) <= vn) if vfs else None
        out["detected_ratio"] = round(len(set(vfs)) / vn, 3) if vn else None   # 영상 프레임 중 관절이 있는 비율
        # frames.csv: 영상 프레임 ↔ 실제 촬영 시각
        fc = os.path.join(d, "frames.csv")
        ts = []
        if os.path.exists(fc):
            with open(fc) as fp:
                next(fp)
                ts = [float(l.split(",")[2]) for l in fp if l.strip()]
        out["frames_csv_rows"] = len(ts)
        if len(ts) != vn:
            warn.append(f"frames.csv {len(ts)}행 ≠ 영상 {vn}프레임")
        if len(ts) > 1:
            real = ts[-1] - ts[0]
            gaps = [b - a for a, b in zip(ts, ts[1:])]
            out["timing"] = {"real_seconds": round(real, 2), "video_seconds": out["video"]["seconds"],
                             "diff_seconds": round(out["video"]["seconds"] - real - 1 / vfps, 2) if vfps else None,
                             "measured_fps": round((len(ts) - 1) / real, 3),
                             "max_gap_ms": round(1000 * max(gaps)), "gaps_over_100ms": sum(g > 0.1 for g in gaps)}
            if abs(out["timing"]["diff_seconds"] or 0) > max(1.0, 0.02 * real):
                warn.append(f"영상 시간과 실제 시간 차이 {out['timing']['diff_seconds']}초")
        if out["dup_vframe"] or out["dup_cam_seq"]:
            warn.append("중복 프레임 있음")
        if not out["vframe_monotonic"]:
            warn.append("영상 프레임 순서 역전")
    else:
        t = [r["t"] for r in rows]
        real = t[-1] - t[0] if len(t) > 1 else 0
        out["timing"] = {"real_seconds": round(real, 2), "video_seconds": out["video"]["seconds"],
                         "diff_seconds": round(out["video"]["seconds"] - real, 2) if vfps else None,
                         "measured_fps": round((len(t) - 1) / real, 3) if real else None}
        if vn != len(rows):
            warn.append(f"영상 {vn}프레임 ≠ 관절 {len(rows)}행")
        if real and abs(out["timing"]["diff_seconds"]) > max(1.0, 0.02 * real):
            warn.append(f"(구버전) 영상 시간과 실제 시간 차이 {out['timing']['diff_seconds']}초 (저장 FPS 고정 문제)")
    # ---- 검출 품질
    def vis(r, a, b):
        m = r.get("main")
        if m is None:
            return False
        k = r["persons"][m]["kpts"]
        return k[a][2] >= 0.5 or k[b][2] >= 0.5
    lab = [r for r in rows if r.get("label")]
    lying = [r for r in lab if r["label"] == "LYING"]
    out["labeled_rows"] = len(lab)
    out["person_pct"] = round(100 * sum(r.get("main") is not None for r in lab) / len(lab), 1) if lab else None
    if lying:
        out["lying_shoulder_hip_pct"] = round(100 * sum(vis(r, 5, 6) and vis(r, 11, 12) for r in lying) / len(lying), 1)
        if out["lying_shoulder_hip_pct"] < 70:
            warn.append(f"누운 자세 어깨·골반 검출 {out['lying_shoulder_hip_pct']}%")
    withp = [r for r in lab if r.get("main") is not None]
    if withp:
        miss = sum(sum(p[2] < 0.5 for p in r["persons"][r["main"]]["kpts"]) for r in withp)
        out["kp_missing_pct"] = round(100 * miss / (17 * len(withp)), 1)
    ev = os.path.join(d, "events.jsonl")
    if os.path.exists(ev):
        kinds = [json.loads(l).get("kind") for l in open(ev) if l.strip()]
        out["camera_lost_events"] = kinds.count("camera_lost")
        if out["camera_lost_events"]:
            warn.append(f"카메라 끊김 {out['camera_lost_events']}회")
    out["warnings"] = warn
    out["ok"] = not warn
    return out


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    for d in args:
        r = check(d.rstrip("/"))
        if "--json" in sys.argv:
            print(json.dumps(r, ensure_ascii=False))
        else:
            print(f"=== {r['dir']}  (schema {r['schema']})  {'OK' if r['ok'] else '경고 ' + str(len(r['warnings'])) + '건'}")
            for k, v in r.items():
                if k not in ("dir", "warnings", "ok", "schema"):
                    print(f"  {k}: {v}")
            for w in r["warnings"]:
                print("  ! " + w)
