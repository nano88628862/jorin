# -*- coding: utf-8 -*-
"""
젯슨 메인 루프 연동 예시 (템플릿)

기존 YOLO Pose + 레이더 코드에 이 구조대로 AlertClient 를 붙이면 된다.
TODO 표시된 함수 3개만 본인 코드로 바꾸면 됨.

판단 규칙 (예시 값, 실험 결과로 조정할 것):
  - 카메라가 '쓰러짐/누움'을 FALL_CONFIRM_SEC 동안 연속 판단 → FALL (긴급)
  - 사람이 있는데 레이더 호흡이 BR_LOW 미만으로 VITAL_CONFIRM_SEC 지속 → VITAL_ABNORMAL (긴급)
  - 심박이 HR_LOW 미만 또는 HR_HIGH 초과로 VITAL_CONFIRM_SEC 지속 → VITAL_ABNORMAL (긴급)
  - 움직임이 NO_MOTION_SEC 동안 없음 → NO_MOTION (주의)
  - 낙상 + 바이탈 이상이 동시에 있으면 메시지에 같이 표기 (신뢰도 ↑)
"""
import logging
import time

from alert_client import AlertClient

SERVER_URL = "http://172.20.177.47:8000"   # 노트북 IP (ipconfig 로 확인, 바뀔 수 있음)
DEVICE_ID = "room-101"                      # 서버 devices.json 의 키와 맞출 것

FALL_CONFIRM_SEC = 3.0
VITAL_CONFIRM_SEC = 10.0
NO_MOTION_SEC = 300.0
BR_LOW = 6          # 호흡 (회/분)
HR_LOW, HR_HIGH = 40, 140


# ---------------------------------------------------------------- TODO: 본인 코드로 교체
def read_camera():
    """반환: (frame, pose_state, confidence)
    pose_state: "standing" | "sitting" | "lying" | "fallen" | "none" """
    return None, "standing", 0.0


def read_radar():
    """반환: dict(present=bool, hr=float|None, br=float|None, moving=bool)"""
    return {"present": True, "hr": 72, "br": 16, "moving": True}


def local_buzzer(on):
    """현장 비상부저 (GPIO). 서버 알림과 별개로 현장에서도 울림."""
    pass
# ----------------------------------------------------------------


class EmergencyDetector(object):
    """순간 오탐을 막기 위해 '일정 시간 연속'일 때만 이벤트로 확정."""

    def __init__(self):
        self.fall_since = None
        self.vital_since = None
        self.last_motion = time.time()

    def update(self, pose_state, cam_conf, radar, now=None):
        now = now or time.time()
        events = []

        # 1) 낙상
        if pose_state in ("fallen", "lying"):
            self.fall_since = self.fall_since or now
        else:
            self.fall_since = None
        fall = self.fall_since is not None and now - self.fall_since >= FALL_CONFIRM_SEC

        # 2) 바이탈
        hr, br = radar.get("hr"), radar.get("br")
        abnormal = radar.get("present") and (
            (br is not None and br < BR_LOW) or
            (hr is not None and (hr < HR_LOW or hr > HR_HIGH)))
        if abnormal:
            self.vital_since = self.vital_since or now
        else:
            self.vital_since = None
        vital = self.vital_since is not None and now - self.vital_since >= VITAL_CONFIRM_SEC

        # 3) 무동작
        if radar.get("moving") or not radar.get("present"):
            self.last_motion = now
        no_motion = now - self.last_motion >= NO_MOTION_SEC

        vitals = {"hr": hr, "br": br}
        if fall:
            msg = "카메라 쓰러짐 %.0f초 지속" % (now - self.fall_since)
            if vital:
                msg += " + 레이더 바이탈 이상 동반"
            events.append(("FALL", "CRITICAL", cam_conf, vitals, msg))
        if vital and not fall:
            events.append(("VITAL_ABNORMAL", "CRITICAL", None, vitals,
                           "호흡 %s / 심박 %s, %.0f초 지속" % (br, hr, now - self.vital_since)))
        if no_motion and not (fall or vital):
            events.append(("NO_MOTION", "WARNING", None, vitals,
                           "%.0f분간 움직임 없음" % ((now - self.last_motion) / 60)))
        return events


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    client = AlertClient(SERVER_URL, DEVICE_ID, cooldown_sec=60).start()
    detector = EmergencyDetector()
    t_prev = time.time()

    try:
        while True:
            frame, pose_state, cam_conf = read_camera()
            radar = read_radar()

            now = time.time()
            fps = 1.0 / max(now - t_prev, 1e-6)
            t_prev = now

            # 하트비트로 나갈 실시간 상태 (대시보드 '기기 현황'에 표시됨)
            client.update_status(
                hr=None if radar.get("hr") is None else round(radar["hr"]),
                br=None if radar.get("br") is None else round(radar["br"]),
                person_state=pose_state if radar.get("present") or pose_state != "none" else "none",
                camera_ok=frame is not None,
                radar_ok=radar is not None,
                fps=round(fps, 1),
            )

            events = detector.update(pose_state, cam_conf, radar, now)
            for etype, level, conf, vitals, msg in events:
                if client.send_event(etype, level=level, confidence=conf, vitals=vitals,
                                     message=msg, snapshot=frame):
                    if level == "CRITICAL":
                        local_buzzer(True)

            time.sleep(0.05)  # 실제 코드에선 추론 시간 때문에 필요 없을 수 있음
    except KeyboardInterrupt:
        pass
    finally:
        local_buzzer(False)
        client.stop()


if __name__ == "__main__":
    main()
