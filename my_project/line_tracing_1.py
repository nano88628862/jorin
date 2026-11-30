import cv2
import numpy as np
import serial
import time

# --- 1. 통신 설정 (여기가 바뀜!) ---
# USB(/dev/ttyACM0) 대신 핀 연결(/dev/ttyTHS1)을 사용합니다.
PORT = '/dev/ttyTHS1'
BAUD_RATE = 9600

try:
    # UART 포트 열기
    ser = serial.Serial(PORT, BAUD_RATE, timeout=1)
    time.sleep(2) # 통신 안정화 대기
    print(f"UART 연결 성공: {PORT}")
except Exception as e:
    print(f"통신 실패: {e}")
    print("터미널에 'sudo chmod 666 /dev/ttyTHS1'을 입력했는지 확인하세요.")
    ser = None

# --- 2. 카메라 및 주행 설정 ---
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# 노란색 범위
LOWER_YELLOW = np.array([20, 100, 100])
UPPER_YELLOW = np.array([40, 255, 255])
PIXELS_PER_CM = 70.0 

# 주행 민감도
LEVEL_1_THRESHOLD = 2.0
LEVEL_2_THRESHOLD = 6.0

def send_cmd(char_cmd):
    """아두이노로 문자 하나 전송"""
    if ser is not None:
        try:
            ser.write(char_cmd.encode())
        except:
            pass

print("--- UART 라인 트레이싱 시작 (종료: q) ---")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 이미지 처리
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_YELLOW, UPPER_YELLOW)
        M = cv2.moments(mask)
        
        cmd = 'S'
        action = "Stop"
        deviation_cm = 0

        if M['m00'] > 0:
            cx = int(M['m10'] / M['m00'])
            center_screen = 640 // 2
            deviation_px = cx - center_screen
            deviation_cm = deviation_px / PIXELS_PER_CM
            
            cv2.circle(frame, (cx, 240), 10, (0, 255, 0), -1)

            # --- 주행 로직 ---
            if deviation_cm < -LEVEL_1_THRESHOLD:
                if deviation_cm < -LEVEL_2_THRESHOLD:
                    cmd = 'l'; action = "LEFT (Strong)"
                else:
                    cmd = 'L'; action = "Left"
            
            elif deviation_cm > LEVEL_1_THRESHOLD:
                if deviation_cm > LEVEL_2_THRESHOLD:
                    cmd = 'r'; action = "RIGHT (Strong)"
                else:
                    cmd = 'R'; action = "Right"
            
            else:
                cmd = 'F'; action = "Forward"
        
        else:
            cmd = 'S'; action = "Line Lost"

        # 명령 전송
        send_cmd(cmd)

        # 화면 표시
        cv2.putText(frame, f"Cmd: {action}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Tracer", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("강제 종료")

finally:
    send_cmd('S')
    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()
