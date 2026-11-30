import cv2
import numpy as np
import serial
import time

# --- 시리얼 통신 설정 ---
try:
    py_serial = serial.Serial(
        port='/dev/ttyACM0',
        baudrate=9600,
        timeout=1
    )
except:
    print("아두이노 포트를 찾을 수 없습니다. USB 연결을 확인하세요.")
    exit()

# --- 카메라 설정 ---
cap = cv2.VideoCapture(0)
cap.set(3, 320)
cap.set(4, 240)

lower_yellow = np.array([20, 100, 100])
upper_yellow = np.array([40, 255, 255])

print("USB 시리얼 주행 시작!")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

        h, w = mask.shape
        search_top = int(3 * h / 4)
        mask[0:search_top, 0:w] = 0

        M = cv2.moments(mask)

        command = 'S'

        if M['m00'] > 0:
            cx = int(M['m10'] / M['m00'])
            err = cx - w/2

            if err < -20:
                command = 'L'
            elif err > 20:
                command = 'R'
            else:
                command = 'F'
        else:
            command = 'S'

        py_serial.write(command.encode())

        # systemd 자동실행에서는 imshow 사용 불가 → 주석 처리
        # cv2.imshow("Mask", mask)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

except KeyboardInterrupt:
    print("종료 중...")

finally:
    py_serial.close()
    cap.release()
    cv2.destroyAllWindows()

