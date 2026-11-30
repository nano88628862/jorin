import cv2
import numpy as np
import datetime

cap = cv2.VideoCapture(0)

# --- 1. 여기에 픽셀-cm 변환 비율을 상수로 정의합니다 ---
# 2cm당 140픽셀
PIXELS_PER_CM = 140 / 2.0  # (70.0 픽셀/cm)

if not cap.isOpened():
    print("카메라를 열 수 없습니다.")
else:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        height, width, _ = frame.shape
        camera_center_x = width // 2

        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([40, 255, 255])
        mask = cv2.inRange(hsv_frame, lower_yellow, upper_yellow)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        offset_pixels = 0
        offset_cm = 0.0 # ### cm는 소수점이 나올 수 있으므로 0.0으로 초기화 ###
        
        if len(contours) > 0:
            c = max(contours, key=cv2.contourArea)
            M = cv2.moments(c)
            
            if M["m00"] > 0:
                lane_center_x = int(M["m10"] / M["m00"])
                
                # 픽셀 오프셋 계산
                offset_pixels = lane_center_x - camera_center_x
                
                # --- 2. 픽셀 오프셋을 cm 오프셋으로 변환합니다 ---
                offset_cm = offset_pixels / PIXELS_PER_CM
                
                # (시각화용) 차선 중심 (빨간색 선)
                cv2.line(frame, (lane_center_x, 0), (lane_center_x, height), (0, 0, 255), 2)
        
        # --- 3. 터미널 출력을 수정합니다 ---
        # .2f는 소수점 둘째 자리까지 반올림해서 보여줍니다.
        print(f"Offset (px): {offset_pixels}, Offset (cm): {offset_cm:.2f} cm")

        # --- 4. 시각화 ---
        # 카메라 중심 (초록색 선)
        cv2.line(frame, (camera_center_x, 0), (camera_center_x, height), (0, 255, 0), 2)
        
        # ### 오프셋 값을 화면에 cm 단위로 표시하도록 수정 ###
        cv2.putText(frame, f"Offset: {offset_cm:.2f} cm", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow("Lane Detection", frame)
        cv2.imshow("Yellow Mask", mask) 

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
