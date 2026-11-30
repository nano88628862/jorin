import cv2
import numpy as np  # HSV 색상 범위를 정의하기 위해 numpy가 필요합니다.
import datetime

# 0번 카메라 열기
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("카메라를 열 수 없습니다.")
else:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("프레임을 받아올 수 없습니다.")
            break

        # --- 1. 카메라 중심 찾기 ---
        # frame.shape[1]은 영상의 너비(width)입니다. // 2는 정수 나누기.
        height, width, _ = frame.shape
        camera_center_x = width // 2

        # --- 2. 색상 공간 변환 (BGR -> HSV) ---
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # --- 3. 노란색만 골라내기 (마스킹) ---
        # 노란색의 HSV 범위 정의 (H: 색상, S: 채도, V: 명도)
        # 이 값은 조명이나 카메라에 따라 조금씩 조절해야 할 수도 있습니다.
        lower_yellow = np.array([20, 100, 100])
        upper_yellow = np.array([40, 255, 255])
        
        mask = cv2.inRange(hsv_frame, lower_yellow, upper_yellow)

        # --- 4. 차선 중심점 찾기 (Contour/Moments) ---
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        lane_center_x = 0  # 차선 중심 x좌표 (기본값)
        offset_pixels = 0  # 오프셋 픽셀 (기본값)
        
        if len(contours) > 0:
            # 발견된 윤곽선 중 가장 큰 것을 차선으로 간주
            c = max(contours, key=cv2.contourArea)
            
            # 무게 중심(Centroid) 계산
            M = cv2.moments(c)
            
            # M['m00']이 0이 아닐 때만 (영역이 있을 때만) 중심 계산 (0으로 나누기 방지)
            if M["m00"] > 0:
                lane_center_x = int(M["m10"] / M["m00"])

                # --- 5. 오프셋 계산 ---
                offset_pixels = lane_center_x - camera_center_x

        # --- 6. 터미널에 오프셋 출력 (과제 요구사항) ---
        print(f"Camera Center: {camera_center_x}, Lane Center: {lane_center_x}, Offset: {offset_pixels} pixels")

        # --- 7. (추천) 시각화 ---
        # 원본 영상(frame)에 중심선들을 그려서 확인
        
        # 카메라 중심 (초록색 선)
        cv2.line(frame, (camera_center_x, 0), (camera_center_x, height), (0, 255, 0), 2)
        
        if lane_center_x > 0: # 차선을 찾았을 때만
            # 차선 중심 (빨간색 선)
            cv2.line(frame, (lane_center_x, 0), (lane_center_x, height), (0, 0, 255), 2)
        
        # 오프셋 값을 화면에 텍스트로 표시
        cv2.putText(frame, f"Offset: {offset_pixels} px", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # 결과 영상 보여주기
        cv2.imshow("Lane Detection", frame)
        # (디버깅용) 마스크 이미지도 같이 보면 노란색이 잘 검출되는지 확인하기 좋습니다.
        cv2.imshow("Yellow Mask", mask) 

        # 'q' 키를 누르면 종료
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
