import cv2
import datetime

# 0번 카메라 열기 (ls /dev/video* 로 확인한 번호)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("카메라를 열 수 없습니다.")
else:
    while True:
        # 카메라로부터 한 프레임씩 읽기
        ret, frame = cap.read()

        if not ret:
            print("프레임을 받아올 수 없습니다. 종료합니다.")
            break

        # "USB Camera"라는 이름의 창에 프레임 보여주기
        cv2.imshow("USB Camera", frame)

        # 키보드 입력을 1밀리초 동안 기다림
        key = cv2.waitKey(1) & 0xFF

        # 's' 키를 누르면 이미지 저장
        if key == ord('s'):
            # 현재 시간을 이용해 고유한 파일 이름 생성
            filename = datetime.datetime.now().strftime("capture_%Y%m%d_%H%M%S.jpg")
            cv2.imwrite(filename, frame)
            print(f"'{filename}' 파일로 저장되었습니다!")

        # 'q' 키를 누르면 루프 종료
        elif key == ord('q'):
            break

# 자원 해제
cap.release()
cv2.destroyAllWindows()
