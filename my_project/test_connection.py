import serial
import time

# UART 포트 설정
PORT = '/dev/ttyTHS1'
BAUD_RATE = 9600

print(f"--- 통신 테스트 시작: {PORT} ---")
print("1초마다 'F'(전진) 신호를 보냅니다.")
print("차가 움직이는지 확인하세요!")

try:
    # 통신 연결
    ser = serial.Serial(PORT, BAUD_RATE, timeout=1)
    time.sleep(2) # 연결 대기

    while True:
        # 1. 전진 명령 전송
        print("명령 전송: F (전진)")
        ser.write('F'.encode()) 
        time.sleep(1.0) 

        # 2. 정지 명령 전송
        print("명령 전송: S (정지)")
        ser.write('S'.encode())
        time.sleep(1.0)

except Exception as e:
    print(f"\n[오류] 통신 포트를 열 수 없습니다: {e}")
    print("해결책: sudo chmod 666 /dev/ttyTHS1 명령어를 입력했는지 확인하세요.")

except KeyboardInterrupt:
    print("\n테스트 종료")
    if 'ser' in locals() and ser.is_open:
        ser.write('S'.encode())
        ser.close()
