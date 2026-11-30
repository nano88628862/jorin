import Jetson.GPIO as GPIO
import time

# --- 제어 가능한 모든 GPIO 핀 목록 (물리적 핀 번호) ---
# 전원(Power)과 접지(GND), I2C(ID_SD/SC) 등을 제외한 안전한 핀들입니다.
SAFE_PINS = [
    7, 11, 12, 13, 15, 16, 18, 19, 21, 22, 23, 24,
    26, 29, 31, 32, 33, 35, 36, 37, 38, 40
]
# 참고: 3, 5, 27, 28번은 통신용(I2C)으로 주로 쓰여서 제외했지만, 
# 필요하다면 추가해도 되지만 권장하지 않습니다.

GPIO.setwarnings(False)
GPIO.setmode(GPIO.BOARD)

print(f"--- 총 {len(SAFE_PINS)}개의 핀을 테스트합니다 ---")

# 1. 모든 핀을 출력 모드로 설정
setup_success_count = 0
for pin in SAFE_PINS:
    try:
        GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)
        setup_success_count += 1
    except Exception as e:
        print(f"{pin}번 핀 설정 실패: {e}")

print(f"설정 완료: {setup_success_count}개 핀 준비됨.")

try:
    while True:
        # 2. 전부 켜기 (HIGH)
        print("\n [ON] 모든 GPIO 핀에 3.3V 출력 중! (지금 측정하세요!)")
        GPIO.output(SAFE_PINS, GPIO.HIGH)
       

except KeyboardInterrupt:
    print("\n테스트 종료")

finally:
    GPIO.cleanup()
