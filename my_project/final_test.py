import RPi.GPIO as GPIO
import time

# 경고 메시지 끄기
GPIO.setwarnings(False)

# 핀 모드 설정 (물리적인 핀 번호 기준)
GPIO.setmode(GPIO.BOARD)

# ### 바뀐 부분 ###
# 사용할 핀 번호를 33번으로 변경합니다.
led_pin = 33

print(f"--- 테스트 시작: {led_pin}번 핀 ---")

try:
    # LED 핀을 출력으로 설정
    GPIO.setup(led_pin, GPIO.OUT)
    print(f"{led_pin}번 핀을 출력(OUT)으로 설정했습니다.")

    while True:
        # LED 켜기
        GPIO.output(led_pin, GPIO.HIGH)
        print("신호: HIGH (LED 켜짐 상태)")
        time.sleep(2) # 2초 대기

        # LED 끄기
        GPIO.output(led_pin, GPIO.LOW)
        print("신호: LOW (LED 꺼짐 상태)")
        time.sleep(2) # 2초 대기

except KeyboardInterrupt:
    print("\n--- 테스트 종료 (Ctrl+C) ---")

finally:
    # 모든 작업이 끝난 후, cleanup()을 호출합니다.
    print("GPIO 설정을 초기화합니다.")
    GPIO.cleanup()
