import Jetson.GPIO as GPIO
import time

# 물리적인 핀 번호 사용
GPIO.setmode(GPIO.BOARD)

led_pin = 7

# 7번 핀을 출력으로 설정
GPIO.setup(led_pin, GPIO.OUT)

print("LED 깜빡임 테스트 시작. (Ctrl+C로 종료)")

try:
    while True:
        # LED 켜기
        GPIO.output(7, GPIO.HIGH)
        print("LED ON")
        time.sleep(1)

        # LED 끄기
        GPIO.output(7, GPIO.LOW)
        print("LED OFF")
        time.sleep(1)

except KeyboardInterrupt:
    print("테스트 종료.")
    GPIO.cleanup()
