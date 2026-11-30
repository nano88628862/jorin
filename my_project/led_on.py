import Jetson.GPIO as GPIO
import time

# 핀 번호를 보드에 인쇄된 물리적인 번호로 사용하겠다고 설정합니다.
# (이 설정 덕분에 핀 번호를 헷갈리지 않을 수 있습니다.)
GPIO.setmode(GPIO.BOARD)

# ### 수정된 부분 ###
# LED가 연결된 핀 번호를 21번이 아닌 7번으로 변경합니다.
led_pin = 7

# LED 핀을 출력(OUTPUT)으로 설정합니다.
GPIO.setup(led_pin, GPIO.OUT)

try:
    print("LED를 켭니다. (Ctrl+C를 눌러 종료)")
    
    # 7번 핀에 HIGH 신호(전기)를 보내 불을 켭니다.
    GPIO.output(led_pin, GPIO.HIGH)
    
    # 프로그램이 바로 끝나지 않도록 계속 대기합니다.
    while True:
        time.sleep(1)

except KeyboardInterrupt:
    # Ctrl+C를 누르면 이 부분이 실행됩니다.
    print("프로그램을 종료합니다.")

finally:
    # 프로그램이 종료될 때 GPIO 설정을 깨끗하게 초기화합니다.
    # 이 부분이 매우 중요합니다!
    GPIO.cleanup()
