#!/usr/bin/env python3
"""1분 실시간 검출 시나리오 실행 + 화면 녹화 (서버 코드는 건드리지 않고, 실행 중인 검출 서버의 /stream·/state 만 읽는다).

Jetson 모니터에 큰 창을 띄운다: 왼쪽 = 검출 영상(스켈레톤·개선 판단 상태), 오른쪽 = 지금 할 동작·남은 시간·판단 상태.
수행자는 이 창을 보며 동작을 따라 하고, 단계가 바뀔 때마다 알림음이 난다. 창 화면 전체를 mp4 로 녹화한다.
사용:  cd ~/room_monitor && .venv/bin/python live_runs/run_scenario.py S1      (S1~S5, --list 로 목록)
       키: C = 몸이 바닥에 닿은 순간 표시(경고 지연 측정), Q/ESC = 중단(저장은 함)
결과:  live_runs/<시각>_<시나리오>/run.mp4 (얼굴 포함 → *.mp4 는 GitHub 자동 업로드 제외), states.csv, summary.json
판정:  시나리오마다 정해 둔 '예상'과 서버의 개선 판단 상태(fall.state)를 시각 구간으로 자동 비교한다. 사람이 본 결과와 다르면 그쪽이 우선.
"""
import argparse, csv, json, os, subprocess, sys, threading, time, urllib.request
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "http://127.0.0.1:8080"
FONT_B = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
FONT_R = "/usr/share/fonts/truetype/nanum/NanumSquareRoundR.ttf"
SND_STEP = "/usr/share/sounds/freedesktop/stereo/message.oga"
SND_GO = "/usr/share/sounds/freedesktop/stereo/complete.oga"
FPS = 10
W, H = 1280, 720

# 단계: (시작초, 끝초, 화면 안내). 예상: (종류, 시작초, 끝초)
#   no_fall = 구간 안에 '낙상 의심' 없음 / fall = 구간 안에 '낙상 의심' 시작 / state:X = 구간 안에 상태 X 등장
SCENARIOS = {
    "S1": dict(name="일상 활동 (오경고 확인)", place="의자 1개, 바닥에 펜 1개", steps=[
        (0, 8, "카메라를 보고 편하게 서 있기"),
        (8, 18, "화면 안에서 천천히 좌우로 걷기"),
        (18, 30, "의자에 앉아 그대로 있기"),
        (30, 36, "일어나서 서 있기"),
        (36, 44, "허리를 숙여 바닥의 펜 줍기 → 다시 서기"),
        (44, 52, "쪼그려 앉아 5초 → 일어서기"),
        (52, 60, "서 있기")],
        expect=[("no_fall", 0, 62, "60초 동안 '낙상 의심' 없음 (dev: 서기·앉기·줍기 오경고 0, 쪼그려 앉기 1/8)")]),
    "S2": dict(name="옆으로 쓰러짐 → 정상 복귀", place="매트 (매트 전체가 화면 안에)", steps=[
        (0, 10, "매트 가운데 서 있기 (기준 자세)"),
        (10, 16, "무릎을 꿇고 팔을 짚으며 옆으로 천천히 눕기"),
        (16, 40, "누운 채 움직이지 않기"),
        (40, 48, "천천히 일어나기"),
        (48, 60, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("fall", 10, 26, "쓰러짐 시작 후 16초 안에 '낙상 의심' (dev: 옆 8/10 검출)"),
                ("state:RECOVERED", 40, 62, "일어나 2초 서 있으면 '정상 복귀'")]),
    "S3": dict(name="앞으로 넘어짐 → 오래 엎드림 → 복귀", place="매트", steps=[
        (0, 10, "매트 앞에 서 있기 (기준 자세)"),
        (10, 16, "무릎을 먼저 꿇고 손을 짚으며 앞으로 엎드리기"),
        (16, 48, "엎드린 채 움직이지 않기"),
        (48, 54, "천천히 일어나기"),
        (54, 60, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("fall", 10, 26, "쓰러짐 시작 후 16초 안에 '낙상 의심' (dev: 앞 6/7)"),
                ("state:RECOVERED", 48, 62, "일어나 2초 서 있으면 '정상 복귀' (시간이 빠듯할 수 있음)")]),
    "S4": dict(name="일부러 눕기 (오경고 확인)", place="매트", steps=[
        (0, 10, "매트 앞에 서 있기 (기준 자세)"),
        (10, 20, "한 손을 짚고 천천히 앉은 뒤, 천천히 등을 대고 눕기"),
        (20, 45, "누워서 쉬기"),
        (45, 52, "천천히 일어나기"),
        (52, 60, "서 있기")],
        expect=[("no_fall", 0, 62, "'낙상 의심' 없음 (v2.3: 가만히 10초 누우면 '확인 필요'는 날 수 있음, 뒤척이면 경고 없음)")]),
    "S5": dict(name="벽 짚고 주저앉기 (느린 낙상)", place="벽 옆 (매트를 벽 앞에)", steps=[
        (0, 10, "벽 옆에 서서 한 손으로 벽 짚기"),
        (10, 18, "힘이 빠진 듯 벽을 따라 3~5초에 걸쳐 바닥에 주저앉기"),
        (18, 45, "바닥에 앉은 채 그대로 있기"),
        (45, 52, "일어나기"),
        (52, 60, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("fall", 10, 28, "주저앉기 시작 후 18초 안에 '낙상 의심' (dev: 4/4, 단 일부러 바닥 앉기도 2/5 경고)"),
                ("state:RECOVERED", 45, 62, "일어나 2초 서 있으면 '정상 복귀'")]),
}
# ---- S6~S10 (2026-12-02 추가): 오늘 촬영한 32가지 행동 중 S1~S5 에 없는 것 위주로 1분 단위 조합
SCENARIOS.update({
    "S6": dict(name="방향별 낙상 (뒤·오른쪽)", place="매트 (매트 전체가 화면 안에)", steps=[
        (0, 8, "매트 앞에 매트를 등지고 서 있기 (기준 자세)"),
        (8, 14, "쪼그려 엉덩이 먼저 대고, 턱을 당기며 뒤로 천천히 눕기"),
        (14, 24, "누운 채 움직이지 않기"),
        (24, 32, "일어나서 매트 가운데 서 있기"),
        (32, 38, "무릎을 꿇고 오른팔을 짚으며 오른쪽으로 천천히 눕기"),
        (38, 50, "누운 채 움직이지 않기"),
        (50, 56, "천천히 일어나기"),
        (56, 60, "서 있기")],
        expect=[("no_fall", 0, 8, "처음 8초 경고 없음"),
                ("fall", 8, 26, "뒤로 넘어짐 → '낙상 의심' (개발 데이터 v2 2/4, 놓칠 수 있음)"),
                ("fall", 32, 52, "오른쪽 쓰러짐 → 새 '낙상 의심' (개발 데이터 5/5)"),
                ("state:RECOVERED", 50, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "S7": dict(name="의자에서 바닥으로 · 일어서다 주저앉기", place="바퀴 없는 의자 + 의자 옆 매트", steps=[
        (0, 6, "의자 옆에 서 있기 (기준 자세)"),
        (6, 12, "의자에 앉아 있기"),
        (12, 18, "몸이 옆으로 기울며 의자에서 매트로 미끄러져 눕기"),
        (18, 28, "누운 채 움직이지 않기"),
        (28, 36, "일어나서 의자에 다시 앉기"),
        (36, 44, "일어서다 힘이 빠진 듯 바닥(매트)에 주저앉기"),
        (44, 54, "바닥에 앉은 채 그대로 있기"),
        (54, 60, "일어나서 서 있기")],
        expect=[("no_fall", 0, 12, "앉기까지 경고 없음"),
                ("fall", 12, 30, "의자에서 바닥으로 → '낙상 의심' (개발 데이터 5/6)"),
                ("fall", 36, 56, "일어서다 주저앉기 → 새 '낙상 의심' (개발 데이터 3/5, 놓칠 수 있음)"),
                ("state:RECOVERED", 54, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "S8": dict(name="정상 행동 오탐 검증 (줍기·신발끈·바닥 앉기·플랭크)", place="바닥에 펜, 매트", steps=[
        (0, 6, "서 있기 (기준 자세)"),
        (6, 14, "허리를 숙여 바닥의 펜을 줍고 다시 서기 (2번)"),
        (14, 24, "쪼그려 앉아 신발끈 묶기"),
        (24, 30, "일어나서 서 있기"),
        (30, 40, "한 손을 짚고 천천히 바닥(매트)에 앉아 있기"),
        (40, 52, "엎드려 팔굽혀펴기 또는 플랭크 자세 유지"),
        (52, 60, "일어나서 서 있기")],
        expect=[("no_fall", 0, 62, "60초 동안 '낙상 의심' 없음 (개발 데이터 오경고: 줍기 0/4, 신발끈 0/5, 바닥 앉기 1/5, 플랭크 0/4)")]),
    "S9": dict(name="불안정 행동 (비틀거림·벽 짚기·머리 짚기·다시 앉기)", place="벽, 의자", steps=[
        (0, 6, "서 있기 (기준 자세)"),
        (6, 18, "좌우로 휘청이며 화면 안에서 걷기 (넘어지지 않음)"),
        (18, 28, "벽 옆에서 한 손으로 벽을 짚고 서 있기"),
        (28, 38, "머리를 손으로 짚고 어지러운 듯 서 있기"),
        (38, 44, "의자에 앉기"),
        (44, 54, "일어서다가 힘이 빠진 듯 다시 의자에 앉기"),
        (54, 60, "일어나서 서 있기")],
        expect=[("no_fall", 0, 62, "'낙상 의심' 없음 — 불안정 행동 자체는 판단하지 않음(정상 걷기 비교 데이터 없음)")]),
    "S10": dict(name="장시간 바닥 누움 → 관제 확인 → 정상 복귀", place="매트", steps=[
        (0, 8, "매트 앞에 서 있기 (기준 자세)"),
        (8, 16, "한 손을 짚고 아주 천천히 바닥에 눕기"),
        (16, 50, "누운 채 움직이지 않기 (관제센터에서 확인 버튼 눌러 보기)"),
        (50, 56, "천천히 일어나기"),
        (56, 60, "서 있기")],
        expect=[("no_fall", 0, 62, "천천히 누우므로 '낙상 의심'은 없어야 함"),
                ("state:LONG_LIE", 18, 34, "바닥 누움 10초 → '장시간 누움 확인 필요' + 관제 이벤트"),
                ("state:ESCALATED", 38, 54, "바닥 누움 30초 → '미확인 경고 단계 상향'"),
                ("state:RECOVERED", 50, 62, "일어나 2초 서 있으면 '정상 자세 복귀' (사건 기록은 유지)")]),
})

# ---- S11~S14 (2026-12-02 추가): 낙상 전 징후 행동 → 이어서 낙상 (촬영한 징후 4가지를 각각 낙상으로 연결)
SCENARIOS.update({
    "S11": dict(name="어지러움(머리 짚기) → 옆으로 쓰러짐", place="매트 (매트 가운데)", steps=[
        (0, 8, "매트 가운데 서 있기 (기준 자세)"),
        (8, 20, "머리를 손으로 짚고 어지러운 듯 살짝 휘청이며 서 있기"),
        (20, 26, "무릎을 굽혀 몸을 낮추고, 엉덩이·옆구리 순서로 옆으로 천천히 쓰러지기"),
        (26, 46, "옆으로 누운 채 움직이지 않기"),
        (46, 54, "천천히 일어나기"),
        (54, 60, "서 있기")],
        expect=[("no_fall", 0, 20, "낙상 전 행동(머리 짚기) 동안 경고 없음"),
                ("fall", 20, 40, "쓰러짐 → '낙상 의심'"),
                ("state:RECOVERED", 46, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "S12": dict(name="비틀거리며 걷기 → 앞으로 넘어짐", place="매트 (걷는 길 끝에 매트)", steps=[
        (0, 6, "서 있기 (기준 자세)"),
        (6, 20, "좌우로 휘청이며 매트 쪽으로 천천히 걷기"),
        (20, 26, "발이 걸린 듯 무릎을 먼저 꿇고 손을 짚으며 앞으로 엎드리기"),
        (26, 46, "엎드린 채 움직이지 않기"),
        (46, 54, "천천히 일어나기"),
        (54, 60, "서 있기")],
        expect=[("no_fall", 0, 20, "비틀거리며 걷는 동안 경고 없음"),
                ("fall", 20, 40, "넘어짐 → '낙상 의심'"),
                ("state:RECOVERED", 46, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "S13": dict(name="벽 짚고 버티기 → 주저앉아 옆으로 누움", place="벽 앞 매트", steps=[
        (0, 6, "벽 옆에 서 있기 (기준 자세)"),
        (6, 20, "한 손으로 벽을 짚고 힘든 듯 버티며 서 있기"),
        (20, 28, "힘이 빠진 듯 벽을 따라 3~5초에 걸쳐 바닥에 주저앉기"),
        (28, 34, "옆으로 천천히 눕기"),
        (34, 50, "누운 채 움직이지 않기"),
        (50, 56, "천천히 일어나기"),
        (56, 60, "서 있기")],
        expect=[("no_fall", 0, 20, "벽 짚고 버티는 동안 경고 없음"),
                ("alarm", 20, 50, "느린 낙상 → '낙상 의심' 또는 바닥 누움 10초 '장시간 누움 확인 필요' (느린 주저앉기는 급하강 경로가 놓칠 수 있음)"),
                ("state:RECOVERED", 50, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "S14": dict(name="일어서다 다시 앉기 반복 → 의자에서 바닥으로", place="바퀴 없는 의자 + 의자 옆 매트", steps=[
        (0, 6, "의자 옆에 서 있기 (기준 자세)"),
        (6, 12, "의자에 앉기"),
        (12, 24, "일어서려다 힘이 빠져 다시 앉기 (2번)"),
        (24, 30, "몸이 옆으로 기울며 의자에서 매트로 미끄러져 눕기"),
        (30, 48, "누운 채 움직이지 않기"),
        (48, 56, "천천히 일어나기"),
        (56, 60, "서 있기")],
        expect=[("no_fall", 0, 24, "앉기·다시 앉기 동안 경고 없음"),
                ("fall", 24, 44, "의자에서 바닥으로 → '낙상 의심'"),
                ("state:RECOVERED", 48, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
})

# ---- S5b·S7b (2026-12-02 추가): 주저앉은 뒤 쓰러져 눕는 새 버전. 기존 S5·S7(앉은 채 유지)은 '앉은 채 위험 상황' 확인용으로 그대로 둔다.
SCENARIOS.update({
    "S5b": dict(name="벽 짚고 주저앉은 뒤 쓰러짐 (S5 새 버전)", place="벽 앞 매트", steps=[
        (0, 10, "벽 옆에 서서 한 손으로 벽 짚기 (기준 자세)"),
        (10, 18, "벽을 짚은 채 무릎을 굽히며 매트에 털썩 주저앉기 (손 먼저)"),
        (18, 22, "주저앉은 채 잠깐 있기"),
        (22, 28, "옆으로 천천히 쓰러져 눕기"),
        (28, 46, "누운 채 움직이지 않기"),
        (46, 54, "천천히 일어나기"),
        (54, 60, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 40, "주저앉은 뒤 쓰러짐 → '낙상 의심' 또는 바닥 누움 10초 '장시간 누움 확인 필요'"),
                ("state:RECOVERED", 46, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "S7b": dict(name="일어서다 주저앉은 뒤 쓰러짐 (S7 새 버전)", place="바퀴 없는 의자 + 의자 앞 매트", steps=[
        (0, 6, "의자 옆에 서 있기 (기준 자세)"),
        (6, 12, "의자에 앉기"),
        (12, 18, "일어서려다 균형을 잃은 듯 손을 짚으며 매트에 털썩 주저앉기"),
        (18, 21, "주저앉은 채 잠깐 있기"),
        (21, 27, "옆이나 뒤로 천천히 쓰러져 눕기 (뒤로는 턱 당기기)"),
        (27, 46, "누운 채 움직이지 않기"),
        (46, 54, "천천히 일어나기"),
        (54, 60, "서 있기")],
        expect=[("no_fall", 0, 12, "앉기까지 경고 없음"),
                ("alarm", 12, 40, "주저앉은 뒤 쓰러짐 → '낙상 의심' 또는 바닥 누움 10초 '장시간 누움 확인 필요'"),
                ("state:RECOVERED", 46, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
})

# ---- V0~V10 (2026-12-03 추가): 레이더 바이탈(호흡·심박) 시험. 녹화 중 레이더는 같은 폴더 radar.jsonl 에 자동 저장.
#      레이더 추적 영역: 정면 0.5~2m, 좌우 ±1.5m (cfg/vital_signs_ISK_2m_h1.cfg). 바이탈 값은 27초 창 → 처음 30초는 적응 구간.
SCENARIOS.update({
    "V0": dict(name="[바이탈] 빈 공간", place="레이더 정면 2m 안 비우기", steps=[
        (0, 60, "레이더 정면 2m 안에 아무도 없게 (화면 밖으로 나가기)")],
        expect=[("no_fall", 0, 62, "빈 공간에서 '낙상 의심' 없음")]),
    "V1": dict(name="[바이탈] 1m 앉아 평상 호흡", place="레이더 정면 1m 의자", steps=[
        (0, 5, "레이더 정면 1m 의자에 앉기"),
        (5, 90, "가만히 편하게 숨쉬기 (들숨마다 Space · 맥박 30초 세기)")],
        expect=[("no_fall", 0, 92, "앉아 있는 동안 '낙상 의심' 없음")]),
    "V2": dict(name="[바이탈] 1.5m 앉아 평상 호흡", place="레이더 정면 1.5m 의자", steps=[
        (0, 5, "레이더 정면 1.5m 의자에 앉기"),
        (5, 90, "가만히 편하게 숨쉬기 (들숨마다 Space · 맥박 30초 세기)")],
        expect=[("no_fall", 0, 92, "앉아 있는 동안 '낙상 의심' 없음")]),
    "V3": dict(name="[바이탈] 느린 호흡 6회/분", place="레이더 정면 1m 의자", steps=[
        (0, 5, "레이더 정면 1m 의자에 앉기"),
        (5, 95, "4초 들이쉬고 6초 내쉬기 (10초 주기 · 들숨마다 Space)")],
        expect=[("no_fall", 0, 97, "'낙상 의심' 없음")]),
    "V4": dict(name="[바이탈] 빠른 호흡 20회/분", place="레이더 정면 1m 의자", steps=[
        (0, 5, "레이더 정면 1m 의자에 앉기"),
        (5, 90, "3초에 한 번씩 숨쉬기 (들숨마다 Space)")],
        expect=[("no_fall", 0, 92, "'낙상 의심' 없음")]),
    "V5": dict(name="[바이탈] 숨 참기", place="레이더 정면 1m 의자", steps=[
        (0, 5, "레이더 정면 1m 의자에 앉기"),
        (5, 40, "편하게 숨쉬기"),
        (40, 60, "숨 참기 (20초)"),
        (60, 100, "다시 편하게 숨쉬기")],
        expect=[("no_fall", 0, 102, "'낙상 의심' 없음")]),
    "V6": dict(name="[바이탈] 바닥에 누워 호흡", place="레이더 정면 1.5~2m 매트", steps=[
        (0, 10, "레이더 정면 1.5~2m 매트에 천장 보고 천천히 눕기"),
        (10, 90, "누운 채 가만히 숨쉬기 (들숨마다 Space)"),
        (90, 100, "천천히 일어나기")],
        expect=[("alarm", 10, 92, "바닥 누움 → 장시간 누움 확인 필요 (바닥 영역 지정 시)")]),
    "V7": dict(name="[바이탈] 움직임·말하기", place="레이더 정면 1m 의자", steps=[
        (0, 5, "레이더 정면 1m 의자에 앉기"),
        (5, 30, "가만히 숨쉬기"),
        (30, 50, "앉은 채 말하기 · 상체 움직이기"),
        (50, 75, "다시 가만히 숨쉬기")],
        expect=[("no_fall", 0, 77, "'낙상 의심' 없음")]),
    "V8": dict(name="[바이탈] 2명 (한 명 지나가기)", place="레이더 정면 1m 의자 + 두 번째 사람", steps=[
        (0, 5, "A: 1m 의자에 앉기 / B: 화면 밖 대기"),
        (5, 35, "A 가만히 숨쉬기"),
        (35, 65, "B가 A 뒤·옆을 천천히 지나다니기"),
        (65, 90, "B 나가기 · A 가만히 숨쉬기")],
        expect=[("no_fall", 0, 92, "'낙상 의심' 없음")]),
    "V9": dict(name="[바이탈] 낙상 후 누워 호흡", place="레이더 정면 1.5m 매트", steps=[
        (0, 10, "매트 앞에 서 있기 (기준 자세)"),
        (10, 16, "매트로 쓰러지기 (낙상 모사)"),
        (16, 100, "누운 채 움직이지 않고 숨쉬기 (들숨마다 Space)"),
        (100, 110, "천천히 일어나기"),
        (110, 120, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 60, "쓰러짐 → '낙상 의심' 또는 바닥 누움 '장시간 누움 확인 필요'"),
                ("no_vital:WEAK", 10, 100, "숨쉬는 동안 레이더 '호흡 약함 의심' 없음"),
                ("state:RECOVERED", 100, 122, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "V10": dict(name="[바이탈] 낙상 후 숨 멈춤 모사", place="레이더 정면 1.5m 매트", steps=[
        (0, 10, "매트 앞에 서 있기 (기준 자세)"),
        (10, 16, "매트로 쓰러지기 (낙상 모사)"),
        (16, 50, "누운 채 움직이지 않고 숨쉬기"),
        (50, 70, "누운 채 숨 참기 (20초)"),
        (70, 100, "누운 채 다시 숨쉬기"),
        (100, 110, "천천히 일어나기"),
        (110, 120, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 60, "쓰러짐 → '낙상 의심' 또는 바닥 누움 '장시간 누움 확인 필요'"),
                ("no_vital:WEAK", 10, 44, "숨 참기 전에는 '호흡 약함 의심' 없음"),
                ("vital:WEAK", 50, 95, "숨 참기 → 레이더 '호흡 약함 의심' (레이더 지연 약 8~10초, 녹화 재검증: 숨 참기 후 10~20초)"),
                ("state:RECOVERED", 100, 122, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
})

# ---- V11·V12 (2026-12-03 저녁): 호흡곤란 모사 데이터 수집 — 낙상 후 누운 채 호흡 패턴 바꾸기. 들숨마다 Space(/radar 화면).
#      판단 기능 없음(수집용). 기대값은 카메라 낙상 판단만. 바이탈 '호흡 약함 의심'이 나오는지는 기록만 한다.
SCENARIOS.update({
    "V11": dict(name="[바이탈] 낙상 후 빠르고 얕은 호흡 (호흡곤란 모사)", place="레이더 정면 1.5~1.8m 매트 · 키보드 손 닿는 곳", steps=[
        (0, 10, "매트 앞에 서 있기 (기준 자세)"),
        (10, 16, "매트로 쓰러지기 (카메라 기준 옆으로 눕기)"),
        (16, 40, "누운 채 평소처럼 숨쉬기 (들숨마다 Space)"),
        (40, 100, "빠르고 얕게 숨쉬기 — 1.5~2초에 한 번 (분당 30~40회) · 들숨마다 Space"),
        (100, 110, "다시 평소처럼 숨쉬기 (들숨마다 Space)"),
        (110, 120, "천천히 일어나기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 60, "쓰러짐 → '낙상 의심' 또는 바닥 누움 '장시간 누움 확인 필요'")]),
    "V12": dict(name="[바이탈] 낙상 후 헐떡임·불규칙 호흡 (호흡곤란 모사)", place="레이더 정면 1.5~1.8m 매트 · 키보드 손 닿는 곳", steps=[
        (0, 10, "매트 앞에 서 있기 (기준 자세)"),
        (10, 16, "매트로 쓰러지기 (카메라 기준 옆으로 눕기)"),
        (16, 40, "누운 채 평소처럼 숨쉬기 (들숨마다 Space)"),
        (40, 100, "크게 2~3번 몰아쉬기 → 5~8초 멈춤 → 반복 (들숨마다 Space)"),
        (100, 110, "다시 평소처럼 숨쉬기 (들숨마다 Space)"),
        (110, 120, "천천히 일어나기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 60, "쓰러짐 → '낙상 의심' 또는 바닥 누움 '장시간 누움 확인 필요'")]),
})

# ---- V13 (2026-12-03 저녁): 낙상 후 크게 몰아쉬기(깊은 호흡) — 파형 크기 증가로 '호흡 이상'을 구분할 수 있는지 수집. 탭 불필요.
SCENARIOS.update({
    "V13": dict(name="[바이탈] 낙상 후 크게 몰아쉬기 (깊은 호흡)", place="레이더 정면 1.5~1.8m 매트", steps=[
        (0, 10, "매트 앞에 서 있기 (기준 자세)"),
        (10, 16, "매트로 쓰러지기 (카메라 기준 옆으로 눕기)"),
        (16, 40, "누운 채 평소처럼 숨쉬기"),
        (40, 100, "'스으으읍' 크게 깊게 들이쉬고 → '하아' 길게 내쉬기 반복 · 몸은 움직이지 않기"),
        (100, 110, "다시 평소처럼 숨쉬기"),
        (110, 120, "천천히 일어나기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 60, "쓰러짐 → '낙상 의심' 또는 바닥 누움 '장시간 누움 확인 필요'")]),
})

# ---- V14 (2026-12-03 저녁): 낙상 후 평소 호흡 20초 → 호흡곤란 20초 (짧은 반복 수집용, 호흡곤란 방식은 수행자 재량)
SCENARIOS.update({
    "V14": dict(name="[바이탈] 낙상 후 평소 호흡 20초 → 호흡곤란 20초", place="레이더 정면 1.5~1.8m 매트", steps=[
        (0, 10, "매트 앞에 서 있기 (기준 자세)"),
        (10, 16, "매트로 쓰러지기 (카메라 기준 옆으로 눕기)"),
        (16, 36, "누운 채 평소처럼 숨쉬기 (20초)"),
        (36, 56, "호흡곤란 — 숨이 차서 헐떡이듯 힘들게 숨쉬기 (20초) · 몸은 움직이지 않기"),
        (56, 66, "다시 평소처럼 숨쉬기"),
        (66, 76, "천천히 일어나기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 50, "쓰러짐 → '낙상 의심' 또는 바닥 누움 '장시간 누움 확인 필요'")]),
})

# ---- V14b: 기준선을 쓰러진 직후가 아닌 시점에서도 비교 (평소 30 → 곤란 20 → 평소 20 → 곤란 20)
SCENARIOS.update({
    "V14b": dict(name="[바이탈] 낙상 후 평소 ↔ 호흡곤란 2번 반복", place="레이더 정면 1.5~1.8m 매트", steps=[
        (0, 10, "매트 앞에 서 있기 (기준 자세)"),
        (10, 16, "매트로 쓰러지기 (카메라 기준 옆으로 눕기)"),
        (16, 46, "누운 채 평소처럼 숨쉬기 (30초)"),
        (46, 66, "호흡곤란 1 — 헐떡이듯 힘들게 숨쉬기 (20초) · 몸은 움직이지 않기"),
        (66, 86, "다시 평소처럼 숨쉬기 (20초)"),
        (86, 106, "호흡곤란 2 — 헐떡이듯 힘들게 숨쉬기 (20초) · 몸은 움직이지 않기"),
        (106, 116, "다시 평소처럼 숨쉬기"),
        (116, 126, "천천히 일어나기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 50, "쓰러짐 → '낙상 의심' 또는 바닥 누움 '장시간 누움 확인 필요'")]),
})

# ---- S4c (2026-12-03 추가, v2.3): 바닥에 누워 뒤척이기 — 자는·쉬는 상황. 움직임이 있으면 경고하지 않는지 확인
SCENARIOS.update({
    "S4c": dict(name="바닥에 누워 뒤척이기 (자는·쉬는 상황)", place="매트 (바닥 영역 안)", steps=[
        (0, 8, "매트 앞에 서 있기 (기준 자세)"),
        (8, 16, "천천히 바닥에 앉았다가 눕기"),
        (16, 26, "누운 채 돌아눕기 (옆으로)"),
        (26, 36, "다시 반대쪽으로 돌아눕거나 팔·다리 자세 바꾸기"),
        (36, 46, "편하게 뒤척이며 쉬기 (5~8초마다 자세 바꾸기)"),
        (46, 54, "천천히 일어나기"),
        (54, 60, "서 있기")],
        expect=[("no_alarm", 0, 62, "낙상 의심·장시간 누움 경고 없음 (10초 안에 한 번씩 뒤척이면 '움직임 있음'으로 경고 보류)")]),
})

# ---- A·B·C (2026-12-03 추가 촬영 요청): A 취약 행동 · B 낙상 이후 움직임 · C 부분 관측. target = 요청 횟수.
#      판정 종류 추가: no_state:X = 구간 안에 상태 X 가 나오면 안 됨 / hold_alarm = 구간 내내 경고(낙상 의심·누움 확인·상향) 유지
_STAND = (0, 10, "매트 앞에 서 있기 (기준 자세 — 전신이 보이게)")
SCENARIOS.update({
    # A. 취약 행동
    "A1": dict(group="A 취약 행동", target=4, name="뒤로 넘어짐 모사", place="매트 (매트를 등지고)", steps=[
        (0, 10, "매트를 등지고 서 있기 (기준 자세)"),
        (10, 16, "쪼그려 엉덩이 먼저 매트에 대고, 턱을 당기며 뒤로 넘어지듯 눕기"),
        (16, 40, "누운 채 움직이지 않기"),
        (40, 48, "천천히 일어나기"),
        (48, 60, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 34, "뒤로 넘어짐 → '낙상 의심' 또는 누움 10초 '장시간 누움 확인 필요' (뒤로는 급하강을 놓칠 수 있음)"),
                ("state:RECOVERED", 40, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "A2": dict(SCENARIOS["S7b"], group="A 취약 행동", target=4, name="일어서다 주저앉은 뒤 쓰러짐 (S7b 와 같은 동작)"),
    "A3": dict(SCENARIOS["S5b"], group="A 취약 행동", target=2, name="벽 짚고 주저앉은 뒤 쓰러짐 (S5b 와 같은 동작)"),
    "A4": dict(group="A 취약 행동", target=2, name="의자에서 바닥 이동 (미끄러져 내려감)", place="바퀴 없는 의자 + 의자 옆 매트", steps=[
        (0, 6, "의자 옆에 서 있기 (기준 자세)"),
        (6, 14, "의자에 앉아 있기"),
        (14, 20, "몸이 옆으로 기울며 의자에서 매트로 미끄러져 내려가기"),
        (20, 42, "바닥에 누운 채 움직이지 않기"),
        (42, 50, "천천히 일어나기"),
        (50, 60, "서 있기")],
        expect=[("no_fall", 0, 14, "앉기까지 경고 없음"),
                ("alarm", 14, 36, "의자에서 바닥으로 → '낙상 의심' 또는 '장시간 누움 확인 필요'"),
                ("state:RECOVERED", 42, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "A5": dict(group="A 취약 행동", target=4, name="정상적으로 비교적 빠르게 눕기 (오경고 확인)", place="매트", steps=[
        _STAND,
        (10, 14, "한 손을 짚고 2~3초 만에 빠르게 앉았다 눕기 (평소 빨리 눕는 정도, 털썩 X)"),
        (14, 40, "누워서 쉬기 — 5~8초마다 팔·다리 자세 바꾸기"),
        (40, 48, "천천히 일어나기"),
        (48, 60, "서 있기")],
        expect=[("no_alarm", 0, 62, "빠르게 눕기 → '낙상 의심' 없음, 뒤척이므로 누움 경고도 없음")]),
    "A6": dict(group="A 취약 행동", target=2, name="정상적으로 천천히 눕기 (오경고 확인)", place="매트", steps=[
        _STAND,
        (10, 20, "한 손을 짚고 천천히 앉은 뒤, 천천히 등을 대고 눕기 (5~10초)"),
        (20, 40, "누워서 쉬기 — 5~8초마다 팔·다리 자세 바꾸기"),
        (40, 48, "천천히 일어나기"),
        (48, 60, "서 있기")],
        expect=[("no_alarm", 0, 62, "천천히 눕기 → '낙상 의심' 없음, 뒤척이므로 누움 경고도 없음")]),
    # B. 낙상 이후 움직임
    "B1": dict(group="B 낙상 이후 움직임", target=2, name="넘어지고 바로 일어나기", place="매트", steps=[
        _STAND,
        (10, 16, "무릎·손을 먼저 짚으며 옆이나 앞으로 쓰러지기"),
        (16, 20, "쓰러진 자세로 잠깐 (3~4초)"),
        (20, 28, "바로 일어나기"),
        (28, 45, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("fall", 10, 24, "쓰러짐 → '낙상 의심' (바닥 3초 유지 필요 — 너무 빨리 일어나면 놓칠 수 있음)"),
                ("state:RECOVERED", 20, 47, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "B2": dict(group="B 낙상 이후 움직임", target=2, name="넘어지고 움직이지만 계속 누워 있기", place="매트", steps=[
        _STAND,
        (10, 16, "무릎·손을 먼저 짚으며 옆이나 앞으로 쓰러지기"),
        (16, 56, "누운 채 계속 움직이기 — 팔 뻗기·몸 비틀기·돌아눕기 (일어나지는 않기)"),
        (56, 66, "천천히 일어나기"),
        (66, 75, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("fall", 10, 26, "쓰러짐 → '낙상 의심'"),
                ("no_state:RECOVERED", 18, 56, "누운 채 움직여도 '정상 복귀'로 풀리지 않음"),
                ("state:ESCALATED", 40, 58, "낙상 후 바닥 30초 → '미확인 경고 단계 상향' (움직여도)"),
                ("state:RECOVERED", 56, 77, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "B3": dict(group="B 낙상 이후 움직임", target=2, name="일어나려다 다시 눕기", place="매트", steps=[
        _STAND,
        (10, 16, "무릎·손을 먼저 짚으며 옆이나 앞으로 쓰러지기"),
        (16, 26, "누운 채 있기"),
        (26, 34, "팔로 짚고 상체를 일으키거나 무릎 꿇기까지 (서지는 않기)"),
        (34, 38, "힘이 빠진 듯 다시 눕기"),
        (38, 56, "누운 채 움직이지 않기"),
        (56, 64, "천천히 일어나기"),
        (64, 75, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("fall", 10, 26, "쓰러짐 → '낙상 의심'"),
                ("no_state:RECOVERED", 18, 56, "일어나려다 실패 → '정상 복귀'로 풀리지 않음"),
                ("state:RECOVERED", 56, 77, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "B4": dict(group="B 낙상 이후 움직임", target=2, name="넘어지고 40초간 조용히 누워 있기", place="매트", steps=[
        _STAND,
        (10, 16, "무릎·손을 먼저 짚으며 옆이나 앞으로 쓰러지기"),
        (16, 56, "누운 채 움직이지 않기 (40초)"),
        (56, 64, "천천히 일어나기"),
        (64, 75, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("fall", 10, 26, "쓰러짐 → '낙상 의심'"),
                ("state:ESCALATED", 40, 58, "낙상 후 바닥 30초 → '미확인 경고 단계 상향'"),
                ("state:RECOVERED", 56, 77, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "B5": dict(group="B 낙상 이후 움직임", target=2, name="정상적으로 누워 40초간 뒤척이기 (오경고 확인)", place="매트 (바닥 영역 안)", steps=[
        _STAND,
        (10, 18, "한 손을 짚고 천천히 앉았다가 눕기"),
        (18, 58, "누워서 뒤척이기 — 5~8초마다 돌아눕기·팔다리 자세 바꾸기 (40초)"),
        (58, 66, "천천히 일어나기"),
        (66, 75, "서 있기")],
        expect=[("no_alarm", 0, 77, "낙상 의심·장시간 누움 경고 없음 (뒤척이면 경고 보류)")]),
    "B6": dict(group="B 낙상 이후 움직임", target=2, name="정상적으로 누워 40초간 조용히 쉬기", place="매트 (바닥 영역 안)", steps=[
        _STAND,
        (10, 18, "한 손을 짚고 천천히 앉았다가 눕기"),
        (18, 58, "누운 채 가만히 쉬기 (40초)"),
        (58, 66, "천천히 일어나기"),
        (66, 75, "서 있기")],
        expect=[("no_fall", 0, 77, "천천히 누우므로 '낙상 의심' 없음"),
                ("state:LONG_LIE", 26, 44, "가만히 10초 → '장시간 누움 확인 필요' (설계상 확인 요청이 맞음)"),
                ("state:RECOVERED", 58, 77, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    # C. 부분 관측
    "C1": dict(group="C 부분 관측", target=2, name="하체 잘린 상태에서 서기·앉기", place="카메라 가까이 의자 (허리 아래가 화면 밖)", steps=[
        (0, 8, "멀리서 전신이 보이게 서 있기 (기준 자세)"),
        (8, 16, "카메라 쪽으로 다가가 허리 아래가 화면 밖으로 나가게 서기"),
        (16, 26, "그 자리에서 서 있기"),
        (26, 36, "카메라 가까운 의자에 앉기 (하체 잘린 채)"),
        (36, 46, "일어서기 → 서 있기"),
        (46, 52, "다시 앉기"),
        (52, 60, "일어나서 뒤로 물러나 전신 보이기")],
        expect=[("no_alarm", 0, 62, "하체가 잘려도 서기·앉기에서 경고 없음 ('판단 불가'는 괜찮음)")]),
    "C2": dict(group="C 부분 관측", target=2, name="신체 일부가 잘린 정상 눕기 (오경고 확인)", place="매트 (머리 또는 다리가 화면 밖으로 나가게)", steps=[
        _STAND,
        (10, 20, "한 손을 짚고 천천히 눕기 — 머리나 다리가 화면 밖으로 나가게"),
        (20, 44, "누워서 쉬기 — 5~8초마다 자세 바꾸기"),
        (44, 52, "천천히 일어나기"),
        (52, 60, "서 있기")],
        expect=[("no_fall", 0, 62, "일부가 잘린 정상 눕기 → '낙상 의심' 없음")]),
    "C3": dict(group="C 부분 관측", target=2, name="신체 일부가 잘린 낙상 모사", place="매트 (쓰러지면 머리 또는 다리가 화면 밖)", steps=[
        _STAND,
        (10, 16, "무릎·손을 먼저 짚으며 화면 가장자리 쪽으로 쓰러지기 (머리나 다리가 화면 밖)"),
        (16, 42, "누운 채 움직이지 않기"),
        (42, 50, "천천히 일어나기"),
        (50, 60, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 36, "일부 잘린 쓰러짐 → '낙상 의심' 또는 '장시간 누움 확인 필요' (놓칠 수 있음 — 확인용)"),
                ("state:RECOVERED", 42, 62, "일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "C4": dict(group="C 부분 관측", target=2, name="낙상 경고 이후 관측 중단", place="매트 + 보조자 (수건·종이로 카메라 가리기) — 혼자면 화면 밖으로 기어 나가기", steps=[
        _STAND,
        (10, 16, "무릎·손을 먼저 짚으며 옆이나 앞으로 쓰러지기"),
        (16, 24, "누운 채 움직이지 않기 (경고가 뜨는지 확인)"),
        (24, 44, "보조자가 카메라를 가리기 (혼자면 매트 밖·화면 밖으로 기어 나가기) — 20초"),
        (44, 50, "가린 것 치우기 / 화면 안으로 돌아오기 (누운 채)"),
        (50, 58, "천천히 일어나기"),
        (58, 70, "서 있기")],
        expect=[("no_fall", 0, 10, "처음 10초 경고 없음"),
                ("alarm", 10, 24, "쓰러짐 → 경고 시작"),
                ("hold_alarm", 26, 44, "보이지 않는 동안에도 경고 유지 (해제·복귀 안 됨)"),
                ("state:RECOVERED", 50, 72, "다시 보이고 일어나 2초 서 있으면 '정상 자세 복귀'")]),
    "C5": dict(group="C 부분 관측", target=2, name="정상 화면 이탈 및 재진입 (오경고 확인)", place="화면 옆 출입 공간", steps=[
        (0, 8, "화면 가운데 서 있기 (기준 자세)"),
        (8, 14, "걸어서 화면 밖으로 나가기"),
        (14, 30, "화면 밖에서 기다리기 (16초)"),
        (30, 36, "걸어서 화면 안으로 들어오기"),
        (36, 44, "서 있기"),
        (44, 50, "반대쪽으로 화면 밖에 나갔다가"),
        (50, 54, "바로 다시 들어오기"),
        (54, 60, "서 있기")],
        expect=[("no_alarm", 0, 62, "나가고 들어올 때 경고 없음 ('사람 미검출'은 괜찮음)")]),
})

STATE_COLOR = {"NORMAL": (61, 220, 132), "DESCENT": (255, 210, 63), "CHANGE": (255, 210, 63), "LIE_WATCH": (255, 210, 63), "LIE_OK": (61, 220, 132),
               "FALL": (255, 59, 92), "ESCALATED": (255, 59, 92), "LONG_LIE": (255, 154, 46), "LYING_LONG": (255, 200, 0),
               "RECOVERED": (61, 220, 132), "UNKNOWN": (138, 147, 166), "INIT": (138, 147, 166), "NO_PERSON": (138, 147, 166),
               "CAMERA_ERROR": (138, 147, 166)}


class Stream:
    """/stream (MJPEG) 에서 최신 프레임만 유지."""
    def __init__(self):
        self.frame, self.ok, self.run = None, False, True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            try:
                r = urllib.request.urlopen(URL + "/stream", timeout=5)
                buf = b""
                while self.run:
                    chunk = r.read(16384)
                    if not chunk:
                        break
                    buf += chunk
                    a, b = buf.find(b"\xff\xd8"), buf.find(b"\xff\xd9")
                    while a != -1 and b != -1 and b > a:
                        img = cv2.imdecode(np.frombuffer(buf[a:b + 2], np.uint8), cv2.IMREAD_COLOR)
                        if img is not None:
                            self.frame, self.ok = img, True
                        buf = buf[b + 2:]
                        a, b = buf.find(b"\xff\xd8"), buf.find(b"\xff\xd9")
                    if len(buf) > 2_000_000:
                        buf = b""
            except Exception:
                self.ok = False
                time.sleep(1)


class State:
    def __init__(self):
        self.s, self.run = {}, True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            try:
                self.s = json.load(urllib.request.urlopen(URL + "/state", timeout=2))
            except Exception:
                self.s = {}
            time.sleep(0.1)


def beep(path):
    try:
        subprocess.Popen(["paplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def evaluate(expect, log):
    res = []
    for kind, a, b, desc in expect:
        win = [r for r in log if a <= r["t"] <= b]
        if kind == "no_fall":
            hit = [r["t"] for r in win if r["state"] == "FALL"]
            ok = not hit
            detail = "경고 없음" if ok else f"{hit[0]:.1f}초에 '낙상 의심'"
        elif kind == "fall":   # 구간 안에서 '낙상 의심'이 새로 시작되어야 함 (이전 경고가 이어진 것은 제외)
            hit, prev_state = [], None
            for r in log:
                if a <= r["t"] <= b and r["state"] == "FALL" and prev_state != "FALL":
                    hit.append(r["t"])
                prev_state = r["state"]
            carried = any(r["state"] == "FALL" for r in log if abs(r["t"] - a) < 0.15)
            ok = bool(hit)
            detail = (f"{hit[0]:.1f}초에 '낙상 의심' 시작 (단계 시작 후 {hit[0] - a:.1f}초)" if hit else "구간 안에 새 '낙상 의심' 없음") + \
                     (" — 구간 시작 때 이전 경고가 남아 있었음" if carried and not hit else "")
        elif kind == "no_alarm":   # 낙상 의심·장시간 누움·단계 상향 어떤 경고도 없어야 함
            hit = [(r["t"], r["state"]) for r in win if r["state"] in ("FALL", "LONG_LIE", "ESCALATED")]
            ok = not hit
            detail = "경고 없음" if ok else f"{hit[0][0]:.1f}초에 '{hit[0][1]}'"
        elif kind == "alarm":   # 낙상 의심 또는 장시간 누움(단계 상향 포함)이 구간 안에서 새로 시작
            hit, prev_state = [], None
            for r in log:
                if a <= r["t"] <= b and r["state"] in ("FALL", "LONG_LIE", "ESCALATED") and prev_state not in ("FALL", "LONG_LIE", "ESCALATED"):
                    hit.append((r["t"], r["state"]))
                prev_state = r["state"]
            ok = bool(hit)
            detail = f"{hit[0][0]:.1f}초에 '{hit[0][1]}' 시작" if hit else "구간 안에 경고 없음"
        elif kind.startswith("vital:") or kind.startswith("no_vital:"):   # 레이더 바이탈 추적 상태 (vital_watch.py)
            st = kind.split(":")[1]
            hit = [r["t"] for r in win if r.get("vital") == st]
            ok = bool(hit) if kind.startswith("vital:") else not hit
            detail = (f"{hit[0]:.1f}초에 바이탈 '{st}'" if hit else f"구간 안에 바이탈 '{st}' 없음")
        elif kind.startswith("no_state:"):   # 구간 안에 상태 X 가 나오면 안 됨
            st = kind.split(":")[1]
            hit = [r["t"] for r in win if r["state"] == st]
            ok = not hit
            detail = f"'{st}' 없음" if ok else f"{hit[0]:.1f}초에 '{st}'"
        elif kind == "hold_alarm":   # 구간 내내 경고 유지 (관측 중단 중에도 해제되면 안 됨)
            bad = [(r["t"], r["state"]) for r in win if r["state"] not in ("FALL", "LONG_LIE", "ESCALATED")]
            ok = bool(win) and not bad
            detail = ("경고 유지" if ok else (f"{bad[0][0]:.1f}초에 '{bad[0][1]}' (경고 풀림)" if bad else "기록 없음"))
        else:
            st = kind.split(":")[1]
            hit = [r["t"] for r in win if r["state"] == st]
            ok = bool(hit)
            detail = f"{hit[0]:.1f}초에 '{st}'" if hit else f"구간 안에 '{st}' 없음"
        res.append(dict(kind=kind, window=[a, b], expect=desc, ok=ok, detail=detail))
    return res


def compose(frame, sc, t, step_i, st, persons, mark_t, total):
    canvas = np.full((H, W, 3), (22, 17, 14), np.uint8)
    if frame is not None:
        fh, fw = frame.shape[:2]
        s = min(760 / fw, 600 / fh)
        fr = cv2.resize(frame, (int(fw * s), int(fh * s)))
        canvas[60:60 + fr.shape[0], 20:20 + fr.shape[1]] = fr
    img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    fb = lambda n: ImageFont.truetype(FONT_B, n)
    fr_ = lambda n: ImageFont.truetype(FONT_R, n)
    d.text((20, 14), f"{sc['id']}  {sc['name']}", font=fb(28), fill=(233, 236, 242))
    d.text((W - 260, 18), f"{max(t, 0):5.1f} / {total}초", font=fb(26), fill=(233, 236, 242))
    x0 = 800
    if t < 0:
        d.text((x0, 90), "준비", font=fb(40), fill=(255, 197, 49))
        d.text((x0, 150), f"{-t:.0f}", font=fb(120), fill=(255, 197, 49))
        d.text((x0, 300), sc["steps"][0][2], font=fb(26), fill=(233, 236, 242))
        d.text((x0, 350), f"준비물: {sc['place']}", font=fr_(20), fill=(170, 178, 195))
    elif step_i is not None:
        a, b, cue = sc["steps"][step_i]
        d.text((x0, 70), f"{step_i + 1}/{len(sc['steps'])} 단계 · 남은 {b - t:4.1f}초", font=fr_(22), fill=(170, 178, 195))
        y = 105
        for line in wrap(cue, 13):
            d.text((x0, y), line, font=fb(36), fill=(255, 255, 255))
            y += 46
        if step_i + 1 < len(sc["steps"]):
            d.text((x0, y + 8), "다음: " + sc["steps"][step_i + 1][2], font=fr_(20), fill=(170, 178, 195))
        bar = int(440 * (t - a) / max(b - a, 1e-6))
        d.rectangle([x0, y + 44, x0 + 440, y + 52], fill=(42, 48, 60))
        d.rectangle([x0, y + 44, x0 + bar, y + 52], fill=(90, 169, 255))
    f = st.get("fall") or {}
    state = f.get("state", "-")
    col = STATE_COLOR.get(state, (200, 200, 200))
    d.rectangle([x0 - 10, 420, W - 20, 700], outline=col, width=4)
    d.text((x0, 432), "개선 판단", font=fr_(20), fill=(170, 178, 195))
    d.text((x0, 460), f.get("label", "서버 응답 없음"), font=fb(48), fill=col)
    for i, line in enumerate(wrap(f.get("reason", ""), 30)[:2]):
        d.text((x0, 520 + 26 * i), line, font=fr_(19), fill=(220, 224, 232))
    num = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"
    old = (st.get("pred") or {}).get("label", "-")
    d.text((x0, 580), f"골반 하강 {num(f.get('hip_drop'))} · 하강 속도 {num(f.get('hip_v'))} · 몸통 {num(f.get('torso_deg'), 0)}°",
           font=fr_(19), fill=(220, 224, 232))
    d.text((x0, 606), f"기존 자세 판단 {old} · 사람 {persons}명 · 바닥 높이 {num(f.get('low_s'), 1)}초",
           font=fr_(19), fill=(220, 224, 232))
    if persons and persons > 1:
        d.text((x0, 640), "※ 화면에 사람이 여러 명 — 한 명만 서 주세요", font=fb(20), fill=(255, 84, 104))
    if mark_t is not None:
        d.text((x0, 668), f"바닥 닿음 표시 {mark_t:.1f}초", font=fr_(18), fill=(255, 197, 49))
    d.text((20, 680), "C = 바닥 닿은 순간 표시   Q = 중단", font=fr_(18), fill=(138, 147, 166))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def wrap(s, n):
    out, cur = [], ""
    for w in s.split(" "):
        if len(cur) + len(w) + 1 > n and cur:
            out.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        out.append(cur)
    return out


def follow():
    """GUI 녹화(/api/rec/start)용 안내 창: 서버의 녹화 진행 상태를 그대로 따라가며 처음 S1~S5 때와 같은 전체 화면을 띄운다.
    녹화·저장은 서버(scenario_rec.py)가 한다. 이 창은 보여 주기만 한다. Q/ESC = 녹화 중지(서버에 요청), C = 바닥 닿음 표시 없음(서버 기록 사용)."""
    stream, state = Stream(), State()
    win = "Live Scenario"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1920, 1080)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    last_key, idle_since, last_cd = None, None, None
    while True:
        try:
            rec = json.load(urllib.request.urlopen(URL + "/api/rec/state", timeout=2))
        except Exception:
            rec = {}
        st = state.s
        persons = (st.get("pred") or {}).get("persons")
        if rec.get("active"):
            idle_since = None
            sc = dict(SCENARIOS[rec["id"]], id=rec["id"])
            t = float(rec.get("t", 0))
            step_i = next((i for i, (a, b, _) in enumerate(sc["steps"]) if a <= t < b), None)
            key = (rec["id"], step_i if t >= 0 else "cd")
            if key != last_key:
                beep(SND_GO if t >= 0 else SND_STEP)
                last_key = key
            if t < 0 and int(-t) != last_cd:
                last_cd = int(-t)
                beep(SND_STEP)
            img = compose(stream.frame, sc, t, step_i, st, persons, None, sc["steps"][-1][1])
            if rec.get("paused"):
                cv2.putText(img, "PAUSED", (900, 380), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 255), 3)
        else:
            idle_since = idle_since or time.time()
            q = rec.get("queue") or []
            img = np.full((H, W, 3), (22, 17, 14), np.uint8)
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            d = ImageDraw.Draw(pil)
            last = rec.get("last") or {}
            if q:
                d.text((60, 200), f"다음 시나리오 {q[0]} 준비", font=ImageFont.truetype(FONT_B, 56), fill=(255, 197, 49))
                d.text((60, 300), SCENARIOS.get(q[0], {}).get("name", ""), font=ImageFont.truetype(FONT_B, 40), fill=(233, 236, 242))
                d.text((60, 370), "첫 단계는 서 있기입니다. 자리를 잡아 주세요.", font=ImageFont.truetype(FONT_R, 30), fill=(170, 178, 195))
            else:
                d.text((60, 200), "녹화 끝 — 저장됨", font=ImageFont.truetype(FONT_B, 56), fill=(61, 220, 132))
            if last:
                d.text((60, 470), f"{last.get('scenario')} 자동 판정: {'통과' if last.get('auto_pass') else '실패'}"
                       + (" (중단)" if last.get("stopped_early") else ""), font=ImageFont.truetype(FONT_B, 34),
                       fill=(61, 220, 132) if last.get("auto_pass") else (255, 84, 104))
                for i, c in enumerate((last.get("checks") or [])[:5]):
                    d.text((60, 530 + 36 * i), ("✓ " if c["ok"] else "✗ ") + c["detail"][:70], font=ImageFont.truetype(FONT_R, 24),
                           fill=(220, 224, 232))
            img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
            if not q and time.time() - idle_since > 6:
                break
        cv2.imshow(win, cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_LINEAR))
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            try:
                urllib.request.urlopen(urllib.request.Request(URL + "/api/rec/stop", data=b"{}", method="POST",
                                                              headers={"Content-Type": "application/json"}), timeout=2)
            except Exception:
                pass
        time.sleep(0.1)
    stream.run = state.run = False
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", default="S1")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--countdown", type=float, default=5)
    ap.add_argument("--duration", type=float, default=None, help="시험용으로 길이를 줄일 때 (기본: 시나리오 길이)")
    ap.add_argument("--no-window", action="store_true", help="창 없이 녹화만 (점검용)")
    ap.add_argument("--follow", action="store_true", help="GUI 녹화(서버) 진행을 따라가는 안내 창만 띄움 (녹화는 서버가 함)")
    a = ap.parse_args()
    if a.follow:
        return follow()
    if a.list:
        for k, v in SCENARIOS.items():
            print(k, v["name"], "|", v["place"])
        return
    sc = dict(SCENARIOS[a.scenario], id=a.scenario)
    total = a.duration or sc["steps"][-1][1]
    try:
        health = urllib.request.urlopen(URL + "/health", timeout=3).read().decode().strip()
    except Exception as e:
        sys.exit(f"검출 서버 응답 없음 ({e}). 먼저 scripts/cam.sh start detect")
    if "fall=" not in health:
        sys.exit("서버에 개선 판단(fall)이 없음: " + health)
    out = os.path.join(HERE, time.strftime("%Y%m%d_%H%M%S_") + a.scenario)
    os.makedirs(out)
    vw = cv2.VideoWriter(os.path.join(out, "run.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    stream, state = Stream(), State()
    win = "Live Scenario"
    if not a.no_window:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1920, 1080)
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    log, mark_t, last_step, last_cd = [], None, None, None
    t_start = time.time() + a.countdown
    nxt, stopped = time.time(), False
    print(f"{a.scenario} {sc['name']} 시작 ({a.countdown:.0f}초 후) → {out}", flush=True)
    while True:
        now = time.time()
        t = now - t_start
        if t > total:
            break
        if t < 0 and (last_cd is None or int(-t) != last_cd):
            last_cd = int(-t)
            beep(SND_STEP)
        step_i = next((i for i, (s, e, _) in enumerate(sc["steps"]) if s <= t < e), None)
        if t >= 0 and step_i != last_step and step_i is not None:
            beep(SND_GO)
            print(f"  {t:5.1f}s  ▶ {sc['steps'][step_i][2]}", flush=True)
            last_step = step_i
        st = state.s
        f = st.get("fall") or {}
        persons = (st.get("pred") or {}).get("persons")
        if t >= 0:
            log.append(dict(t=round(t, 2), step=step_i + 1 if step_i is not None else "", state=f.get("state", ""),
                            label=f.get("label", ""), reason=f.get("reason", ""), hip_drop=f.get("hip_drop"),
                            hip_v=f.get("hip_v"), torso=f.get("torso_deg"), low_s=f.get("low_s"), lying_s=f.get("lying_s"),
                            posture_old=(st.get("pred") or {}).get("label"), persons=persons, fps=st.get("fps"),
                            cam_ok=st.get("cam_ok")))
        img = compose(stream.frame, sc, t, step_i, st, persons, mark_t, total)
        vw.write(img)
        if not a.no_window:
            cv2.imshow(win, cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_LINEAR))  # 화면 표시만 확대 (녹화는 1280×720)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                stopped = True
                break
            if k in (ord("c"), ord("C")) and t >= 0:
                mark_t = round(t, 2)
                print(f"  {t:5.1f}s  바닥 닿음 표시", flush=True)
        nxt += 1.0 / FPS
        time.sleep(max(0, nxt - time.time()))
    vw.release()
    stream.run = state.run = False
    if not a.no_window:
        cv2.destroyAllWindows()
    res = evaluate(sc["expect"], log)
    fall_t = next((r["t"] for r in log if r["state"] == "FALL"), None)
    seq = []
    for r in log:
        if not seq or seq[-1][1] != r["state"]:
            seq.append((r["t"], r["state"]))
    summ = dict(scenario=a.scenario, name=sc["name"], started=time.strftime("%F %T", time.localtime(t_start)),
                duration_s=round(log[-1]["t"], 1) if log else 0, stopped_early=stopped, samples=len(log),
                server=health, first_fall_s=fall_t, contact_mark_s=mark_t,
                latency_from_contact_s=round(fall_t - mark_t, 2) if fall_t is not None and mark_t is not None and fall_t >= mark_t else None,
                max_persons=max([r["persons"] or 0 for r in log] or [0]),
                camera_lost_samples=sum(1 for r in log if r["cam_ok"] is False),
                state_sequence=seq, checks=res, auto_pass=all(c["ok"] for c in res) and not stopped,
                note="자동 판정은 서버 상태 기록과 예정 시간 구간 비교. 수행자가 안내와 다르게 움직였다면 영상(run.mp4)을 보고 판단")
    with open(os.path.join(out, "states.csv"), "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(log[0].keys()) if log else ["t"])
        w.writeheader()
        w.writerows(log)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: summ[k] for k in ("scenario", "duration_s", "first_fall_s", "contact_mark_s", "max_persons", "auto_pass")},
                     ensure_ascii=False))
    for c in res:
        print(("  통과 " if c["ok"] else "  실패 ") + f"[{c['window'][0]}~{c['window'][1]}초] {c['expect']} → {c['detail']}")
    print("상태 변화:", " → ".join(f"{s}({t:.0f}s)" for t, s in seq))


if __name__ == "__main__":
    main()
