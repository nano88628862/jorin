# room_monitor (종합설계 낙상 감지) — Jetson 작업 규칙

이 폴더는 Jetson Orin Nano(`/home/jorin/room_monitor`)에 있다. Claude Code가 이 폴더에서 실행되면 **Jetson 위에서 실행되는 것**이므로 명령을 직접(로컬로) 실행한다. ssh로 다시 접속하지 않는다. 사용자에게는 한국어로 답한다.
노트북에서 원격으로 작업하는 방법은 `~/capstone_laptop_kit/CLAUDE.md`에 있다.

## 핵심 정보
- 카메라: Logitech C920 `/dev/video0`. 한 번에 한 프로세스만 사용할 수 있다.
- Python은 반드시 `.venv/bin/python`을 쓴다 (torch 2.8 / ultralytics / TensorRT, `constraints.txt` 고정). 패키지·JetPack·CUDA를 업그레이드하지 않는다.
- 영상 서버는 `127.0.0.1:8080`에서만 열린다(학교 Wi-Fi에 노출 금지, `0.0.0.0`으로 바꾸지 않는다).
- 팀원 파일은 삭제하거나 덮어쓰지 않는다. 수정할 때는 `파일.bak.YYYYmmdd_HHMMSS`로 백업을 먼저 만든다.
- `scripts/git_autosync.sh`가 `~/room_monitor_github`로 복사해서 GitHub에 올린다. 비밀정보를 이 폴더에 두지 않는다.

## 자연어 요청 → 실행
명령을 실행한 뒤 **출력을 확인하고** 성공/실패를 보고한다.

| 요청 | 실행 |
|---|---|
| "검출 모드 켜 줘" | `scripts/cam.sh status`로 확인 → 꺼져 있으면 `scripts/cam.sh start detect`, 일반 모드로 켜져 있으면 `scripts/cam.sh restart detect`, 이미 detect 모드면 그대로 둔다 |
| "카메라 켜 줘" (원본 영상) | `scripts/cam.sh start` |
| "카메라/검출 꺼 줘" | `scripts/cam.sh stop` → `status`로 꺼졌는지 확인 |
| "상태 확인해 줘" | `scripts/cam.sh status` (`/health`: mode, fps, persons, posture, rec) |
| "오류 확인해 줘" | `scripts/cam.sh log 50`, `ls /dev/video*`, `fuser -v /dev/video0` |
| "실행 중인 프로그램 확인해 줘" | `ps -eo pid,etime,pcpu,pmem,cmd --sort=-pcpu | grep -E "python|yolo" | grep -v grep; ss -tlnp` |

서버를 켠 뒤에는 사용자에게 반드시 다음 내용을 안내한다. 포트 전달은 **사용자가 직접** 한다.
- **영상 보기:**
  1. VS Code 하단 **포트(PORTS)** 탭 → **포트 전달** → `8080`을 입력한다.
  2. 포트 탭의 "전달된 주소"(보통 `localhost:8080`)를 브라우저에서 연다.
  - 이미 다른 창이 8080을 쓰고 있으면 VS Code가 8081처럼 다른 로컬 포트를 배정한다. 포트 탭에 표시된 주소를 쓴다.
  - VS Code 없이 볼 때: `ssh -N -L 8080:127.0.0.1:8080 jorin@<젯슨IP>` 후 `http://localhost:8080`
- **포트 전달은 VS Code 창마다 따로 걸린다.** 다른 창(예: `~/my_project`를 연 창)에서 서버를 켰다면 그 창에만 전달이 걸려 있다. 서버는 어느 창에서 켜든 `~/room_monitor`의 같은 프로세스 하나다.

## 데이터 수집 프로그램 (2026-12-02 업데이트, schema 2)
- 구성: `pose_stream.py`(서버) · `collect.py`(세션·저장) · `scenarios.py`(시나리오 24개 + 기본 자세 12개) · `posture.py`(1차 자세 판단, 수정 안 함) · `web/detect.html`(촬영 화면) · `web/review.html`(검토 화면)
- 촬영 화면: `http://localhost:8080` / 검토 화면(실제 동작 구간 수정): `http://localhost:8080/review`
- 모델: `--model auto`(기본). `models/yolo11s-pose.engine`(TensorRT FP16)을 시험 추론해 보고, 실패하면 `models/yolo11s-pose.pt`로 자동 복구. `/health`의 `model=`과 화면 상단에 표시된다.
  2026-12-02 비교(200프레임): 인원수 100% 일치, 관절 평균 오차 2.4px, 지연 33.2→28.5ms.
- 저장: `recordings/collect_<시각>_<피험자ID>/` = raw.mp4, frames.csv, keypoints.jsonl, events.jsonl, meta.json, summary.json, (검토 후) annotations.json. 필드 설명은 `collect.py` 맨 위 주석에 있다.
  - 라벨 분리: `scenario`/`cls`(시나리오) · `label`(구간 실제 자세, 타이머 예정값) · `pred`/`pred_smooth`(AI) · `act`(촬영자 M 표시) — 섞지 않는다.
  - 타이머 구간은 예정값이다. 실제 동작 구간은 `annotations.json` → `summary.json`의 `marks` 순으로 우선한다.
- 품질 검사: `.venv/bin/python tools/check_recording.py recordings/<폴더>` (읽기 전용)
- 모델 비교: 서버를 끈 뒤 `.venv/bin/python tools/compare_models.py <영상.mp4>`
- 진행률 목표: `cfg/collect_targets.json` (시나리오당 횟수, 기본 5 → 24×5=120). 화면에서 바꿀 수 있다.
- 촬영 데이터(`recordings/`)는 개인·생체 데이터이므로 GitHub 자동 업로드에서 제외되어 있다. 이 제외를 풀지 않는다.
- 2026-12-01 이전(schema 1) 데이터는 영상 저장 FPS가 25로 고정되어 영상 시간이 실제와 다르다(예: 560초 → 497초). 시간은 keypoints.jsonl의 `t`를 기준으로 쓴다. 기존 파일은 수정하지 않는다.
- 서버 재시작 전에는 `/health`의 `rec=off`(촬영 중 아님)를 반드시 확인한다.
- 낙상 모사 시나리오는 **데이터 수집용**이다. 낙상 자동 판단은 아직 구현되지 않았다.

## 알려진 문제
- Jetson 부팅 직후 첫 실행에서 `CUBLAS_STATUS_ALLOC_FAILED`가 날 수 있다(GPU 메모리). 서버는 모델 로딩을 2번 시도한다. 그래도 실패하면 `cam.sh restart detect`로 다시 시작한다. GPU를 쓰는 다른 프로그램(벤치마크, 모델 비교 등)과 동시에 실행하지 않는다.
- `myprogram.service`(예전 라인트레이싱 `~/my_project/save_image.py`)가 약 3초마다 크래시·재시작하며 `/dev/video0`을 잠깐씩 잡는다. `cam.sh start`가 최대 8초까지 기다렸다가 카메라를 잡는다. 근본 해결(`sudo systemctl disable --now myprogram.service`)은 사용자 승인을 받은 뒤 사용자가 직접 실행한다.

## 낙상 판단 v2 · 관제 연동 (2026-12-02 추가)
- 판단: `fall_detector.py` v2 = 경로 A 급하강 낙상 의심 + 경로 B 장시간 바닥 누움(3/10/30초). v1 은 `fall_detector_v1.py`(비교용, `/live` 비교 탭).
  경로 A 값은 `analysis/optimize_v2.py`(개발 데이터·사람 단위 4겹)로 선정. 바꾸면 그 스크립트를 다시 돌려 근거를 남긴다.
- 화면: `http://localhost:8080/live` — 개선 판단(v2)·비교·실시간 테스트·설정(바닥 영역·누움 시간·관제 연동).
  카메라를 옮기면 설정 탭에서 **바닥 영역을 다시 지정**한다(`cfg/floor_roi.json`). 누움 시간은 `cfg/fall_params.json`.
  2026-12-04: 카메라 영상(/stream·스냅샷·`/demo`)은 원본 + 시각만 표시 — 바닥 영역 선(`--show-roi`)·관절/사람 박스/하단 상태 글자(`--overlay`)는 기본 끔. 판단에는 영향 없음.
- 사건·관제: `events.py`. 저장 `events/`(GitHub 업로드 제외). API: GET `/api/events`, `/api/events/stream`(SSE),
  POST `/api/events/<id>/received`·`/action`(acknowledged/responding/resolved/false_alarm), `/api/events/test`(시험 이벤트, test=true).
  웹훅은 `cfg/control_center.json` 의 webhook_url (2xx 응답일 때만 전달 성공, 실패 시 5회 재시도).
- 응급관제센터 GUI 본체는 노트북·팀원 PC 에 있다(Jetson 에 없음). 새로 만들지 말고 위 API 로 연결한다.
- 실시간 테스트 결과: `live_tests/live_tests.jsonl`. 1분 시나리오 녹화: `live_runs/run_scenario.py S1~S5`.
- 프로세스를 끌 때 `pkill -f <패턴>`을 쓰지 않는다(Claude 셸 자신의 명령줄과 일치해 셸이 종료됨). PID 로 종료한다.

## 2026-12-03 현재 판단 구성 (v2.2)
- 실시간: `fall_detector.py` v2.2 (RF 미사용). v2.1 = 정상 복귀 시 골반 높이 기준 서기 인정, v2.2 = 연속 하강 조건
  (급하강이 바닥 높이 시작 1.5초 이내였거나 진입 속도 ≥0.5 일 때만 FALL. 앉았다 멈춘 뒤 천천히 눕기는 LONG_LIE 경로로)
  + 바닥 영역 없고 높이로 판단 불가하면 '위치 미확인'으로 누움 시간 측정.
- **2026-12-03 21시 이후: RF 꺼짐 (사용자 요청)** — RF 구조(rescue) 모드가 급하강 없이 누운 모습만으로 낙상 의심을 냄. 실시간은 `v2.5` 만 사용.
  v2.5 = 상체 세운 앉은 자세(몸통 < 35°, 누운 모양 아님) 10초 → 정상 복귀(`recovered_by=sit`). 다시 켤 때는 필터 모드만 검토(`train_rf.py --modes v2,filter`).
- (이전) 적용: `rf-20261203_2041` (데이터 수집 221회 + 시나리오 녹화 55회, 기존 데이터 부분 검출 78.7%·오경고 5.5%). 시나리오 녹화는 `analysis/live_takes.py` 가 시간표로 라벨(쓰러짐 ±1초 제외), `--no-live` 로 뺄 수 있음.
  적용 안전장치: 기존 데이터 부분 검출률이 적용 중 모델 교차검증 검출률보다 낮으면 적용 안 함. 빠른 정상 눕기(A5)는 여전히 4/4 낙상 의심.
- (이전) RF(`fall_rf.py`, `analysis/train_rf.py`): 2026-12-03 20:10 재학습본 `rf-20261203_2010`(`cfg/fall_model.json` enabled=true, 결합 mode=both).
  221회 시도(오늘 15:30 이후 64회 추가, 8명)·사람 단위 교차검증: 검출 v2 68.0% → v2+RF 76.0%, 오경고 6.8% 동일, F1 0.750→0.803.
  오늘 P01 세션은 2명이 찍었으나 한 묶음 `P01_1203` 으로 처리(검증상 보수적). 앞으로는 사람마다 다른 피험자 ID 사용. `live_runs/` 시나리오 녹화는 RF 학습에 쓰이지 않는다.
  추가 촬영 후 재학습: `nice -n 10 .venv/bin/python analysis/train_rf.py` (나아질 때만 자동 적용)
- 회귀 시험: `nice -n 10 .venv/bin/python analysis/eval_v22.py` (개발 데이터 + live_runs 녹화본 다시 검출)
- 녹화 시나리오: S1~S14 + S5b·S7b (`live_runs/run_scenario.py`), GUI `/live` 시나리오 탭. 수집 항목 26개(주저앉은 뒤 쓰러짐 2개 추가).
- 카메라를 옮겼으면(현재 실험실) `/live` 설정 탭에서 바닥 영역을 지정해야 바닥/침대 구분이 된다.

## 레이더 (2026-12-03 추가)
- 장치: IWR6843ISK (CP2105) `/dev/ttyUSB0`=CLI 115200, `/dev/ttyUSB1`=데이터 921600. 펌웨어 = TI **Vital Signs with People Tracking** (SDK 3.5).
- cfg: `cfg/vital_signs_ISK_2m.cfg` (TI Radar Toolbox 4.30 원본, 추적 영역 정면 0.5~2m), 서버 기본값은 `cfg/vital_signs_ISK_2m_h1.cfg` (설치 높이 1m·아래 15°, 대략값). **`cfg/iwr6843isk_3dpt.cfg` 를 보내면 보드가 멈춘다** (이 펌웨어 전용 cfg 아님).
- 수신: `radar.py` 가 `pose_stream.py` 안에서 돈다(`--radar off` 로 끔). 보드가 이미 프레임을 보내면 cfg 를 다시 보내지 않는다(실행 중 sensorStop → 멈춤). 멈춰 있으면 cfg 자동 전송.
  CLI 무응답이면 레이더 5V 전원을 뺐다 꽂는다. 포트는 한 프로세스만 → 서버가 켜져 있으면 `radar_test.py`·`radar.py` 단독 실행 금지.
- 화면: `http://localhost:8080/radar` (호흡·심박 값/파형, 들숨 탭 비교, 점구름·트랙, 지연 측정, 카메라↔레이더 시간차 측정).
  API: GET `/api/radar/state`, `/api/radar/stream`(SSE, 약 11Hz), `/api/radar/ping` · POST `/api/radar/sync {"sec":20}`. `/health` 에 `radar=ok rfps= br= hr=`.
- TLV 1040(136B '<2H33f') = id, rangeBin, breathDeviation, heartRate, breathRate, heartWave[15], breathWave[15] — TI 시각화 도구 배치로 추정, 실측 확인 중.
  바이탈 갱신은 실측 16프레임(1.44초)마다, 계산 창 300프레임(27초).
- 수집 세션(`recordings/`)에는 아직 레이더를 저장하지 않는다(`radar.recorded=false`).
- 바이탈 시나리오 V0~V10 (`live_runs/run_scenario.py`, `/radar` 또는 `/live` 시나리오 탭에서 시작). **모든 녹화(시나리오 S·V, 데이터 수집)는 레이더를 같은 폴더에
  `radar.jsonl`(meta·frame·vitals·camera·tap·mark·summary, t=time.time()) + `radar_summary.json` 으로 자동 저장**한다(`pose_stream._radar_follow`).
  레이더 기록은 건강 데이터라 `git_autosync.sh` 에서 업로드 제외(radar.jsonl, radar_summary.json).

## 추가 촬영 A·B·C (2026-12-03 추가)
- `live_runs/run_scenario.py` 에 A1~A6(취약 행동)·B1~B6(낙상 이후 움직임)·C1~C5(부분 관측) 17개, 시나리오마다 `target`(요청 횟수, 합계 40회).
  `/live` 시나리오 탭에 그룹별 완료/목표 횟수(끝까지 녹화된 것만 셈, `scenario_rec.run_counts()`) + "남은 횟수만큼 순차 녹화" 버튼.
- 판정 종류 추가: `no_state:X`(구간 안에 X 나오면 실패), `hold_alarm`(구간 내내 경고 유지, 관측 중단 확인용).
- A2=S7b, A3=S5b 와 같은 동작(ID 만 다름). `analysis/eval_v22.py`·`transition_features.py` 는 아직 `_S*` 폴더만 읽는다.

## 낙상 후 바이탈 추적 · 관제 3단계 (2026-12-03 추가)
- 구조: 카메라 낙상 판단(사건 FALL·LONG_LIE) → `vital_watch.py` 가 그 사건 동안 레이더 **호흡 신호 세기(breath_dev)** 추적 → 약하게 유지되면 `WEAK`(호흡 약함 의심)
  → `events.on_vital` 이 같은 관제 사건을 **stage 3**(`vital_alert=true`, change=`vital_alert`, webhook 전달). 이벤트에 `vital` 필드(상태·세기·기준) 추가.
- 판단(v2, 기본값): 사건(또는 새 누움) 시작 후 15초 안정 대기 → **원본 호흡 파형(breath_wave) 최근 4초 표준편차** < min(0.06, 0.35×본인 기준선) 이 3초 이상.
  재검증: 숨 참기 후 10~20초(중간 12.5초) 감지, 정상 누움 오경고 0. 레이더 펌웨어 지연 약 8~10초가 하한. (v1 = breath_dev 10초 중앙값·6초 유지·30초 대기: 8~25초, 오경고 1) 레이더 트랙 없으면 `NO_TARGET`(확인 불가, 경고 아님).
  값은 `cfg/vital_params.json` 으로 덮어쓸 수 있다(없으면 기본값). 바꾸면 `nice -n 10 .venv/bin/python analysis/eval_vital.py` 로 다시 확인.
- **호흡수(br)·심박(hr) 숫자는 판단에 쓰지 않는다**: 빈 방에서도 값이 나옴, 숨 참아도 정상처럼 나옴, 들숨 탭 대비 약 절반(2026-12-03 강의실 V0·V2·V10).
  시험용 기준이며 무호흡 진단이 아니다.
- **v2.6 (2026-12-04)**: 낙상 의심(FALL)도 바닥 누움 30초 + 레이더 호흡 NORMAL 이면 `LIE_OK` 로 해제(빠른 정상 눕기 오경고 대응, 사용자 결정). 급하강 기준 v_fall 은 0.8 유지
  (가상 시험: 1.0 이면 검출 74→67%, 정상 눕기 오경고 12→10/21 — 손해가 커서 안 올림). 숨 참기면 해제 취소 → 호흡 약함 응급상황.
- **v2.4 (2026-12-03 밤)**: 장시간 누움(LONG_LIE) 사건에서 바닥 누움 30초 이상 + 레이더 호흡 `NORMAL` → 상태 `LIE_OK`("바닥 누움 · 호흡 정상 (경고 해제)"), 2단계 상향 안 함, 이벤트 `vital_cleared`.
  사건은 열어 둔 채라 레이더 감시 계속 → `WEAK`·`NO_TARGET` 등이 되면 해제 취소(`vital_uncleared`). 급하강 `FALL` 은 해제하지 않음. 숨 멈춤 유지 3→5초(감지 중간 14.5초).
- 응급상황: 3단계가 되면 이벤트에 `emergency=true`·`headline`·`kind_ko="응급상황 (…)"`, `/live`·`/radar` 에 전체 화면 "🚨 응급상황 발생"(사건이 끝날 때까지, 닫기 가능, /live 경고음 체크 시 반복음).
- 관제센터 전달은 노트북 관제센터 서버 + 젯슨 `cc_bridge.py --cc http://<노트북IP>:8000` 둘 다 켜져 있어야 한다(사건 전체를 그대로 넘기므로 3단계·vital 필드도 전달됨).
- 표시: `/live` 개선 판단·시나리오 탭 "레이더 바이탈" 배너, `/radar` 상단 "낙상 후 바이탈 추적", `/health` 의 `vital=`. 시나리오 기대값 `vital:WEAK`·`no_vital:WEAK`(V9·V10).
- 레이더 배치: 1m 높이·아래 15° 면 바닥은 약 1.4m 부터 보이고 추적 영역은 정면 2m 까지 → 매트는 레이더 정면 1.5~1.8m, 카메라 기준 옆으로 눕기.

## 응급관제센터 연동 (cc_bridge.py)
- `cc_bridge.py`는 events.py API로 사건을 노트북 관제센터(monitoring-system/server.py)에 중계한다. 팀원 파일은 수정하지 않는다.
- 사용하는 API: `/api/events/stream`, `/api/events?open=1`, `/api/events/<id>/snapshot.jpg`, `/api/events/<id>/received`, `/api/events/<id>/action`, `/state`
- 사용하는 사건 필드: id, kind, kind_ko, stage, stage_reason, reason, recovered, sensor_status, admin.status/history, created_ts, test, drill
- 위 API·필드를 바꾸거나 새 사건 종류(kind)를 추가하면 이강옥에게 알린다 (관제센터 표시·등급 매핑 수정 필요).
- 실행: `.venv/bin/python cc_bridge.py --cc http://<노트북IP>:8000` (IP는 매번 확인)
- 연동 점검: `curl -X POST http://127.0.0.1:8080/api/events/test -H 'Content-Type: application/json' -d '{"note":"연동 확인"}'`
