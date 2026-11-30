# 노트북 설정 안내 (한 번만)

이 폴더(`/home/jorin/capstone_laptop_kit`)는 Jetson에 있습니다. 노트북으로 옮겨서 사용하세요.

## 1. 노트북 작업공간 만들기
1. 노트북에 종합설계 전용 폴더를 만듭니다. 예: `C:\Users\<사용자>\capstone`
   (DOFBOT 폴더와는 따로 만드세요.)
2. 지금 열려 있는 Remote-SSH 창에서 `capstone_laptop_kit/CLAUDE.md`를 열고 전체 복사합니다.
   그다음 노트북 폴더에 `CLAUDE.md`로 저장합니다.
   (탐색기에서 파일을 우클릭한 뒤 "Download..."를 써도 됩니다.)

## 2. 노트북 로컬 VS Code에서 Claude Code 열기
- **새 VS Code 창**(Remote-SSH가 아닌 로컬 창)에서 위 폴더를 엽니다.
- 왼쪽 아래에 `SSH: ...` 표시가 **없어야** 로컬 창입니다.
- 이 창에서 Claude Code를 열고, 아래 문장을 그대로 붙여 넣습니다.

```
CLAUDE.md를 읽고 노트북 쪽 설정을 진행해 줘.
1) ~/.ssh 폴더(기존 키, config)와 VS Code 사용자 settings.json의 sshfs.configs(DOFBOT 설정)를 확인만 하고 수정하지 마.
2) 노트북 공개키 중 Jetson authorized_keys의 leechangmin@DESKTOP-IRLLUA6 키와 같은 것이 있는지 확인해. 없으면 ~/.ssh/id_ed25519_capstone 키를 새로 만들어. 기존 키는 덮어쓰지 마.
3) ~/.ssh/config에 Host capstone-jetson을 추가해. 기존 항목은 유지해.
4) 공개키 등록에 비밀번호가 필요하면, 내가 터미널에서 직접 실행할 명령어 한 줄을 알려 줘.
5) ssh -o BatchMode=yes capstone-jetson hostname 으로 키 인증이 되는지 확인해.
6) settings.json의 sshfs.configs에 capstone-jetson 항목을 추가해(root=/home/jorin/room_monitor). 수정 전에 settings.json을 백업해.
7) 카메라를 켜고, 포트 포워딩으로 http://localhost:8080 에 접속되는지 curl로 검증한 다음 꺼 줘.
```

## 3. 공개키 등록 (비밀번호가 1회 필요한 경우)
Windows PowerShell에서 다음을 실행합니다.
```powershell
type $env:USERPROFILE\.ssh\id_ed25519_capstone.pub | ssh jorin@165.229.126.211 "umask 077; mkdir -p ~/.ssh; cat >> ~/.ssh/authorized_keys"
```
비밀번호 없이 등록하는 방법도 있습니다. 지금 열려 있는 Jetson 쪽 Claude Code 세션에 **공개키(.pub) 내용**을 붙여 넣으면, 그 세션이 `authorized_keys`에 추가해 줍니다. 개인키는 절대 붙여 넣지 마세요.

## 4. SSH FS로 파일 열기 (VS Code UI, 직접 하셔야 하는 부분)
왼쪽 SSH FS 아이콘 → `capstone-jetson` → **Add as Workspace folder** 순서로 누릅니다.
그러면 `room_monitor`가 탐색기에 나타나고, 파일을 열고 수정하고 저장할 수 있습니다.
