@echo off
chcp 65001 >nul
rem 캠퍼스 360 투어 보기 (Windows): 더블클릭하면 브라우저가 열림 → http://localhost:8082
cd /d "%~dp0"
set PORT=8082
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY python -c "import sys; sys.exit(0 if sys.version_info[0]==3 else 1)" >nul 2>nul && set PY=python
if not defined PY (
  echo Python 3가 없습니다. https://www.python.org/downloads/ 에서 설치하세요 ^(설치 첫 화면에서 Add python.exe to PATH 체크^)
  pause
  exit /b 1
)
echo 투어 주소: http://localhost:%PORT%   ^(끝내려면 이 창을 닫으세요^)
start "" /b cmd /c "timeout /t 2 /nobreak >nul && start http://localhost:%PORT%"
%PY% -m http.server %PORT% --bind 127.0.0.1
pause
