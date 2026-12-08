@echo off
chcp 65001 >nul
rem 캠퍼스 360 투어 보기 (Windows): 더블클릭 → http://localhost:8082
cd /d "%~dp0"
echo 투어 주소: http://localhost:8082  (끝내려면 이 창에서 Ctrl+C)
start "" http://localhost:8082
python -m http.server 8082 || py -m http.server 8082
pause
