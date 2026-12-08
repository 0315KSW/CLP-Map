#!/usr/bin/env bash
# 캠퍼스 360 투어 보기: 이 폴더에서 웹 서버를 켜고 브라우저로 엶 → http://localhost:8082
# 실행: bash campus_tour/run.sh        (다른 포트: bash campus_tour/run.sh 9000)
# 필요한 것: Python 3, 인터넷(뷰어 라이브러리 pannellum·three.js를 CDN에서 받음)
cd "$(dirname "$0")" || exit 1
PORT=${1:-8082}
PY=$(command -v python3 || command -v python) || { echo "Python 3가 필요합니다"; exit 1; }
URL="http://localhost:$PORT"
echo "투어 주소: $URL  (끝내려면 Ctrl+C)"
( sleep 1; xdg-open "$URL" >/dev/null 2>&1 || open "$URL" >/dev/null 2>&1 ) &
exec "$PY" -m http.server "$PORT" --bind 127.0.0.1
