#!/usr/bin/env bash
# 11/25 2호관 도보 촬영 4단계: 360 가상 투어 시연본
# 실행: bash ~/Desktop/CLP/scripts/clp_walk4.sh   (약 5~10분, 끝나면 서버 브라우저에서 http://localhost:8082, 끝내려면 Ctrl+C)
#   위치 = 같은 시각 Femto 위치(미터), 시점 간격 = 앞쪽 깊이 × 0.4 (2~8 m), 방위 = 방향 고정 360 사진의 한 값
# 결과: 04_tour/walk1125/ (index.html, pano/*.jpg, tour.json, report.txt)

C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
D=~/Desktop
OUT=$C/04_tour/walk1125
mkdir -p "$C/logs"
set -o pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
FF=$(python -c "import imageio_ffmpeg as m; print(m.get_ffmpeg_exe())" 2>/dev/null)
[ -n "$FF" ] && [ -x "$FF" ] || { echo "imageio-ffmpeg 없음"; exit 1; }
[ -s "$R/walk_path/path_femto.csv" ] || { echo "3단계(clp_walk3.sh)를 먼저 실행"; exit 1; }
find1() { for f in "$@"; do [ -s "$f" ] && { echo "$f"; return 0; }; done; return 1; }
X3=$(find1 "$C/01_raw/x3_360/20261125_121521_083.mp4" "$D/20261125_121521_083.mp4") || { echo "X3 360 mp4를 못 찾음"; exit 1; }

echo "===== $(date '+%T') 360 투어 만들기 ====="
python "$S/walk_tour.py" --femto "$R/walk_femto" --path "$R/walk_path/path_femto.csv" \
  --matches "$R/walk_sync/20261125_121521_083_matches.csv" --video "$X3" \
  --offset 8.58 --sync_yaw 25 --out "$OUT" --ffmpeg "$FF" 2>&1 | tee "$C/logs/walk4_log.txt" || exit 1
du -sh "$OUT"

echo
echo "===== 투어 보기: 서버 브라우저에서 http://localhost:8082 (끝내려면 Ctrl+C) ====="
cd "$OUT" && python -m http.server 8082
