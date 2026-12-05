#!/usr/bin/env bash
# 캠퍼스 360 투어 v3 (v2 + 시점 간격 고침 + 사람 지우기): 11/18 차 2주행 + 11/25 2호관 도보를 GPS 좌표 하나로 합친 투어 + 3D 모드
#   1) X3 채우기 폴더마다 360 사진별 자세(위치·방위)만 다시 저장 (점구름은 안 만듦)
#   2) 시점 고르기(가까운 장애물까지 거리로 간격), 360 사진 꺼내기, 지도·3D 점 만들기
#   3) 사람 지우기, 3-2) 객체 라벨(가로등·기둥·표지판·차 등의 위치·높이)
#   (이전 설명) 사람 지우기 (Mask2Former로 찾고, 도보는 앞뒤 1초 중 사람 적은 순간, 남은 사람은 LaMa로 채움)
#   4) 서버 브라우저 http://localhost:8082 (끝내려면 Ctrl+C), 원본은 http://localhost:8082/?raw
# 실행: bash ~/Desktop/CLP/scripts/clp_tour3.sh   (약 30~50분, 다시 실행하면 끝난 사진은 재사용)
# 결과: 04_tour/campus_v3/ (index.html, pano/, pano_clean/, map.jpg, points.bin, tour.json, report.txt, clean_report.txt)
C=~/Desktop/CLP
R=$C/02_runs
S=$C/scripts
D=~/Desktop
OUT=$C/04_tour/campus_v3
mkdir -p "$C/logs"
exec > >(tee "$C/logs/tour3_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
FF=$(python -c "import imageio_ffmpeg as m; print(m.get_ffmpeg_exe())" 2>/dev/null)
[ -x "$FF" ] || { echo "imageio-ffmpeg 없음"; exit 1; }
[ -s "$C/03_merged_geo_x3/merged_geo.ply" ] || { echo "합친 점구름 없음 (clp_x3_fill.sh 먼저)"; exit 1; }
find1() { for f in "$@"; do [ -s "$f" ] && { echo "$f"; return 0; }; done; return 1; }
V25=$(find1 "$C/01_raw/x3_360/20261125_121521_083.mp4" "$D/20261125_121521_083.mp4") || { echo "11/25 360 영상 없음"; exit 1; }
V18A=$(find1 "$C/01_raw/x3_360/20261118_110552_070.mp4") || { echo "11/18 주행1 360 영상 없음"; exit 1; }
V18B=$(find1 "$C/01_raw/x3_360/20261118_105913_140.mp4") || { echo "11/18 주행2 360 영상 없음"; exit 1; }
OSM=""
for f in "$C/01_raw/map.osm" ~/Downloads/map.osm; do [ -s "$f" ] && { OSM="$f"; break; }; done

step "1. 360 사진별 자세 저장"
pose() {   # fill 이름, X3 폴더, GPS 보정 경로, 시간 차이
  if [ -s "$R/fill_$1/poses_x3.npz" ] && python -c "import numpy as np,sys; sys.exit(0 if 'near' in np.load('$R/fill_$1/poses_x3.npz').files else 1)"; then
    echo "[$1] 있음 → 건너뜀"; return 0; fi
  python "$S/x3_fill.py" --x3 "$2" --geo "$3" --offset "$4" --out "$R/fill_$1" --poses_only | grep -E "자세|창 |주변" 
}
pose 1125_y025 "$R/x3_walk_y025" "$R/walk_geo/path_geo.csv" 8.58 || exit 1
pose 1125_y205 "$R/x3_walk_y205" "$R/walk_geo/path_geo.csv" 8.58 || exit 1
pose 1118_d1_left  "$R/x3_d1_left"  "$R/geo_1118_d1/path_geo.csv" -19.99 || exit 1
pose 1118_d1_right "$R/x3_d1_right" "$R/geo_1118_d1/path_geo.csv" -19.99 || exit 1
pose 1118_d2_left  "$R/x3_d2_left"  "$R/geo_1118_d2/path_geo.csv" 35.49 || exit 1
pose 1118_d2_right "$R/x3_d2_right" "$R/geo_1118_d2/path_geo.csv" 35.49 || exit 1

step "2. 투어 만들기"
python "$S/tour_v2.py" --out "$OUT" --cloud "$C/03_merged_geo_x3/merged_geo.ply" --osm "$OSM" --ffmpeg "$FF" \
  --shoot "1125_walk|$V25|8.58|$R/walk_geo/path_geo.csv|$R/fill_1125_y025,$R/fill_1125_y205" \
  --shoot "1118_drive1|$V18A|-19.99|$R/geo_1118_d1/path_geo.csv|$R/fill_1118_d1_left,$R/fill_1118_d1_right" \
  --shoot "1118_drive2|$V18B|35.49|$R/geo_1118_d2/path_geo.csv|$R/fill_1118_d2_left,$R/fill_1118_d2_right" \
  | grep -v "  360 사진" || exit 1
du -sh "$OUT"

step "3. 사람 지우기"
python -c "import simple_lama_inpainting" 2>/dev/null || pip install --no-deps simple-lama-inpainting || echo "LaMa 설치 실패 → OpenCV 지우기로 진행"
python "$S/pano_clean.py" --tour "$OUT" --ffmpeg "$FF" --video "1125_walk=$V25" --video "1118_drive1=$V18A" \
  --video "1118_drive2=$V18B" --pick_shoots 1125_walk || exit 1

step "3-2. 객체 라벨 (360 사진에서 찾아 3D 지도로 위치·높이)"
python "$S/tour_objects.py" --tour "$OUT" --cloud "$C/03_merged_geo_x3/merged_geo.ply" || exit 1

step "4. 투어 보기: 서버 브라우저에서 http://localhost:8082 (원본은 ?raw, 끝내려면 Ctrl+C)"
cd "$OUT" && python -m http.server 8082
