#!/usr/bin/env bash
# X3 360 옆·뒤 사진의 깊이로 빈 곳 채우기 → Femto 3개 + X3 6개를 합친 지도
#   위치는 GPS 보정된 Femto 경로(같은 시각), LingBot 창(120장)마다 크기·방향만 따로 맞춤, 수평 360이라 위아래 축은 고정
#   11/18: 왼쪽·오른쪽 사진 (앞은 Femto가 봄), 11/25 도보: y025·y205 두 방향
# 실행: bash ~/Desktop/CLP/scripts/clp_x3_fill.sh   (약 30~40분, 끝나면 서버 브라우저 http://localhost:8081, 끝내려면 Ctrl+C)
#   다시 실행하면 끝난 것은 건너뜀
# 결과: 02_runs/fill_*/ (fill_report.txt, cloud/map_geo.ply), 03_merged_geo_x3/ (merged_geo.ply, topview.png, merge_report.txt)
C=~/Desktop/CLP
R=$C/02_runs
S=$C/scripts
mkdir -p "$C/logs"
exec > >(tee "$C/logs/x3_fill_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
for f in "$R/walk_geo/path_geo.csv" "$R/geo_1118_d1/path_geo.csv" "$R/geo_1118_d2/path_geo.csv"; do
  [ -s "$f" ] || { echo "없음: $f (clp_walk_geo.sh, clp_merge_geo.sh 먼저)"; exit 1; }
done
OSM=""
for f in "$C/01_raw/map.osm" ~/Downloads/map.osm; do [ -s "$f" ] && { OSM="$f"; break; }; done

fill() {   # 결과 이름, X3 폴더, GPS 보정 경로, 시간 차이(Femto - X3)
  local out=$R/fill_$1
  step "[$1] X3로 채우기"
  if [ -s "$out/cloud/map_geo.ply" ]; then echo "이미 했음 → 건너뜀"; return 0; fi
  [ -s "$2/lingbot/pred.npz" ] || { echo "LingBot 결과 없음: $2 → 건너뜀"; return 0; }
  python "$S/x3_fill.py" --x3 "$2" --geo "$3" --offset "$4" --out "$out"
}
fill 1125_y025 "$R/x3_walk_y025" "$R/walk_geo/path_geo.csv" 8.58 || exit 1
fill 1125_y205 "$R/x3_walk_y205" "$R/walk_geo/path_geo.csv" 8.58 || exit 1
fill 1118_d1_left  "$R/x3_d1_left"  "$R/geo_1118_d1/path_geo.csv" -19.99 || exit 1
fill 1118_d1_right "$R/x3_d1_right" "$R/geo_1118_d1/path_geo.csv" -19.99 || exit 1
fill 1118_d2_left  "$R/x3_d2_left"  "$R/geo_1118_d2/path_geo.csv" 35.49 || exit 1
fill 1118_d2_right "$R/x3_d2_right" "$R/geo_1118_d2/path_geo.csv" 35.49 || exit 1

step "합치기 (Femto 3 + X3 6)"
RUNS=(1118_d1="$R/geo_1118_d1" 1118_d2="$R/geo_1118_d2" 1125_walk="$R/walk_geo")
for n in 1125_y025 1125_y205 1118_d1_left 1118_d1_right 1118_d2_left 1118_d2_right; do
  [ -s "$R/fill_$n/cloud/map_geo.ply" ] && RUNS+=("x3_$n=$R/fill_$n")
done
python "$S/merge_geo.py" --runs "${RUNS[@]}" --out "$C/03_merged_geo_x3" --osm "$OSM" || exit 1
ls -lh "$C/03_merged_geo_x3/merged_geo.ply"
for n in 1125_y025 1125_y205 1118_d1_left 1118_d1_right 1118_d2_left 1118_d2_right; do
  [ -s "$R/fill_$n/fill_report.txt" ] && { echo "--- $n"; head -4 "$R/fill_$n/fill_report.txt"; }
done

step "3D 보기: 서버 브라우저에서 http://localhost:8081 (끝내려면 Ctrl+C)"
cd "$S" && python view_ply.py --run "$C/03_merged_geo_x3" --ply merged_geo.ply --traj trajectory.ply --zup --port 8081
