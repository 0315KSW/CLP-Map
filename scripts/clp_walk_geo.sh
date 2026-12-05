#!/usr/bin/env bash
# 2호관 도보 촬영: Femto 경로를 GPS로 바로잡고 실제 지도(동-북-위, 미터) 위에 올리기
#   모양은 Femto(1분 안쪽은 GPS와 1~2 m), 큰 위치·크기·방향은 GPS (5초마다 앞뒤 30초 구간을 GPS에 맞춤)
# 실행: bash ~/Desktop/CLP/scripts/clp_walk_geo.sh   (약 5분)
# 결과: 02_runs/walk_geo/compare.png (왼쪽 보정 전, 오른쪽 후, 주황 = OSM 건물), geo_report.txt, path_geo.csv, poses_geo.npz
C=~/Desktop/CLP
R=$C/02_runs
mkdir -p "$C/logs"
set -o pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
[ -s "$R/walk_path/path_femto.csv" ] || { echo "3단계(clp_walk3.sh)를 먼저 실행"; exit 1; }
OSM=""
for f in "$C/01_raw/map.osm" ~/Downloads/map.osm; do [ -s "$f" ] && { OSM="$f"; break; }; done
echo "OSM: ${OSM:-없음 (건물 윤곽 없이 그림)}"
python "$C/scripts/walk_geo.py" --femto "$R/walk_femto" --path "$R/walk_path/path_femto.csv" \
  --gps "$R/gps/VID_20261125_115550_00_007_gps.csv" --x3_start 20261125_115550 \
  --osm "$OSM" --out "$R/walk_geo" 2>&1 | tee "$C/logs/walk_geo_log.txt"
