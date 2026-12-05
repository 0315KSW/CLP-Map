#!/usr/bin/env bash
# 12/2 2호관 내부 3단계: OSM 2호관 외곽선에 맞춰 지도 좌표(ENU)로 옮기고 1·2세트 합치기
# 실행: bash ~/Desktop/CLP/scripts/clp_in3.sh   (약 5~10분)
#   in1: 경로가 건물 외곽선 안에 가장 많이 들어가게 + 시작 지점 = 입구 GPS(36.16754, 128.46726)
#   in2: 외곽선으로 대략 맞춘 뒤 in1 경로에 2D ICP로 맞춤 (크기는 Femto 그대로)
# 결과: 02_runs/in?_femto/geo/ (osm_fit.png, trajectory_final.csv, indoor_final.npz)
#       03_merged_in/ (indoor_enu.ply, topview.png, report.txt)
C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
OSM=~/Downloads/map.osm
mkdir -p "$C/logs"
exec > >(tee "$C/logs/in3_log.txt") 2>&1
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
[ -s "$OSM" ] || { echo "map.osm 없음: $OSM"; exit 1; }
step "1. in1 → OSM 외곽선 + 입구 GPS"
python "$S/in_osm.py" --run "$R/in1_femto" --osm "$OSM" --entrance 36.16754,128.46726 || exit 1
step "2. in2 → OSM 외곽선 (대략)"
python "$S/in_osm.py" --run "$R/in2_femto" --osm "$OSM" || exit 1
step "3. in2를 in1에 맞추고 점구름 합치기"
python "$S/in_merge.py" --runs "$R/in1_femto" "$R/in2_femto" --out "$C/03_merged_in" || exit 1
step "결과"
ls -lh "$C/03_merged_in"
df -h "$C" | tail -1
echo "끝 — 3D 보기: cd $S && python view_ply.py --run $C/03_merged_in --ply indoor_enu.ply --zup --port 8081"
