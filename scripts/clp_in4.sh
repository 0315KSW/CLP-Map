#!/usr/bin/env bash
# 12/2 2호관 실내: 영상으로 확인한 층 표(in_labels.json)로 다시 바로잡기 → OSM 맞추기 → 1·2세트 합치기
# 실행: bash ~/Desktop/CLP/scripts/clp_in4.sh   (약 20~25분)
#   1) in_floors2.py: 층 구간마다 높이를 층 번호로 고정(층 높이 4 m), 기울기 펴기, 층끼리 2D ICP로 수평 맞춤
#   2) scale_and_ply.py --loop: 바로잡은 경로로 점구름 다시 만들기
#   3) in_osm.py: 1세트 = OSM 2호관 외곽선 + 왼쪽 입구 GPS / 2세트 = 외곽선으로 대략
#   4) in_merge.py: 2세트를 1세트에 맞추고 점구름 합치기 (1층 카메라 높이 = 1.5 m)
# 결과: 02_runs/in?_femto/check/floors_before_after.png, floors_report.txt / 02_runs/in?_femto/geo/osm_fit.png
#       03_merged_in/indoor_enu.ply, topview.png, report.txt
C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
OSM=~/Downloads/map.osm
mkdir -p "$C/logs"
exec > >(tee "$C/logs/in4_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
for N in in1 in2; do
  RUN=$R/${N}_femto
  [ -s "$RUN/cloud_raw/trajectory.csv" ] || { echo "$N: cloud_raw/trajectory.csv 없음 (clp_in2.sh가 만들어 둠)"; exit 1; }
  step "$N 1) 층 표로 바로잡기"
  python "$S/in_floors2.py" --run "$RUN" || exit 1
  step "$N 2) 점구름 다시 만들기"
  python "$S/scale_and_ply.py" --run "$RUN" --scale_mode femto_local --femto_filter \
    --max_depth 15 --voxel 0.03 --loop 2>&1 | grep -E "루프|점구름: |구간 길이|스케일 모드" || exit 1
done
step "3) OSM 2호관 외곽선에 맞추기"
python "$S/in_osm.py" --run "$R/in1_femto" --osm "$OSM" --entrance 36.16754,128.46726 || exit 1
python "$S/in_osm.py" --run "$R/in2_femto" --osm "$OSM" || exit 1
step "4) 1·2세트 합치기"
python "$S/in_merge.py" --runs "$R/in1_femto" "$R/in2_femto" --out "$C/03_merged_in" || exit 1
step "결과"
ls -lh "$C/03_merged_in"
echo "끝 — 3D 보기: cd $S && python view_ply.py --run $C/03_merged_in --ply indoor_enu.ply --zup --port 8081"
