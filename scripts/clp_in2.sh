#!/usr/bin/env bash
# 12/2 2호관 내부 2단계: 층마다 어긋난 경로 바로잡기 → 점구름 다시 만들기
# 실행: bash ~/Desktop/CLP/scripts/clp_in2.sh   (약 15~20분)
#   1) in_floors.py: 층 구간 나누기, 기울기 펴기, 층 높이 통일, 층끼리 2D ICP로 수평 위치·방향 맞추기
#   2) scale_and_ply.py --loop: 바로잡은 경로로 점구름 다시 만듦
# 처음 결과는 cloud_raw/ 에 남겨 둠 (trajectory.csv, topview.png)
# 결과: 02_runs/in?_femto/check/floors_before_after.png, floors_report.txt, topview.png(새로), cloud/map_scaled.ply(새로)
C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
mkdir -p "$C/logs"
exec > >(tee "$C/logs/in2_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
for N in in1 in2; do
  RUN=$R/${N}_femto
  [ -s "$RUN/cloud/trajectory.csv" ] || { echo "$N: clp_in1.sh를 먼저 실행"; exit 1; }
  if [ ! -s "$RUN/cloud_raw/trajectory.csv" ]; then
    mkdir -p "$RUN/cloud_raw"
    cp "$RUN/cloud/trajectory.csv" "$RUN/cloud_raw/" && cp "$RUN/check/topview.png" "$RUN/cloud_raw/topview.png"
  fi
  step "$N 1) 층 바로잡기"
  python "$S/in_floors.py" --run "$RUN" || exit 1
  step "$N 2) 바로잡은 경로로 점구름 다시 만들기"
  python "$S/scale_and_ply.py" --run "$RUN" --scale_mode femto_local --femto_filter \
    --max_depth 15 --voxel 0.03 --loop 2>&1 | grep -v "점구름 .*/.*프레임" || exit 1
done
step "결과"
ls -lh "$R"/in?_femto/check/floors_before_after.png "$R"/in?_femto/check/topview.png
echo "끝"
