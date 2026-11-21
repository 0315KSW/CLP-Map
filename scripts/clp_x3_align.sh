#!/usr/bin/env bash
# X3(앞/왼쪽/오른쪽) 결과를 Femto 지도에 붙이고 전부 합치기
# 실행: bash ~/Desktop/CLP/scripts/clp_x3_align.sh   (약 20~30분)
# 결과: 02_runs/x3_d*_*/cloud/map_enu.ply, x3_d*_front/align/ (확인 그림, 보고서), 03_merged_x3/merged_enu.ply

C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
ROADS=$C/00_docs/osm_roads_enu.json
mkdir -p "$C/logs"
exec > >(tee "$C/logs/x3_align_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

step "1. [주행 1] X3 → 지도 좌표"
python "$S/x3_align.py" --femto "$R/femto_104014_win" --x3 "$R/x3_d1" --roads "$ROADS" || exit 1

step "2. [주행 2] X3 → 지도 좌표"
python "$S/x3_align.py" --femto "$R/femto_104455_win" --x3 "$R/x3_d2" --roads "$ROADS" || exit 1

step "3. Femto 2개 + X3 6개 합치기"
python "$S/merge_clouds.py" --runs "$R/femto_104014_win" "$R/femto_104455_win" \
  "$R/x3_d1_front" "$R/x3_d1_left" "$R/x3_d1_right" "$R/x3_d2_front" "$R/x3_d2_left" "$R/x3_d2_right" \
  --out "$C/03_merged_x3" --roads "$ROADS" || exit 1
ls -lh "$C/03_merged_x3"
echo
echo "3D로 보기: bash ~/Desktop/CLP/scripts/clp_view.sh merged_x3"
