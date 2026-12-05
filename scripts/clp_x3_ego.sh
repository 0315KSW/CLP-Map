#!/usr/bin/env bash
# X3 점구름에서 우리 차(앞유리·지붕)를 빼고 다시 만들기 → 다시 합치기
# (카메라에서 4 m 안의 Car/Ego Vehicle 라벨 픽셀 = 우리 차. 주차된 다른 차는 라벨 붙인 채로 남음)
# 실행: bash ~/Desktop/CLP/scripts/clp_x3_ego.sh   (약 15분)

C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
ROADS=$C/00_docs/osm_roads_enu.json
LAB=$C/00_docs/seg_labels.json
mkdir -p "$C/logs"
exec > >(tee "$C/logs/x3_ego_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

step "1. X3 점구름 다시 만들기 (우리 차 빼기)"
python "$S/x3_align.py" --femto "$R/femto_104014_win" --x3 "$R/x3_d1" --roads "$ROADS" --seg --ego_dist 4 2>&1 \
  | grep -E "앵커 [0-9]|점 |!!!|Error|error" || exit 1
python "$S/x3_align.py" --femto "$R/femto_104455_win" --x3 "$R/x3_d2" --roads "$ROADS" --seg --ego_dist 4 2>&1 \
  | grep -E "앵커 [0-9]|점 |!!!|Error|error" || exit 1

step "2. 다시 합치기 (Femto + X3 → 03_merged_x3)"
python "$S/merge_clouds.py" --runs "$R/femto_104014_win" "$R/femto_104455_win" \
  "$R/x3_d1_front" "$R/x3_d1_left" "$R/x3_d1_right" "$R/x3_d2_front" "$R/x3_d2_left" "$R/x3_d2_right" \
  --out "$C/03_merged_x3" --roads "$ROADS" --labels "$LAB" || exit 1
echo
echo "3D로 보기: bash ~/Desktop/CLP/scripts/clp_view.sh merged_x3   (왼쪽 메뉴 '라벨 색으로 보기')"
