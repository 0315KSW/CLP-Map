#!/usr/bin/env bash
# 사진마다 의미 라벨(도로·인도·건물·나무·차·사람 …) → 점마다 라벨을 붙여 점구름 다시 만들기 → 다시 합치기
# 차·사람은 지우지 않고 라벨만 붙임 (나중에 라벨로 골라서 지우거나 객체로 분리)
# 실행: bash ~/Desktop/CLP/scripts/clp_seg.sh   (약 1시간, 중간에 끊겨도 다시 실행하면 라벨은 이어서 함)
# 결과: 02_runs/*/seg/ (사진별 라벨), 03_merged/, 03_merged_x3/ (merged_enu.ply에 label, merged_labels.png, label_stats.txt)

C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
ROADS=$C/00_docs/osm_roads_enu.json
LAB=$C/00_docs/seg_labels.json
mkdir -p "$C/logs"
exec > >(tee "$C/logs/seg_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
python -c "import transformers" 2>/dev/null || { echo "transformers 설치 (lingbot-map 환경에만)"; pip install -q transformers || exit 1; }

step "1. 사진마다 의미 라벨 (Mask2Former, Mapillary Vistas)"
python "$S/seg_label.py" --labels_out "$LAB" --runs "$R/femto_104014_win" "$R/femto_104455_win" \
  "$R/x3_d1_front" "$R/x3_d2_front" "$R/x3_d1_left" "$R/x3_d1_right" "$R/x3_d2_left" "$R/x3_d2_right" \
  2>&1 | grep -v -E "Warning|warn\(|it/s\]" || exit 1

step "2. Femto 점구름에 라벨 (주행 1, 주행 2)"
python "$S/scale_and_ply.py" --run "$R/femto_104014_win" --loop --georef --seg \
  --frame_step 1 --px_step 1 --voxel 0.03 --max_depth 40 2>&1 | grep -E "OSM|루프|라벨|점구름:|!!!|Error|error" || exit 1
python "$S/scale_and_ply.py" --run "$R/femto_104455_win" --georef --pair --seg \
  --frame_step 1 --px_step 1 --voxel 0.03 --max_depth 40 2>&1 | grep -E "OSM|맞붙이기|라벨|점구름:|!!!|Error|error" || exit 1

step "3. X3 점구름에 라벨"
python "$S/x3_align.py" --femto "$R/femto_104014_win" --x3 "$R/x3_d1" --roads "$ROADS" --seg 2>&1 \
  | grep -E "앵커 [0-9]|점 |!!!|Error|error" || exit 1
python "$S/x3_align.py" --femto "$R/femto_104455_win" --x3 "$R/x3_d2" --roads "$ROADS" --seg 2>&1 \
  | grep -E "앵커 [0-9]|점 |!!!|Error|error" || exit 1

step "4. 다시 합치기 (Femto만 → 03_merged, 전부 → 03_merged_x3)"
python "$S/merge_clouds.py" --runs "$R/femto_104014_win" "$R/femto_104455_win" \
  --out "$C/03_merged" --roads "$ROADS" --labels "$LAB" || exit 1
python "$S/merge_clouds.py" --runs "$R/femto_104014_win" "$R/femto_104455_win" \
  "$R/x3_d1_front" "$R/x3_d1_left" "$R/x3_d1_right" "$R/x3_d2_front" "$R/x3_d2_left" "$R/x3_d2_right" \
  --out "$C/03_merged_x3" --roads "$ROADS" --labels "$LAB" || exit 1
ls -lh "$C/03_merged_x3"
echo
echo "3D로 보기: bash ~/Desktop/CLP/scripts/clp_view.sh merged_x3   (왼쪽 메뉴 '라벨 색으로 보기')"
