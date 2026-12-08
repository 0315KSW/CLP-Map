#!/usr/bin/env bash
# 루프 보정한 지도로 1단계(시점 고르기) 다시: 점구름에 관심 대상 라벨 다시 붙이고 → 합치고 → 시점 고르기
# 실행: bash ~/Desktop/CLP/scripts/clp_views2.sh        (약 15분: 점구름 라벨 + 합치기 + 시점 고르기)
#       bash ~/Desktop/CLP/scripts/clp_views2.sh fast   (1분: clp_in5.sh 가 라벨까지 붙였으면 시점 고르기만)
#   라벨(02_runs/in?_femto/seg)은 이미 있으니 다시 만들지 않음 / 예전 결과는 05_views_before_loops 로 보관
C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
LAB=$C/00_docs/seg_labels_ade.json
mkdir -p "$C/logs"
exec > >(tee "$C/logs/views2_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
[ -d "$C/05_views" ] && [ ! -d "$C/05_views_before_loops" ] && cp -r "$C/05_views" "$C/05_views_before_loops"
if [ "$1" != "fast" ]; then
for N in in1 in2; do
  step "1. $N 점구름 + 관심 대상 라벨 (루프 보정 반영)"
  python "$S/scale_and_ply.py" --run "$R/${N}_femto" --scale_mode femto_local --femto_filter \
    --max_depth 15 --voxel 0.03 --loop --seg 2>&1 | grep -E "루프|점구름: |라벨|스케일 모드|Error|error" || exit 1
done
step "2. 1·2세트 합치기 (라벨 포함)"
python "$S/in_merge.py" --runs "$R/in1_femto" "$R/in2_femto" --out "$C/03_merged_in" || exit 1
fi
step "3. 시점 고르기"
python "$S/in_views.py" --merged "$C/03_merged_in" --runs "$R/in1_femto" "$R/in2_femto" \
  --out "$C/05_views" --labels "$LAB" 2>&1 | grep -v -E "Warning|warn\(" || exit 1
step "비교: 루프 보정 전 → 후"
echo "--- 전 (05_views_before_loops/metrics.txt)"; head -40 "$C/05_views_before_loops/metrics.txt" 2>/dev/null
echo "--- 후 (05_views/metrics.txt)"; head -40 "$C/05_views/metrics.txt"
