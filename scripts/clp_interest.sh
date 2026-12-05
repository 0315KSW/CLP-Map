#!/usr/bin/env bash
# 2호관 실내 '관심 대상'(문·창문·계단·게시판 등) 붙이기 → 시점 고르기 다시 (교수님 면담 12/2: 관심 점수)
# 실행: bash ~/Desktop/CLP/scripts/clp_interest.sh   (약 30~50분, 처음엔 모델 내려받기 포함. 끊기면 다시 실행: 라벨은 이어서 함)
#   1) seg_label.py: Femto 사진마다 ADE20K 실내 라벨 (Mask2Former) → 02_runs/in?_femto/seg/
#   2) scale_and_ply.py --seg: 지난번(clp_in4)과 같은 설정으로 점구름에 라벨만 더 붙임 (위치·모양은 같음)
#   3) in_merge.py: 1·2세트 합치기 (라벨 포함) → 03_merged_in/indoor_enu.ply
#   4) in_views.py --labels: 관심 대상은 가중치 5, 다른 위치에서 2번 이상 보이게 → 05_views/
C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
LAB=$C/00_docs/seg_labels_ade.json
mkdir -p "$C/logs"
exec > >(tee "$C/logs/interest_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
python -c "import transformers" || { echo "transformers 없음 — 설치하지 않고 멈춤 (알려주세요)"; exit 1; }

step "1. 사진마다 실내 라벨 (Mask2Former ADE20K)"
python "$S/seg_label.py" --model facebook/mask2former-swin-large-ade-semantic --labels_out "$LAB" \
  --runs "$R/in1_femto" "$R/in2_femto" 2>&1 | grep -v -E "Warning|warn\(|it/s\]" || exit 1

for N in in1 in2; do
  step "2. $N 점구름에 라벨"
  python "$S/scale_and_ply.py" --run "$R/${N}_femto" --scale_mode femto_local --femto_filter \
    --max_depth 15 --voxel 0.03 --loop --seg 2>&1 | grep -E "루프|점구름: |라벨|스케일 모드|Error|error" || exit 1
done

step "3. 1·2세트 합치기 (라벨 포함)"
cp "$C/03_merged_in/report.txt" "$C/03_merged_in/report_before_seg.txt" 2>/dev/null
python "$S/in_merge.py" --runs "$R/in1_femto" "$R/in2_femto" --out "$C/03_merged_in" || exit 1

step "4. 시점 고르기 (관심 대상 포함)"
python "$S/in_views.py" --merged "$C/03_merged_in" --runs "$R/in1_femto" "$R/in2_femto" \
  --out "$C/05_views" --labels "$LAB" || exit 1
ls "$R/in1_femto/seg" | grep preview | head -3
echo "확인용 라벨 사진: $R/in1_femto/seg/preview_*.jpg"
