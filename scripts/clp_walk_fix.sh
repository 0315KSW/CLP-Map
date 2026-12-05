#!/usr/bin/env bash
# 2호관 도보 촬영: Femto 경로 방향 보정 (360 영상을 나침반으로) + 보정 전/후 점구름 비교
# 실행: bash ~/Desktop/CLP/scripts/clp_walk_fix.sh   (약 5분)
# 결과: 02_runs/walk_fix/compare.png (왼쪽 보정 전, 오른쪽 후), fix_report.txt, path_femto_fixed.csv, poses_fixed.npz
C=~/Desktop/CLP
R=$C/02_runs
mkdir -p "$C/logs"
set -o pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
[ -s "$R/walk_femto/cloud/trajectory.csv" ] || { echo "3단계(clp_walk3.sh)를 먼저 실행"; exit 1; }
python "$C/scripts/walk_fix.py" --femto "$R/walk_femto" \
  --matches "$R/walk_sync/20261125_121521_083_matches.csv" --offset 8.58 --sync_yaw 25 \
  --out "$R/walk_fix" 2>&1 | tee "$C/logs/walk_fix_log.txt"
