#!/usr/bin/env bash
# 11/25 2호관 도보 촬영 3단계: 실제 크기(미터) 맞추기 + 경로를 위에서 본 그림
# 실행: bash ~/Desktop/CLP/scripts/clp_walk3.sh   (약 10~20분)
#   1) Femto 경로: Femto 깊이 ÷ LingBot 깊이 = 크기 (6초 이동 중앙값, 걷는 길은 도로면이 일정하지 않아 높이 방식 대신 씀)
#   2) X3 경로: 같은 시각의 Femto 위치에 Umeyama로 맞춤 (시간 차이 +8.58초)
# 결과: 02_runs/walk_femto/check/scale_report.txt, 02_runs/walk_path/ (report.txt, topview.png, path_*.csv)

C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
mkdir -p "$C/logs"
exec > >(tee "$C/logs/walk3_log.txt") 2>&1
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
[ -s "$R/walk_femto/lingbot/pred.npz" ] || { echo "2단계(clp_walk2.sh)를 먼저 실행"; exit 1; }

step "1. Femto 경로 실제 크기 (Femto 깊이 비교)"
if [ -s "$R/walk_femto/cloud/trajectory.csv" ]; then
  echo "이미 했음 → 건너뜀"
else
  python "$S/scale_and_ply.py" --run "$R/walk_femto" --scale_mode femto_local || exit 1
fi

step "2. X3 경로를 Femto 미터 경로에 맞추기"
python "$S/walk_path.py" --femto "$R/walk_femto" --x3 "$R/x3_walk_y025" "$R/x3_walk_y205" \
  --offset 8.58 --out "$R/walk_path" || exit 1

step "결과"
cat "$R/walk_femto/check/scale_report.txt"
echo
cat "$R/walk_path/report.txt"
echo "그림: $R/walk_path/topview.png"
echo "끝"
