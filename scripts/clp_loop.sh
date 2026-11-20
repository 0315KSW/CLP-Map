#!/usr/bin/env bash
# 영상 1 루프 클로저: 출발점으로 돌아온 경로의 벌어짐을 바로잡고 점구름 다시 만들기
# 실행: bash ~/Desktop/CLP/scripts/clp_loop.sh   (clp_final.sh가 끝난 뒤, 약 5~8분)

C=~/Desktop/CLP
S=$C/scripts
RUN=$C/02_runs/femto_104014_win
mkdir -p "$C/logs"
exec > >(tee "$C/logs/loop_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

if pgrep -f clp_final.sh >/dev/null; then echo "clp_final.sh가 아직 돌고 있어요. 끝난 뒤 실행하세요."; exit 1; fi
[ -s "$RUN/check/scale_per_frame.csv" ] || { echo "femto_104014_win 결과가 없어요 (clp_final.sh 먼저)"; exit 1; }

step "1. 보정 전 지도 보관"
[ -f "$RUN/check/topview_before_loop.png" ] || cp "$RUN/check/topview.png" "$RUN/check/topview_before_loop.png"
cp "$RUN/cloud/trajectory.csv" "$RUN/cloud/trajectory_before_loop.csv"

step "2. 루프 보정값 계산 (마지막 6초 + 처음 3초로 LingBot 짧게)"
python "$S/loop_close.py" --run "$RUN" || exit 1

step "3. 보정 적용해서 점구름 다시 만들기 (3cm, 모든 프레임·픽셀)"
python "$S/scale_and_ply.py" --run "$RUN" --loop --frame_step 1 --px_step 1 --voxel 0.03 --max_depth 40 2>&1 \
  | grep -v "점구름 [0-9]*/" || exit 1

step "끝: check/topview_before_loop.png(보정 전)와 check/topview.png(보정 후)를 비교"
