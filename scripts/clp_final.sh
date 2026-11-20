#!/usr/bin/env bash
# Femto 영상 2개를 구간 처리 방식(windowed)으로 확정 → 촘촘한 점구름 (3cm, 모든 프레임·픽셀, 40m 이내)
# 실행: bash ~/Desktop/CLP/scripts/clp_final.sh   (약 25~35분, 하나씩 차례로 실행)
# 결과: 02_runs/femto_104014_win, 02_runs/femto_104455_win

C=~/Desktop/CLP
S=$C/scripts
mkdir -p "$C/logs"
exec > >(tee "$C/logs/final_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

# 104455용 폴더 (원본 사진·깊이는 기존 폴더를 링크로 공유)
SRC=$C/02_runs/femto_104455
R=${SRC}_win
mkdir -p "$R/check"
for f in color depth calibration.json color_ts.csv depth_ts.csv; do ln -sfn "$SRC/$f" "$R/$f"; done
[ -f "$R/check/femto_height.txt" ] || cp "$SRC/check/femto_height.txt" "$R/check/"

step "1. [104455] LingBot 구간 처리 방식"
if [ -s "$R/lingbot/pred.npz" ]; then
  echo "pred.npz 있음 → 건너뜀"
else
  python "$S/run_lingbot.py" --image_folder "$SRC/color" --stride 3 --use_sdpa \
    --mode windowed --window_size 128 --overlap_keyframes 8 --out "$R/lingbot/pred.npz" 2>&1 \
    | grep -v -E "it/s\]|s/it\]|Loading images" || exit 1
fi

for NAME in 104014 104455; do
  step "2. [$NAME] 스케일 보정 + 촘촘한 점구름"
  R2=$C/02_runs/femto_${NAME}_win
  LOOPOPT=""; [ -s "$R2/loop/loop_correction.npz" ] && LOOPOPT="--loop" && echo "루프 클로저 보정 있음 → 적용"
  if [ "$NAME" = 104014 ] && [ -n "$LOOPOPT" ] && [ "$R2/cloud/map_scaled.ply" -nt "$R2/loop/loop_correction.npz" ]; then
    echo "루프 보정 점구름이 이미 있음 → 건너뜀"; continue
  fi
  python "$S/scale_and_ply.py" --run "$R2" $LOOPOPT \
    --frame_step 1 --px_step 1 --voxel 0.03 --max_depth 40 2>&1 | grep -v "점구름 [0-9]*/" || exit 1
done

step "3. 경로 떨림 비교 (작을수록 좋음)"
python "$S/traj_metrics.py" "$C/02_runs/femto_104014" "$C/02_runs/femto_104014_win" \
  "$C/02_runs/femto_104455" "$C/02_runs/femto_104455_win"
ls -lh "$C"/02_runs/femto_*_win/cloud/map_scaled.ply
