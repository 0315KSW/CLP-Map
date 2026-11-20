#!/usr/bin/env bash
# CLP: Femto 영상 2개 전체 → 추출 → LingBot → 카메라 높이 → 스케일 보정 + 촘촘한 점구름
# 실행: bash ~/Desktop/CLP/scripts/clp_drives.sh      (약 20~30분, 중간에 끊겨도 다시 실행하면 이어서 함)
# 결과: 02_runs/femto_104014/, 02_runs/femto_104455/  (각각 cloud/map_scaled.ply, check/topview.png ...)

C=~/Desktop/CLP
S=$C/scripts
mkdir -p "$C/logs"
exec > >(tee "$C/logs/drives_log.txt") 2>&1
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

for NAME in 104014 104455; do
  RAW=$C/01_raw/femto/drive_20261118_$NAME.mkv
  RUN=$C/02_runs/femto_$NAME

  step "[$NAME] 1. 추출 (전체 길이)"
  bash "$S/extract_femto.sh" "$RAW" "$RUN" || exit 1

  step "[$NAME] 2. LingBot 추론 (10fps)"
  if [ -s "$RUN/lingbot/pred.npz" ]; then
    echo "pred.npz 있음 → 건너뜀"
  else
    python "$S/run_lingbot.py" --image_folder "$RUN/color" --out "$RUN/lingbot/pred.npz" --stride 3 --use_sdpa || exit 1
  fi

  step "[$NAME] 3. Femto만으로 카메라 높이"
  python "$S/femto_check.py" --run "$RUN" || exit 1

  step "[$NAME] 4. 스케일 보정 + 점구름 (3cm, 모든 프레임·픽셀, 40m 이내)"
  python "$S/scale_and_ply.py" --run "$RUN" --frame_step 1 --px_step 1 --voxel 0.03 --max_depth 40 || exit 1
done

step "요약"
for NAME in 104014 104455; do
  echo "--- femto_$NAME"
  grep -E "높이: 중앙값|이동 거리|점구름" "$C/02_runs/femto_$NAME/check/femto_height.txt" "$C/02_runs/femto_$NAME/check/scale_report.txt" | sed 's#.*/check/##'
  ls -lh "$C/02_runs/femto_$NAME/cloud/map_scaled.ply"
done
