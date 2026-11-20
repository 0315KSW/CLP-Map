#!/usr/bin/env bash
# CLP M2: drive01 앞 2분 → LingBot 결과 저장 → Femto 깊이로 스케일 보정 → 미터 단위 PLY
# 실행: bash ~/Desktop/CLP/scripts/clp_step2.sh
# 결과: 02_runs/drive01/lingbot/pred.npz, cloud/map_scaled.ply, check/scale_report.txt, check/topview.png

C=~/Desktop/CLP
RUN=$C/02_runs/drive01
S=$C/scripts
mkdir -p "$C/logs"
exec > >(tee "$C/logs/step2_log.txt") 2>&1
step() { echo; echo "===== $(date '+%T') $* ====="; }

source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

step "1. LingBot 추론 + 저장 (stride 3 = 10fps, SDPA)"
if [ -s "$RUN/lingbot/pred.npz" ]; then
  echo "pred.npz 이미 있음 → 건너뜀 (다시 하려면 지우고 실행)"
else
  python "$S/run_lingbot.py" --image_folder "$RUN/color" --out "$RUN/lingbot/pred.npz" --stride 3 --use_sdpa || exit 1
fi

step "2. Femto만으로 카메라 높이 (기준값)"
python "$S/femto_check.py" --run "$RUN" || exit 1

step "3. 스케일 보정 + PLY (카메라 높이 기준, 실제 초점거리)"
python "$S/scale_and_ply.py" --run "$RUN" || exit 1

step "4. 진단: 깊이→컬러 변환 방향 확인"
python "$S/diag_scale.py" --run "$RUN"

step "끝"
ls -lh "$RUN/cloud" "$RUN/check"
