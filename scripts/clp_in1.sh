#!/usr/bin/env bash
# 12/2 2호관 내부 촬영 1단계: Femto 꺼내기 → LingBot 3D 경로 → Femto 깊이로 실제 크기(m) + 점구름
# 실행: bash ~/Desktop/CLP/scripts/clp_in1.sh   (약 1시간, 중간에 끊겨도 다시 실행하면 끝난 부분은 건너뜀)
#   in1 = drive_20261202_141540.mkv (584초) / in2 = drive_20261202_144644.mkv (941초)
#   실내라 Femto 깊이(0.5~5m)가 거의 전부 잡힘 → 크기는 Femto 깊이 ÷ LingBot 깊이 (구간별)
# 결과: 02_runs/in1_femto, in2_femto (lingbot/pred.npz, cloud/map_scaled.ply, check/topview.png, scale_report.txt)
C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
D=~/Desktop
mkdir -p "$C/logs"
exec > >(tee -a "$C/logs/in1_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

find1() { for f in "$@"; do [ -s "$f" ] && { echo "$f"; return 0; }; done; return 1; }
for SET in in1:141540 in2:144644; do
  N=${SET%%:*}; T=${SET##*:}
  MKV=$(find1 "$D/femto/drive_20261202_$T.mkv" "$C/01_raw/femto/20261202/drive_20261202_$T.mkv") \
    || { echo "$N: Femto 파일을 못 찾음"; exit 1; }
  RUN=$R/${N}_femto

  step "$N 1) Femto 꺼내기: $MKV"
  bash "$S/extract_femto.sh" "$MKV" "$RUN" || exit 1

  step "$N 2) LingBot (30fps 중 3장마다 = 10fps)"
  if [ -s "$RUN/lingbot/pred.npz" ]; then echo "pred.npz 있음 → 건너뜀"
  else
    python "$S/run_lingbot.py" --image_folder "$RUN/color" --stride 3 --use_sdpa \
      --mode windowed --window_size 128 --overlap_keyframes 8 --out "$RUN/lingbot/pred.npz" 2>&1 \
      | grep -v -E "it/s\]|s/it\]|Loading images"
    [ -s "$RUN/lingbot/pred.npz" ] || { echo "$N: LingBot 실패"; exit 1; }
  fi

  step "$N 3) 실제 크기 + 점구름"
  if [ -s "$RUN/cloud/trajectory.csv" ]; then echo "이미 했음 → 건너뜀"
  else
    python "$S/scale_and_ply.py" --run "$RUN" --scale_mode femto_local --femto_filter \
      --max_depth 15 --voxel 0.03 || exit 1
  fi
  cat "$RUN/check/scale_report.txt"
done

step "결과"
ls -lh "$R"/in?_femto/cloud/map_scaled.ply "$R"/in?_femto/check/topview.png
df -h "$C" | tail -1
echo "끝 — 3D 보기: cd $S && python view_ply.py --run $R/in2_femto --ply cloud/map_scaled.ply --traj cloud/trajectory.ply --port 8081"
