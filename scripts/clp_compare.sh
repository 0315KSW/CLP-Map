#!/usr/bin/env bash
# 긴 영상에서 경로가 점점 떨리는 문제 → LingBot 실행 방식 비교 (GPU에 2개 동시 실행)
#   기존  : streaming + lingbot-map.pt          (femto_104014)
#   win   : windowed(128, overlap 8) + lingbot-map.pt   (femto_104014_win)
#   long  : streaming + lingbot-map-long.pt     (femto_104014_long)
# 실행: bash ~/Desktop/CLP/scripts/clp_compare.sh   (약 10~15분)

C=~/Desktop/CLP
S=$C/scripts
LB=$C/tools/lingbot-map
SRC=$C/02_runs/femto_104014
exec > >(tee "$C/logs/compare_log.txt") 2>&1
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

step "0. flashinfer: lingbot이 쓰는 버전(0.7.5)과 맞는 미리 컴파일된 커널로 다시 시도"
pip install -q "flashinfer-jit-cache==$(python -c 'import flashinfer;print(flashinfer.__version__)')" \
  -f https://flashinfer.ai/whl/cu128/flashinfer-jit-cache/ 2>&1 | tail -1
ATT="--use_sdpa"
if python "$S/run_lingbot.py" --image_folder "$C/02_runs/drive01/color" --first_k 300 --stride 3 \
     --out /tmp/clp_fi.npz 2>&1 | grep -E "inference [0-9]"; then
  ATT=""; echo ">>> flashinfer 사용"
else
  echo ">>> flashinfer 여전히 안 됨 → SDPA 사용"
fi
rm -f /tmp/clp_fi.npz

step "1. 비교용 폴더 (원본 사진은 링크로 공유)"
[ -f "$LB/checkpoints/lingbot-map-long.pt" ] || python - <<PY
from huggingface_hub import hf_hub_download
print(hf_hub_download("robbyant/lingbot-map", "lingbot-map-long.pt", local_dir="$LB/checkpoints"))
PY
for V in win long; do
  R=${SRC}_$V
  mkdir -p "$R/check"
  for f in color depth calibration.json color_ts.csv depth_ts.csv; do ln -sfn "$SRC/$f" "$R/$f"; done
  cp "$SRC/check/femto_height.txt" "$R/check/"
done

step "2. LingBot 2개 동시 실행"
[ -s "${SRC}_win/lingbot/pred.npz" ] || python "$S/run_lingbot.py" --image_folder "$SRC/color" --stride 3 $ATT \
  --mode windowed --window_size 128 --overlap_keyframes 8 --out "${SRC}_win/lingbot/pred.npz" > "$C/logs/compare_win.txt" 2>&1 &
P1=$!
[ -s "${SRC}_long/lingbot/pred.npz" ] || python "$S/run_lingbot.py" --image_folder "$SRC/color" --stride 3 $ATT \
  --model_path "$LB/checkpoints/lingbot-map-long.pt" --out "${SRC}_long/lingbot/pred.npz" > "$C/logs/compare_long.txt" 2>&1 &
P2=$!
for p in $P1 $P2; do wait "$p"; done   # 로그용 tee까지 기다리지 않도록 두 작업만 지정
grep -h -E "inference [0-9]|Error" "$C/logs/compare_win.txt" "$C/logs/compare_long.txt"

step "3. 스케일 보정 + 점구름 (비교용이라 5cm, 2프레임마다)"
for V in win long; do
  python "$S/scale_and_ply.py" --run "${SRC}_$V" 2>&1 | grep -E "스케일 모드|이동 거리 [0-9]|점구름:"
done

step "4. 경로 떨림 비교 (작을수록 좋음)"
python "$S/traj_metrics.py" "$SRC" "${SRC}_win" "${SRC}_long"
