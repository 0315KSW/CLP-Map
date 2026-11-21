#!/usr/bin/env bash
# X3 360 영상 → 앞/왼쪽/오른쪽 사진(10fps) → LingBot 구간 처리(windowed)
# 실행: bash ~/Desktop/CLP/scripts/clp_x3_lingbot.sh   (약 30~40분, 중간에 끊겨도 다시 실행하면 이어서 함)
# 결과: 02_runs/x3_d1_front, x3_d1_left, x3_d1_right, x3_d2_front, x3_d2_left, x3_d2_right
#   d1 = Femto 주행 1(104014) ↔ X3 20261118_110552_070.mp4 (Femto - X3 = -19.99초)
#   d2 = Femto 주행 2(104455) ↔ X3 20261118_105913_140.mp4 (Femto - X3 = +35.49초)

C=~/Desktop/CLP
S=$C/scripts
mkdir -p "$C/logs"
exec > >(tee "$C/logs/x3_lingbot_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
FF=$(python -c "import imageio_ffmpeg as m; print(m.get_ffmpeg_exe())" 2>/dev/null)
[ -n "$FF" ] && [ -x "$FF" ] || { echo "H.264 읽는 ffmpeg가 없음: clp_x3_sync.sh를 먼저 실행"; exit 1; }

extract() {   # 이름, 영상, Femto 폴더, 시간 차이
  if [ -s "$C/02_runs/x3_$1_front/color_ts.csv" ]; then echo "[$1] 이미 꺼냄 → 건너뜀"; return 0; fi
  python "$S/x3_extract.py" --name "$1" --video "$C/01_raw/x3_360/$2" --femto "$C/02_runs/$3" \
    --offset "$4" --out "$C/02_runs" --ffmpeg "$FF"
}
step "1. 360 영상 → 방향별 사진"
extract d1 20261118_110552_070.mp4 femto_104014 -19.99 || exit 1
extract d2 20261118_105913_140.mp4 femto_104455 35.49 || exit 1

for V in d1_front d2_front d1_left d1_right d2_left d2_right; do
  R=$C/02_runs/x3_$V
  step "2. [$V] LingBot 구간 처리 ($(ls "$R/color" | wc -l)장)"
  if [ -s "$R/lingbot/pred.npz" ]; then echo "pred.npz 있음 → 건너뜀"; continue; fi
  python "$S/run_lingbot.py" --image_folder "$R/color" --stride 1 --use_sdpa \
    --mode windowed --window_size 128 --overlap_keyframes 8 --out "$R/lingbot/pred.npz" 2>&1 \
    | grep -v -E "it/s\]|s/it\]|Loading images" || exit 1
done
echo
ls -lh "$C"/02_runs/x3_*/lingbot/pred.npz
echo "끝"
