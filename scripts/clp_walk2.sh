#!/usr/bin/env bash
# 11/25 2호관 도보 촬영 2단계: X3 360 → 일반 사진 2방향, LingBot 경로 (X3 2방향 + Femto)
# 실행: bash ~/Desktop/CLP/scripts/clp_walk2.sh   (약 40~50분, 중간에 끊겨도 다시 실행하면 이어서 함)
# 1단계 결과: 시간 차이 Femto - X3 = +8.58초 (짝 140장, 흩어짐 0.98초)
#   X3 mp4는 방향 고정(세상 기준)으로 내보내짐 → 잘라낸 방향은 걷는 방향과 상관없이 늘 같은 방위
#   y025 = Femto와 같은 방위를 가장 자주 본 방향, y205 = 그 반대쪽
# 결과: 02_runs/x3_walk_y025, x3_walk_y205 (color/, mask.png, lingbot/pred.npz), 02_runs/walk_femto/lingbot/pred.npz

C=~/Desktop/CLP
S=$C/scripts
D=~/Desktop
OFFSET=8.58
mkdir -p "$C/logs"
exec > >(tee "$C/logs/walk2_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
FF=$(python -c "import imageio_ffmpeg as m; print(m.get_ffmpeg_exe())" 2>/dev/null)
[ -n "$FF" ] && [ -x "$FF" ] || { echo "imageio-ffmpeg 없음"; exit 1; }
[ -s "$C/02_runs/walk_femto/color_ts.csv" ] || { echo "1단계(clp_walk1.sh)를 먼저 실행"; exit 1; }

find1() { for f in "$@"; do [ -s "$f" ] && { echo "$f"; return 0; }; done; return 1; }
X3=$(find1 "$C/01_raw/x3_360/20261125_121521_083.mp4" "$D/20261125_121521_083.mp4") \
  || { echo "X3 360 mp4를 못 찾음"; exit 1; }

step "1. X3 360 → 일반 사진 2방향 (10fps, 가로 90°)"
if [ -s "$C/02_runs/x3_walk_y025/color_ts.csv" ] && [ -s "$C/02_runs/x3_walk_y205/color_ts.csv" ]; then
  echo "이미 꺼냄 → 건너뜀"
else
  python "$S/x3_extract.py" --name walk --video "$X3" --femto "$C/02_runs/walk_femto" \
    --offset $OFFSET --out "$C/02_runs" --ffmpeg "$FF" --views "y025:25:0,y205:205:0" || exit 1
fi

lingbot() {   # 이름, 사진 폴더, 결과 폴더, stride
  if [ -s "$3/pred.npz" ]; then echo "[$1] pred.npz 있음 → 건너뜀"; return 0; fi
  echo "[$1] 사진 $(ls "$2" | wc -l)장, stride $4"
  python "$S/run_lingbot.py" --image_folder "$2" --stride "$4" --use_sdpa \
    --mode windowed --window_size 128 --overlap_keyframes 8 --out "$3/pred.npz" 2>&1 \
    | grep -v -E "it/s\]|s/it\]|Loading images"
}
step "2. LingBot: X3 y025"
lingbot y025 "$C/02_runs/x3_walk_y025/color" "$C/02_runs/x3_walk_y025/lingbot" 1 || exit 1
step "3. LingBot: X3 y205"
lingbot y205 "$C/02_runs/x3_walk_y205/color" "$C/02_runs/x3_walk_y205/lingbot" 1 || exit 1
step "4. LingBot: Femto (30fps 중 3장마다 = 10fps, 크기 맞추기용)"
lingbot femto "$C/02_runs/walk_femto/color" "$C/02_runs/walk_femto/lingbot" 3 || exit 1

step "결과"
ls -lh "$C"/02_runs/x3_walk_*/lingbot/pred.npz "$C/02_runs/walk_femto/lingbot/pred.npz"
df -h "$C" | tail -1
echo "끝"
