#!/usr/bin/env bash
# 11/25 2호관 도보 촬영 1단계: Femto 꺼내기 + X3 360 영상과 시간·방향 맞추기
# 실행: bash ~/Desktop/CLP/scripts/clp_walk1.sh   (약 15~20분, 다시 실행하면 끝난 부분은 건너뜀)
#   Femto: drive_20261125_115539-004.mkv (514초)
#   X3   : 20261125_121521_083.mp4 (= VID_20261125_115550_00_007.insv를 360 전체로 내보낸 것, 502초)
# 결과: 02_runs/walk_femto (컬러·깊이·calibration), 02_runs/walk_sync/x3_sync_report.txt

C=~/Desktop/CLP
S=$C/scripts
D=~/Desktop
mkdir -p "$C/logs"
exec > >(tee "$C/logs/walk1_log.txt") 2>&1
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
FF=$(python -c "import imageio_ffmpeg as m; print(m.get_ffmpeg_exe())" 2>/dev/null)
[ -n "$FF" ] && [ -x "$FF" ] || { echo "imageio-ffmpeg 없음: pip install imageio-ffmpeg"; exit 1; }

find1() { for f in "$@"; do [ -s "$f" ] && { echo "$f"; return 0; }; done; return 1; }
FEMTO=$(find1 "$C/01_raw/femto/20261125/drive_20261125_115539-004.mkv" "$D/drive_20261125_115539-004.mkv") \
  || { echo "Femto 파일을 못 찾음"; exit 1; }
X3=$(find1 "$C/01_raw/x3_360/20261125_121521_083.mp4" "$D/20261125_121521_083.mp4") \
  || { echo "X3 360 mp4를 못 찾음"; exit 1; }
echo "Femto: $FEMTO"
echo "X3   : $X3"

step "1. Femto 꺼내기 (컬러 30fps, 깊이, calibration)"
bash "$S/extract_femto.sh" "$FEMTO" "$C/02_runs/walk_femto" || exit 1

step "2. X3와 Femto 시간·방향 맞추기"
if [ -s "$C/02_runs/walk_sync/x3_sync_report.txt" ]; then
  echo "이미 했음 → 건너뜀"
else
  python "$S/x3_sync.py" --videos "$X3" --femto "$C/02_runs/walk_femto" \
    --out "$C/02_runs/walk_sync" --ffmpeg "$FF" || exit 1
fi

step "결과"
cat "$C/02_runs/walk_sync/x3_sync_report.txt"
df -h "$C" | tail -1
echo "끝"
