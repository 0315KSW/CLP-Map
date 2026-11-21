#!/usr/bin/env bash
# X3 360 영상과 Femto 주행 맞추기: 차 앞 방향(yaw) + 시간 차이 찾기
# 실행: bash ~/Desktop/CLP/scripts/clp_x3_sync.sh   (약 10분)
# 결과: 02_runs/x3_sync/ (x3_sync_report.txt, 방향별 사진, 짝 사진)

C=~/Desktop/CLP
S=$C/scripts
mkdir -p "$C/logs"
exec > >(tee "$C/logs/x3_sync_log.txt") 2>&1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

has_h264() { [ -n "$1" ] && [ -x "$1" ] && "$1" -hide_banner -decoders 2>/dev/null | grep -qE '^ V[^ ]* +h264 '; }
FF=""
for c in "$(command -v ffmpeg)" "$CONDA_PREFIX/bin/ffmpeg" ~/miniconda3/bin/ffmpeg /usr/bin/ffmpeg /usr/local/bin/ffmpeg; do
  if has_h264 "$c"; then FF=$c; break; fi
done
if [ -z "$FF" ]; then
  echo "H.264를 읽을 수 있는 ffmpeg가 없어서 lingbot-map 환경에만 imageio-ffmpeg 설치 (시스템은 안 건드림)"
  pip install -q imageio-ffmpeg
  c=$(python -c "import imageio_ffmpeg as m; print(m.get_ffmpeg_exe())" 2>/dev/null)
  has_h264 "$c" && FF=$c
fi
echo "사용할 ffmpeg: ${FF:-없음 (OpenCV로 읽음, 느림)}"
echo

python "$S/x3_sync.py" --videos "$C"/01_raw/x3_360/*.mp4 \
  --femto "$C/02_runs/femto_104014" "$C/02_runs/femto_104455" \
  --out "$C/02_runs/x3_sync" --ffmpeg "$FF" || exit 1
echo "끝"
