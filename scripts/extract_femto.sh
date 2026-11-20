#!/usr/bin/env bash
# Femto MKV 전체 → color/*.jpg(30fps 전부), depth/*.png(16bit mm), calibration.json, color_ts.csv, depth_ts.csv
# 사용: bash extract_femto.sh <MKV> <RUN 폴더>   (conda lingbot-map 환경에서)
RAW=$1; RUN=$2
mkdir -p "$RUN/color" "$RUN/depth"
cd "$RUN" || exit 1

[ -s calibration.json ] || ffmpeg -hide_banner -loglevel quiet -y -dump_attachment:3 calibration.json -i "$RAW" 2>/dev/null
ls -l calibration.json || exit 1

if [ "$(ls color | wc -l)" -lt 100 ]; then
  ffmpeg -hide_banner -loglevel error -y -i "$RAW" -map 0:0 -c:v copy -bsf:v mjpeg2jpeg \
    -fps_mode passthrough -start_number 0 color/%05d.jpg || exit 1
fi
echo "컬러: $(ls color | wc -l)장"

if [ "$(ls depth | wc -l)" -lt 100 ]; then
  ffmpeg -hide_banner -loglevel error -y -i "$RAW" -map 0:1 -c:v copy -f rawvideo depth.raw || exit 1
  python - <<'PY'
import numpy as np, cv2
W, H = 320, 288
raw = np.fromfile("depth.raw", dtype=np.uint8)
n = raw.size // (W * H * 2)
d = np.frombuffer(raw[:n * W * H * 2].tobytes(), dtype=">u2").reshape(n, H, W).astype(np.uint16)
nz = d[d > 0]
print(f"깊이 {n}장, 0 아닌 값 중앙값 {np.median(nz):.0f} mm")
for i in range(n):
    cv2.imwrite(f"depth/{i:05d}.png", d[i])
PY
  rm -f depth.raw
fi
echo "깊이: $(ls depth | wc -l)장"

[ -s color_ts.csv ] || ffprobe -v error -select_streams v:0 -show_entries packet=pts_time -of csv=p=0 "$RAW" > color_ts.csv
[ -s depth_ts.csv ] || ffprobe -v error -select_streams v:1 -show_entries packet=pts_time -of csv=p=0 "$RAW" > depth_ts.csv
echo "시각: color $(wc -l < color_ts.csv)줄, depth $(wc -l < depth_ts.csv)줄"
