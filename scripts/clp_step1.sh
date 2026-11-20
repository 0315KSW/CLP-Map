#!/usr/bin/env bash
# CLP M1: Femto 앞 2분 → 컬러/깊이/캘리브레이션 추출 → LingBot-Map 첫 실행(뷰어)
# 실행: bash ~/Desktop/CLP/scripts/clp_step1.sh
# 이미 만든 결과(컬러, calibration.json)는 건너뜀
# 수정 내역 (11/20 18:35):
#  - 깊이: conda(base)의 ffmpeg에 png 인코더가 없음 → 원본 바이트를 그대로 꺼내 Python으로 16bit png 저장
#  - 시각 기록: 디코딩 없이 패킷 시각으로 기록
#  - LingBot: nvcc가 없어 flashinfer JIT 빌드 실패 → --use_sdpa 로 실행

C=~/Desktop/CLP
mkdir -p "$C/logs"
exec > >(tee "$C/logs/step1_log.txt") 2>&1
step() { echo; echo "===== $(date '+%T') $* ====="; }

RAW=$C/01_raw/femto/drive_20261118_104014.mkv
RUN=$C/02_runs/drive01
DUR=120
LB=$C/tools/lingbot-map
mkdir -p "$RUN/color" "$RUN/depth"
cd "$RUN" || exit 1
echo "ffmpeg: $(command -v ffmpeg)"

source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

step "1. 캘리브레이션"
[ -s calibration.json ] || ffmpeg -hide_banner -loglevel quiet -y -dump_attachment:3 calibration.json -i "$RAW" 2>/dev/null
ls -l calibration.json

step "2. 컬러 (앞 ${DUR}초, MJPG 복사)"
if [ "$(ls color | wc -l)" -lt 100 ]; then
  ffmpeg -hide_banner -loglevel error -y -t $DUR -i "$RAW" -map 0:0 -c:v copy -bsf:v mjpeg2jpeg \
    -fps_mode passthrough -start_number 0 color/%05d.jpg
fi
echo "컬러 프레임: $(ls color | wc -l)장"

step "3. 깊이 (원본 바이트 → 16bit png, mm)"
ffmpeg -hide_banner -loglevel error -y -t $DUR -i "$RAW" -map 0:1 -c:v copy -f rawvideo depth.raw
ls -l depth.raw
python - <<'PY'
import numpy as np, cv2, os
W, H = 320, 288
raw = np.fromfile("depth.raw", dtype=np.uint8)
n = raw.size // (W*H*2)
print("깊이 프레임 수:", n, "| 남는 바이트:", raw.size - n*W*H*2)
# 엔디언 자동 판별: 0이 아닌 값의 중앙값이 mm 범위(200~10000)인 쪽 선택
best = None
for dt in (">u2", "<u2"):
    a = np.frombuffer(raw[:min(n,30)*W*H*2].tobytes(), dtype=dt)
    nz = a[a > 0]
    med = float(np.median(nz)) if nz.size else -1
    print(f"{dt}: 0 아닌 값 비율 {nz.size/a.size:.2f}, 중앙값 {med:.0f}")
    if 200 <= med <= 10000 and best is None:
        best = dt
if best is None:
    raise SystemExit("!!! 깊이 값 해석 실패 (엔디언 판별 불가)")
print("사용:", best)
d = np.frombuffer(raw[:n*W*H*2].tobytes(), dtype=best).reshape(n, H, W).astype(np.uint16)
os.makedirs("depth", exist_ok=True)
for i in range(n):
    cv2.imwrite(f"depth/{i:05d}.png", d[i])
valid = d[d > 0]
print(f"전체 유효 픽셀 비율 {valid.size/d.size:.2f}, 유효 깊이 범위 {np.percentile(valid,5):.0f}~{np.percentile(valid,95):.0f} mm (5~95%)")
PY
rm -f depth.raw
echo "깊이 png: $(ls depth | wc -l)장"

step "4. 프레임 시각 (패킷 기준)"
ffprobe -v error -select_streams v:0 -show_entries packet=pts_time -of csv=p=0 "$RAW" | awk -v d=$DUR '$1<d' > color_ts.csv
ffprobe -v error -select_streams v:1 -show_entries packet=pts_time -of csv=p=0 "$RAW" | awk -v d=$DUR '$1<d' > depth_ts.csv
echo "color_ts $(wc -l < color_ts.csv)줄 (처음 $(head -1 color_ts.csv)s) | depth_ts $(wc -l < depth_ts.csv)줄 (처음 $(head -1 depth_ts.csv)s)"

step "5. LingBot-Map 첫 실행 (stride 3 = 10fps, SDPA)"
echo ">>> 'Running streaming inference'가 끝나면 서버 브라우저에서 http://localhost:8080 을 여세요. 끝내려면 Ctrl+C"
cd "$LB" || exit 1
python demo.py --model_path checkpoints/lingbot-map.pt \
  --image_folder "$RUN/color" --stride 3 --mask_sky --use_sdpa --port 8080
