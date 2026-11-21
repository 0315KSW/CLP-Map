#!/usr/bin/env bash
# X3 360 영상 확인: 길이·촬영 시각 정보, 위치별 360 사진, 방향별(앞/오른쪽/뒤/왼쪽) 잘라낸 사진
# 실행: bash ~/Desktop/CLP/scripts/clp_x3_probe.sh   (1~2분)
# 결과: 02_runs/x3_probe/<영상이름>/  ,  logs/x3_probe_log.txt

C=~/Desktop/CLP
OUT=$C/02_runs/x3_probe
mkdir -p "$OUT" "$C/logs"
exec > >(tee "$C/logs/x3_probe_log.txt") 2>&1
FF=/usr/bin/ffmpeg; [ -x "$FF" ] || FF=ffmpeg
FP=/usr/bin/ffprobe; [ -x "$FP" ] || FP=ffprobe
echo "ffmpeg: $FF  (jpg 인코더: $($FF -hide_banner -encoders 2>/dev/null | grep -c ' mjpeg '))"

for V in "$C"/01_raw/x3_360/*.mp4 "$C"/01_raw/x3_flat/*.mp4; do
  [ -f "$V" ] || continue
  N=$(basename "$V" .mp4)
  D=$OUT/$(basename "$(dirname "$V")")_$N
  mkdir -p "$D"
  echo
  echo "===== $(basename "$(dirname "$V")")/$N.mp4 ====="
  $FP -v error -show_entries format=duration,size:format_tags:stream=index,codec_type,codec_name,width,height,r_frame_rate,nb_frames:stream_tags \
      -of default=noprint_wrappers=1 "$V" | grep -vE "^(TAG:)?(handler_name|vendor_id|encoder|language)=" | head -60
  DUR=$($FP -v error -show_entries format=duration -of csv=p=0 "$V")
  # 영상 길이의 10% 지점부터 90%까지 5장
  for P in 10 30 50 70 90; do
    T=$(python3 -c "print(f'{$DUR*$P/100:.1f}')")
    if [[ "$(dirname "$V")" == *x3_360 ]]; then
      $FF -v error -y -ss "$T" -i "$V" -frames:v 1 -vf scale=1920:960 -q:v 3 "$D/eq_${P}pct_${T}s.jpg"
    else
      $FF -v error -y -ss "$T" -i "$V" -frames:v 1 -vf scale=-2:960 -q:v 3 "$D/flat_${P}pct_${T}s.jpg"
    fi
  done
  # 360 영상은 가운데 지점에서 방향 4개로 잘라 보기 (yaw 0=앞, 90=오른쪽, 180=뒤, -90=왼쪽 후보)
  if [[ "$(dirname "$V")" == *x3_360 ]]; then
    T=$(python3 -c "print(f'{$DUR*0.5:.1f}')")
    for Y in 0 90 180 -90; do
      $FF -v error -y -ss "$T" -i "$V" -frames:v 1 \
        -vf "v360=e:flat:yaw=$Y:h_fov=90:v_fov=60:w=960:h=640" -q:v 3 "$D/crop_yaw${Y}.jpg"
    done
  fi
  ls "$D" | tr '\n' ' '; echo
done
echo
echo "Femto 녹화 시각: $(tr '\n' ' ' < "$C"/01_raw/femto/record_log.txt)"
ls -l --time-style=+%H:%M:%S "$C"/01_raw/x3_360 "$C"/01_raw/x3_flat
echo "끝"
