#!/usr/bin/env bash
# CLP 영상/환경 확인 (읽기 전용: 아무것도 설치·수정하지 않음)
# 결과는 ~/Desktop/clp_probe.txt 로 저장됨
cd ~/Desktop || exit 1
OUT=~/Desktop/clp_probe.txt
{
  echo "=== $(date '+%F %T') ==="

  for f in drive_*.mkv; do
    echo; echo "##### FEMTO $f"
    ffprobe -v error \
      -show_entries format=duration,size:format_tags:stream=index,codec_type,codec_name,width,height,avg_frame_rate,pix_fmt,nb_frames:stream_tags \
      -of default=nw=1 "$f"
  done

  for f in 2026*.mp4; do
    echo; echo "##### X3 $f"
    ffprobe -v error \
      -show_entries format=duration,size,bit_rate:format_tags:stream=index,codec_type,codec_name,width,height,avg_frame_rate,pix_fmt:stream_tags:stream_side_data \
      -of default=nw=1 "$f"
  done

  echo; echo "##### SYSTEM"
  uname -r
  nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv
  df -h ~ | tail -1
  ~/miniconda3/bin/conda env list 2>/dev/null
  ls ~/lingbot-map 2>/dev/null && echo "lingbot-map 폴더 있음" || echo "lingbot-map 폴더 없음"
} > "$OUT" 2>&1
echo "완료: $OUT"
