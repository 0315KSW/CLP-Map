#!/usr/bin/env bash
# 모든 촬영본 영상 검수용 사진 만들기 (원본은 읽기만 함)
# 실행: bash ~/Desktop/CLP/scripts/clp_review.sh   (약 20~40분)
#   11/18 주행, 11/24, 11/25 도보, 12/2 실내: 10초마다 Femto·X3 같은 시각 장면
#   투어(campus_v3) 360 사진 전부: 24장씩
# 결과: 00_docs/review/<날짜>/*__sheetNN.jpg, files.txt / 00_docs/review/tour/tour__sheetNN.jpg
C=~/Desktop/CLP
mkdir -p "$C/logs"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
python "$C/scripts/review_sheets.py" "$@" 2>&1 | tee "$C/logs/review_log.txt"
echo
ls "$C/00_docs/review"/*/ | head -80
du -sh "$C/00_docs/review"
