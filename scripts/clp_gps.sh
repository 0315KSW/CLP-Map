#!/usr/bin/env bash
# X3 영상에서 GPS 꺼내기 (Insta360 공식 앱 연결 촬영 → 원본 insv 끝부분에 폰 GPS가 들어 있음)
# 11/18 차 촬영, 11/24, 11/25 도보 촬영 원본 insv + 내보낸 mp4를 모두 확인 (구글 드라이브로 옮겨도 파일 내용은 그대로라 GPS 유지)
# 실행: bash ~/Desktop/CLP/scripts/clp_gps.sh   (2~3분, 파일은 읽기만 함)
# 결과: 02_runs/gps/<파일>_gps.csv, <파일>_gps.png
C=~/Desktop/CLP
D=~/Desktop
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
shopt -s nullglob
FILES=( $D/insta360/DCIM/Camera01/VID_*.insv $C/01_raw/x3_360/*.mp4 $C/01_raw/x3_flat/*.mp4 $D/2026*.mp4 )
echo "확인할 파일 ${#FILES[@]}개"
python "$C/scripts/gps_extract.py" --out "$C/02_runs/gps" --files "${FILES[@]}" 2>&1 | tee "$C/logs/gps_log.txt"
