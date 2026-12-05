#!/usr/bin/env bash
# 12/2 2호관 내부 촬영 확인: Femto·X3 길이와 같은 시각 장면 비교 + X3 원본의 폰 GPS 확인 (파일은 읽기만 함)
# 실행: bash ~/Desktop/CLP/scripts/clp_check1202.sh   (5~10분)
# 결과: 00_docs/check_20261202/sheet.jpg, durations.txt / 02_runs/gps/VID_20261202_*_gps.csv, png
C=~/Desktop/CLP
mkdir -p "$C/logs"
exec > >(tee "$C/logs/check1202_log.txt") 2>&1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
echo "===== 1. 길이와 같은 시각 장면 비교"
python "$C/scripts/check_pairs.py" --date 20261202 --n 6 --out "$C/00_docs/check_20261202"
echo
echo "===== 2. X3 원본에서 폰 GPS 확인"
shopt -s nullglob
X3=( ~/Desktop/*/DCIM/Camera01/VID_20261202_*.insv )
python "$C/scripts/gps_extract.py" --out "$C/02_runs/gps" --files "${X3[@]}"
echo
ls -la "$C/02_runs/gps/" | grep 20261202
df -h "$C" | tail -1
echo "끝"
