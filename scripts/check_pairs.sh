#!/usr/bin/env bash
# 11/25 촬영본 확인: Femto와 X3를 같은 시각 장면끼리 한 장으로 비교 (몇 분 걸림)
# 실행: bash ~/Desktop/CLP/scripts/check_pairs.sh
# 결과: ~/Desktop/CLP/00_docs/check_20261125/sheet.jpg, durations.txt

source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
python ~/Desktop/CLP/scripts/check_pairs.py "$@"
