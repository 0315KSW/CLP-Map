#!/usr/bin/env bash
# 서쪽 끝 확인 영상: 1세트 1층·2세트 3층 서쪽 날개 복도 vs 2세트 지하 1층 서쪽 끝 짧은 통로(창문) 원본 영상 + 위치 지도
# 실행: bash ~/Desktop/CLP/scripts/clp_west_check.sh   (1~2분) → 07_tour/west_check.mp4
C=~/Desktop/CLP
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
mkdir -p "$C/07_tour"
cd "$C" && python scripts/stair_clips.py --out 07_tour/west_check.mp4 \
  --clip "02_runs/in1_femto:12:42:1세트 1층 서쪽 날개 → 가운데 복도 (동 -19 m)" \
  --clip "02_runs/in2_femto:48:85:2세트 3층 서쪽 날개 → 가운데 복도 (동 -19 m)" \
  --clip "02_runs/in2_femto:848:892:2세트 지하 1층 서쪽 끝 → 짧은 통로·창문 → 돌아옴 (동 -25 m)"
ls -la "$C/07_tour/west_check.mp4"
