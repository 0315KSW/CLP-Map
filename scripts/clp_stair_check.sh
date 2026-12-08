#!/usr/bin/env bash
# 동쪽 계단 확인 영상: 1세트 1→2층, 2세트 3→4층, 2세트 5→1층(내려가기 시작·도착) 원본 영상 + 위치 지도
# 실행: bash ~/Desktop/CLP/scripts/clp_stair_check.sh   (1~2분) → 07_tour/stairs_east_check.mp4
C=~/Desktop/CLP
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
mkdir -p "$C/07_tour"
cd "$C" && python scripts/stair_clips.py --out 07_tour/stairs_east_check.mp4 \
  --clip "02_runs/in1_femto:262:302:1세트 1층→2층 (동 46 m 계단)" \
  --clip "02_runs/in2_femto:190:240:2세트 3층→4층 (동 47 m 계단)" \
  --clip "02_runs/in2_femto:422:450:2세트 5층에서 내려가기 시작 (동 42 m 계단)" \
  --clip "02_runs/in2_femto:512:540:2세트 1층 도착 (동 42 m 계단)"
ls -la "$C/07_tour/stairs_east_check.mp4"
