#!/usr/bin/env bash
# 2호관 실내 투어 영상 만들기: 찍은 길을 따라 흔들림 없이, 사람 지운 실제 사진으로 → 07_tour/tour_1층.mp4 ...
# 실행: bash ~/Desktop/CLP/scripts/clp_indoor_tour.sh          (모든 층)
#       bash ~/Desktop/CLP/scripts/clp_indoor_tour.sh 1 2      (1층, 2층만)
C=~/Desktop/CLP
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$C" && python scripts/indoor_view.py --runs 02_runs/in1_femto 02_runs/in2_femto --merged 03_merged_in \
  --labels 00_docs/seg_labels_ade.json --tour "$@" --tour_out 07_tour 2>&1 | grep -v -E "Warning|warn\("
ls -la "$C/07_tour"
