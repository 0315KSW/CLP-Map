#!/usr/bin/env bash
# 가우시안 스플래팅 1인칭 자유 이동 뷰어 → 브라우저 http://localhost:8090 (방향키/WASD, 마우스 끌기)
# 실행: bash ~/Desktop/CLP/scripts/clp_gs_view.sh                       (2층, 프레임 전부로 학습한 모델)
#       bash ~/Desktop/CLP/scripts/clp_gs_view.sh 06_gs/f2_in1_femto_v2/ours/params.pt   (다른 모델)
C=~/Desktop/CLP
MODEL=${1:-06_gs/f2_in1_femto_dense/dense/params.pt}
FLOOR=${2:-2}
RUNN=${3:-in1_femto}
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
POSES=${4:-}
cd "$C" && python scripts/gs_view.py --model "$MODEL" --views 05_views --run "02_runs/$RUNN" --floor "$FLOOR" --port 8090 ${POSES:+--poses $POSES}
