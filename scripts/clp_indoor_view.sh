#!/usr/bin/env bash
# 2호관 실내 1인칭 자유 이동 (지하 1층~5층, 계단으로 층 이동, 사람 지움) → 브라우저 http://localhost:8090
# 실행: bash ~/Desktop/CLP/scripts/clp_indoor_view.sh        (처음 준비 2~3분, 다른 층은 처음 갈 때 30초쯤)
#   M = 가우시안(3DGS): 지도의 초록 상자 안에서만, 밖은 영상 따라가기
#       2층 서쪽 날개 = 최종 모델, 나머지 층·구간 = 06_gs/all 에 구간별로 학습한 것 (있으면 자동으로 읽음)
#   미니맵을 누르면 그 자리로 바로 이동
#       bash ~/Desktop/CLP/scripts/clp_indoor_view.sh 2      (2층에서 시작)
C=~/Desktop/CLP
START=${1:-1}
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
GSARG=()
[ -f "$C/06_gs/f2_in1_femto_dense/dense/params.pt" ] && GSARG=(--gs "2:$C/06_gs/f2_in1_femto_dense/dense/params.pt")
[ -f "$C/06_gs/f2_in1_femto_loop/dense/params.pt" ] && GSARG=(--gs "2:$C/06_gs/f2_in1_femto_loop/dense/params.pt")   # 루프 보정 후 학습한 것 우선
[ -f "$C/06_gs/f2_in1_femto_ba/dense/params.pt" ] && GSARG=(--gs "2:$C/06_gs/f2_in1_femto_ba/dense/params.pt")       # 번들 조정한 것
# 가장 우선: 2층 서쪽 날개 구간만 학습한 것 (층 전체보다 훨씬 깨끗) — 그 구간 안에서만 3DGS, 밖은 영상 따라가기
for M in f2_wing_c f2_wing_g f2_wing_g_sh3; do   # 뒤에 있을수록 우선 (G = 검은 테두리 빼고 학습, 시험 28.0 dB)
  [ -f "$C/06_gs/$M/dense/params.pt" ] && GSARG=(--gs "2:$C/06_gs/$M/dense/params.pt@-23,-14,12,44")
done
cd "$C" && python scripts/indoor_view.py --runs 02_runs/in1_femto 02_runs/in2_femto --merged 03_merged_in \
  --labels 00_docs/seg_labels_ade.json --start_floor "$START" "${GSARG[@]}" --gs_dir "$C/06_gs/all" 2>&1 | grep -v -E "Warning|warn\("
