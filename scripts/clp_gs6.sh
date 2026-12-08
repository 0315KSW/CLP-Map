#!/usr/bin/env bash
# 1단계(시점 고르기) 독립 검증: 고른 시점으로만 3DGS를 학습하면, 비슷한 수의 일정 간격보다 잘 그리나?
#   (지금 1단계 표의 '덮는 비율'은 고를 때 쓴 기준으로 다시 잰 것 → 다른 방법으로 확인)
#   2층 전체, 루프 보정 지도·새로 고른 시점: 우리 방식 77개 vs 3 m 간격 67개 vs 2 m 간격 96개
#   같은 시험 사진(어느 세트의 학습 사진과도 0.4초 이상 떨어진 것)을 셋으로 나눠 점수:
#     노드 근처(갈림길·코너·막다른 끝·계단 입구 3 m 안) / 직선 복도 / 관심 대상(문·창문·게시판 등) 픽셀만
#   12/5(루프 보정 전)에는 전체 점수로 우리 방식이 2 m 간격보다 0.89 dB 낮았음
# 실행: bash ~/Desktop/CLP/scripts/clp_gs6.sh   (약 25분)
# 결과: 06_gs/f2_sets_loop/report.txt
C=~/Desktop/CLP
RUNN=in1_femto
OUT=$C/06_gs/f2_sets_loop
mkdir -p "$C/logs"
exec > >(tee "$C/logs/gs6_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
FILT='^[IW][0-9]{8} |Warning|warn\(|IMAGEIO|detach|^$'
export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

step "우리 방식 vs 3 m 간격 vs 2 m 간격 (2층, 같은 시험 사진)"
rm -f "$OUT"/*/params.pt "$OUT"/*/cams.pt
python "$C/scripts/gs_train.py" --run "$C/02_runs/$RUNN" --floor 2 --views "$C/05_views" --merged "$C/03_merged_in" \
  --sets ours,uniform3m,uniform2m --steps 7000 --edge_s 3 --needle 0.1 --absgrad --tto_blur 0 --no_video \
  --out "$OUT" 2>&1 | grep -v -E "$FILT" || exit 1

step "요약"
sed -n '/1단계 검증/,$p' "$OUT/report.txt"
