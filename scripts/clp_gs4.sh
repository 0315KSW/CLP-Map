#!/usr/bin/env bash
# 3DGS 4차: 층 전체(100 m, 사진 1000장) 대신 '복도 한 구간'(2층 서쪽 날개 + 갈림길, 약 30 m)만 학습
#   → 사진 한 장당 학습 횟수가 7배 (층 전체는 3만 번 중 한 사진이 30번 = 덜 배움)
#   같은 구간을 두 가지 자세로: A) 루프 보정 자세  B) + 번들 조정(이상한 점 버리고 Cauchy로 다시, 지난번 발산 고침)
# 실행: bash ~/Desktop/CLP/scripts/clp_gs4.sh   (자세 다듬기 약 4분 + 학습 2번 × 약 20분)
# 결과: 06_gs/f2_wing_loop/, 06_gs/f2_wing_ba/ (report.txt: 시험 PSNR + 학습 사진 다시 그리기 PSNR, test_*.jpg, axis_compare.jpg)
C=~/Desktop/CLP
RUNN=in1_femto
BOX="-23 -14 12 44"
BA=$C/06_gs/ba_f2_${RUNN}
mkdir -p "$C/logs"
exec > >(tee "$C/logs/gs4_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
FILT='^[IW][0-9]{8} |Residuals|Parameters|Iterations|Time :|Initial cost|Final cost|Termination|^$|Bundle adjustment report|Warning|warn\(|IMAGEIO|detach'

step "1. 자세 다듬기 (번들 조정, 2층 전체)"
python "$C/scripts/gs_ba.py" --run "$C/02_runs/$RUNN" --floor 2 --bucket 0.15 --out "$BA" 2>&1 | grep -v -E "$FILT" || exit 1

export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
COMMON=(--run "$C/02_runs/$RUNN" --floor 2 --views "$C/05_views" --merged "$C/03_merged_in" --dense --steps 30000 --edge_s 3 --box $BOX)
step "2A. 3DGS 복도 한 구간 (루프 보정 자세)"
rm -f "$C/06_gs/f2_wing_loop/dense/params.pt"
python "$C/scripts/gs_train.py" "${COMMON[@]}" --sharp 0.6 --out "$C/06_gs/f2_wing_loop" 2>&1 | grep -v -E "$FILT" || exit 1
step "2B. 3DGS 복도 한 구간 (+ 번들 조정 자세)"
rm -f "$C/06_gs/f2_wing_ba/dense/params.pt"
python "$C/scripts/gs_train.py" "${COMMON[@]}" --poses "$BA/poses.npz" --pose_src colmap --out "$C/06_gs/f2_wing_ba" 2>&1 | grep -v -E "$FILT" || exit 1

step "비교 (2층 서쪽 날개 구간)"
for D in f2_wing_loop f2_wing_ba; do
  echo "--- $D"; grep -E "^dense |학습 사진 .*다시 그리기" "$C/06_gs/$D/report.txt" | tail -2
done
echo "참고: 층 전체 학습은 시험 PSNR 15.3~15.9 dB (자세·밝기 맞춘 뒤 18.7~18.8)"
