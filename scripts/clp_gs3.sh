#!/usr/bin/env bash
# 3DGS 3차: 사진끼리 자세를 픽셀 단위로 다듬고(번들 조정, 루프 보정한 자세에서 출발) 다시 학습 → 예전 두 결과와 비교
# 실행: bash ~/Desktop/CLP/scripts/clp_gs3.sh            (2층, 자세 다듬기 20~40분 + 학습 약 30분)
#       bash ~/Desktop/CLP/scripts/clp_gs3.sh 3 in2_femto (3층)
# 결과: 06_gs/ba_f<층>_<세트>/ (poses.npz, change.png, report.txt), 06_gs/f<층>_<세트>_ba/ (report.txt, axis_compare.jpg, dense/params.pt)
C=~/Desktop/CLP
FLOOR=${1:-2}
RUNN=${2:-in1_femto}
BA=$C/06_gs/ba_f${FLOOR}_${RUNN}
OUT=$C/06_gs/f${FLOOR}_${RUNN}_ba
mkdir -p "$C/logs" "$BA" "$OUT"
exec > >(tee "$C/logs/gs3_f${FLOOR}_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
python -c "import pycolmap; print('pycolmap', pycolmap.__version__)" || exit 1

step "1. 자세 다듬기 (번들 조정)"
python "$C/scripts/gs_ba.py" --run "$C/02_runs/$RUNN" --floor "$FLOOR" --bucket 0.15 --out "$BA" 2>&1 \
  | grep -v -E "^[IW][0-9]{8} |Residuals|Parameters|Iterations|Time :|Initial cost|Final cost|Termination|^$|Bundle adjustment report" || exit 1

export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
step "2. 3DGS 학습 (다듬은 자세)"
python "$C/scripts/gs_train.py" --run "$C/02_runs/$RUNN" --floor "$FLOOR" --views "$C/05_views" --merged "$C/03_merged_in" \
  --out "$OUT" --dense --steps 30000 --edge_s 3 --poses "$BA/poses.npz" --pose_src colmap 2>&1 \
  | grep -v -E "Warning|warn\(|IMAGEIO|detach" || exit 1

step "비교 (같은 2층, 시험 사진 PSNR)"
for D in f${FLOOR}_${RUNN}_dense f${FLOOR}_${RUNN}_loop f${FLOOR}_${RUNN}_ba; do
  printf "%-28s " "$D"; grep -E "^dense " "$C/06_gs/$D/report.txt" 2>/dev/null | tail -1
done
echo "(dense = 루프 보정 전, loop = 루프 보정 + 흔들린 사진 빼기, ba = + 번들 조정)"
