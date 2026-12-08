#!/usr/bin/env bash
# 1번: COLMAP으로 사진끼리 자세를 다시 맞추고 가우시안 스플래팅 다시 학습 (같은 사진, 기존 자세와 공정 비교)
# 실행: bash ~/Desktop/CLP/scripts/clp_colmap.sh              (2층 전체, 약 1시간)
#       bash ~/Desktop/CLP/scripts/clp_colmap.sh 2 300 400      (2층 300~400초 구간만, 더 빠름)
# 결과: 06_gs/colmap_f2/ (poses.npz, align.png, report.txt), 06_gs/f2_colmap/ (COLMAP 자세), 06_gs/f2_colmap_ours/ (같은 사진, 기존 자세)
C=~/Desktop/CLP
FLOOR=${1:-2}; T0=${2:-}; T1=${3:-}
RUN=$C/02_runs/in1_femto
TAG=f${FLOOR}${T0:+_${T0}_${T1}}
mkdir -p "$C/logs"
exec > >(tee "$C/logs/colmap_${TAG}_log.txt") 2>&1
set -o pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
step() { echo; echo "===== $(date '+%T') $* ====="; }

step "0. pycolmap (없으면 설치: torch·numpy 안 바뀌는지 먼저 확인)"
if ! python -c "import pycolmap" 2>/dev/null; then
  DRY=$(pip install --dry-run pycolmap 2>&1 | grep "Would install")
  echo "$DRY"
  if echo "$DRY" | grep -q -E "torch|numpy|opencv"; then echo "!!! torch/numpy/opencv가 바뀜 — 설치 안 하고 멈춤 (알려주세요)"; exit 1; fi
  pip install pycolmap || exit 1
fi
python -c "import pycolmap; print('pycolmap', pycolmap.__version__)"

step "1. COLMAP 자세 다시 구하기"
python "$C/scripts/gs_colmap.py" --run "$RUN" --floor "$FLOOR" ${T0:+--t0 $T0} ${T1:+--t1 $T1} --out "$C/06_gs/colmap_${TAG}" 2>&1 \
  | grep -v -E "^[IW][0-9]{8} " || exit 1

export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for SRC in colmap ours; do
  step "2. 가우시안 스플래팅 ($SRC 자세, 같은 사진)"
  python "$C/scripts/gs_train.py" --run "$RUN" --floor "$FLOOR" --views "$C/05_views" --merged "$C/03_merged_in" \
    --out "$C/06_gs/${TAG}_colmap_$SRC" --dense --steps 15000 --poses "$C/06_gs/colmap_${TAG}/poses.npz" --pose_src $SRC \
    2>&1 | grep -v -E "Warning|warn\(|IMAGEIO|detach" || exit 1
done
step "비교"
grep -h -E "^dense|자세:" "$C/06_gs/${TAG}_colmap_colmap/report.txt" "$C/06_gs/${TAG}_colmap_ours/report.txt"
echo "뷰어: bash $C/scripts/clp_gs_view.sh 06_gs/${TAG}_colmap_colmap/dense/params.pt $FLOOR in1_femto 06_gs/colmap_${TAG}/poses.npz"
