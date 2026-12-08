#!/usr/bin/env bash
# 3DGS 다시 (루프 보정한 자세 + 흔들린 사진 빼기): 2층 전체 프레임으로 학습 → 예전(보정 전) 결과와 같은 방식으로 비교
# 실행: bash ~/Desktop/CLP/scripts/clp_gs2.sh            (2층, 약 30분)
#       bash ~/Desktop/CLP/scripts/clp_gs2.sh 3 in2_femto (3층)
# 결과: 06_gs/f<층>_<세트>_loop/report.txt, axis_compare.jpg, axis_*.mp4, dense/params.pt (뷰어 M 키)
# 예전 결과(비교용): 06_gs/f2_in1_femto_dense/report.txt (PSNR 15.90 / 자세·밝기 맞춘 뒤 18.83 dB)
C=~/Desktop/CLP
FLOOR=${1:-2}
RUNN=${2:-in1_femto}
OUT=$C/06_gs/f${FLOOR}_${RUNN}_loop
mkdir -p "$C/logs" "$OUT"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python "$C/scripts/gs_train.py" --run "$C/02_runs/$RUNN" --floor "$FLOOR" --views "$C/05_views" \
  --merged "$C/03_merged_in" --out "$OUT" --dense --steps 30000 --sharp 0.6 --edge_s 3 2>&1 \
  | grep -v -E "Warning|warn\(" | tee "$C/logs/gs2_f${FLOOR}_log.txt"
echo; echo "== 예전 (루프 보정 전) =="; tail -3 "$C/06_gs/f${FLOOR}_${RUNN}_dense/report.txt" 2>/dev/null
