#!/usr/bin/env bash
# 2호관 한 층 가우시안 스플래팅 (교수님 2단계): 우리 방식 vs 2 m 간격 vs 1초마다 전부 → 같은 시험 사진으로 화질 비교
#   + 복도 중앙 축(찍지 않은 위치)을 따라 걷는 영상
# 실행: bash ~/Desktop/CLP/scripts/clp_gs.sh            (기본 2층, 세트 3개 × 약 10분)
#       bash ~/Desktop/CLP/scripts/clp_gs.sh 3 in2_femto (3층, 2세트 영상)
#       bash ~/Desktop/CLP/scripts/clp_gs.sh 2 in1_femto --dense --steps 30000   (품질 최대: 층 프레임 전부로 학습)
# 결과: 06_gs/f<층>_<세트>_v2 (v2: Femto 깊이 손실 + 자세·밝기 미세 보정)/report.txt, axis_*.mp4, axis_compare.jpg, pose_check.jpg, <세트>/gaussians.ply·test_*.jpg
C=~/Desktop/CLP
FLOOR=${1:-2}
RUNN=${2:-in1_femto}
shift 2 2>/dev/null
OUT=$C/06_gs/f${FLOOR}_${RUNN}_v2
case " $* " in *" --dense "*) OUT=$C/06_gs/f${FLOOR}_${RUNN}_dense ;; esac
mkdir -p "$C/logs" "$OUT"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
# gsplat CUDA 확장 (clp_gs_check.sh 때와 같은 설정, conda 환경 안 CUDA만 씀)
export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python "$C/scripts/gs_train.py" --run "$C/02_runs/$RUNN" --floor "$FLOOR" --views "$C/05_views" \
  --merged "$C/03_merged_in" --out "$OUT" "$@" 2>&1 | grep -v -E "Warning|warn\(" | tee "$C/logs/gs_f${FLOOR}_log.txt"
