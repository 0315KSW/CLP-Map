#!/usr/bin/env bash
# 3DGS 5차 (2층 서쪽 날개 구간, 번들 조정 자세):
#   원래 사진이 많이 흔들려 있음(모션 블러) → 흔들린 사진을 그대로 따라 그리면 가우시안이 흐려지고 찍지 않은 시점에서 얼룩이 생김
#   B) 4차 결과 (다시 평가만: 흔들림까지 맞춘 점수, 선명한 시험 사진만 점수, 학습 사진 같은 방법 점수)
#   C) B + 바늘 모양 가우시안 벌점 (바닥·천장 검은 줄무늬) + AbsGS 쪼개기 (흐린 큰 가우시안)
#   D) C + 흔들림 모델 (노출 동안 카메라 움직임을 가상 시점 4개로 그려 평균 → 가우시안은 선명하게)
# 실행: bash ~/Desktop/CLP/scripts/clp_gs5.sh   (B 약 5분 + C 약 20분 + D 약 50분)
# 결과: 06_gs/f2_wing_ba/, 06_gs/f2_wing_c/, 06_gs/f2_wing_blur/  (report.txt, test_*.jpg, axis_frames.jpg, axis_dense.mp4)
C=~/Desktop/CLP
RUNN=in1_femto
BOX="-23 -14 12 44"
BA=$C/06_gs/ba_f2_${RUNN}
mkdir -p "$C/logs"
exec > >(tee "$C/logs/gs5_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
FILT='^[IW][0-9]{8} |Warning|warn\(|IMAGEIO|detach|^$'
[ -f "$BA/poses.npz" ] || { echo "번들 조정 자세가 없음: $BA/poses.npz (clp_gs4.sh 1단계 먼저)"; exit 1; }

export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
COMMON=(--run "$C/02_runs/$RUNN" --floor 2 --views "$C/05_views" --merged "$C/03_merged_in" --dense --steps 30000 --edge_s 3 --box $BOX
        --poses "$BA/poses.npz" --pose_src colmap)

step "B. 4차 결과 다시 평가 (학습 안 함)"
python "$C/scripts/gs_train.py" "${COMMON[@]}" --out "$C/06_gs/f2_wing_ba" 2>&1 | grep -v -E "$FILT" || exit 1

step "C. + 바늘 벌점 + AbsGS"
rm -f "$C/06_gs/f2_wing_c/dense/params.pt" "$C/06_gs/f2_wing_c/dense/cams.pt"
python "$C/scripts/gs_train.py" "${COMMON[@]}" --needle 0.1 --absgrad --out "$C/06_gs/f2_wing_c" 2>&1 | grep -v -E "$FILT" || exit 1

step "D. + 흔들림 모델 (가상 시점 4개)"
rm -f "$C/06_gs/f2_wing_blur/dense/params.pt" "$C/06_gs/f2_wing_blur/dense/cams.pt"
python "$C/scripts/gs_train.py" "${COMMON[@]}" --needle 0.1 --absgrad --blur 4 --out "$C/06_gs/f2_wing_blur" 2>&1 | grep -v -E "$FILT" || exit 1

step "비교 (같은 시험 사진)"
echo "세트 | 학습 사진 | PSNR(dB) | 밝기 보정 | 자세·밝기 맞춘 뒤 | +흔들림 | 선명한 시험만 | 학습 사진(같은 방법) | SSIM (맞춘 뒤) | 가우시안"
for D in f2_wing_ba f2_wing_c f2_wing_blur; do
  printf "%-13s " "$D"; grep -E "^dense " "$C/06_gs/$D/report.txt" | tail -1
done
