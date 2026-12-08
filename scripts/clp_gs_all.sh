#!/usr/bin/env bash
# 2호관 전 층 3DGS: 층마다 번들 조정 → 촬영한 곳을 구간(약 36 x 28 m, 4 m 겹침)으로 나눠 구간마다 학습
# 실행: bash ~/Desktop/CLP/scripts/clp_gs_all.sh   (약 6시간, 이미 학습한 구간은 건너뜀)
#   설정은 최종 모델(f2_wing_g_sh3)과 같음 / 결과: 06_gs/all/f<층>_<구간>/ (실내 뷰어가 자동으로 읽음), 06_gs/all/summary.txt
#   이미 학습한 구간은 건너뜀 (다시 돌리면 이어서)
C=~/Desktop/CLP
OUT=$C/06_gs/all
mkdir -p "$OUT"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
export TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=8 CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
export CPATH="$(dirname "$H")${CPATH:+:$CPATH}" LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}" LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
FILT='^[IW][0-9]{8} |Residuals|Parameters|Iterations|Time :|Initial cost|Final cost|Termination|^$|Bundle adjustment report|Warning|warn\(|IMAGEIO|detach|손실 0'
# 층 → 촬영 세트 (1·2층 = 1세트, 3·4·5층·지하 1층 = 2세트)
declare -A RUNOF=([2]=in1_femto [1]=in1_femto [3]=in2_femto [4]=in2_femto [5]=in2_femto [-1]=in2_femto)
for F in 2 1 3 4 5 -1; do
  RUNN=${RUNOF[$F]}; R=$C/02_runs/$RUNN
  echo; echo "===== $(date '+%T') ${F}층 (${RUNN}) ====="
  BA=$C/06_gs/ba_f${F}_${RUNN}
  if [ ! -f "$BA/poses.npz" ]; then
    echo "--- 번들 조정"
    python -u "$C/scripts/gs_ba.py" --run "$R" --floor "$F" --bucket 0.15 --out "$BA" 2>&1 | grep --line-buffered -v -E "$FILT" | tail -15
  fi
  POSE=(); [ -f "$BA/poses.npz" ] && POSE=(--poses "$BA/poses.npz" --pose_src colmap)
  # 구간 나누기: 이 층 카메라 위치로 격자 구간마다 사진 수 세기
  TILES=$(python - "$R" "$F" <<'PY'
import sys, numpy as np
R, F = sys.argv[1], int(sys.argv[2])
T = np.loadtxt(f"{R}/geo/trajectory_final.csv", delimiter=",", comments="#")
FL = np.loadtxt(f"{R}/check/floor_labels.csv", delimiter=",", skiprows=1)[:, 2].astype(int)
P = T[FL == F, 2:4]
EX = [(-31, 6, "w"), (2, 38, "c"), (34, 65, "e")]
NY = [(2, 30, "s"), (26, 53, "n")]
for e0, e1, en in EX:
    for n0, n1, nn in NY:
        k = int(((P[:, 0] >= e0) & (P[:, 0] <= e1) & (P[:, 1] >= n0) & (P[:, 1] <= n1)).sum())
        if k >= 120:
            print(f"{en}{nn} {e0} {e1} {n0} {n1} {k}")
PY
)
  echo "$TILES" | sed 's/^/  구간 /'
  while read -r NM E0 E1 N0 N1 K; do
    [ -z "$NM" ] && continue
    D=$OUT/f${F}_${NM}
    mkdir -p "$D"
    echo "{\"floor\": $F, \"box\": [$E0, $E1, $N0, $N1], \"run\": \"$RUNN\", \"frames\": $K}" > "$D/box.json"
    if [ -f "$D/dense/params.pt" ] && [ -f "$D/report.txt" ]; then echo "--- ${F}층 $NM 이미 있음"; continue; fi
    echo "--- $(date '+%T') ${F}층 $NM (E $E0~$E1, N $N0~$N1, 사진 $K장)"
    python -u "$C/scripts/gs_train.py" --run "$R" --floor "$F" --views "$C/05_views" --merged "$C/03_merged_in" \
      --dense --steps 30000 --edge_s 3 --box $E0 $E1 $N0 $N1 "${POSE[@]}" --needle 0.1 --absgrad --sh 3 --every 1 \
      --no_video --tto_blur 0 --out "$D" 2>&1 | grep --line-buffered -v -E "$FILT" | grep --line-buffered -E "프레임|^dense|PSNR|실패|Error|error" | tail -6
  done <<< "$TILES"
done
echo; echo "===== $(date '+%T') 요약 ====="
for D in "$OUT"/f*; do
  [ -f "$D/report.txt" ] && printf "%-12s %s\n" "$(basename "$D")" "$(grep -E '^dense ' "$D/report.txt" | tail -1)"
done | tee "$OUT/summary.txt"
