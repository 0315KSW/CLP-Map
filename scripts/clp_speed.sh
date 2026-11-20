#!/usr/bin/env bash
# CLP 속도 개선: flashinfer 살리기 + SDPA와 속도 비교
# 실행: bash ~/Desktop/CLP/scripts/clp_speed.sh   (LingBot 추론이 돌고 있지 않을 때)
# 시스템 CUDA/드라이버는 건드리지 않음. conda 환경 lingbot-map 안에만 설치.

C=~/Desktop/CLP
S=$C/scripts
TEST=$C/02_runs/drive01/color        # 2분 테스트 구간 사진
exec > >(tee "$C/logs/speed_log.txt") 2>&1
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

if pgrep -f run_lingbot.py >/dev/null; then
  echo "LingBot 추론이 돌고 있어요. 끝난 뒤에 다시 실행하세요."; exit 1
fi

bench() {  # $1 = 추가 옵션, 결과에서 inference 시간만 출력
  python "$S/run_lingbot.py" --image_folder "$TEST" --first_k 900 --stride 3 \
    --out /tmp/clp_bench.npz $1 2>&1 | grep -E "inference|Error|error" | tail -3
}

step "1. 기준: SDPA (지금 방식), 300장"
bench "--use_sdpa"

step "2. flashinfer 미리 컴파일된 커널 설치 (CUDA 12.8용)"
pip install flashinfer-jit-cache --index-url https://flashinfer.ai/whl/cu128 2>&1 | tail -2
OUT=$(bench "")
echo "$OUT"

if echo "$OUT" | grep -qi "error"; then
  step "3. 커널 패키지로 안 됨 → conda 환경 안에 CUDA 12.8 컴파일러 설치"
  conda install -y -c nvidia/label/cuda-12.8.0 cuda-toolkit 2>&1 | tail -3
  export CUDA_HOME=$CONDA_PREFIX
  conda env config vars set CUDA_HOME=$CONDA_PREFIX >/dev/null
  echo "nvcc: $(command -v nvcc) $(nvcc --version | tail -1)"
  step "4. flashinfer 다시 시험 (처음엔 컴파일로 몇 분 걸릴 수 있음)"
  bench ""
fi

step "5. flashinfer + torch.compile"
bench "--compile"

rm -f /tmp/clp_bench.npz
step "끝 — 위 inference 시간을 비교 (SDPA vs flashinfer)"
