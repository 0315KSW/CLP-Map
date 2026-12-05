#!/usr/bin/env bash
# 가우시안 스플래팅 준비 확인: lingbot-map 환경 안에서만 확인·설치 (시스템 CUDA·드라이버·커널은 안 건드림)
#   gsplat은 --no-deps로 설치 → 이미 깔린 torch 버전을 바꾸지 않음
# 실행: bash ~/Desktop/CLP/scripts/clp_gs_check.sh   (1~5분)
C=~/Desktop/CLP
mkdir -p "$C/logs"
exec > >(tee "$C/logs/gs_check_log.txt") 2>&1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
# 이 GPU(RTX 6000 Ada = 계산 능력 8.9)용으로만 컴파일. 지정 안 하면 옛 GPU(5.x, 6.x)용까지 만들다가
# 그 GPU에 없는 기능(cooperative_groups::labeled_partition) 때문에 실패함
export TORCH_CUDA_ARCH_LIST="8.9"
export MAX_JOBS=8
# 지난번 실패한 컴파일 임시 파일만 지움 (torch가 만든 캐시, 다음 실행 때 다시 만들어짐)
rm -rf ~/.cache/torch_extensions/*/gsplat_cuda
# conda 환경 안의 CUDA 헤더·라이브러리 위치 알려 주기 (conda는 targets/x86_64-linux 아래에 둠)
export CUDA_HOME="$CONDA_PREFIX"
H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
if [ -z "$H" ]; then
  NV=$(nvcc --version | grep -oE "release [0-9]+\.[0-9]+" | awk '{print $2}')
  echo "CUDA 헤더(cuda_runtime_api.h)가 환경 안에 없음 → lingbot-map 환경에만 cuda-cudart-dev $NV 설치"
  conda install -y -n lingbot-map -c nvidia --freeze-installed "cuda-cudart-dev=$NV" || { echo "설치 실패"; exit 1; }
  H=$(find "$CONDA_PREFIX" -name cuda_runtime_api.h -path "*include*" 2>/dev/null | head -1)
fi
[ -n "$H" ] || { echo "CUDA 헤더를 못 찾음"; exit 1; }
INC=$(dirname "$H")
LIB=$(dirname "$(find "$CONDA_PREFIX" -name 'libcudart.so*' 2>/dev/null | head -1)")
echo "CUDA 헤더: $INC"
echo "CUDA 라이브러리: $LIB"
export CPATH="$INC${CPATH:+:$CPATH}"
export LIBRARY_PATH="$LIB${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "===== 현재 환경 ====="
python - <<'EOF'
import torch, sys
print("python", sys.version.split()[0])
print("torch", torch.__version__, "| torch CUDA", torch.version.cuda, "| GPU 사용 가능", torch.cuda.is_available())
if torch.cuda.is_available():
    f, t = torch.cuda.mem_get_info()
    print("GPU", torch.cuda.get_device_name(0), f"| 남은 메모리 {f/2**30:.1f} / {t/2**30:.1f} GB")
EOF
echo "nvcc: $(command -v nvcc || echo '없음')"
[ -n "$CONDA_PREFIX" ] && ls "$CONDA_PREFIX/bin/nvcc" 2>/dev/null && echo "(conda 환경 안 nvcc 있음)"
pip list 2>/dev/null | grep -i -E "^(torch|gsplat|ninja|numpy|opencv-python) "

echo
echo "===== gsplat 설치 (이미 있으면 건너뜀, torch는 안 바꿈) ====="
python -c "import gsplat" 2>/dev/null && echo "gsplat 이미 있음" || pip install gsplat --no-deps
pip install ninja jaxtyping rich --quiet 2>/dev/null

echo
echo "===== gsplat 실제로 GPU에서 그려지는지 시험 ====="
python - <<'EOF'
import time, torch
try:
    import gsplat
    from gsplat import rasterization
    print("gsplat", gsplat.__version__)
    n = 10000
    dev = "cuda"
    means = torch.randn(n, 3, device=dev) + torch.tensor([0, 0, 5.0], device=dev)
    quats = torch.nn.functional.normalize(torch.randn(n, 4, device=dev), dim=-1)
    scales = torch.full((n, 3), 0.02, device=dev)
    opac = torch.full((n,), 0.8, device=dev)
    cols = torch.rand(n, 3, device=dev)
    view = torch.eye(4, device=dev)[None]
    K = torch.tensor([[300.0, 0, 259], [0, 300.0, 147], [0, 0, 1]], device=dev)[None]
    t0 = time.time()
    img, alpha, _ = rasterization(means, quats, scales, opac, cols, view, K, 518, 294)
    torch.cuda.synchronize()
    print(f"그리기 성공: {tuple(img.shape)}, 첫 실행 {time.time() - t0:.1f}초 (처음엔 CUDA 코드 컴파일로 오래 걸릴 수 있음)")
    t0 = time.time()
    for _ in range(20):
        img, alpha, _ = rasterization(means, quats, scales, opac, cols, view, K, 518, 294)
    torch.cuda.synchronize()
    print(f"20번 그리기 {time.time() - t0:.3f}초 → 준비 완료")
except Exception as e:
    msg = str(e).splitlines()
    errs = [l for l in msg if "error" in l.lower() and "warning" not in l.lower()]
    print("실패:", type(e).__name__, msg[0][:200] if msg else "")
    print("\n".join(errs[:10]))
EOF
echo "끝"
