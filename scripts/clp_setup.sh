#!/usr/bin/env bash
# CLP: LingBot-Map 설치 (서버 axcenter)
# 실행: bash ~/Desktop/clp_setup.sh
# 로그: ~/Desktop/clp_setup_log.txt
# 커널·드라이버·apt는 건드리지 않음. conda 환경 lingbot-map 과 ~/clp 폴더만 만듦.

LOG=~/Desktop/clp_setup_log.txt
exec > >(tee "$LOG") 2>&1
step() { echo; echo "===== $(date '+%T') $* ====="; }
fail() { echo "!!! 실패: $*"; exit 1; }

step "0. 영상/시스템 점검 (clp_probe.sh)"
bash ~/Desktop/clp_probe.sh || echo "probe 실패 (설치는 계속)"

step "1. conda 환경 lingbot-map"
source ~/miniconda3/etc/profile.d/conda.sh || fail "conda를 못 찾음 (~/miniconda3)"
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main >/dev/null 2>&1 || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r >/dev/null 2>&1 || true
if conda env list | grep -q '^lingbot-map '; then
  echo "lingbot-map 환경 이미 있음 → 재사용"
else
  conda create -n lingbot-map python=3.10 -y || fail "환경 생성"
fi
conda activate lingbot-map || fail "환경 활성화"
python --version

step "2. PyTorch 2.8.0 + torchvision 0.23.0 (CUDA 12.8)"
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128 || fail "torch 설치"
python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"

step "3. LingBot-Map 코드 (~/clp/lingbot-map)"
mkdir -p ~/clp && cd ~/clp || fail "~/clp 생성"
[ -d lingbot-map ] || git clone https://github.com/robbyant/lingbot-map || fail "git clone"
cd lingbot-map || fail "폴더 이동"
git log -1 --oneline
pip install -e ".[vis]" || fail "pip install -e .[vis]"

step "4. 가속 패키지 (실패해도 진행)"
pip install --index-url https://pypi.org/simple flashinfer-python || echo "flashinfer 실패 → 실행할 때 --use_sdpa 옵션 사용"
pip install onnxruntime-gpu || echo "onnxruntime-gpu 실패"

step "5. 체크포인트 다운로드 (HF robbyant/lingbot-map, 약 4.6GB)"
pip install -q huggingface_hub
mkdir -p checkpoints
python - <<'PY'
from huggingface_hub import hf_hub_download, list_repo_files
repo = "robbyant/lingbot-map"
files = list_repo_files(repo)
print("저장소 파일:", files)
target = "lingbot-map.pt" if "lingbot-map.pt" in files else next((f for f in files if f.endswith(".pt")), None)
if target is None:
    raise SystemExit("!!! .pt 체크포인트를 저장소에서 못 찾음")
path = hf_hub_download(repo, target, local_dir="checkpoints")
print("받음:", path)
PY
[ $? -eq 0 ] || fail "체크포인트 다운로드"
ls -lh checkpoints

step "6. 확인"
python demo.py --help 2>&1 | head -60
pip list 2>/dev/null | grep -iE "^(torch|torchvision|flashinfer|onnxruntime|lingbot)"
echo
echo "===== 완료: $(date '+%F %T') ====="
