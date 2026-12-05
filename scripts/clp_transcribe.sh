#!/usr/bin/env bash
# 교수님 면담 녹음 받아쓰기 (lingbot-map 환경 안에만 faster-whisper 설치, 시스템은 건드리지 않음)
# 실행: bash ~/Desktop/CLP/scripts/clp_transcribe.sh   (처음 1회 모델 받기 1~3분 + 받아쓰기 1분)
C=~/Desktop/CLP
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
if ! python -c "import faster_whisper" 2>/dev/null; then
  echo "== faster-whisper 설치 전 점검: 기존 패키지가 바뀌는지 확인"
  pip install --dry-run faster-whisper 2>/dev/null | grep -i "would install" | tee /tmp/fw_dry.txt
  if grep -qiE "(^| )(torch|numpy|transformers|torchvision)-[0-9]" /tmp/fw_dry.txt; then
    echo "중단: torch/numpy/transformers 버전이 바뀜 → 설치 안 함 (위 목록을 붙여 주세요)"; exit 1
  fi
  pip install faster-whisper || exit 1
fi
python "$C/scripts/transcribe.py" "$C/00_docs/meeting_1202/meeting_1202.m4a" 2>&1 | grep -v Warning
