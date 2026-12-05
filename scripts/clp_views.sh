#!/usr/bin/env bash
# 2호관 실내 시점 고르기 (교수님 면담 12/2): 기하 노드 + 관심 대상(문·창문 등) + 공동 가시성 → 보여줄 시점, 일정 간격 방식과 비교
# 실행: bash ~/Desktop/CLP/scripts/clp_views.sh   (약 20초, GPU)   — 다른 설정은 뒤에 붙임 (예: --w_interest 3)
# 입력: 03_merged_in/indoor_enu.ply (라벨 있으면 관심 대상 사용: clp_interest.sh), 02_runs/in?_femto 경로·층 표
# 결과: 05_views/metrics.txt (비교표), floor_<층>.png, views_ours.json, nodes.json, plans.npz
C=~/Desktop/CLP
LAB=$C/00_docs/seg_labels_ade.json
mkdir -p "$C/logs"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
EXTRA=()
[ -s "$LAB" ] && EXTRA=(--labels "$LAB")
python "$C/scripts/in_views.py" --merged "$C/03_merged_in" \
  --runs "$C/02_runs/in1_femto" "$C/02_runs/in2_femto" --out "$C/05_views" "${EXTRA[@]}" "$@" 2>&1 | tee "$C/logs/views_log.txt"
