#!/usr/bin/env bash
# 영상 2를 영상 1에 맞붙이기 → 영상 2 점구름 다시 만들기 → 두 영상 다시 합치기
# 실행: bash ~/Desktop/CLP/scripts/clp_pair.sh   (약 10분)
# 결과: 02_runs/femto_104455_win/pair/ (짝 찾기 결과, pair_overlay.png), 03_merged/merged_enu.ply, merged_topview.png

C=~/Desktop/CLP
S=$C/scripts
ROADS=$C/00_docs/osm_roads_enu.json
A=$C/02_runs/femto_104014_win
B=$C/02_runs/femto_104455_win
mkdir -p "$C/logs"
exec > >(tee "$C/logs/pair_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

step "1. 두 영상에서 같은 장소 사진 짝 찾기 → 영상 2 위치 바로잡기"
python "$S/pair_align.py" --ref "$A" --run "$B" --roads "$ROADS" || exit 1

step "2. 영상 2 점구름 다시 만들기 (보정 적용, 3cm)"
python "$S/scale_and_ply.py" --run "$B" --georef --pair \
  --frame_step 1 --px_step 1 --voxel 0.03 --max_depth 40 2>&1 \
  | grep -E "OSM|맞붙이기|이동 거리 [0-9]|점구름:|Error|error" || exit 1

step "3. 두 영상 다시 합치기"
python "$S/merge_clouds.py" --runs "$A" "$B" --out "$C/03_merged" --roads "$ROADS" || exit 1
ls -lh "$C/03_merged"
echo
echo "3D로 보기: bash ~/Desktop/CLP/scripts/clp_view.sh merged"
