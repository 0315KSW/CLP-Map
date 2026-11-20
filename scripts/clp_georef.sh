#!/usr/bin/env bash
# OSM 지도 정렬 → 이동 거리 크기 보정 + 지도 좌표(ENU) 점구름 → 두 영상 합치기
# 실행: bash ~/Desktop/CLP/scripts/clp_georef.sh   (약 15~20분, 하나씩 차례로)
# 결과: 02_runs/femto_*_win/geo/ (정렬 결과), cloud/map_enu.ply, 03_merged/merged_enu.ply, merged_topview.png

C=~/Desktop/CLP
S=$C/scripts
ROADS=$C/00_docs/osm_roads_enu.json
mkdir -p "$C/logs"
exec > >(tee "$C/logs/georef_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
[ -s "$ROADS" ] || { echo "OSM 도로 파일이 없어요: $ROADS"; exit 1; }

RUNS=""
for NAME in 104014 104455; do
  R=$C/02_runs/femto_${NAME}_win
  RUNS="$RUNS $R"
  step "[$NAME] 1. OSM 도로에 경로 맞추기"
  python "$S/osm_fit.py" --run "$R" --roads "$ROADS" || exit 1

  step "[$NAME] 2. 지도 좌표 점구름 (이동 거리 보정, 3cm)"
  LOOPOPT=""; [ -s "$R/loop/loop_correction.npz" ] && LOOPOPT="--loop" && echo "루프 클로저 보정도 적용"
  python "$S/scale_and_ply.py" --run "$R" $LOOPOPT --georef \
    --frame_step 1 --px_step 1 --voxel 0.03 --max_depth 40 2>&1 \
    | grep -E "OSM|루프|이동 거리 [0-9]|점구름:|Error|error" || exit 1
done

step "3. 두 영상 합치기"
python "$S/merge_clouds.py" --runs $RUNS --out "$C/03_merged" --roads "$ROADS" || exit 1
ls -lh "$C/03_merged"
echo
echo "3D로 보기: bash ~/Desktop/CLP/scripts/clp_view.sh merged"
