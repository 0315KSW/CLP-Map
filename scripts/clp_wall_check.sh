#!/usr/bin/env bash
# 점구름에 OSM 건물 윤곽을 겹쳐서 벽이 어디까지 찍혔는지 확인 (2호관 등)
# 실행: bash ~/Desktop/CLP/scripts/clp_wall_check.sh   (약 3~5분)
# 결과: 03_merged_x3/wall_check/ (wall_topview.png, wall_height.png, wall_report.txt)

C=~/Desktop/CLP
mkdir -p "$C/logs"
exec > >(tee "$C/logs/wall_check_log.txt") 2>&1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
python "$C/scripts/wall_check.py" --ply "$C/03_merged_x3/merged_enu.ply" \
  --buildings "$C/00_docs/osm_buildings_enu.json" --roads "$C/00_docs/osm_roads_enu.json" \
  --out "$C/03_merged_x3/wall_check" || exit 1
echo "끝"
