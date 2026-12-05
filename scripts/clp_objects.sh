#!/usr/bin/env bash
# 지도 점구름을 객체(차 1대, 가로등 1개, 건물 1동 …)로 나누기. 점은 지우지 않고 객체 번호만 붙임
# 실행: bash ~/Desktop/CLP/scripts/clp_objects.sh            (03_merged_x3, Femto + X3)
#       bash ~/Desktop/CLP/scripts/clp_objects.sh merged     (03_merged, Femto만)
# 결과: 03_merged_x3/objects/  objects_summary.txt (종류별 개수), objects.csv (목록, 엑셀),
#       objects_topview.png (위에서 본 그림), ply/ (객체별 점구름), obj_id.npy, objects.json
# 로그: ~/Desktop/CLP/logs/objects_log.txt

C=~/Desktop/CLP
S=$C/scripts
ARG=${1:-merged_x3}
D=$C/03_$ARG
mkdir -p "$C/logs"
exec > >(tee "$C/logs/objects_log.txt") 2>&1
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
[ -f "$D/merged_enu.ply" ] || { echo "!!! $D/merged_enu.ply 없음"; exit 1; }

echo "===== $(date '+%T') 객체 나누기: $D/merged_enu.ply ====="
python "$S/obj_split.py" --ply "$D/merged_enu.ply" --labels "$C/00_docs/seg_labels.json" \
  --buildings "$C/00_docs/osm_buildings_enu.json" --roads "$C/00_docs/osm_roads_enu.json" \
  --out "$D/objects" || exit 1
echo
echo "객체 켜기/끄기 뷰어: bash ~/Desktop/CLP/scripts/clp_view.sh $ARG"
