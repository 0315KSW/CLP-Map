#!/usr/bin/env bash
# CLP 3D 지도 뷰어 (서버 브라우저에서 http://localhost:8081, 끝내려면 Ctrl+C)
# 실행: bash ~/Desktop/CLP/scripts/clp_view.sh [merged_x3|merged|femto_104014_win|x3_d1_front|...]
#   merged_x3 = 03_merged_x3 (Femto + X3), merged = 03_merged (Femto 두 주행)
#   객체를 나눈 뒤(clp_objects.sh)에는 객체 켜기/끄기 뷰어로 열림

C=~/Desktop/CLP
ARG=${1:-merged_x3}
RUN=$C/02_runs/$ARG
S=$C/scripts
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

echo "===== 3D 지도 뷰어 (서버 브라우저에서 http://localhost:8081) ====="
if [ -f "$C/03_$ARG/objects/objects.json" ]; then
  python "$S/view_objects.py" --dir "$C/03_$ARG" --port 8081
elif [ -f "$C/03_$ARG/merged_enu.ply" ]; then
  python "$S/view_ply.py" --run "$C/03_$ARG" --ply merged_enu.ply --traj none --zup --port 8081
elif [ -f "$RUN/cloud/map_enu.ply" ]; then
  python "$S/view_ply.py" --run "$RUN" --ply cloud/map_enu.ply --traj cloud/trajectory_enu.ply --zup --port 8081
else
  python "$S/view_ply.py" --run "$RUN" --port 8081
fi
