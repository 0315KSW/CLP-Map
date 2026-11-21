#!/usr/bin/env bash
# CLP 결과 보기: (1) Femto만으로 카메라 높이 검사 (2) 3D 지도 뷰어
# 실행: bash ~/Desktop/CLP/scripts/clp_view.sh [merged|merged_x3|femto_104014_win|x3_d1_front|...]
#   merged = 03_merged/merged_enu.ply (두 영상 합친 지도 좌표 점구름)
# 뷰어: 서버 브라우저에서 http://localhost:8081  (끝내려면 Ctrl+C)

C=~/Desktop/CLP
ARG=${1:-merged}
RUN=$C/02_runs/$ARG
S=$C/scripts
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1

echo "===== 3D 지도 뷰어 (서버 브라우저에서 http://localhost:8081) ====="
if [ -f "$C/03_$ARG/merged_enu.ply" ]; then      # merged (Femto 두 주행), merged_x3 (Femto + X3)
  python "$S/view_ply.py" --run "$C/03_$ARG" --ply merged_enu.ply --traj none --zup --port 8081
elif [ -f "$RUN/cloud/map_enu.ply" ]; then
  python "$S/view_ply.py" --run "$RUN" --ply cloud/map_enu.ply --traj cloud/trajectory_enu.ply --zup --port 8081
else
  python "$S/view_ply.py" --run "$RUN" --port 8081
fi
