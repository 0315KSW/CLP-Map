#!/usr/bin/env bash
# 2호관 도보 촬영: GPS로 바로잡은 자세로 컬러 점구름 다시 만들기 (동-북-위 미터) + 3D 뷰어
# 실행: bash ~/Desktop/CLP/scripts/clp_walk_cloud.sh   (약 10~15분, 끝나면 서버 브라우저에서 http://localhost:8081, 끝내려면 Ctrl+C)
# 결과: 02_runs/walk_geo/cloud/map_geo.ply, topview_color.png
C=~/Desktop/CLP
R=$C/02_runs
mkdir -p "$C/logs"
set -o pipefail
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
[ -s "$R/walk_geo/poses_geo.npz" ] || { echo "clp_walk_geo.sh를 먼저 실행"; exit 1; }
if [ -s "$R/walk_geo/cloud/map_geo.ply" ]; then
  echo "점구름 있음 → 건너뜀 (다시 만들려면 02_runs/walk_geo/cloud 폴더를 지우고 실행)"
else
  python "$C/scripts/walk_cloud.py" --femto "$R/walk_femto" --poses "$R/walk_geo/poses_geo.npz" \
    --out "$R/walk_geo" 2>&1 | tee "$C/logs/walk_cloud_log.txt" || exit 1
fi
ls -lh "$R/walk_geo/cloud/map_geo.ply"
echo
echo "===== 3D 보기: 서버 브라우저에서 http://localhost:8081 (끝내려면 Ctrl+C) ====="
cd "$C/scripts" && python view_ply.py --run "$R/walk_geo" --ply cloud/map_geo.ply --traj cloud/trajectory.ply --zup --port 8081
