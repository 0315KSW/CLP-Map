#!/usr/bin/env bash
# 11/18 차 촬영 2주행 + 11/25 2호관 도보를 GPS로 같은 좌표(CLP 공통 원점, 동-북-위 m)에 올려 합치기
#   각 촬영을 GPS에 따로 맞춤(5초마다 앞뒤 30초 구간) → 서로 붙이는 계산(PnP·ICP·OSM 강제 정렬) 없이 겹쳐 놓기만 함
#   11/18은 루프 보정 전 경로를 씀 (루프 보정은 GPS 구간 보정이 대신함)
# 실행: bash ~/Desktop/CLP/scripts/clp_merge_geo.sh   (약 30~40분, 끝나면 서버 브라우저 http://localhost:8081, 끝내려면 Ctrl+C)
#   다시 실행하면 끝난 단계는 건너뜀
# 결과: 02_runs/geo_1118_d1, geo_1118_d2 (compare.png, cloud/map_geo.ply), 03_merged_geo/ (merged_geo.ply, topview.png, merge_report.txt)
C=~/Desktop/CLP
R=$C/02_runs
S=$C/scripts
mkdir -p "$C/logs"
exec > >(tee "$C/logs/merge_geo_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
[ -s "$R/walk_geo/cloud/map_geo.ply" ] || { echo "11/25 도보 점구름(clp_walk_cloud.sh)을 먼저 만들 것"; exit 1; }
OSM=""
for f in "$C/01_raw/map.osm" ~/Downloads/map.osm; do [ -s "$f" ] && { OSM="$f"; break; }; done

geo() {   # 이름, Femto 실행 폴더, GPS csv, 시작 시각
  local name=$1 run=$2 gps=$3 start=$4 out=$R/geo_$1
  step "[$name] GPS 구간 보정"
  if [ -s "$out/poses_geo.npz" ]; then echo "이미 했음 → 건너뜀"; else
    local tr=cloud/trajectory_before_loop.csv
    [ -s "$run/$tr" ] || tr=cloud/trajectory.csv
    echo "경로: $tr"
    python "$S/walk_geo.py" --femto "$run" --traj "$tr" --gps "$gps" --x3_start "$start" --dt_range 30 \
      --osm "$OSM" --out "$out" || return 1
  fi
  step "[$name] 컬러 점구름"
  if [ -s "$out/cloud/map_geo.ply" ]; then echo "이미 했음 → 건너뜀"; else
    python "$S/walk_cloud.py" --femto "$run" --poses "$out/poses_geo.npz" --out "$out" || return 1
  fi
}
geo 1118_d1 "$R/femto_104014_win" "$R/gps/VID_20261118_103956_00_001_gps.csv" 20261118_104014 || exit 1
geo 1118_d2 "$R/femto_104455_win" "$R/gps/VID_20261118_104533_00_002_gps.csv" 20261118_104455 || exit 1

step "합치기"
python "$S/merge_geo.py" --runs 1118_d1="$R/geo_1118_d1" 1118_d2="$R/geo_1118_d2" 1125_walk="$R/walk_geo" \
  --out "$C/03_merged_geo" --osm "$OSM" || exit 1
ls -lh "$C/03_merged_geo/merged_geo.ply"

step "3D 보기: 서버 브라우저에서 http://localhost:8081 (끝내려면 Ctrl+C)"
cd "$S" && python view_ply.py --run "$C/03_merged_geo" --ply merged_geo.ply --traj trajectory.ply --zup --port 8081
