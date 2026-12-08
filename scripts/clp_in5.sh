#!/usr/bin/env bash
# 12/2 2호관 실내 5단계: 루프 클로저(같은 곳 다시 지나간 데 + 위아래 층 벽 + 기준 세트 지도) → 점구름·지도 좌표 다시
# 실행: bash ~/Desktop/CLP/scripts/clp_in5.sh   (약 20~30분, 관심 대상 라벨(seg)이 있으면 점구름에 같이 붙임)
#   1) in1: in_loops.py (같은 층 + 위아래 층) → 점구름 → OSM 맞추기   ← 기준 세트
#   2) in2: in_loops.py --ref in1 (층마다 구조가 같으니 in2 모든 층을 in1 벽 지도에도 맞춤) → 점구름 → OSM 맞추기
#   3) in_merge.py: 1·2세트 합치기
#   (층만 맞춘 예전 보정은 loop/loop_correction_floors.npz 로 보관, 되돌리려면 그걸 loop_correction.npz 로 복사)
# 결과: 02_runs/in?_femto/check/loops_before_after.png, loops_report.txt, topview.png / 03_merged_in/
C=~/Desktop/CLP
S=$C/scripts
R=$C/02_runs
OSM=~/Downloads/map.osm
mkdir -p "$C/logs"
exec > >(tee "$C/logs/in5_log.txt") 2>&1
set -o pipefail
step() { echo; echo "===== $(date '+%T') $* ====="; }
source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map || exit 1
export PYTHONWARNINGS="ignore::UserWarning"
cloud() {
  python "$S/scale_and_ply.py" --run "$1" --scale_mode femto_local --femto_filter \
    --max_depth 15 --voxel 0.03 --loop $([ -d "$1/seg" ] && echo --seg) 2>&1 | grep -E "루프|점구름: |구간 길이|스케일 모드|라벨"
}
for N in in1 in2; do
  RUN=$R/${N}_femto
  [ -s "$RUN/check/topview.png" ] && [ ! -s "$RUN/check/topview_before_loops.png" ] && cp "$RUN/check/topview.png" "$RUN/check/topview_before_loops.png"
done

step "in1 1) 루프 클로저 (기준 세트)"
python "$S/in_loops.py" --run "$R/in1_femto" || exit 1
step "in1 2) 점구름"
cloud "$R/in1_femto" || exit 1
step "in1 3) OSM 2호관 외곽선 + 입구 GPS"
python "$S/in_osm.py" --run "$R/in1_femto" --osm "$OSM" --entrance 36.16754,128.46726 2>&1 | grep -v Glyph | grep -v savefig || exit 1

step "in2 1) 루프 클로저 + in1 벽 지도에 맞추기"
python "$S/in_loops.py" --run "$R/in2_femto" --ref "$R/in1_femto" || exit 1
step "in2 2) 점구름"
cloud "$R/in2_femto" || exit 1
step "in2 3) OSM 2호관 외곽선"
python "$S/in_osm.py" --run "$R/in2_femto" --osm "$OSM" 2>&1 | grep -v Glyph | grep -v savefig || exit 1

step "4) 1·2세트 합치기"
python "$S/in_merge.py" --runs "$R/in1_femto" "$R/in2_femto" --out "$C/03_merged_in" || exit 1
step "결과"
cat "$R"/in?_femto/check/loops_report.txt
ls -lh "$C/03_merged_in/topview.png"
echo "끝 — 보정 전 그림: check/topview_before_loops.png / 보정 후: check/topview.png / 합친 지도: 03_merged_in/topview.png"
