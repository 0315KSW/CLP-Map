#!/usr/bin/env bash
# CLP 바탕화면 정리: ~/Desktop/CLP 아래로 이동만 함 (삭제 없음)
# 실행: bash ~/Desktop/clp_organize.sh
# - 영상/문서/로그/스크립트는 바로 이동
# - LingBot 코드(~/clp/lingbot-map)는 설치(clp_setup.sh)가 끝날 때까지 백그라운드에서 기다렸다가 이동
#   (pip editable 설치 경로가 바뀌므로 이동 후 다시 등록함)

D=~/Desktop
C=$D/CLP

after_setup() {
  LOGF=$C/logs/organize_tools.log
  exec >>"$LOGF" 2>&1
  echo "=== $(date '+%F %T') 설치 끝나기를 기다림 ==="
  while pgrep -f "clp_setup.sh" >/dev/null; do sleep 20; done
  echo "=== $(date '+%F %T') 설치 종료 확인 ==="
  if [ -d ~/clp/lingbot-map ] && [ ! -e "$C/tools/lingbot-map" ]; then
    mv ~/clp/lingbot-map "$C/tools/lingbot-map" && echo "lingbot-map → $C/tools/lingbot-map"
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate lingbot-map \
      && cd "$C/tools/lingbot-map" && pip install -e . --no-deps -q \
      && echo "editable 설치 경로 다시 등록 완료" \
      && python demo.py --help 2>&1 | head -5
    rmdir ~/clp 2>/dev/null && echo "빈 ~/clp 폴더 정리"
  else
    echo "~/clp/lingbot-map 없음 또는 이미 이동됨 → 할 일 없음"
  fi
  echo "=== $(date '+%F %T') 끝 ==="
}

if [ "${1:-}" = "--after-setup" ]; then after_setup; exit 0; fi

mkdir -p "$C"/{00_docs,01_raw/femto,01_raw/x3_360,01_raw/x3_flat,02_runs,scripts,logs,tools}

mvv() { [ -e "$1" ] && mv -n "$1" "$2" && echo "  $(basename "$1") → ${2#$D/}"; }

echo "[문서]"
mvv "$D/CLP_서버작업_인계.md"            "$C/00_docs/"
mvv "$D/CLP 구상도 및 진행 계획.docx"      "$C/00_docs/"

echo "[Femto 원본]"
mvv "$D/drive_20261118_104014.mkv"        "$C/01_raw/femto/"
mvv "$D/drive_20261118_104455.mkv"        "$C/01_raw/femto/"
mvv "$D/record_log.txt"                   "$C/01_raw/femto/"

echo "[X3 360 (3840x1920 등장방형)]"
mvv "$D/20261118_105913_140.mp4"          "$C/01_raw/x3_360/"
mvv "$D/20261118_110552_070.mp4"          "$C/01_raw/x3_360/"

echo "[X3 평평한 영상 (세로 1080x1920)]"
mvv "$D/20261118_105420_718.mp4"          "$C/01_raw/x3_flat/"
mvv "$D/20261118_110250_742.mp4"          "$C/01_raw/x3_flat/"

echo "[로그] (설치 중이어도 이동 가능: 같은 파일이 계속 기록됨)"
mvv "$D/clp_probe.txt"                    "$C/logs/"
mvv "$D/clp_setup_log.txt"                "$C/logs/"

echo "[스크립트]"
mvv "$D/clp_probe.sh"                     "$C/scripts/"
mvv "$D/clp_setup.sh"                     "$C/scripts/"

cat > "$C/01_raw/README.txt" <<'EOF'
CLP 원본 영상 (2026-11-18 촬영)

femto/  Femto Bolt, k4arecorder MKV (컬러 1920x1080 MJPG 30fps, 깊이 320x288 NFOV 2x2 binned, IR, calibration.json 첨부)
  drive_20261118_104014.mkv   223.2초  시작 10:40:16
  drive_20261118_104455.mkv   184.0초  시작 10:44:59
  record_log.txt              시작 시각만 있음 (종료 기록 없음)

x3_360/  Insta360 X3, 360 등장방형 3840x1920, 59.94fps
  20261118_105913_140.mp4     147.7초
  20261118_110552_070.mp4     242.8초

x3_flat/  같은 X3 촬영을 세로(1080x1920)로 내보낸 것. 3D 복원에는 안 씀
  20261118_105420_718.mp4     147.7초  (= x3_360/105913 과 같은 촬영)
  20261118_110250_742.mp4     242.8초  (= x3_360/110552 와 같은 촬영)

주의: X3 파일명/creation_time(10:54~11:05)은 내보낸 시각이라 촬영 시각이 아님.
      Femto와 시간 맞추기는 영상 내용(출발 순간 움직임, 손 흔들기)으로 함.
EOF
echo "  01_raw/README.txt 작성"

cp -n "$0" "$C/scripts/clp_organize.sh" 2>/dev/null

if pgrep -f "clp_setup.sh" >/dev/null; then
  echo "[LingBot 코드] 설치가 아직 진행 중 → 끝나면 자동으로 CLP/tools 로 옮김 (기록: CLP/logs/organize_tools.log)"
  nohup bash "$C/scripts/clp_organize.sh" --after-setup >/dev/null 2>&1 &
else
  echo "[LingBot 코드]"
  bash "$C/scripts/clp_organize.sh" --after-setup
  tail -n 6 "$C/logs/organize_tools.log"
fi

rm -f "$D/clp_organize.sh"   # 바탕화면의 실행용 사본만 지움 (CLP/scripts 에 보관됨)
echo
echo "완료. 바탕화면에는 CLP 폴더와 CLP와 상관없는 파일만 남음."
ls "$D"
