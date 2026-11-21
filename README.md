# CLP-Map

캠퍼스 3D 지도 / 객체 편집형 디지털 트윈 (2026년 2학기 CLP, 경운대학교 소프트웨어학과)

차량(QM6) 보닛에 **Orbbec Femto Bolt(RGB-D)** 와 그 위에 **Insta360 X3(360°)** 를 달고 캠퍼스를 주행하며 촬영한 영상으로 3D 점구름 지도를 만든다.
카메라 경로와 3D 구조는 [LingBot-Map](https://github.com/robbyant/lingbot-map)으로 추정하고, Femto 깊이로 실제 크기를 맞춘 뒤 OpenStreetMap 도로에 정렬해 지도 좌표(위경도)에 올린다.

![Femto 2회 주행 + X3 6방향을 합친 지도](docs/images/merged_x3_topview.png)

## 처리 흐름

```
Femto MKV ─ ffmpeg 추출 (컬러 1080p, 깊이 320x288, 캘리브레이션)
   │
   ├─ LingBot-Map (windowed, 10fps, 518x294) → 프레임별 카메라 자세 + 깊이
   │
   ├─ 실제 크기: Femto로 잰 카메라 높이(1.44 m) ÷ LingBot 도로면 거리 → 프레임별 스케일
   │
   ├─ 루프 클로저: 출발점으로 돌아온 지점의 어긋남(21 m, 14°)을 경로 전체에 나눠 보정
   │
   ├─ OSM 정렬: 경로를 학교 도로 중심선에 맞춰 지도 좌표(ENU)로 변환 (GPS 대신)
   │
   ├─ 두 주행 맞붙이기: 같은 장소 사진 짝(ORB) + 기준 영상 깊이로 PnP → 두 번째 주행 경로 보정
   │
   └─ 합치기: 3 cm 복셀로 중복 제거 → merged_enu.ply

X3 360 MP4 ─ 시간·방향 맞추기 (Femto 사진과 ORB 짝, 시간 차이가 일정한 방향 선택)
   │
   ├─ 앞/왼쪽/오른쪽으로 잘라내기 (가로 90°, 10fps) → LingBot-Map (windowed)
   │
   ├─ 방향마다 Femto 사진과 짝 → Femto 깊이로 PnP → X3 카메라 지도 자세 + 깊이 크기
   │
   └─ X3 위치 = Femto 경로 + 장착 위치, 방향 = 360 사진 방향 → 방향별 점구름 → merged_x3
```

## 결과 (2026-11-18 촬영, 주행 2회)

| 항목 | 값 |
|---|---|
| 주행 1 / 주행 2 | 223초, 631 m / 184초, 550 m (약 10~11 km/h) |
| 카메라 높이 (Femto 깊이만으로 측정) | 1.44 m / 1.45 m |
| 경로 떨림 (streaming → windowed) | 1.18 m → 0.11~0.15 m |
| OSM 도로 중심선까지 거리 (중앙값) | 1.25 m / 0.82 m |
| 두 주행 경로 차이 (맞붙이기 전 → 후, 중앙값) | 6.5 m → 0.69 m |
| 합친 점구름 | 8,790만 점, 복셀 3 cm |

두 번째 주행은 초반에 경로가 10~19 m 밀려 있었다. 같은 시점 사진을 비교해 같은 길을 달린 것을 확인했고(`docs/images/same_place_check.jpg`), 사진 짝 맞추기로 바로잡았다.

![두 번째 주행 보정 전후](docs/images/pair_overlay.png)

### X3 360 영상

| 항목 | 값 |
|---|---|
| 영상 ↔ 주행 | `110552_070`(243초) ↔ 주행 1 (Femto − X3 = −20.7초), `105913_140`(148초) ↔ 주행 2 (+35.4초) |
| 앵커 (X3 사진 ↔ Femto PnP) | 주행 1: 120개, 주행 2: 90개 |
| 앵커와 위치 차이 (중앙값) | 0.08 m / 0.22 m |
| X3 장착 위치 (Femto 카메라 기준) | 5~9 cm 위 |
| Femto + X3 합친 점구름 | 1억 6,240만 점, 복셀 3 cm |

X3 영상은 방향 고정(세상 기준)으로 내보내져 있어서, 잘라낸 각 방향이 차 진행 방향과 관계없이 늘 같은 방위를 본다.
그래서 방향마다 그 방향이 차 앞쪽을 볼 때만 Femto와 짝이 맞고, 세 방향의 앵커를 모아 360 사진의 방향과 장착 위치를 구한다.

![X3 경로와 방향별 앵커 (주행 1)](docs/images/x3_d1_overlay.png)

주행 경로는 운동장과 그 남쪽 건물을 한 바퀴 도는 길이다 (`docs/images/osm_buildings.png`, OSM 건물 윤곽).
땅에서 찍은 영상이라 도로 쪽 벽만 보이고 지붕과 운동장 안쪽은 비어 있다.

## 폴더

```
scripts/   처리 스크립트 (아래 표)
data/      osm_roads_enu.json      학교 주변 OSM 도로 중심선 (ENU 미터, 원점 36.1688N 128.4668E)
           osm_buildings_enu.json  같은 좌표의 OSM 건물 윤곽
docs/      결과 그림
```

서버의 작업 폴더(`~/Desktop/CLP`)는 다음 구조를 쓴다. 영상과 점구름은 용량 때문에 저장소에 넣지 않는다.

```
00_docs/   문서, osm_roads_enu.json
01_raw/    femto/*.mkv, x3_360/*.mp4
02_runs/   영상별 추출 결과와 LingBot 결과, 점구름 (femto_104014_win, femto_104455_win …)
03_merged/ merged_enu.ply (Femto 두 주행 합친 지도)
03_merged_x3/ merged_enu.ply (Femto 두 주행 + X3 6방향)
scripts/   이 저장소의 scripts/
logs/
tools/lingbot-map/  LingBot-Map 코드와 체크포인트
```

## 스크립트

| 파일 | 하는 일 |
|---|---|
| `clp_setup.sh` | conda 환경 `lingbot-map`(Python 3.10, torch 2.8.0+cu128)과 LingBot-Map 설치 |
| `clp_organize.sh` | 바탕화면 자료를 `~/Desktop/CLP` 구조로 정리 |
| `extract_femto.sh` | MKV → 컬러 jpg, 깊이 png(mm), calibration.json, 타임스탬프 |
| `run_lingbot.py` | LingBot-Map 실행 (`--mode windowed --use_sdpa`), 자세·깊이를 npz로 저장 |
| `femto_check.py` | Femto 깊이만으로 도로면을 맞춰 카메라 높이 측정 |
| `scale_and_ply.py` | 프레임별 스케일 계산, 카메라 경로와 점구름 PLY 생성 (`--loop --georef --pair`) |
| `loop_close.py` | 끝 구간 + 시작 구간을 이어 붙여 루프 클로저 보정값 계산 |
| `osm_fit.py` | 경로를 OSM 도로에 맞춤 (거리 지도 탐색 + 닮음 변환 ICP) |
| `pair_align.py` | 두 주행의 같은 장소 사진 짝을 찾아 두 번째 주행 경로를 첫 번째에 맞춤 |
| `merge_clouds.py` | 지도 좌표 점구름 여러 개를 합치고 위에서 본 그림 생성 |
| `view_ply.py` | 웹 3D 뷰어 (viser, `localhost:8081`) |
| `x3_sync.py` | X3 360 영상과 Femto 주행의 시간 차이, 앞 방향 찾기 |
| `x3_extract.py` | 360 영상 → 방향별 일반 사진 (가로 90°, 10fps), 안 변하는 영역 마스크 |
| `x3_align.py` | X3 방향별 LingBot 결과를 Femto 지도 좌표에 붙이고 점구름 생성 |
| `diag_scale.py`, `traj_metrics.py` | 스케일 진단, 경로 떨림·길이 측정 |
| `clp_final.sh` | windowed LingBot + 3 cm 점구름 (두 영상) |
| `clp_loop.sh` | 루프 클로저 |
| `clp_georef.sh` | OSM 정렬 + 지도 좌표 점구름 + 합치기 |
| `clp_pair.sh` | 두 번째 주행을 첫 번째에 맞붙이고 다시 합치기 |
| `clp_x3_probe.sh` | X3 영상 정보 확인 |
| `clp_x3_sync.sh` | X3 시간·방향 맞추기 |
| `clp_x3_lingbot.sh` | X3 방향별 사진 추출 + LingBot |
| `clp_x3_align.sh` | X3를 지도에 붙이고 Femto와 전부 합치기 |
| `clp_view.sh` | 3D 뷰어 실행 (`clp_view.sh merged`, `clp_view.sh merged_x3`) |

나머지 `clp_*.sh`(`probe`, `step1`, `step2`, `drives`, `speed`, `compare`)는 초기 확인과 비교 실험용이다.

## 실행 순서

```bash
bash scripts/clp_setup.sh          # 설치 (한 번)
bash scripts/clp_final.sh          # 추출 + LingBot + 점구름
bash scripts/clp_loop.sh           # 루프 클로저 (주행 1)
bash scripts/clp_georef.sh         # OSM 정렬 + 합치기
bash scripts/clp_pair.sh           # 주행 2를 주행 1에 맞붙이기
bash scripts/clp_x3_sync.sh        # X3 시간·방향 맞추기
bash scripts/clp_x3_lingbot.sh     # X3 방향별 사진 + LingBot
bash scripts/clp_x3_align.sh       # X3를 지도에 붙이고 전부 합치기
bash scripts/clp_view.sh merged_x3 # 3D로 보기
```

## 환경

- Ubuntu 24.04, RTX 6000 Ada 48GB, NVIDIA 드라이버 570 / CUDA 12.8
- conda 환경 `lingbot-map`: Python 3.10, PyTorch 2.8.0+cu128, OpenCV, NumPy, SciPy, viser, imageio-ffmpeg (X3 H.264 읽기)
- flashinfer 대신 PyTorch SDPA 사용 (`--use_sdpa`)

## 좌표

`merged_enu.ply`, `map_enu.ply`는 ENU(동, 북, 위) 미터 좌표이고 원점은 위도 36.1688, 경도 128.4668이다.

```
위도 ≈ 36.1688 + y / 110574
경도 ≈ 128.4668 + x / (111320 · cos(36.1688°))
```

## 앞으로 할 일

- 운동장 남쪽 건물 주변을 걸어서 X3로 촬영해 벽과 안쪽 채우기
- YOLO Segmentation으로 사람·차량 제거
- 객체 분리와 메시 생성 → Omniverse
