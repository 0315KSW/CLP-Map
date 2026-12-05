# CLP-Map

캠퍼스 360 가상 투어 + 3D 지도, 2호관 실내 디지털 트윈 (2026년 2학기 CLP, 경운대학교 소프트웨어학과)

**Orbbec Femto Bolt(RGB-D)** 위에 **Insta360 X3(360°)** 를 달고 캠퍼스를 차(11/18)와 도보(11/25)로 촬영했다.
카메라 경로와 깊이는 [LingBot-Map](https://github.com/robbyant/lingbot-map)으로 추정하고, Femto 깊이로 실제 크기를 맞춘 뒤,
**X3 원본 파일 안에 저장된 폰 GPS**로 촬영마다 따로 지도 좌표(동-북-위, m)에 올린다.
화면에 보여주는 것은 360 사진 투어이고, 3D 지도는 사진마다 위치·방향·시점 간격·객체 위치를 정하는 데 쓴다.

![세 촬영(11/18 차 2바퀴 + 11/25 도보)을 GPS 좌표 하나에 합친 지도](docs/images/merged_geo_topview.jpg)

## 3주차 (12/2~12/8): 2호관 실내, 시점 고르기

캠퍼스 바깥 대신 **2호관 실내(지하 1층~5층)** 를 Femto + X3로 걸으며 촬영했다 (12/2, 2세트: 9분 45초, 15분 44초).
지도교수 면담(12/2)에서 받은 방향 — ① AI 없이 **시점의 중요도**(갈림길·코너·계단 같은 구조 + 문·창문 같은 관심 대상 + 겹침 정리)로 보여줄 시점을 고르고
② 고른 사진으로 **찍지 않은 위치에서 본 장면을 새로 그리기**(가우시안 스플래팅) — 중 ①을 만들었다.

![2호관 2층: 기하 노드(갈림길·막다른 끝·계단 입구)와 고른 시점 — 왼쪽 우리 방식, 오른쪽 2 m 간격](docs/images/views_floor2.jpg)

### 실내 지도
```
Femto MKV ─ LingBot-Map (windowed, 5,851장 / 9,438장 — 5,000장이 넘으면 결과를 CPU에 두어 GPU 48 GB 넘침 방지)  run_lingbot.py --offload
   ├─ 영상 검수: 10초마다 Femto·X3 장면표로 층·계단 구간 직접 확인 (높이로 층을 나누면 한 층 안에서도 1~4 m 흔들려 틀림)  review_sheets.py
   ├─ 층 표(in_labels.json)로 층마다 높이 고정(층 4 m), 기울기 펴기, 층끼리 2D ICP로 수평 맞춤                     in_floors2.py
   ├─ Femto 깊이로 구간별 실제 크기 (LingBot 크기가 2.3~13배까지 흔들려서)                                     scale_and_ply.py --scale_mode femto_local
   ├─ 1세트 → OSM 2호관 외곽선('ㄷ'자) + 정문 쪽 입구 GPS, 2세트 → 1세트 경로에 맞춤                           in_osm.py, in_merge.py
   └─ 문·창문 등 라벨: Femto 사진마다 Mask2Former(ADE20K) → 점구름 라벨                                       seg_label.py, clp_interest.sh
```

| 항목 | 값 |
|---|---|
| 1세트 → OSM 외곽선 | 경로 98.4%가 건물 안, 시작점이 입구 GPS에서 3.6 m |
| 2세트 → 1세트 | 회전 +3.3°, 경로가 1세트 0.8 m 안에 든 비율 71%, 거리 중앙값 0.32 m |
| 합친 점구름 | 4,339만 점 (3 cm), 지하 1층~5층 |
| 라벨 (많은 순) | 벽 55%, 천장 13%, 바닥 10%, 문 8%, 창문 5~7%, 게시판·표지판 각 2% |

![2호관 실내 합친 지도 (위에서, 빨강 = 1세트, 초록 = 2세트)](docs/images/in_topview.jpg)

### 시점 고르기 (`in_views.py`, `skel_nodes.py`)
1. 후보: 층 경로에서 1초마다, 계단에서 0.5초마다
2. 가시성: 후보 위치에서 전 방향 4,000개 광선 → 처음 맞는 0.1 m 칸 (10 m 안), 0.5 m 단위로 묶어 셈 (GPU)
3. 기하 노드: 층 평면(바닥 +0.3~1.8 m 점 = 벽) → 경로 주변 빈 공간 → 뼈대 그래프 → 잔가지(3 m 미만) 정리 →
   갈림길(둘레 교차 수 3 이상)·코너(앞뒤 1.5 m 방향 45° 이상)·막다른 끝, 계단 입구·층참(방향 100° 이상 꺾임)
4. 관심 대상: 문·창문·게시판·표지판·포스터·그림·스크린 라벨 점이 80개 이상인 0.5 m 단위 (계단은 노드로 이미 들어가서 뺌)
5. 고르기: 노드마다 가장 가까운 시점 반드시 → 새로 보이는 곳이 많은 시점 추가(관심 대상 가중치 5, 95%까지) →
   관심 대상은 1.5 m 이상 떨어진 곳에서 한 번 더 → 겹침 정리(ORB-SLAM 키프레임 규칙: 90%를 다른 시점 3개 이상이 보면 지움) →
   계단은 고른 시점 사이가 3 m를 넘지 않게
6. 비교: 경로를 따라 1·2·3·5 m 간격으로 고른 시점

| 층 (지하 1층~5층 합계) | 우리 방식 | 2 m 간격 | 1 m 간격 |
|---|---|---|---|
| 시점 수 | **388** | 430 | 783 |
| 덮는 비율 | 96~98% | 87~94% | 92~100% |
| 노드(갈림길·코너·끝·계단 입구) 덮음 | **모든 층 100%** | 85~100% | 96~100% |
| 관심 대상을 2번 이상 봄 | 83~91% | 73~89% | 80~94% |

- 같은 덮는 비율·노드 덮음·관심 대상 2번 이상을 내려면 일정 간격은 647개 필요 → **40% 줄임** (1층은 0.25 m 간격으로도 못 따라옴)

계단 7구간 (1층→2층, 3층→4층, 4층→5층, 5층→1층, 1층→5층, 5층→지하 1층, 지하 1층→1층)

| 계단 합계 | 우리 방식 | 2 m 간격 | 1 m 간격 |
|---|---|---|---|
| 시점 수 | 284 | 111 | 199 |
| 덮는 비율 | 95~96% | 75~82% | 83~89% |
| 관심 대상을 2번 이상 봄 | 68~84% | 28~67% | 45~76% |
| 고른 시점 사이 가장 긴 빈 구간 | 3.0 m 이하 | 2.4~2.6 m | 1.4~1.8 m |

- 계단은 몇 걸음마다 보이는 것이 크게 바뀌어서 복도보다 시점이 촘촘히 필요함 — 일정 간격으로 같은 품질을 내려면 0.25 m 간격으로 551개 (우리 방식 284개, 48% 줄임)
- 층과 계단 합계: 우리 방식 672개 vs 같은 품질의 일정 간격 1,198개 → **44% 줄임**
- 덮는 비율은 고를 때 쓴 기준으로 다시 잰 값이라, 가우시안 스플래팅으로 빼 둔 사진을 다시 그려 화질(PSNR)로 따로 검증할 예정

![계단 7구간: 회색 = 걸은 경로, 빨강 = 고른 시점, 초록 = 계단 입구, 주황 = 층참](docs/images/views_stairs.jpg)

### 실행 (서버, conda 환경 lingbot-map)
```
bash scripts/clp_check1202.sh   # 12/2 촬영 짝 확인 + GPS
bash scripts/clp_in1.sh         # Femto 추출 + LingBot + 점구름 (2세트)
bash scripts/clp_review.sh      # 영상 검수용 장면표
bash scripts/clp_in4.sh         # 층 표로 바로잡기 + OSM + 합치기
bash scripts/clp_interest.sh    # 문·창문 라벨 + 시점 고르기
bash scripts/clp_views.sh       # 시점 고르기만 다시 (약 20초)
```

## 2주차 (11/25~12/1): GPS 정렬, 360 투어

### 바뀐 점
- OSM 도로에 맞추던 정렬을 **폰 GPS 정렬**로 바꿈 (OSM에 맞추면 실제 경로가 펴지는 문제). OSM은 확인용으로만 겹쳐 봄
- 두 주행 끝을 PnP로 붙이던 방식 대신 **촬영마다 같은 GPS 좌표에 따로 올려서 겹쳐 놓기**
- Femto가 못 보는 옆·뒤는 **X3 360 깊이로 채움**
- 결과물은 **웹 360 투어 + 3D 미리보기**

### 처리 흐름
```
X3 원본 insv ─ 끝부분에서 폰 GPS 꺼내기 (Insta360 앱 연결 촬영 시 1초마다 저장)      gps_extract.py
Femto 경로(LingBot) ─ 5초마다 앞뒤 30초 구간을 GPS에 Umeyama(크기·회전·이동)로 맞춤      walk_geo.py
   │                 → 모양은 LingBot, 큰 위치·크기·방향은 GPS
   ├─ 컬러 점구름 (동-북-위, 3 cm)                                                       walk_cloud.py
X3 잘라낸 사진(LingBot) ─ 128장 구간마다 GPS 보정 경로에 맞춤 (수평 360 → 위아래 고정)      x3_fill.py
   └─ 옆·뒤 점구름 + 사진마다 자세·주변 거리
합치기 ─ 같은 좌표라 겹쳐 놓고 3 cm 중복 제거                                             merge_geo.py
360 투어 ─ 시점 고르기(주변 물체까지 거리 = 간격), 방위 보정, 지도, 3D 미리보기             tour_v2.py
   ├─ 사람 지우기 (Mask2Former + 앞뒤 1초 중 사람 적은 순간 + LaMa)                        pano_clean.py
   └─ 객체 라벨 (사진에서 찾아 3D 지도로 광선 → 위치·높이)                                tour_objects.py
```

### 결과
| 항목 | 값 |
|---|---|
| GPS와 카메라 위치 차이 (보정 전 → 후, 중앙값) | 도보 12.1 → 1.1 m, 차 주행1 3.4 → 1.0 m, 주행2 3.3 → 2.1 m |
| LingBot 구간별 크기 흔들림 | 0.70~1.38배 (도보), 0.87~0.97배 (차) |
| 두 주행 겹침 (벽 점이 40 cm 안) | 90% |
| X3 구간 맞춤 위치 차이 | 0.15~0.45 m, Femto 점과 겹침 80~87% |
| 합친 점구름 (Femto 3 + X3 6) | 1억 6,974만 점, 3 cm |
| 360 사진 방위 정확도 (두 방향에서 따로 구해 비교) | 1.5~2.8° ('방향 고정' 영상도 8분간 최대 138° 돌아감) |
| Femto ↔ X3 시간 차이 (도보) | +8.58초 (짝 140장) |

![GPS 보정 전후 (빨강 = 카메라, 파랑 = GPS, 주황 = OSM 건물)](docs/images/geo_compare.jpg)

![360 사진 사람 지우기 전후 (위: 원본, 아래: 지운 사진)](docs/images/pano_clean_compare.jpg)

![360 투어 시점 (파랑 = 차, 초록 = 도보, 주황 = OSM 건물)](docs/images/tour_map.jpg)

### 실행 (서버, conda 환경 lingbot-map)
```
bash scripts/clp_walk1.sh      # 도보: Femto 꺼내기 + X3 시간 맞추기
bash scripts/clp_walk2.sh      # LingBot (X3 2방향 + Femto)
bash scripts/clp_walk3.sh      # Femto 크기 맞추기
bash scripts/clp_gps.sh        # X3 원본에서 GPS 꺼내기
bash scripts/clp_walk_geo.sh   # 도보 경로 GPS 보정
bash scripts/clp_walk_cloud.sh # 도보 컬러 점구름
bash scripts/clp_merge_geo.sh  # 11/18 두 주행도 GPS 보정 + 합치기
bash scripts/clp_x3_fill.sh    # X3로 옆·뒤 채우기 + 합치기
bash scripts/clp_tour3.sh      # 360 투어 (시점·방위·사람 지우기·객체 라벨) → http://localhost:8082
bash scripts/clp_gs_check.sh   # 가우시안 스플래팅(gsplat) 설치·GPU 시험
```

## 1주차 (11/18~11/23): 차량 촬영, 첫 3D 지도

### 처리 흐름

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

### 결과 (2026-11-18 촬영, 주행 2회)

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
03_merged_in/ indoor_enu.ply (2호관 실내, 라벨 포함)
05_views/  시점 고르기 결과 (metrics.txt, floor_*.png, stairs.png, views_ours.json)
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
| `obj_split.py`, `view_objects.py`, `clp_objects.sh` | 점구름 객체 분리, 객체를 켜고 끄는 3D 뷰어 |
| `seg_label.py`, `clp_seg.sh`, `clp_x3_ego.sh` | Mask2Former 종류 라벨, 우리 차 영역 제거 |
| `wall_check.py`, `clp_wall_check.sh` | 벽 채움 정도 확인 |
| **2주차** | |
| `check_pairs.py`, `check_pairs.sh` | Femto·X3 짝마다 같은 시각 장면을 한 장으로 비교 |
| `clp_walk1~4.sh`, `walk_path.py`, `walk_tour.py` | 도보 촬영: 동기화, LingBot, 크기, 투어 시연본 |
| `gps_extract.py`, `clp_gps.sh` | X3 원본 insv에서 폰 GPS 꺼내기 |
| `walk_geo.py`, `clp_walk_geo.sh` | Femto 경로를 30초 구간마다 GPS에 맞춤 (동-북-위 m) |
| `walk_cloud.py`, `clp_walk_cloud.sh` | GPS 보정 자세로 컬러 점구름 |
| `merge_geo.py`, `clp_merge_geo.sh` | 촬영들을 같은 GPS 좌표에 겹쳐 합치기, 겹침 검사 |
| `x3_fill.py`, `clp_x3_fill.sh` | X3 옆·뒤 깊이로 빈 곳 채우기, 사진마다 자세·주변 거리 |
| `tour_v2.py`, `tour_v2_viewer.html`, `clp_tour3.sh` | 360 투어 (시점 고르기, 방위 보정, 지도, 3D 미리보기) |
| `pano_clean.py` | 360 사진 사람 지우기 (Mask2Former + LaMa) |
| `tour_objects.py` | 360 사진 객체를 3D 지도로 옮겨 위치·높이 붙이기 |
| `walk_fix.py`, `clp_walk_fix.sh` | 360 방향을 나침반으로 쓰는 보정 (시험 후 폐기: X3 '방향 고정'도 돌아감) |
| `clp_gs_check.sh` | 가우시안 스플래팅(gsplat) 설치·GPU 시험 |
| **3주차** | |
| `clp_check1202.sh`, `clp_in1.sh` | 2호관 실내: 짝 확인, Femto 추출·LingBot(`--offload`)·점구름 |
| `review_sheets.py`, `clp_review.sh` | 영상 검수용 장면표 (10초마다 Femto·X3) |
| `in_labels.json`, `in_floors2.py` | 영상으로 확인한 층·계단 구간, 층 높이 고정·수평 맞춤 |
| `in_osm.py`, `in_merge.py`, `clp_in4.sh` | OSM 2호관 외곽선에 맞추기, 두 세트 합치기 (라벨 포함) |
| `in_views.py`, `skel_nodes.py`, `clp_views.sh` | 시점 고르기 (기하 노드·관심 대상·겹침 정리) + 일정 간격 비교 |
| `clp_interest.sh` | 실내 라벨(ADE20K) → 점구름 라벨 → 시점 고르기 |
| `transcribe.py`, `clp_transcribe.sh` | 면담 녹음 받아쓰기 (faster-whisper) |
| `in_floors.py`, `clp_in2.sh`, `clp_in3.sh` | 높이로 층 나누기 (영상 검수 후 폐기) |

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

2주차부터(`*_geo.ply`, 투어)는 GPS 기준 동-북-위 미터, 원점 위도 36.1675, 경도 128.4675 (모든 촬영 공통).
아래는 1주차(OSM 정렬) 좌표다.

`merged_enu.ply`, `map_enu.ply`는 ENU(동, 북, 위) 미터 좌표이고 원점은 위도 36.1688, 경도 128.4668이다.

```
위도 ≈ 36.1688 + y / 110574
경도 ≈ 128.4668 + x / (111320 · cos(36.1688°))
```

## 앞으로 할 일

- 고른 시점으로 가우시안 스플래팅 학습 (2호관 복도 한 구간 + 계단 하나) → 복도 중앙 축 등 찍지 않은 위치에서 보기, 방향키로 자유 이동
- 우리 방식 vs 2 m 간격 학습 결과를 빼 둔 사진으로 화질(PSNR) 비교
- 2호관 층별 실내 투어 (층 선택, 계단으로 층 이동), X3 360 영상 연결
- 층 안 휨(서쪽 날개·4층 두 줄, 약 2 m) 보정, 실내 정문 로비 ↔ 바깥 도보 경로 연결
- 360 사진 사람 지우기 마무리 (그림자·발밑)
