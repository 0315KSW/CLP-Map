# results/ — 서버 결과 자료 모음

서버 작업 폴더(`~/Desktop/CLP`)의 결과 중 보고서·표·그림·짧은 영상·문서를 같은 폴더 구조로 모은 것이다.
영상 원본, 추출 프레임, 점구름(.ply), 3DGS 모델(.pt), 중간 결과(.npz)는 용량 때문에 넣지 않았고,
점구름과 3DGS 최종 모델은 Release **data-1208** 에 첨부했다.

| 폴더 | 내용 |
|---|---|
| `00_docs/` | 진행상황 세미나 발표(11/24, 12/1), OSM 도로·건물(지도 좌표), 라벨 이름표, 촬영 짝 확인(check_*), 영상 검수 장면표(review/: 10초마다 Femto·X3 장면) |
| `02_runs/` | 촬영별 처리 결과 보고서: LingBot 경로·크기(check/), 루프 클로저(loop/), OSM·GPS 정렬(geo/, gps/), 두 주행 맞붙이기(pair/), X3 정렬(align/), 실내 2세트(in1_femto, in2_femto) |
| `03_merged*/` | 합친 점구름 보고서와 위에서 본 그림: 1주 Femto(03_merged), 1주 Femto+X3(03_merged_x3, 라벨 통계·벽 확인·객체 1,031개 목록), 2주 GPS 정렬(03_merged_geo, 03_merged_geo_x3), 2호관 실내(03_merged_in) |
| `04_tour/` | 캠퍼스 360 투어 v3 보고서(시점 고르기·방위 정확도·사람 지우기). 바로 보는 투어는 저장소 맨 위 `campus_tour/` |
| `05_views/` | 2호관 1단계 시점 고르기 결과(루프 보정 후): 층별 그림, metrics.txt(우리 방식 vs 일정 간격), 노드·계단·고른 시점 json. `05_views_before_loops/` 는 보정 전 |
| `06_gs/` | 3DGS 실험 전부: 실험마다 report.txt·metrics.json, 시험 사진 비교(dense/test_*.jpg), 오차 지도(err_map.jpg). 최종은 `f2_wing_g_sh3/`(28.9 dB, 복도 가운데 영상·고른 시점 다듬기), 1단계 독립 검증은 `f2_sets_masked/` |
| `07_tour/` | 계단·서쪽 날개 확인 영상 (층별 투어 영상은 `indoor_tour/videos/`) |
| `08_발표/` | 최종 발표 자료 4종 (A 기본형, B 결과 먼저, C 5분, D 문제→원인→해결) |
| `logs/` | 서버 처리 실행 기록 |

## 3DGS 실험 폴더 (06_gs)

| 폴더 | 실험 |
|---|---|
| `f2_in1_femto`, `f2_in1_femto_v2` | 2층 전체, 우리 방식 vs 1 m·2 m 간격 (루프 보정 전) |
| `f2_in1_femto_dense`, `_ba`, `_loop` | 2층 전체, 프레임 전부 / 번들 조정 / 루프 보정 자세 |
| `f2_colmap_colmap`, `f2_colmap_ours`, `colmap_f2` | COLMAP 자세 vs 우리 자세 비교 |
| `f2_wing_loop`, `f2_wing_ba` | 서쪽 날개 구간 (구간 A, B) |
| `f2_wing_c`, `f2_wing_blur`, `f2_wing_rs` | 구간 C (AbsGS·바늘 벌점), 흔들림 모델, 롤링 셔터 모델 |
| `f2_wing_g`, `f2_wing_g_sh3`, `f2_wing_h` | 검은 테두리 제외(G), + SH 3차·사진 2배(최종), 5만 번 학습(H, 안 씀) |
| `f2_sets_loop`, `f2_sets_masked` | 1단계 독립 검증 (고른 시점만으로 학습) — masked 가 최종 |
| `dollhouse` | 층별 3DGS 모델을 천장을 잘라 위에서 비스듬히 본 그림 (지하 1층~5층, 2층 서쪽 날개) |
| `views_pick` | 층마다 정해진 자리와 방향에서 3DGS로 그린 장면 16장과 자리 목록(poses.json). 찍은 사진이 적은 방향은 흐리거나 뭉개짐 |
| `walk` | 층별 복도를 걷는 3DGS 영상 8개와 가운데 장면 (지하 1층~5층, 발표용) |
| `border_cmp` | 같은 자리에서 검은 테두리를 빼기 전(C_*)과 뺀 뒤 최종 모델(G_*) 비교, 2층 서쪽 날개 |

## Release data-1208 (큰 파일)

https://github.com/0315KSW/CLP-Map/releases/tag/data-1208

- 캠퍼스 점구름: 1주 Femto+X3, 2주 GPS 정렬 Femto+X3 (2 GB가 넘어서 조각으로 나눔, 합치는 방법은 Release 설명)
- 2호관 실내 점구름, 캠퍼스 객체 1,031개(zip)
- 2층 서쪽 날개 3DGS 최종 모델 (gaussians.ply, params.pt)

원본 촬영 영상(Femto mkv, X3 mp4·insv, 합계 30 GB 이상)은 용량과 개인정보(지나가는 사람) 때문에 올리지 않았다.

- `06_gs/all/`: 전 층 3DGS 구간별 학습 결과 (summary.txt = 구간별 점수, 구간마다 report·시험 그림 2장: 왼쪽 실제 사진, 오른쪽 3DGS)
