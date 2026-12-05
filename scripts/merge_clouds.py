"""지도 좌표(ENU)로 정렬된 점구름 여러 개를 하나로 합치기 (의미 라벨이 있으면 같이)

사용: python merge_clouds.py --runs RUN1 RUN2 --out ~/Desktop/CLP/03_merged --roads 00_docs/osm_roads_enu.json [--labels 00_docs/seg_labels.json]
출력: OUT/merged_enu.ply, OUT/merged_topview.png (OSM 도로 + 점구름 + 경로), OUT/README.txt
      라벨이 있으면 OUT/merged_labels.png (라벨 색), OUT/label_stats.txt (라벨별 점 수)
"""
import argparse
import json
import os

import cv2
import numpy as np

from ply_io import read_ply, write_ply

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--roads", required=True)
p.add_argument("--labels", default=None, help="seg_label.py가 만든 라벨 이름·색 json")
p.add_argument("--voxel", type=float, default=0.03)
a = p.parse_args()
OUT = os.path.expanduser(a.out)
os.makedirs(OUT, exist_ok=True)

clouds, trajs = [], []
for r in a.runs:
    r = os.path.expanduser(r)
    v = read_ply(os.path.join(r, "cloud", "map_enu.ply"))
    t = read_ply(os.path.join(r, "cloud", "trajectory_enu.ply"))
    print(f"{os.path.basename(r)}: 점 {len(v):,}개" + (" (라벨 있음)" if "label" in v.dtype.names else ""))
    clouds.append(v)
    trajs.append(np.stack([t["x"], t["y"], t["z"]], 1))
has_lab = all("label" in v.dtype.names for v in clouds)
P = np.concatenate([np.stack([v["x"], v["y"], v["z"]], 1) for v in clouds]).astype(np.float32)
C = np.concatenate([np.stack([v["r"], v["g"], v["b"]], 1) for v in clouds])
L = np.concatenate([v["label"] for v in clouds]) if has_lab else None
del clouds
key = np.ascontiguousarray(np.floor(P / a.voxel).astype(np.int32))
_, first = np.unique(key.view([("", np.int32)] * 3).ravel(), return_index=True)
first = np.sort(first)
P, C = P[first], C[first]
L = L[first] if has_lab else None
print(f"합친 뒤 {a.voxel} m 복셀로 겹치는 점 정리: {len(P):,}개")
write_ply(os.path.join(OUT, "merged_enu.ply"), P, C, L)

# 위에서 본 그림: OSM 도로 위에 점구름과 경로
lo = np.percentile(P[:, :2], 0.2, axis=0) - 20
hi = np.percentile(P[:, :2], 99.8, axis=0) + 20
k = 2000 / float((hi - lo).max())
Wd, Hd = int((hi[0] - lo[0]) * k) + 1, int((hi[1] - lo[1]) * k) + 1


def px(Q):
    return np.stack([(Q[:, 0] - lo[0]) * k, Hd - 1 - (Q[:, 1] - lo[1]) * k], 1).astype(np.int32)


roads = json.load(open(os.path.expanduser(a.roads)))
q = px(P)
ok = (q[:, 0] >= 0) & (q[:, 0] < Wd) & (q[:, 1] >= 0) & (q[:, 1] < Hd)
order = np.argsort(P[ok, 2])
COLS = [(0, 0, 230), (0, 140, 255), (200, 0, 160), (0, 160, 0), (230, 120, 0), (120, 60, 0), (160, 160, 0), (90, 90, 90)]


def draw(colors_bgr, name, legend=None):
    img = np.full((Hd, Wd, 3), 255, np.uint8)
    for g in roads:
        cv2.polylines(img, [px(np.array(g))], False, (215, 215, 215), max(2, int(6 * k)), cv2.LINE_AA)
    img[q[ok][order, 1], q[ok][order, 0]] = colors_bgr[ok][order]
    for g in roads:                                          # 도로 중심선을 점 위에 얇게 (정렬 확인용)
        cv2.polylines(img, [px(np.array(g))], False, (60, 60, 60), 1, cv2.LINE_AA)
    if legend is None:
        for i, T in enumerate(trajs):
            cv2.polylines(img, [px(T)], False, COLS[i % len(COLS)], 3, cv2.LINE_AA)
    else:
        for j, (txt, col) in enumerate(legend):
            cv2.rectangle(img, (20, 20 + 26 * j), (40, 40 + 26 * j), col, -1)
            cv2.putText(img, txt, (48, 37 + 26 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    bar = int(20 * k)
    cv2.line(img, (30, Hd - 30), (30 + bar, Hd - 30), (0, 0, 0), 4)
    cv2.putText(img, "20 m", (30, Hd - 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(img, "N", (Wd - 50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    cv2.arrowedLine(img, (Wd - 40, 120), (Wd - 40, 65), (0, 0, 0), 3, tipLength=0.3)
    cv2.imwrite(os.path.join(OUT, name), img)


draw(C[:, ::-1], "merged_topview.png")
if has_lab:
    names, pal = {}, np.full((256, 3), 128, np.uint8)
    if a.labels and os.path.exists(os.path.expanduser(a.labels)):
        for i, d in json.load(open(os.path.expanduser(a.labels))).items():
            names[int(i)] = d["name"]
            pal[int(i)] = d["color"][::-1]
    names.setdefault(255, "(라벨 없음)")
    cnt = np.bincount(L, minlength=256)
    top = [i for i in np.argsort(cnt)[::-1] if cnt[i] > 0]
    lines = [f"{names.get(int(i), str(i))}: {cnt[i]:,}점 ({100 * cnt[i] / len(L):.1f}%)" for i in top]
    legend = [(names.get(int(i), str(i)).encode("ascii", "ignore").decode() or str(i), tuple(int(c) for c in pal[i]))
              for i in top[:18] if int(i) != 255]
    draw(pal[L], "merged_labels.png", legend)
    open(os.path.join(OUT, "label_stats.txt"), "w").write("\n".join(lines) + "\n")
    print("라벨별 점 (많은 순 10개): " + ", ".join(lines[:10]))

open(os.path.join(OUT, "README.txt"), "w").write(
    "merged_enu.ply: 지도 좌표(ENU, 미터). 원점 위도 36.1688, 경도 128.4668. x=동쪽, y=북쪽, z=위\n"
    "위도 ≈ 36.1688 + y/110574, 경도 ≈ 128.4668 + x/(111320·cos(36.1688°))\n"
    f"합친 영상: {', '.join(os.path.basename(os.path.expanduser(r)) for r in a.runs)}\n"
    f"점 {len(P):,}개, 복셀 {a.voxel} m\n"
    + ("점마다 label(의미 라벨 번호) 있음. 이름·색: 00_docs/seg_labels.json, 255 = 라벨 없음\n" if has_lab else ""))
print("저장:", os.path.join(OUT, "merged_enu.ply"))
