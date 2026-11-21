"""지도 좌표(ENU)로 정렬된 점구름 여러 개를 하나로 합치기

사용: python merge_clouds.py --runs RUN1 RUN2 --out ~/Desktop/CLP/03_merged --roads 00_docs/osm_roads_enu.json
출력: OUT/merged_enu.ply, OUT/merged_topview.png (OSM 도로 + 점구름 + 경로), OUT/README.txt
"""
import argparse
import json
import os

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--out", required=True)
p.add_argument("--roads", required=True)
p.add_argument("--voxel", type=float, default=0.03)
a = p.parse_args()
OUT = os.path.expanduser(a.out)
os.makedirs(OUT, exist_ok=True)
DT = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])


def read_ply(path):
    with open(path, "rb") as f:
        n = 0
        while True:
            line = f.readline().decode().strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            if line == "end_header":
                break
        return np.frombuffer(f.read(n * DT.itemsize), dtype=DT, count=n)


clouds, trajs = [], []
for r in a.runs:
    r = os.path.expanduser(r)
    v = read_ply(os.path.join(r, "cloud", "map_enu.ply"))
    t = read_ply(os.path.join(r, "cloud", "trajectory_enu.ply"))
    print(f"{os.path.basename(r)}: 점 {len(v):,}개")
    clouds.append(v)
    trajs.append(np.stack([t["x"], t["y"], t["z"]], 1))
V = np.concatenate(clouds)
P = np.stack([V["x"], V["y"], V["z"]], 1)
key = np.ascontiguousarray(np.floor(P / a.voxel).astype(np.int32))
_, first = np.unique(key.view([("", np.int32)] * 3).ravel(), return_index=True)
V = V[np.sort(first)]
print(f"합친 뒤 {a.voxel} m 복셀로 겹치는 점 정리: {len(V):,}개")
with open(os.path.join(OUT, "merged_enu.ply"), "wb") as f:
    f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(V)}\n"
             "property float x\nproperty float y\nproperty float z\n"
             "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
    f.write(V.tobytes())

# 위에서 본 그림: OSM 도로 위에 점구름과 경로
P = np.stack([V["x"], V["y"], V["z"]], 1)
C = np.stack([V["b"], V["g"], V["r"]], 1)
lo = np.percentile(P[:, :2], 0.2, axis=0) - 20
hi = np.percentile(P[:, :2], 99.8, axis=0) + 20
k = 2000 / float((hi - lo).max())
Wd, Hd = int((hi[0] - lo[0]) * k) + 1, int((hi[1] - lo[1]) * k) + 1
img = np.full((Hd, Wd, 3), 255, np.uint8)


def px(Q):
    return np.stack([(Q[:, 0] - lo[0]) * k, Hd - 1 - (Q[:, 1] - lo[1]) * k], 1).astype(np.int32)


for g in json.load(open(os.path.expanduser(a.roads))):
    cv2.polylines(img, [px(np.array(g))], False, (215, 215, 215), max(2, int(6 * k)), cv2.LINE_AA)
q = px(P)
ok = (q[:, 0] >= 0) & (q[:, 0] < Wd) & (q[:, 1] >= 0) & (q[:, 1] < Hd)
order = np.argsort(P[ok, 2])
img[q[ok][order, 1], q[ok][order, 0]] = C[ok][order]
for g in json.load(open(os.path.expanduser(a.roads))):          # 도로 중심선을 점 위에 얇게 (정렬 확인용)
    cv2.polylines(img, [px(np.array(g))], False, (60, 60, 60), 1, cv2.LINE_AA)
COLS = [(0, 0, 230), (0, 140, 255), (200, 0, 160), (0, 160, 0), (230, 120, 0), (120, 60, 0), (160, 160, 0), (90, 90, 90)]
for i, T in enumerate(trajs):
    col = COLS[i % len(COLS)]
    cv2.polylines(img, [px(T)], False, col, 3, cv2.LINE_AA)
bar = int(20 * k)
cv2.line(img, (30, Hd - 30), (30 + bar, Hd - 30), (0, 0, 0), 4)
cv2.putText(img, "20 m", (30, Hd - 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
cv2.putText(img, "N", (Wd - 50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
cv2.arrowedLine(img, (Wd - 40, 120), (Wd - 40, 65), (0, 0, 0), 3, tipLength=0.3)
cv2.imwrite(os.path.join(OUT, "merged_topview.png"), img)

open(os.path.join(OUT, "README.txt"), "w").write(
    "merged_enu.ply: 지도 좌표(ENU, 미터). 원점 위도 36.1688, 경도 128.4668. x=동쪽, y=북쪽, z=위\n"
    "위도 ≈ 36.1688 + y/110574, 경도 ≈ 128.4668 + x/(111320·cos(36.1688°))\n"
    f"합친 영상: {', '.join(os.path.basename(os.path.expanduser(r)) for r in a.runs)}\n"
    f"점 {len(V):,}개, 복셀 {a.voxel} m\n")
print("저장:", os.path.join(OUT, "merged_enu.ply"))
