"""카메라 경로를 OSM 도로 중심선에 맞춰 실제 지도 좌표(ENU, 미터)로 정렬

GPS 로그 대신 지도 정렬로 전역 위치·방향·이동 거리 크기를 구한다.
 - 입력: RUN/cloud/trajectory.csv (내부 좌표, scale_and_ply.py 결과), OSM 도로 (ENU 미터 폴리라인 JSON)
 - 방법: 경로를 지면 평면에 투영 → 회전·위치 전역 탐색 → 닮음변환(크기 포함) ICP
 - 출력: RUN/geo/georef.npz (s, R2, t2, c, e1, e2, n), RUN/geo/osm_fit.txt, RUN/geo/osm_overlay.png
ENU 원점: 위도 36.1688, 경도 128.4668 (E=동, N=북, U=위)

사용: python osm_fit.py --run RUN --roads ~/Desktop/CLP/00_docs/osm_roads_enu.json
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy.spatial import cKDTree

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--roads", required=True)
a = p.parse_args()
RUN = os.path.expanduser(a.run)
GEO = os.path.join(RUN, "geo")
os.makedirs(GEO, exist_ok=True)

roads = json.load(open(os.path.expanduser(a.roads)))
pts = []
for g in roads:
    g = np.array(g, float)
    for u, v in zip(g[:-1], g[1:]):
        n = max(2, int(np.linalg.norm(v - u) / 1.0) + 1)
        pts.append(u + (v - u) * np.linspace(0, 1, n)[:, None])
Rd = np.unique(np.round(np.concatenate(pts), 1), axis=0)
tree = cKDTree(Rd)

T = np.loadtxt(os.path.join(RUN, "cloud", "trajectory.csv"), delimiter=",", skiprows=1)
P = T[:, 2:5]
c = P.mean(0)
w, V = np.linalg.eigh(np.cov((P - c).T))
nrm = V[:, 0]
if nrm @ np.array([0, -1, 0]) < 0:  # 지면 법선을 위쪽(카메라 -y)으로
    nrm = -nrm
e1 = np.array([1.0, 0, 0]) - nrm[0] * nrm
e1 /= np.linalg.norm(e1)
e2 = np.cross(nrm, e1)              # (e1, e2, 위)가 오른손 좌표 → 지도와 좌우가 같음
Q = np.stack([(P - c) @ e1, (P - c) @ e2], 1)
Qs = Q[::10]


def score(X):
    d, _ = tree.query(X)
    return float(np.mean(np.minimum(d, 15.0)))


def rot(th):
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def umeyama2(A, B):
    ma, mb = A.mean(0), B.mean(0)
    A0, B0 = A - ma, B - mb
    U, S, Vt = np.linalg.svd(B0.T @ A0 / len(A))
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    Rm = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (A0 ** 2).sum(1).mean()
    return s, Rm, mb - s * Rm @ ma


def icp(Qx, s, Rm, t, iters=40):
    for _ in range(iters):
        d, j = tree.query(s * Qx @ Rm.T + t)
        keep = d < max(3 * np.median(d), 2.0)
        s, Rm, t = umeyama2(Qx[keep], Rd[j[keep]])
    return s, Rm, t


# 전역 탐색: 도로 거리 지도(1 m 격자)를 만들어 회전 6° × 위치 4 m 간격으로 빠르게 점수 계산 (크기 1 가정)
org = Rd.min(0) - 60
size = (Rd.max(0) - org + 60).astype(int) + 1
canvas = np.full((size[1], size[0]), 255, np.uint8)
for g in roads:
    gg = ((np.array(g) - org)).astype(np.int32)
    cv2.polylines(canvas, [gg], False, 0, 1)
dmap = np.minimum(cv2.distanceTransform(canvas, cv2.DIST_L2, 5), 15.0)
cands = []
xs = np.arange(Rd.min(0)[0], Rd.max(0)[0], 4.0)
ys = np.arange(Rd.min(0)[1], Rd.max(0)[1], 4.0)
GX, GY = np.meshgrid(xs, ys)
off = np.stack([GX.ravel(), GY.ravel()], 1)
for th in np.radians(np.arange(0, 360, 6)):
    base = Qs @ rot(th).T
    ix = np.clip((base[None, :, 0] + off[:, None, 0] - org[0]).astype(int), 0, size[0] - 1)
    iy = np.clip((base[None, :, 1] + off[:, None, 1] - org[1]).astype(int), 0, size[1] - 1)
    sc = dmap[iy, ix].mean(1)
    for k_ in np.argsort(sc)[:10]:
        cands.append((float(sc[k_]), th, off[k_, 0], off[k_, 1]))
cands.sort(key=lambda r: r[0])
best = None
for sc, th, x, y in cands[:40]:
    s, Rm, t = icp(Qs, 1.0, rot(th), np.array([x, y]))
    r = (score(s * Qs @ Rm.T + t), s, Rm, t)
    if best is None or r[0] < best[0]:
        best = r
_, s, R2, t2 = best
X = s * Q @ R2.T + t2
d, _ = tree.query(X)
np.savez(os.path.join(GEO, "georef.npz"), s=s, R2=R2, t2=t2, c=c, e1=e1, e2=e2, n=nrm)
rep = [f"OSM 정렬: 이동 거리 배율 {s:.3f} (보정 전 경로가 {(1 / s - 1) * 100:+.1f}% 큼), "
       f"방위 {np.degrees(np.arctan2(R2[1, 0], R2[0, 0])):.1f}°",
       f"도로 중심선까지 거리: 중앙값 {np.median(d):.2f} m, 90% {np.percentile(d, 90):.2f} m, 최대 {d.max():.1f} m",
       "ENU 원점 위도 36.1688, 경도 128.4668"]
open(os.path.join(GEO, "osm_fit.txt"), "w").write("\n".join(rep) + "\n")
print("\n".join(rep))

lo = X.min(0) - 60
hi = X.max(0) + 60
k = 4.0
W, H = int((hi[0] - lo[0]) * k), int((hi[1] - lo[1]) * k)
img = np.full((H, W, 3), 255, np.uint8)


def px(Pp):
    return np.stack([(Pp[:, 0] - lo[0]) * k, H - 1 - (Pp[:, 1] - lo[1]) * k], 1).astype(np.int32)


for g in roads:
    cv2.polylines(img, [px(np.array(g))], False, (170, 170, 170), 18, cv2.LINE_AA)
for g in roads:
    cv2.polylines(img, [px(np.array(g))], False, (90, 90, 90), 2, cv2.LINE_AA)
cv2.polylines(img, [px(X)], False, (0, 0, 230), 4, cv2.LINE_AA)
cv2.circle(img, tuple(int(v) for v in px(X[:1])[0]), 10, (0, 160, 0), -1)
cv2.line(img, (30, H - 30), (30 + int(50 * k), H - 30), (0, 0, 0), 4)
cv2.putText(img, "50 m", (30, H - 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
cv2.imwrite(os.path.join(GEO, "osm_overlay.png"), img)
