"""실내 경로를 OSM 건물 외곽선 안에 맞춰 지도 좌표(ENU: 동·북·위, CLP 공통 원점)로 옮기기

왜: 건물 안은 GPS가 튀어서 못 씀. 대신 걸은 경로(복도)는 반드시 건물 외곽선 안에 있어야 하고,
    2호관은 'ㄷ'자라 회전·위치가 한 가지로 정해짐. 크기는 Femto로 이미 m 단위.
방법: 경로 점(층 상관없이 위에서 본 x·z)을 외곽선 안에 가장 많이 들어가게 회전·이동 훑기 → 다듬기 (크기는 Femto 그대로).
      --entrance 주면 시작 지점이 그 근처(반경 8 m)일 때 점수 가산 (1세트 시작 GPS)
결과: RUN/geo/indoor_enu.npz (s, R(3x3, 카메라 세계→ENU), t, ...), RUN/geo/osm_fit.png, osm_fit.txt
      scale_and_ply 의 --georef 형식이 아니라 별도 형식 (in_merge.py 가 읽음)
"""
import argparse, json, math, os
import numpy as np
from matplotlib.path import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--osm", default=os.path.expanduser("~/Downloads/map.osm"))
ap.add_argument("--building", type=int, default=1161848558, help="OSM way id (2호관)")
ap.add_argument("--entrance", default=None, help="lat,lon (시작 지점 GPS)")
ap.add_argument("--origin", default="36.1675,128.4675")
ap.add_argument("--labels", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "in_labels.json"),
                help="anchors: 시간 구간 프레임이 ENU 지점 근처에 있어야 함 (예: 정문 로비)")
ap.add_argument("--scale_search", action="store_true", help="크기도 ±6%% 훑기 (기본: Femto 크기 그대로 1.0)")
a = ap.parse_args()
lat0, lon0 = map(float, a.origin.split(","))


def enu(lat, lon):
    return np.array([(lon - lon0) * 111320 * math.cos(math.radians(lat0)), (lat - lat0) * 110540])


txt = open(a.osm, encoding="utf-8").read()
if txt.lstrip().startswith("{"):
    els = json.loads(txt)["elements"]
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in els if e["type"] == "node"}
    way = next(e for e in els if e["type"] == "way" and e["id"] == a.building)
    nids = way["nodes"]
else:
    import xml.etree.ElementTree as ET
    r = ET.fromstring(txt)
    nodes = {int(n.get("id")): (float(n.get("lat")), float(n.get("lon"))) for n in r.iter("node")}
    way = next(w for w in r.iter("way") if int(w.get("id")) == a.building)
    nids = [int(nd.get("ref")) for nd in way.iter("nd")]
poly = np.array([enu(*nodes[n]) for n in nids])
path = Path(poly)
pc = poly[:-1].mean(0)

T = np.loadtxt(f"{a.run}/cloud/trajectory.csv", delimiter=",", skiprows=1)
C = T[:, 2:5]
XY = np.stack([C[:, 0], C[:, 2]], 1)            # (동, 북) 후보 = (x, z), 위 = -y  (오른손 좌표 유지)
Q = XY[::5]
qc = Q.mean(0)
ent = enu(*map(float, a.entrance.split(","))) if a.entrance else None
start = XY[:20].mean(0)
name = os.path.basename(os.path.normpath(a.run))
try:
    ANC = json.load(open(a.labels)).get("anchors", {}).get(name, [])
except Exception:
    ANC = []
tt = T[:, 1]
anc = [(XY[(tt >= t0) & (tt < t1)][::3], np.array([x, y]), r) for t0, t1, x, y, r in ANC]
if anc:
    print("기준 지점:", [(t0, t1, x, y, r) for t0, t1, x, y, r in ANC])


def tf(P, th, s, t):
    c, sn = np.cos(th), np.sin(th)
    return s * (P - qc) @ np.array([[c, -sn], [sn, c]]).T + t


def score(th, s, t):
    X = tf(Q, th, s, t)
    sc = path.contains_points(X).mean()
    if ent is not None:
        d = np.linalg.norm(tf(start[None], th, s, t)[0] - ent)
        sc += 0.15 * max(0.0, 1 - d / 8.0)
    for Pa, ctr, r in anc:   # 이 시간대 경로가 지점 반경 안에 든 비율
        sc += 0.8 * float((np.linalg.norm(tf(Pa, th, s, t) - ctr, axis=1) < r).mean())
    return sc


best = (-1, 0, 1, pc)
for s in ((0.94, 0.97, 1.0, 1.03, 1.06) if a.scale_search else (1.0,)):
    for th in np.radians(np.arange(0, 360, 2)):
        for dx in np.arange(-20, 20.1, 2):
            for dy in np.arange(-15, 15.1, 2):
                t = pc + np.array([dx, dy])
                v = score(th, s, t)
                if v > best[0]:
                    best = (v, th, s, t)
v, th, s, t = best
for step_th, step_t, step_s in [(0.5, 0.5, 0.01), (0.2, 0.2, 0.005)]:     # 다듬기
    improved = True
    while improved:
        improved = False
        for d in [(step_th, 0, 0, 0), (-step_th, 0, 0, 0), (0, step_t, 0, 0), (0, -step_t, 0, 0),
                  (0, 0, step_t, 0), (0, 0, -step_t, 0), ] + ([(0, 0, 0, step_s), (0, 0, 0, -step_s)] if a.scale_search else []):
            th2, t2, s2 = th + np.radians(d[0]), t + np.array([d[1], d[2]]), min(1.08, max(0.92, s + d[3]))
            v2 = score(th2, s2, t2)
            if v2 > v + 1e-6:
                v, th, t, s = v2, th2, t2, s2
                improved = True
inside = path.contains_points(tf(XY, th, s, t)).mean()

# 3D: ENU = [E, N, U] ; 카메라 세계 (x, y, z) → (x, z, -y) 후 수평 회전·크기·이동, 높이는 1층 바닥 기준 대략 0
B = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)     # (x,y,z) → (x, z, -y)
c, sn = np.cos(th), np.sin(th)
Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1]])
R = Rz @ B
U = -C[:, 1]
FL = f"{a.run}/check/floor_labels.csv"
if os.path.exists(FL):                                         # 층 표가 있으면 1층 카메라 높이 = 1.5 m
    fl = np.loadtxt(FL, delimiter=",", skiprows=1)[:, 2]
    u0 = float(np.median(U[fl == 1])) if (fl == 1).any() else float(np.percentile(U, 5))
else:
    u0 = np.percentile(U, 5)                                   # 가장 낮은 층 카메라 높이 ≈ 0 + 카메라 높이
tvec = np.array([t[0], t[1], 0.0]) - s * (Rz @ np.array([qc[0], qc[1], 0.0])) - s * np.array([0, 0, u0]) \
    + np.array([0, 0, 1.5])
Cg = s * (C @ R.T) + tvec
os.makedirs(f"{a.run}/geo", exist_ok=True)
np.savez(f"{a.run}/geo/indoor_enu.npz", s=s, R=R, t=tvec, yaw_deg=np.degrees(th), inside=inside,
         origin=np.array([lat0, lon0]), building=a.building)
np.savetxt(f"{a.run}/geo/trajectory_enu.csv", np.column_stack([T[:, :2], Cg]), delimiter=",",
           header="color_idx,time_s,E,N,U", fmt="%.4f")
rep = (f"{a.run}: 회전 {np.degrees(th) % 360:.1f}°, 크기 x{s:.3f}, 이동 ({t[0]:.1f}, {t[1]:.1f}) m, "
       f"경로가 건물 안에 든 비율 {inside*100:.1f}%"
       + (f", 시작 지점-입구 GPS 거리 {np.linalg.norm(Cg[:20, :2].mean(0) - ent):.1f} m" if ent is not None else ""))
print(rep)
open(f"{a.run}/geo/osm_fit.txt", "w").write(rep + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(poly[:, 0], poly[:, 1], "b-", lw=2, label="OSM building")
sc_ = ax.scatter(Cg[::3, 0], Cg[::3, 1], c=Cg[::3, 2], s=1, cmap="viridis")
plt.colorbar(sc_, label="height m")
if ent is not None:
    ax.plot(*ent, "r*", ms=14, label="entrance GPS")
ax.set_aspect("equal"); ax.legend(); ax.grid(alpha=.3); ax.set_title(rep, fontsize=8)
plt.savefig(f"{a.run}/geo/osm_fit.png", dpi=90, bbox_inches="tight")
