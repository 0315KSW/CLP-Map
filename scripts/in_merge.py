"""실내 1·2세트를 한 지도(ENU)로 합치기: 기준 세트(입구 GPS로 맞춘 in1)에 다른 세트 경로를 2D ICP로 맞춘 뒤 점구름 합치기

입력: RUN/geo/indoor_enu.npz (in_osm.py), RUN/cloud/map_scaled.ply, RUN/cloud/trajectory.csv
결과: RUN/geo/indoor_final.npz (R, t: 카메라 세계 → ENU, 크기 1), RUN/geo/trajectory_final.csv
      OUT/indoor_enu.ply (3 cm 중복 정리), OUT/topview.png, OUT/report.txt
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_io import read_ply, write_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="첫 번째가 기준")
ap.add_argument("--out", required=True)
ap.add_argument("--voxel", type=float, default=0.03)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def load(run):
    G = np.load(f"{run}/geo/indoor_enu.npz")
    T = np.loadtxt(f"{run}/cloud/trajectory.csv", delimiter=",", skiprows=1)
    E = float(G["s"]) * T[:, 2:5] @ G["R"].T + G["t"]
    return G, T, E


def dens(Q, step=0.3):
    out = [Q[0]]
    for p in Q[1:]:
        if np.linalg.norm(p - out[-1]) >= step:
            out.append(p)
    return np.array(out)


try:
    from scipy.spatial import cKDTree as KD
except Exception:
    KD = None


class NN:
    def __init__(self, ref):
        self.ref = ref
        self.kd = KD(ref) if KD is not None else None

    def q(self, X):
        if self.kd is not None:
            return self.kd.query(X)
        d = np.empty(len(X)); i = np.empty(len(X), int)
        for s in range(0, len(X), 2000):
            D = ((X[s:s + 2000, None] - self.ref[None]) ** 2).sum(-1)
            i[s:s + 2000] = D.argmin(1); d[s:s + 2000] = np.sqrt(D.min(1))
        return d, i


def R2(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def icp(src, nn, th, t):
    for maxd in [5, 4, 3, 2, 1.5, 1.2, 1, 1, 0.8, 0.8]:
        d, i = nn.q(src @ R2(th).T + t)
        m = d < maxd
        if m.sum() < 30:
            break
        S, D = src[m], nn.ref[i[m]]
        ms, md = S.mean(0), D.mean(0)
        U, _, Vt = np.linalg.svd((S - ms).T @ (D - md))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1; R = Vt.T @ U.T
        th = np.arctan2(R[1, 0], R[0, 0]); t = md - R @ ms
    d, _ = nn.q(src @ R2(th).T + t)
    return th, t, float((d < 0.8).mean()), float(np.median(d))


lines = []
ref_runs = []
all_pts, all_col, all_lab = [], [], []
for k, run in enumerate(a.runs):
    G, T, E = load(run)
    R3, t3 = float(G["s"]) * G["R"], G["t"].copy()
    if k == 0:
        lines.append(f"{run}: 기준 (OSM 외곽선 + 입구 GPS)")
    else:
        nn = NN(np.vstack([dens(r) for r in ref_runs]))
        src = dens(E[:, :2]); ctr = src.mean(0)
        best = None
        for th0 in np.radians(np.arange(-12, 13, 2)):
            for dx in range(-12, 13, 2):
                for dy in range(-12, 13, 2):
                    t0 = ctr - R2(th0) @ ctr + np.array([dx, dy])
                    r = icp(src, nn, th0, t0)
                    if best is None or r[2] > best[2] + 1e-9:
                        best = r
        th, t2, f, md = best
        Rz = np.eye(3); Rz[:2, :2] = R2(th)
        R3 = Rz @ R3
        t3 = Rz @ t3 + np.array([t2[0], t2[1], 0.0])
        # 높이: 기준 세트와 가장 낮은 층 카메라 높이 맞춤 (둘 다 5퍼센타일)
        E2 = T[:, 2:5] @ R3.T + t3
        lines.append(f"{run}: 기준에 맞춤 회전 {np.degrees(th):+.1f}°, 이동 ({t2[0]:+.1f}, {t2[1]:+.1f}) m, "
                     f"경로가 기준 경로 0.8 m 안에 든 비율 {f*100:.0f}%, 거리 중앙값 {md:.2f} m")
    Ef = T[:, 2:5] @ R3.T + t3
    ref_runs.append(Ef[:, :2])
    np.savez(f"{run}/geo/indoor_final.npz", R=R3, t=t3)
    np.savetxt(f"{run}/geo/trajectory_final.csv", np.column_stack([T[:, :2], Ef]), delimiter=",",
               header="color_idx,time_s,E,N,U", fmt="%.4f")
    v = read_ply(f"{run}/cloud/map_scaled.ply")
    P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    all_pts.append((P @ R3.T + t3).astype(np.float32))
    all_col.append(np.stack([v["r"], v["g"], v["b"]], 1))
    all_lab.append(np.array(v["label"]) if "label" in v.dtype.names else None)
    print(lines[-1], f"점 {len(P):,}개", flush=True)

P = np.concatenate(all_pts); Cc = np.concatenate(all_col)
Lb = np.concatenate(all_lab) if all(x is not None for x in all_lab) else None   # 의미 라벨 (scale_and_ply --seg)
key = np.floor(P / a.voxel).astype(np.int32)
_, first = np.unique(np.ascontiguousarray(key).view([("", np.int32)] * 3).ravel(), return_index=True)
P, Cc = P[first], Cc[first]
Lb = Lb[first] if Lb is not None else None
write_ply(f"{a.out}/indoor_enu.ply", P, Cc, Lb)
if Lb is not None:
    lines.append(f"의미 라벨: 점 {100 * (Lb != 255).mean():.1f}%에 라벨")
lines.append(f"합친 점구름 {len(P):,}개 ({a.voxel*100:.0f} cm 중복 정리), 범위 동 {P[:,0].min():.0f}~{P[:,0].max():.0f}, "
             f"북 {P[:,1].min():.0f}~{P[:,1].max():.0f}, 높이 {P[:,2].min():.0f}~{P[:,2].max():.0f} m")
rep = "\n".join(lines)
print(rep)
open(f"{a.out}/report.txt", "w").write(rep + "\n")

# 위에서 본 그림 (높은 점이 위에 오게, 천장 근처 1 m는 빼서 복도가 보이게: 층마다 높이 다르므로 단순히 전체 그림)
import cv2
res = 0.05
x0, y0 = P[:, 0].min(), P[:, 1].min()
W = int((P[:, 0].max() - x0) / res) + 1; H = int((P[:, 1].max() - y0) / res) + 1
img = np.full((H, W, 3), 255, np.uint8)
o = np.argsort(P[:, 2])
u = ((P[o, 0] - x0) / res).astype(int); vv = (H - 1 - (P[o, 1] - y0) / res).astype(int)
img[vv, u] = Cc[o][:, ::-1]
for run_xy, col in zip(ref_runs, [(0, 0, 255), (0, 160, 0), (255, 0, 0)]):
    pts = np.stack([((run_xy[:, 0] - x0) / res), (H - 1 - (run_xy[:, 1] - y0) / res)], 1).astype(np.int32)
    cv2.polylines(img, [pts], False, col, 2)
s = 1600 / max(W, H)
cv2.imwrite(f"{a.out}/topview.png", cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA))
print(f"그림: {a.out}/topview.png")
