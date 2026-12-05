"""GPS로 바로잡은 자세로 컬러 점구름 다시 만들기 (동-북-위 미터 좌표)

점 = LingBot 깊이 × (Femto 깊이 크기 × GPS 구간 크기)를 카메라 자세(walk_geo.py의 poses_geo.npz)로 옮긴 것, 색 = Femto 컬러 사진
3 cm 칸마다 점 하나만 남김 (중복 제거 = 실시간으로 볼 수 있는 크기로 줄이기)

출력: OUT/cloud/map_geo.ply, OUT/cloud/trajectory.ply, OUT/topview_color.png, OUT/cloud_report.txt
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_io import write_ply  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--femto", required=True)
    p.add_argument("--poses", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frame_step", type=int, default=2)
    p.add_argument("--pix_step", type=int, default=2)
    p.add_argument("--max_depth", type=float, default=12.0)
    p.add_argument("--conf_pct", type=float, default=30.0, help="프레임마다 확신도 하위 몇 %를 버릴지")
    p.add_argument("--voxel", type=float, default=0.03)
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, "cloud"), exist_ok=True)

    z = np.load(os.path.join(a.femto, "lingbot", "pred.npz"), allow_pickle=True)
    Pz = np.load(a.poses)
    R, C, S = Pz["R_c2w"].astype(np.float64), Pz["C"].astype(np.float64), Pz["scale"].astype(np.float64)
    K = z["intrinsic"].astype(np.float64)
    dep = z["depth"]
    if dep.ndim == 4:
        dep = dep[..., 0]
    conf = z["depth_conf"] if "depth_conf" in z.files else None
    n = min(len(R), len(dep))
    H, W = dep.shape[1:3]
    paths = [str(x) for x in z["frame_paths"]] if "frame_paths" in z.files else None
    if paths is None:
        import glob
        allc = sorted(glob.glob(os.path.join(a.femto, "color", "*.jpg")))
        step = max(1, round(len(allc) / n))
        paths = allc[::step][:n]
    ps = a.pix_step
    vv, uu = np.mgrid[0:H:ps, 0:W:ps]

    keys_all, xyz_all, rgb_all = [], [], []

    def flush():
        k = np.concatenate(keys_all)
        x = np.concatenate(xyz_all)
        c = np.concatenate(rgb_all)
        _, first = np.unique(k, return_index=True)
        keys_all.clear(), xyz_all.clear(), rgb_all.clear()
        keys_all.append(k[first]), xyz_all.append(x[first]), rgb_all.append(c[first])

    def vkey(P):
        q = np.floor(P / a.voxel).astype(np.int64) + (1 << 20)
        return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]

    used = 0
    for i in range(0, n, a.frame_step):
        img = cv2.imread(paths[i])
        if img is None:
            continue
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        d = dep[i, ::ps, ::ps].astype(np.float64) * S[i]
        ok = (d > 0.3) & (d < a.max_depth)
        if conf is not None:
            c = conf[i, ::ps, ::ps]
            ok &= c > np.percentile(c, a.conf_pct)
        if not ok.any():
            continue
        u, v, dd = uu[ok], vv[ok], d[ok]
        Xc = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0] * dd, (v - K[i, 1, 2]) / K[i, 1, 1] * dd, dd], 1)
        Pw = (R[i] @ Xc.T).T + C[i]
        keys_all.append(vkey(Pw))
        xyz_all.append(Pw.astype(np.float32))
        rgb_all.append(img[v, u, ::-1].copy())
        used += 1
        if used % 100 == 0:
            flush()
            print(f"  {i + 1}/{n}프레임: {len(xyz_all[0]):,}점", flush=True)
    flush()
    xyz, rgb = xyz_all[0], rgb_all[0]
    write_ply(os.path.join(a.out, "cloud", "map_geo.ply"), xyz, rgb)
    tr = C[:n].astype(np.float32)
    write_ply(os.path.join(a.out, "cloud", "trajectory.ply"), tr, np.tile([[230, 30, 30]], (len(tr), 1)).astype(np.uint8))

    # 위에서 본 컬러 그림 (5 cm 칸마다 가장 높은 점의 색, 카메라 높이 + 3 m 아래만 = 나무 꼭대기에 덮이지 않게)
    top = xyz[:, 2] < np.median(C[:, 2]) + 3.0
    X, Cc = xyz[top], rgb[top]
    lo, hi = np.percentile(X[:, :2], 0.5, axis=0) - 2, np.percentile(X[:, :2], 99.5, axis=0) + 2
    cell = max(0.05, max(hi - lo) / 2400)
    ij = np.floor((X[:, :2] - lo) / cell).astype(int)
    Wd, Hd = int((hi[0] - lo[0]) / cell) + 1, int((hi[1] - lo[1]) / cell) + 1
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < Wd) & (ij[:, 1] >= 0) & (ij[:, 1] < Hd)
    ij, Xz, Cc = ij[ok], X[ok, 2], Cc[ok]
    order = np.argsort(Xz)
    canvas = np.full((Hd, Wd, 3), 255, np.uint8)
    canvas[Hd - 1 - ij[order, 1], ij[order, 0]] = Cc[order, ::-1]
    q = np.floor((C[:n, :2] - lo) / cell).astype(np.int32)
    cv2.polylines(canvas, [np.ascontiguousarray(np.stack([q[::5, 0], Hd - 1 - q[::5, 1]], 1))], False, (30, 30, 230), 2)
    bar = int(10 / cell)
    cv2.line(canvas, (20, Hd - 25), (20 + bar, Hd - 25), (0, 0, 0), 4)
    cv2.putText(canvas, "10 m  N up", (28 + bar, Hd - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    cv2.imwrite(os.path.join(a.out, "topview_color.png"), canvas)

    ext = np.ptp(xyz, axis=0)
    msg = (f"점구름 {len(xyz):,}점 (칸 {a.voxel * 100:.0f} cm, 프레임 {used}장 사용), "
           f"범위 동서 {ext[0]:.0f} m × 남북 {ext[1]:.0f} m × 높이 {ext[2]:.0f} m")
    print(msg)
    open(os.path.join(a.out, "cloud_report.txt"), "w").write(msg + "\n")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
