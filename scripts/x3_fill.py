"""X3 360에서 잘라낸 사진(옆·뒤)의 LingBot 깊이를 GPS 보정 경로 위에 올려 빈 곳 채우기

왜: Femto는 앞쪽 90°만 봄 → 도로 옆 건물, 광장 옆·뒤가 비어 있음. X3 360은 다 봄
문제: X3 사진만으로 구한 LingBot 경로는 128장 창마다 크기가 따로 놀아서 그대로는 못 씀
방법: 위치는 이미 앎 (같은 시각 Femto 위치, GPS 보정됨). 그래서 LingBot 창(120장)마다 따로
      1) 360 영상은 수평이 잡혀 있으므로(수평 고정) 잘라낸 사진의 '아래' 방향 = 땅 방향 → 위아래 축을 맞춤
      2) 그 창의 X3 카메라 위치들을 같은 시각 GPS 보정 경로에 맞춤 (크기·방향·이동, 평면 Umeyama)
      3) 맞춘 크기로 깊이를 키워 점으로 바꿈. 창 안에서 위치 차이가 크거나 거의 안 움직인 창은 버림
출력: OUT/cloud/map_geo.ply, OUT/cloud/trajectory.ply, OUT/fill_report.txt
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_io import write_ply  # noqa: E402


def sim2(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[1, 1] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / max(Xc.var(0).sum(), 1e-12)
    return s, R, my - s * R @ mx


def align_down(dv):
    """벡터 dv(월드에서 '아래')를 (0,0,-1)로 보내는 회전"""
    a = dv / np.linalg.norm(dv)
    b = np.array([0, 0, -1.0])
    v, c = np.cross(a, b), a @ b
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1, -1, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--x3", required=True, help="x3_extract.py 결과 폴더 (lingbot/pred.npz, color_ts.csv, x3_info.json)")
    p.add_argument("--geo", required=True, help="walk_geo.py의 path_geo.csv (2번째 열 = Femto 시각)")
    p.add_argument("--offset", type=float, required=True, help="Femto 시각 - X3 시각 (초)")
    p.add_argument("--out", required=True)
    p.add_argument("--chunk", type=int, default=120, help="LingBot 창 간격 (창 128장 - 겹침 8장)")
    p.add_argument("--min_move", type=float, default=3.0, help="창 안에서 이만큼(m) 안 움직이면 크기를 못 정해 버림")
    p.add_argument("--max_res", type=float, default=1.0, help="창 안 위치 차이 중앙값이 이보다(m) 크면 버림")
    p.add_argument("--frame_step", type=int, default=2)
    p.add_argument("--pix_step", type=int, default=2)
    p.add_argument("--min_depth", type=float, default=1.5)
    p.add_argument("--max_depth", type=float, default=15.0)
    p.add_argument("--conf_pct", type=float, default=30.0)
    p.add_argument("--voxel", type=float, default=0.03)
    p.add_argument("--poses_only", action="store_true", help="점구름은 안 만들고 사진마다 자세(동북위 위치·회전)만 저장")
    p.add_argument("--near_min", type=float, default=2.5, help="주변 거리 잴 때 이보다 가까운 것(우리 장비·팀원·차 몸체)은 뺌")
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, "cloud"), exist_ok=True)
    rep = []

    def log(s):
        print(s, flush=True)
        rep.append(s)

    info = json.load(open(os.path.join(a.x3, "x3_info.json")))
    pit = np.radians(info.get("pitch", 0.0))
    down_cam = np.array([0, np.cos(pit), -np.sin(pit)])          # 수평 360에서 잘라낸 사진의 땅 방향 (카메라 좌표)
    z = np.load(os.path.join(a.x3, "lingbot", "pred.npz"), allow_pickle=True)
    ext = z["extrinsic"].astype(np.float64)
    K = z["intrinsic"].astype(np.float64)
    dep = z["depth"]
    if dep.ndim == 4:
        dep = dep[..., 0]
    conf = z["depth_conf"] if "depth_conf" in z.files else None
    paths = [str(x) for x in z["frame_paths"]]
    n, H, W = dep.shape[:3]
    xt = np.loadtxt(os.path.join(a.x3, "color_ts.csv"), delimiter=",", ndmin=1)
    xt = xt[np.linspace(0, len(xt) - 1, n).round().astype(int)] if len(xt) != n else xt
    ft = xt + a.offset
    G = np.loadtxt(a.geo, delimiter=",", ndmin=2)
    gt, GP = G[:, 1], G[:, 2:5]
    inside = (ft >= gt.min()) & (ft <= gt.max())
    tgt = np.stack([np.interp(ft, gt, GP[:, k]) for k in range(3)], 1)
    Rw2c = ext[:, :, :3]
    Rc2w = np.transpose(Rw2c, (0, 2, 1))
    Cc = -np.einsum("sji,sj->si", Rw2c, ext[:, :, 3])
    mpath = os.path.join(a.x3, "mask.png")
    mask = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE) if os.path.exists(mpath) else None
    keep_px = np.ones((H, W), bool) if mask is None else cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST) > 127   # 0 = 안 변하는 곳(차 몸체 등) → 뺌
    log(f"{os.path.basename(a.x3.rstrip('/'))}: {n}장, X3 {xt[0]:.1f}~{xt[-1]:.1f}초, 경로와 겹치는 장 {inside.sum()}, "
        f"가림 마스크 {(~keep_px).mean() * 100:.1f}%")

    ps = a.pix_step
    vv, uu = np.mgrid[0:H:ps, 0:W:ps]
    okpx = keep_px[::ps, ::ps]
    keys_all, xyz_all, rgb_all, traj = [], [], [], []
    stats = []
    pose_ok = np.zeros(n, bool)
    pose_C = np.full((n, 3), np.nan)
    pose_R = np.full((n, 3, 3), np.nan)
    pose_S = np.full(n, np.nan)
    near = np.full(n, np.nan)              # 눈높이 띠(사진 세로 35~60%)에서 가까운 쪽 20% 깊이 (m)
    r0, r1 = int(H * 0.35), int(H * 0.60)

    def vkey(P):
        q = np.floor(P / a.voxel).astype(np.int64) + (1 << 20)
        return (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]

    for c0 in range(0, n, a.chunk):
        idx = np.arange(c0, min(n, c0 + a.chunk))
        idx = idx[inside[idx]]
        if len(idx) < 20:
            continue
        A = align_down(np.mean(np.einsum("sij,j->si", Rc2w[idx], down_cam), 0))
        X = Cc[idx] @ A.T
        Y = tgt[idx]
        move = np.linalg.norm(np.diff(Y[:, :2], axis=0), axis=1).sum()
        if move < a.min_move:
            stats.append((c0, np.nan, np.nan, move, "안 움직임"))
            continue
        s, R2, t2 = sim2(X[:, :2], Y[:, :2])
        res = np.linalg.norm((s * (R2 @ X[:, :2].T)).T + t2 - Y[:, :2], axis=1)
        if np.median(res) > a.max_res or not (0.01 < s < 1000):
            stats.append((c0, s, np.median(res), move, "위치 안 맞음"))
            continue
        tz = np.median(Y[:, 2] - s * X[:, 2])
        R3 = np.eye(3)
        R3[:2, :2] = R2
        M = R3 @ A                                                 # LingBot 월드 → 동북위 (회전)
        stats.append((c0, s, np.median(res), move, "사용"))
        Xa = Cc[idx] @ A.T
        pose_C[idx] = np.c_[s * (Xa[:, :2] @ R2.T) + t2, s * Xa[:, 2] + tz]
        pose_R[idx] = np.einsum("ij,sjk->sik", M, Rc2w[idx])
        pose_ok[idx] = True
        pose_S[idx] = s
        for i in idx:
            band = dep[i, r0:r1, ::4].astype(np.float32) * s
            vals = band[(band > a.near_min) & (band < 60)]
            if vals.size > 50:
                near[i] = np.percentile(vals, 20)
        if a.poses_only:
            continue
        for i in idx[::a.frame_step]:
            img = cv2.imread(paths[i])
            if img is None:
                continue
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
            d = dep[i, ::ps, ::ps].astype(np.float64) * s
            ok = okpx & (d > a.min_depth) & (d < a.max_depth)
            if conf is not None:
                cf = conf[i, ::ps, ::ps]
                ok &= cf > np.percentile(cf, a.conf_pct)
            if not ok.any():
                continue
            u, v, dd = uu[ok], vv[ok], d[ok]
            Xc = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0] * dd, (v - K[i, 1, 2]) / K[i, 1, 1] * dd, dd], 1)
            Ci = np.r_[s * (R2 @ (A @ Cc[i])[:2]) + t2, s * (A @ Cc[i])[2] + tz]
            Pw = (M @ Rc2w[i] @ Xc.T).T + Ci
            traj.append(Ci)
            keys_all.append(vkey(Pw))
            xyz_all.append(Pw.astype(np.float32))
            rgb_all.append(img[v, u, ::-1].copy())
        if len(keys_all) > 1:
            k = np.concatenate(keys_all)
            _, f = np.unique(k, return_index=True)
            xs, cs = np.concatenate(xyz_all)[f], np.concatenate(rgb_all)[f]
            keys_all[:], xyz_all[:], rgb_all[:] = [k[f]], [xs], [cs]

    np.savez(os.path.join(a.out, "poses_x3.npz"), ok=pose_ok, C=pose_C.astype(np.float32), R_c2w=pose_R.astype(np.float32),
             x3_t=xt, femto_t=ft, yaw=info.get("yaw", 0.0), pitch=info.get("pitch", 0.0),
             scale=pose_S.astype(np.float32), near=near.astype(np.float32))
    used = [r for r in stats if r[4] == "사용"]
    log(f"창 {len(stats)}개 중 사용 {len(used)}개 (안 움직임 {sum(r[4] == '안 움직임' for r in stats)}, "
        f"위치 안 맞음 {sum(r[4] == '위치 안 맞음' for r in stats)})")
    if used:
        sv = np.array([r[1] for r in used])
        rv = np.array([r[2] for r in used])
        log(f"  창별 크기 {sv.min():.2f}~{sv.max():.2f} (m/LingBot 단위), 창 안 위치 차이 중앙값 {np.median(rv):.2f} m (최대 {rv.max():.2f} m)")
    log(f"자세 저장: {pose_ok.sum()}/{n}장 (poses_x3.npz)")
    if np.isfinite(near).any():
        log(f"  주변 물체까지 거리(눈높이, {a.near_min} m 넘는 것 중 가까운 20%): 10% {np.nanpercentile(near, 10):.1f} m, "
            f"중앙값 {np.nanmedian(near):.1f} m, 90% {np.nanpercentile(near, 90):.1f} m")
    if a.poses_only or not xyz_all:
        log("점구름은 만들지 않음" if a.poses_only else "점 없음")
        open(os.path.join(a.out, "poses_report.txt" if a.poses_only else "fill_report.txt"), "w").write("\n".join(rep) + "\n")
        return
    xyz, rgb = xyz_all[0], rgb_all[0]
    write_ply(os.path.join(a.out, "cloud", "map_geo.ply"), xyz, rgb)
    tr = np.array(traj, np.float32)
    write_ply(os.path.join(a.out, "cloud", "trajectory.ply"), tr, np.tile([[30, 160, 30]], (len(tr), 1)).astype(np.uint8))
    log(f"점구름 {len(xyz):,}점 ({a.voxel * 100:.0f} cm 칸)")
    with open(os.path.join(a.out, "fill_report.txt"), "w") as fp:
        fp.write("\n".join(rep) + "\n\n창 시작, 크기, 위치차이(m), 이동(m), 판정\n")
        for r in stats:
            fp.write(f"{r[0]}, {r[1]:.3f}, {r[2]:.2f}, {r[3]:.1f}, {r[4]}\n")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
