"""도보 촬영 Femto 경로 방향 보정 (360 영상을 나침반으로)

문제: LingBot은 128장씩 끊어 처리하면서 방향 오차가 조금씩 쌓임 → 경로가 돌아가고, 점구름에서 같은 벽이 두 겹으로 보임
단서: X3 영상은 방향 고정으로 내보내져 360 사진의 방위가 내내 같음
      Femto와 짝이 맞은 시각마다 "Femto가 본 방향(360 yaw 25°) - Femto 경로의 방향"을 재면 원래는 늘 같은 값이어야 함
      → 이 값이 시간에 따라 변한 만큼(δ)이 LingBot 방향 오차 → 경로의 각 걸음을 δ만큼 되돌려 다시 이어 붙임
확인: 보정 전/후 점구름을 위에서 보고, 벽 높이 점들이 차지하는 칸 수를 비교 (벽이 한 겹으로 모이면 칸 수가 줄어듦)

출력: OUT/compare.png, OUT/fix_report.txt, OUT/path_femto_fixed.csv, OUT/poses_fixed.npz
"""
import argparse
import os

import cv2
import numpy as np


def map_basis(Pf, ext):
    down_cam = np.median(ext[:, 1, :3], axis=0)
    up = np.linalg.svd(Pf - Pf.mean(0), full_matrices=False)[2][-1]
    if up @ down_cam > 0:
        up = -up
    e1 = np.cross(up, [0, 0, 1.0]) if abs(up[2]) < 0.9 else np.cross(up, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(up, e1), up])


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def rotz_cw(deg):
    """지도 평면에서 시계 방향 회전 (방위각 +deg)"""
    r = np.radians(deg)
    c, s = np.cos(r), np.sin(r)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--femto", required=True)
    p.add_argument("--matches", required=True)
    p.add_argument("--offset", type=float, required=True)
    p.add_argument("--sync_yaw", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--win", type=float, default=60.0, help="방향 차이를 평균 내는 시간 창 (초)")
    p.add_argument("--frame_step", type=int, default=4)
    p.add_argument("--pix_step", type=int, default=6)
    p.add_argument("--max_depth", type=float, default=15.0)
    p.add_argument("--cell", type=float, default=0.10)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = []

    def log(s):
        print(s, flush=True)
        rep.append(s)

    ct = np.loadtxt(os.path.join(a.femto, "color_ts.csv"), delimiter=",", ndmin=1)
    T = np.loadtxt(os.path.join(a.femto, "cloud", "trajectory.csv"), delimiter=",", ndmin=2)
    z = np.load(os.path.join(a.femto, "lingbot", "pred.npz"), allow_pickle=True)
    ext = z["extrinsic"].astype(np.float64)
    n = min(len(T), len(ext))
    T, ext = T[:n], ext[:n]
    ft = T[:, 1] - ct[0]                      # Femto 시각 (초)
    xt = ft - a.offset                        # X3 시각 (초)
    B = map_basis(T[:, 2:5], ext)
    C = (T[:, 2:5] - T[0, 2:5]) @ B.T         # 지도 좌표 카메라 중심 (z=위)
    Rc2w = np.einsum("ij,sjk->sik", B, np.transpose(ext[:, :, :3], (0, 2, 1)))   # 카메라 → 지도
    fwd = Rc2w[:, :, 2]
    head = np.degrees(np.arctan2(fwd[:, 0], fwd[:, 1]))

    # ---- 방향 차이 (짝이 맞은 시각마다)
    M = np.loadtxt(a.matches, delimiter=",", ndmin=2)
    good = (M[:, 3] >= 30) & (M[:, 3] >= 1.8 * M[:, 4]) & (np.abs(M[:, 2] - M[:, 0] - a.offset) < 3)
    tt, offs = [], []
    for t in M[good, 0]:
        i = int(np.argmin(np.abs(xt - t)))
        tt.append(t)
        offs.append(wrap(a.sync_yaw - head[i]))
    tt, offs = np.array(tt), np.array(offs)
    ang = np.radians(offs)
    grid = np.arange(xt.min(), xt.max() + 5, 5.0)
    gv = []
    for g in grid:
        m = np.abs(tt - g) <= a.win / 2
        if m.sum() < 3:
            m = np.argsort(np.abs(tt - g))[:5]
        gv.append(np.degrees(np.arctan2(np.sin(ang[m]).mean(), np.cos(ang[m]).mean())))
    gv = np.degrees(np.unwrap(np.radians(gv)))
    off_t = np.interp(xt, grid, gv)
    delta = off_t - off_t[0]                  # 처음 방향 기준으로 쌓인 회전
    raw = np.abs(wrap(offs - offs.mean()))
    log(f"짝 {len(tt)}개 ({tt.min():.0f}~{tt.max():.0f}초). 짝이 없는 구간은 앞뒤 값을 이어서 씀")
    gaps = np.diff(np.sort(tt))
    big = np.where(gaps > 30)[0]
    if len(big):
        st = np.sort(tt)
        log("  짝이 30초 넘게 없는 구간: " + ", ".join(f"{st[k]:.0f}~{st[k + 1]:.0f}초" for k in big))
    log(f"쌓인 방향 오차 δ: 처음 0° → 끝 {delta[-1]:+.0f}° (최소 {delta.min():+.0f}°, 최대 {delta.max():+.0f}°)")

    # ---- 경로 다시 이어 붙이기: 각 걸음을 δ만큼 되돌림
    steps = np.diff(C, axis=0)
    fixed = np.zeros_like(C)
    for i in range(1, n):
        fixed[i] = fixed[i - 1] + rotz_cw(delta[i]) @ steps[i - 1]
    Rfix = np.einsum("sij,sjk->sik", np.stack([rotz_cw(d) for d in delta]), Rc2w)
    resid = np.abs(wrap(a.sync_yaw - np.degrees(np.arctan2(Rfix[:, 0, 2], Rfix[:, 1, 2]))
                        [[int(np.argmin(np.abs(xt - t))) for t in tt]] - off_t[0]))
    log(f"보정 후 방향 차이: 중앙값 {np.median(resid):.1f}° (90% {np.percentile(resid, 90):.1f}°)  "
        f"[보정 전 {np.median(raw):.1f}° / {np.percentile(raw, 90):.1f}°]")
    L = np.linalg.norm(steps[:, :2], axis=1).sum()
    log(f"경로 길이 {L:.1f} m (보정해도 같음), 출발↔끝 거리: 보정 전 {np.linalg.norm(C[-1, :2] - C[0, :2]):.1f} m → "
        f"후 {np.linalg.norm(fixed[-1, :2] - fixed[0, :2]):.1f} m")

    # ---- 점구름 (보정 전/후 같은 점을 다른 자세로)
    sc = np.loadtxt(os.path.join(a.femto, "check", "scale_per_frame.csv"), delimiter=",", ndmin=2)[:, -1]
    K = z["intrinsic"].astype(np.float64)
    ps = a.pix_step
    dep = z["depth"]
    conf = z["depth_conf"] if "depth_conf" in z.files else None
    if dep.ndim == 4:
        dep = dep[..., 0]
    Hh, Ww = dep.shape[1:3]
    vv, uu = np.mgrid[0:Hh:ps, 0:Ww:ps]
    before, after = [], []
    for i in range(0, n, a.frame_step):
        d = dep[i, ::ps, ::ps].astype(np.float64) * sc[i]
        ok = (d > 0.3) & (d < a.max_depth)
        if conf is not None:
            c = conf[i, ::ps, ::ps]
            ok &= c > np.percentile(c, 30)
        if not ok.any():
            continue
        u, v, dd = uu[ok], vv[ok], d[ok]
        X = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0] * dd, (v - K[i, 1, 2]) / K[i, 1, 1] * dd, dd], 1)
        before.append((Rc2w[i] @ X.T).T + C[i])
        after.append((Rfix[i] @ X.T).T + fixed[i])
    before, after = np.vstack(before), np.vstack(after)

    def wall_band(P, path):
        # 카메라 높이 기준 -1.0 ~ +1.5 m (벽·기둥·나무 줄기), 바닥과 하늘은 뺌
        zc = np.interp(np.arange(len(P)), np.linspace(0, len(P) - 1, len(path)), path[:, 2])
        return P[(P[:, 2] - zc > -1.0) & (P[:, 2] - zc < 1.5)]

    wb, wa = wall_band(before, C), wall_band(after, fixed)
    allxy = np.vstack([wb[:, :2], wa[:, :2], C[:, :2], fixed[:, :2]])
    lo, hi = np.percentile(allxy, 0.5, axis=0) - 5, np.percentile(allxy, 99.5, axis=0) + 5

    def occ(P):
        ij = np.floor((P[:, :2] - lo) / a.cell).astype(int)
        ij = ij[(ij >= 0).all(1) & (ij[:, 0] < int((hi[0] - lo[0]) / a.cell)) & (ij[:, 1] < int((hi[1] - lo[1]) / a.cell))]
        cnt = {}
        keys, num = np.unique(ij, axis=0, return_counts=True)
        return keys, num

    kb, nb = occ(wb)
    ka, na = occ(wa)
    # 점이 3개 이상 모인 칸만 셈 (흩어진 잡음 제외)
    cb, ca = int((nb >= 3).sum()), int((na >= 3).sum())
    log(f"벽 높이 점이 차지한 {a.cell * 100:.0f} cm 칸 수: 보정 전 {cb:,} → 후 {ca:,} ({(ca - cb) / cb * 100:+.1f}%, 줄면 벽이 한 겹으로 모인 것)")

    S = 1100 / max(hi - lo)
    W_, H_ = int((hi[0] - lo[0]) * S) + 1, int((hi[1] - lo[1]) * S) + 1

    def draw(P, path, title):
        img = np.zeros((H_, W_), np.float32)
        x = ((P[:, 0] - lo[0]) * S).astype(int)
        y = ((hi[1] - P[:, 1]) * S).astype(int)
        ok = (x >= 0) & (x < W_) & (y >= 0) & (y < H_)
        np.add.at(img, (y[ok], x[ok]), 1)
        img = np.log1p(img)
        img = (255 - np.clip(img / (np.percentile(img[img > 0], 99) + 1e-9), 0, 1) * 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        pts = np.stack([(path[:, 0] - lo[0]) * S, (hi[1] - path[:, 1]) * S], 1).astype(np.int32)
        cv2.polylines(img, [np.ascontiguousarray(pts[::3])], False, (40, 40, 230), 1, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in pts[0]), 7, (0, 170, 0), -1)
        cv2.circle(img, tuple(int(v) for v in pts[-1]), 7, (0, 0, 200), 2)
        cv2.rectangle(img, (0, 0), (W_, 34), (255, 255, 255), -1)
        cv2.putText(img, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        bar = int(10 * S)
        cv2.line(img, (10, H_ - 15), (10 + bar, H_ - 15), (0, 0, 0), 3)
        cv2.putText(img, "10 m", (14 + bar, H_ - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        return img

    img = np.hstack([draw(wb, C, f"BEFORE  cells {cb:,}"), np.full((H_, 8, 3), 255, np.uint8),
                     draw(wa, fixed, f"AFTER (360 compass)  cells {ca:,}")])
    cv2.imwrite(os.path.join(a.out, "compare.png"), img)

    np.savetxt(os.path.join(a.out, "path_femto_fixed.csv"), np.column_stack([xt, ft, fixed]), delimiter=",",
               fmt="%.4f", header="x3_t,femto_t,x_m,y_m,z_m (z=위, 360 나침반 보정)")
    np.savez(os.path.join(a.out, "poses_fixed.npz"), R_c2w=Rfix.astype(np.float32), C=fixed.astype(np.float32),
             x3_t=xt, femto_t=ft, delta_deg=delta, basis=B, origin=T[0, 2:5])
    open(os.path.join(a.out, "fix_report.txt"), "w").write("\n".join(rep) + "\n")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
