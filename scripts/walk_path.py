"""도보 촬영 경로: X3 LingBot 경로를 Femto 미터 경로에 같은 시각끼리 맞춰 실제 크기로 바꾼다.

두 카메라는 한 몸으로 들고 다녔으므로 같은 시각의 위치가 거의 같다(차이 약 10 cm).
→ X3 카메라 중심(LingBot 단위)과 Femto 카메라 중심(미터)을 시간으로 짝지어 Umeyama(회전+이동+크기)로 맞춤.

입력: --femto RUN (cloud/trajectory.csv, color_ts.csv), --x3 RUN ... (lingbot/pred.npz, color_ts.csv), --offset (Femto - X3 초)
출력: OUT/path_<이름>.csv (x3_t, femto_t, x, y, z 미터, 위쪽 축은 z), OUT/topview.png, OUT/report.txt
"""
import argparse
import os

import cv2
import numpy as np


def centers_from_npz(path):
    z = np.load(path, allow_pickle=True)
    E = z["extrinsic"].astype(np.float64)          # W2C
    R, t = E[:, :, :3], E[:, :, 3]
    C = -np.einsum("sji,sj->si", R, t)             # 카메라 중심 = -R^T t
    return C, R


def umeyama(X, Y):
    """Y ≈ s R X + t"""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / Xc.var(0).sum()
    return s, R, my - s * R @ mx


def robust_sim3(X, Y, it=4):
    keep = np.ones(len(X), bool)
    for _ in range(it):
        s, R, t = umeyama(X[keep], Y[keep])
        r = np.linalg.norm((s * (R @ X.T)).T + t - Y, axis=1)
        keep = r <= max(3 * np.median(r[keep]), 0.05)
    return s, R, t, r, keep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--femto", required=True)
    p.add_argument("--x3", nargs="+", required=True)
    p.add_argument("--offset", type=float, required=True, help="Femto 시각 - X3 시각 (초)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = []

    def log(s):
        print(s, flush=True)
        rep.append(s)

    # ---- Femto 미터 경로
    ct = np.loadtxt(os.path.join(a.femto, "color_ts.csv"), delimiter=",", ndmin=1)
    T = np.loadtxt(os.path.join(a.femto, "cloud", "trajectory.csv"), delimiter=",", ndmin=2)
    tf, Pf = T[:, 1] - ct[0], T[:, 2:5]
    # 위쪽 축: 걸은 길은 거의 평평 → 경로 점들의 분산이 가장 작은 방향 (Femto 카메라 y축은 아래쪽이므로 부호 맞춤)
    zf = np.load(os.path.join(a.femto, "lingbot", "pred.npz"), allow_pickle=True)
    down_cam = np.median(zf["extrinsic"][:, 1, :3], axis=0)       # 카메라 y축(아래)을 월드로
    up = np.linalg.svd(Pf - Pf.mean(0), full_matrices=False)[2][-1]
    if up @ down_cam > 0:
        up = -up
    e1 = np.cross(up, [0, 0, 1.0]) if abs(up[2]) < 0.9 else np.cross(up, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    B = np.stack([e1, e2, up])                                      # 월드 → (동쪽 비슷, 북쪽 비슷, 위)  ※ 실제 방위는 아직 모름
    Pf_l = (Pf - Pf[0]) @ B.T
    seg = np.linalg.norm(np.diff(Pf_l, axis=0), axis=1)
    log(f"Femto 경로: {len(Pf)}점, {tf[-1] - tf[0]:.0f}초, 길이 {seg.sum():.1f} m, 평균 속도 {seg.sum() / (tf[-1] - tf[0]):.2f} m/s")
    log(f"  출발점↔끝점 거리 {np.linalg.norm(Pf_l[-1] - Pf_l[0]):.1f} m, 높이 변화 {Pf_l[:, 2].min():.2f}~{Pf_l[:, 2].max():.2f} m")
    np.savetxt(os.path.join(a.out, "path_femto.csv"), np.column_stack([tf - a.offset, tf, Pf_l]), delimiter=",",
               fmt="%.4f", header="x3_t,femto_t,x_m,y_m,z_m (z=위)")

    paths = {"femto": Pf_l}
    best = None
    for run in a.x3:
        name = os.path.basename(run.rstrip("/")).replace("x3_walk_", "")
        C, R = centers_from_npz(os.path.join(run, "lingbot", "pred.npz"))
        tx = np.loadtxt(os.path.join(run, "color_ts.csv"), delimiter=",", ndmin=1)[:len(C)]
        tfx = tx + a.offset
        ok = (tfx >= tf[0]) & (tfx <= tf[-1])
        Yf = np.stack([np.interp(tfx[ok], tf, Pf_l[:, k]) for k in range(3)], -1)
        s, Rs, t, r, keep = robust_sim3(C[ok], Yf)
        P = (s * (Rs @ C.T)).T + t
        # 방향 고정 확인: 방향 고정이면 X3 카메라 방향이 거의 안 변함
        fwd = R[:, 2, :]                                            # 카메라 앞(z)축을 월드로
        ang = np.degrees(np.arccos(np.clip(fwd @ np.median(fwd, 0) / np.linalg.norm(np.median(fwd, 0)), -1, 1)))
        # 구간별 크기 (60초씩 따로 맞췄을 때)
        segs = []
        for lo in np.arange(tx[ok][0], tx[ok][-1], 60.0):
            m = ok & (tx >= lo) & (tx < lo + 60)
            if m.sum() > 50:
                Ym = np.stack([np.interp(tfx[m], tf, Pf_l[:, k]) for k in range(3)], -1)
                if np.linalg.norm(Ym.std(0)) > 1.0:
                    segs.append(umeyama(C[m], Ym)[0] / s)
        log(f"[{name}] {len(C)}장, 크기 {s:.3f} m/단위, 맞춘 뒤 Femto와 위치 차이 중앙값 {np.median(r):.2f} m "
            f"(90% {np.percentile(r, 90):.2f} m, 바깥값 제외 {int((~keep).sum())}장)")
        log(f"   카메라 방향 변화 중앙값 {np.median(ang):.1f}° (90% {np.percentile(ang, 90):.1f}°) "
            f"→ {'방향 고정 영상 맞음' if np.percentile(ang, 90) < 20 else '방향이 걷는 방향 따라 바뀜'}")
        if segs:
            log(f"   60초 구간별 크기 / 전체 크기: {', '.join(f'{v:.2f}' for v in segs)}")
        np.savetxt(os.path.join(a.out, f"path_{name}.csv"), np.column_stack([tx, tfx, P]), delimiter=",",
                   fmt="%.4f", header="x3_t,femto_t,x_m,y_m,z_m (z=위)")
        paths[name] = P
        if best is None or np.median(r) < best[1]:
            best = (name, float(np.median(r)))
    log(f"Femto와 더 잘 맞는 X3 방향: {best[0]} (투어 위치는 이걸 기본으로 씀)")

    # ---- 위에서 본 그림
    allp = np.vstack([v[:, :2] for v in paths.values()])
    lo, hi = allp.min(0) - 5, allp.max(0) + 5
    sc = 1000 / max(hi - lo)
    Wd, Hd = int((hi[0] - lo[0]) * sc) + 1, int((hi[1] - lo[1]) * sc) + 60
    img = np.full((Hd, Wd, 3), 255, np.uint8)
    to = lambda q: (int((q[0] - lo[0]) * sc), int((hi[1] - q[1]) * sc) + 50)
    for gx in np.arange(np.ceil(lo[0] / 10) * 10, hi[0], 10):
        cv2.line(img, to((gx, lo[1])), to((gx, hi[1])), (235, 235, 235), 1)
    for gy in np.arange(np.ceil(lo[1] / 10) * 10, hi[1], 10):
        cv2.line(img, to((lo[0], gy)), to((hi[0], gy)), (235, 235, 235), 1)
    col = {"femto": (40, 40, 40), "y025": (60, 60, 230), "y205": (220, 120, 30)}
    for k, v in paths.items():
        pts = np.array([to(q) for q in v[::3]], np.int32)
        cv2.polylines(img, [pts], False, col.get(k, (0, 160, 0)), 2 if k == "femto" else 1, cv2.LINE_AA)
    cv2.circle(img, to(paths["femto"][0]), 8, (0, 170, 0), -1)
    cv2.circle(img, to(paths["femto"][-1]), 8, (0, 0, 200), 2)
    leg = "black=Femto (m)  red=X3 y025  blue=X3 y205  green dot=start  red ring=end  grid 10 m"
    cv2.rectangle(img, (0, 0), (Wd, 40), (255, 255, 255), -1)
    cv2.putText(img, leg, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.out, "topview.png"), img)
    open(os.path.join(a.out, "report.txt"), "w").write("\n".join(rep) + "\n")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
