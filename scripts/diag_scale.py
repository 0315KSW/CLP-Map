"""스케일 오차 원인 진단 2: 깊이→컬러 변환 방향 가설 3가지 비교

각 가설로 Femto 점을 LingBot 화면에 옮겨 비율(스케일)을 구하고, 실제 초점거리로 잰 도로면 높이에 곱한다.
Femto만으로 잰 높이(femto_height.txt)에 가장 가까운 가설이 맞는 변환이다.
  A: X_color = R·X_depth + t      (지금 방식, K4A 규칙)
  B: X_color = Rᵀ·(X_depth − t)   (반대 방향)
  C: X_color = X_depth + t        (회전 없음)
또 Femto 도로면과 LingBot 도로면의 기울기(pitch)를 비교한다.

사용: python diag_scale.py --run ~/Desktop/CLP/02_runs/drive01
결과: check/diag_scale.txt
"""
import argparse
import json
import os
import re

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--conf", type=float, default=1.5)
p.add_argument("--every", type=int, default=10)
a = p.parse_args()
RUN = os.path.expanduser(a.run)

P = np.load(os.path.join(RUN, "lingbot", "pred.npz"))
Kl, dl, cl = P["intrinsic"], P["depth"], P["depth_conf"].astype(np.float32)
paths = [str(x) for x in P["frame_paths"]]
S, H, W = dl.shape

cam = {c["Purpose"]: c for c in json.load(open(os.path.join(RUN, "calibration.json")))["CalibrationInformation"]["Cameras"]}


def intr(c, res, crop):
    q = c["Intrinsics"]["ModelParameters"]
    K = np.array([[q[2] * res[0], 0, q[0] * res[0] - crop[0] - 0.5], [0, q[3] * res[1], q[1] * res[1] - crop[1] - 0.5], [0, 0, 1]])
    return K, np.array([q[4], q[5], q[13], q[12], q[6], q[7], q[8], q[9]])


Kd, distd = intr(cam["CALIBRATION_CameraPurposeDepth"], (512, 512), (96, 112))
Kc, distc = intr(cam["CALIBRATION_CameraPurposePhotoVideo"], (1920, 1440), (0, 180))
rt = cam["CALIBRATION_CameraPurposePhotoVideo"]["Rt"]
R = np.array(rt["Rotation"]).reshape(3, 3)
t = np.array(rt["Translation"])
Kt = np.array([[Kc[0, 0] * W / 1920, 0, (Kc[0, 2] + 0.5) * W / 1920 - 0.5],
               [0, Kc[1, 1] * H / 1080, (Kc[1, 2] + 0.5) * H / 1080 - 0.5], [0, 0, 1]])
hyp = {"A (지금 방식)": lambda X: X @ R.T + t,
       "B (반대 방향)": lambda X: (X - t) @ R,
       "C (회전 없음)": lambda X: X + t}

du, dv = np.meshgrid(np.arange(320), np.arange(288))
norm = cv2.undistortPoints(np.stack([du, dv], -1).reshape(-1, 1, 2).astype(np.float64), Kd, distd).reshape(288, 320, 2)
ct = np.loadtxt(os.path.join(RUN, "color_ts.csv"), ndmin=1)
dts = np.loadtxt(os.path.join(RUN, "depth_ts.csv"), ndmin=1)[:len(os.listdir(os.path.join(RUN, "depth")))]
gv, gu = np.meshgrid(np.arange(int(H * 0.78), H, 2), np.arange(int(W * 0.35), int(W * 0.65), 2), indexing="ij")


def plane(X):
    for _ in range(2):
        c0 = X.mean(0)
        n = np.linalg.svd(X - c0, full_matrices=False)[2][-1]
        res = np.abs((X - c0) @ n)
        X = X[res <= max(2.5 * np.median(res), 1e-9)]
        if len(X) < 30:
            return None
    n = n if n[1] < 0 else -n  # 위쪽(카메라 -y)을 향하게
    return n, abs(float(n @ X.mean(0)))


res = {k: [] for k in hyp}
pitch_l, pitch_f = [], []
for i in range(0, S, a.every):
    k = int(os.path.splitext(os.path.basename(paths[i]))[0])
    j = int(np.argmin(np.abs(dts - ct[k])))
    if abs(dts[j] - ct[k]) > 0.02:
        continue
    m = cl[i, gv, gu] > a.conf
    if m.sum() < 50:
        continue
    pl = plane((np.stack([gu[m], gv[m], np.ones(m.sum())], -1) @ np.linalg.inv(Kt).T) * dl[i, gv, gu][m][:, None])
    if pl is None:
        continue
    nl, hl = pl
    d = cv2.imread(os.path.join(RUN, "depth", f"{j:05d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float64) / 1000
    mm = (d >= 0.5) & (d <= 5.0)
    if mm.sum() < 50:
        continue
    z = d[mm]
    Xd = np.stack([norm[..., 0][mm] * z, norm[..., 1][mm] * z, z], -1)
    for name, f in hyp.items():
        Xc = f(Xd)
        Xc = Xc[Xc[:, 2] > 0.1]
        uv = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), Kc, distc)[0].reshape(-1, 2)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < 1920) & (uv[:, 1] >= 0) & (uv[:, 1] < 1080)
        ui = np.clip((uv[ok, 0] * W / 1920).astype(int), 0, W - 1)
        vi = np.clip((uv[ok, 1] * H / 1080).astype(int), 0, H - 1)
        zl = dl[i, vi, ui]
        g = (cl[i, vi, ui] > a.conf) & (zl > 1e-6)
        if g.sum() >= 30:
            res[name].append(float(np.median(Xc[ok][g, 2] / zl[g])) * hl)
        if name.startswith("A"):
            pf = plane(Xc[Xc[:, 1] > 0.3])  # 카메라보다 아래 점(도로)만
            if pf is not None:
                pitch_f.append(np.degrees(np.arctan2(pf[0][2], -pf[0][1])))
    pitch_l.append(np.degrees(np.arctan2(nl[2], -nl[1])))

txt = open(os.path.join(RUN, "check", "femto_height.txt")).read() if os.path.exists(os.path.join(RUN, "check", "femto_height.txt")) else ""
mh = re.search(r"중앙값 ([0-9.]+) m", txt)
ref = float(mh.group(1)) if mh else float("nan")
out = [f"Femto만으로 잰 카메라 높이 (기준): {ref:.2f} m", "가설별 카메라 높이 (실제 초점거리, Femto 비율 스케일):"]
for name, v in res.items():
    v = np.array(v)
    out.append(f"  {name}: 중앙값 {np.median(v):.2f} m (p10 {np.percentile(v,10):.2f}, p90 {np.percentile(v,90):.2f}, {len(v)}프레임)"
               f"  기준 대비 {np.median(v)/ref:.2f}배")
out += [f"도로면 기울기: LingBot {np.median(pitch_l):+.1f}° / Femto(가설 A로 컬러 좌표 변환) {np.median(pitch_f):+.1f}°",
        "  (두 값이 비슷하면 깊이→컬러 회전 방향이 맞음)"]
open(os.path.join(RUN, "check", "diag_scale.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
