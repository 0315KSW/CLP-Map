"""Femto 깊이만으로 카메라 높이 재기 (LingBot 없이) + 깊이 그림 저장

Femto 깊이 점들에 도로면 평면(RANSAC)을 맞춰 컬러 카메라~도로면 거리를 구한다.
 - 이 값이 실제 높이(보닛 약 1.2m)와 맞으면 → Femto 깊이는 정상, LingBot 쪽 비교 방식을 의심
 - 이 값도 1.8m 근처면 → Femto 깊이 자체가 실외에서 크게 나옴 (또는 카메라가 실제로 높음)

사용: python femto_check.py --run ~/Desktop/CLP/02_runs/drive01
출력: check/femto_height.txt, check/femto_depth_XXXXX.jpg (왼쪽 컬러, 오른쪽 Femto 깊이 0~5m)
"""
import argparse
import json
import os

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--every", type=int, default=15)
a = p.parse_args()
RUN = os.path.expanduser(a.run)
os.makedirs(os.path.join(RUN, "check"), exist_ok=True)

cal = json.load(open(os.path.join(RUN, "calibration.json")))["CalibrationInformation"]["Cameras"]
cam = {c["Purpose"]: c for c in cal}
q = cam["CALIBRATION_CameraPurposeDepth"]["Intrinsics"]["ModelParameters"]
Kd = np.array([[q[2] * 512, 0, q[0] * 512 - 96 - 0.5], [0, q[3] * 512, q[1] * 512 - 112 - 0.5], [0, 0, 1]])
distd = np.array([q[4], q[5], q[13], q[12], q[6], q[7], q[8], q[9]])
rt = cam["CALIBRATION_CameraPurposePhotoVideo"]["Rt"]
R = np.array(rt["Rotation"]).reshape(3, 3)
t = np.array(rt["Translation"])

du, dv = np.meshgrid(np.arange(320), np.arange(288))
norm = cv2.undistortPoints(np.stack([du, dv], -1).reshape(-1, 1, 2).astype(np.float64), Kd, distd).reshape(288, 320, 2)
ct = np.loadtxt(os.path.join(RUN, "color_ts.csv"), ndmin=1)
dts = np.loadtxt(os.path.join(RUN, "depth_ts.csv"), ndmin=1)
nd = len(os.listdir(os.path.join(RUN, "depth")))
rng = np.random.default_rng(0)

rows, hist_lo, hist_hi = [], 0, 0
for j in range(0, nd, a.every):
    d = cv2.imread(os.path.join(RUN, "depth", f"{j:05d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float64) / 1000
    v = d > 0
    hist_lo += int(v[144:].sum()); hist_hi += int(v[:144].sum())
    m = (d >= 0.5) & (d <= 5.0)
    if m.sum() < 100:
        continue
    z = d[m]
    X = np.stack([norm[..., 0][m] * z, norm[..., 1][m] * z, z], -1) @ R.T + t  # 컬러 카메라 좌표
    best, best_n = None, 0
    for _ in range(300):
        s3 = X[rng.choice(len(X), 3, replace=False)]
        n = np.cross(s3[1] - s3[0], s3[2] - s3[0])
        ln = np.linalg.norm(n)
        if ln < 1e-9:
            continue
        n /= ln
        if abs(n[1]) < 0.8:  # 도로면: 법선이 카메라 위아래 방향
            continue
        inl = np.abs((X - s3[0]) @ n) < 0.03
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    if best is None or best_n < 100:
        continue
    Y = X[best]
    c0 = Y.mean(0)
    n = np.linalg.svd(Y - c0, full_matrices=False)[2][-1]
    hgt = abs(float(n @ c0))
    pitch = float(np.degrees(np.arcsin(abs(n[2]))))
    rows.append((j, len(X), best_n, hgt, pitch, float(np.median(Y[:, 2]))))
    if len(rows) in (5, 40, 100):
        k = int(np.argmin(np.abs(ct - dts[j])))
        col = cv2.imread(os.path.join(RUN, "color", f"{k:05d}.jpg"))
        dv8 = (np.clip(d / 5.0, 0, 1) * 255).astype(np.uint8)
        dimg = cv2.applyColorMap(dv8, cv2.COLORMAP_TURBO)
        dimg[d == 0] = 0
        dimg = cv2.resize(dimg, (600, 540), interpolation=cv2.INTER_NEAREST)
        cv2.putText(dimg, f"Femto depth 0-5m  h={hgt:.2f}m", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(RUN, "check", f"femto_depth_{j:05d}.jpg"),
                    np.hstack([cv2.resize(col, (960, 540)), dimg]))

r = np.array(rows)
out = [f"검사한 깊이 프레임 {len(range(0, nd, a.every))}개 중 도로면을 찾은 프레임 {len(r)}개",
       f"유효 깊이 픽셀: 화면 위쪽 절반 {hist_hi:,} / 아래쪽 절반 {hist_lo:,}"]
if len(r):
    out += [f"Femto만으로 잰 카메라 높이: 중앙값 {np.median(r[:,3]):.2f} m (p10 {np.percentile(r[:,3],10):.2f}, p90 {np.percentile(r[:,3],90):.2f})",
            f"도로면 점 수 중앙값 {np.median(r[:,2]):.0f}개, 도로면 점들의 앞쪽 거리 중앙값 {np.median(r[:,5]):.2f} m",
            f"카메라 기울기(도로면 기준) 중앙값 {np.median(r[:,4]):.1f}°"]
    for lo in range(0, nd, 450):
        mm = (r[:, 0] >= lo) & (r[:, 0] < lo + 450)
        if mm.any():
            out.append(f"  깊이 프레임 {lo:4d}~: 높이 {np.median(r[mm,3]):.2f} m ({mm.sum()}프레임)")
open(os.path.join(RUN, "check", "femto_height.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
