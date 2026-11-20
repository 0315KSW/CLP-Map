"""카메라 경로 품질 비교: 떨림(부드러운 경로에서 벗어난 정도)과 실제 이동 거리

사용: python traj_metrics.py RUN1 RUN2 ...   (각 RUN/cloud/trajectory.csv)
 - 떨림: 31프레임(약 3초) 이동평균 경로와의 거리. 작을수록 좋음. 구간을 6개로 나눠 시간이 갈수록 커지는지 봄
 - 이동 거리: 1초 간격으로 뽑은 경로 길이 (프레임마다 떨린 값이 거리에 더해지지 않게)
"""
import os
import sys

import numpy as np

for run in sys.argv[1:]:
    run = os.path.expanduser(run)
    f = os.path.join(run, "cloud", "trajectory.csv")
    if not os.path.exists(f):
        print(f"{os.path.basename(run)}: trajectory.csv 없음")
        continue
    a = np.loadtxt(f, delimiter=",", skiprows=1)
    t, p = a[:, 1], a[:, 2:5]
    k = 31
    ps = np.stack([np.convolve(p[:, i], np.ones(k) / k, mode="same") for i in range(3)], 1)
    r = np.linalg.norm(p - ps, axis=1)
    r[:k] = np.nan
    r[-k:] = np.nan
    seg = int(np.ceil(len(p) / 6))
    segs = [np.nanmedian(r[s:s + seg]) if np.isfinite(r[s:s + seg]).any() else np.nan for s in range(0, len(p), seg)]
    q = p[::10]
    L = float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
    dur = float(t[-1] - t[0])
    print(f"{os.path.basename(run):22s} 떨림 중앙값 {np.nanmedian(r):.2f} m | 구간별 " +
          " ".join(f"{x:.2f}" for x in segs) + f" | 이동 {L:.0f} m, 평균 {L / dur * 3.6:.1f} km/h")
