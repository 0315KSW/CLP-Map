"""루프 클로저: 출발점으로 돌아온 경로의 벌어짐(드리프트)을 바로잡는 보정값 계산

1) 마지막 N초 + 처음 M초 사진을 이어 붙여 LingBot을 짧게 돌림 → 끝 지점과 시작 지점의 실제 상대 위치
2) 지금 지도(미터 단위)에서의 상대 위치와 비교 → 벌어진 거리·각도
3) 그 차이를 이동 거리 비율로 경로 전체에 나눠 적용할 프레임별 보정(Rd, td)을 저장
   → scale_and_ply.py --loop 로 점구름을 다시 만들면 적용됨

사용 (lingbot-map 환경): python loop_close.py --run ~/Desktop/CLP/02_runs/femto_104014_win
결과: RUN/loop/loop_correction.npz, RUN/loop/loop_report.txt
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--end_sec", type=float, default=6.0)
p.add_argument("--start_sec", type=float, default=3.0)
p.add_argument("--short_npz", default=None, help="(시험용) 짧은 LingBot 결과를 직접 지정")
p.add_argument("--scripts", default=os.path.dirname(os.path.abspath(__file__)))
a = p.parse_args()
RUN = os.path.expanduser(a.run)
LOOP = os.path.join(RUN, "loop")
os.makedirs(LOOP, exist_ok=True)

# ---------- 지금 지도의 미터 단위 카메라 자세 (scale_and_ply.py와 같은 계산) ----------
P = np.load(os.path.join(RUN, "lingbot", "pred.npz"))
ext = P["extrinsic"].astype(np.float64)
paths = [str(x) for x in P["frame_paths"]]
S = len(ext)
csv = np.loadtxt(os.path.join(RUN, "check", "scale_per_frame.csv"), delimiter=",", skiprows=1)
s_use = csv[:, 5]
Rw = ext[:, :, :3]                                   # W2C 회전
c_raw = -np.einsum("sji,sj->si", Rw, ext[:, :, 3])
steps = np.diff(c_raw, axis=0) * (0.5 * (s_use[1:] + s_use[:-1]))[:, None]
centers = np.vstack([c_raw[:1] * s_use[0], c_raw[:1] * s_use[0] + np.cumsum(steps, axis=0)])


def T_of(R_w2c, c):
    T = np.eye(4)
    T[:3, :3] = R_w2c.T   # C2W
    T[:3, 3] = c
    return T


Tm = [T_of(Rw[i], centers[i]) for i in range(S)]

n_end = int(round(a.end_sec * 10))
n_start = int(round(a.start_sec * 10))
end_idx = list(range(S - n_end, S))
start_idx = list(range(0, n_start))

# ---------- 짧은 LingBot: 끝 → 시작을 이어 붙인 사진 ----------
if a.short_npz:
    short = a.short_npz
else:
    img_dir = os.path.join(LOOP, "imgs")
    os.makedirs(img_dir, exist_ok=True)
    for f in os.listdir(img_dir):
        os.remove(os.path.join(img_dir, f))
    for k, i in enumerate(end_idx + start_idx):
        os.symlink(paths[i], os.path.join(img_dir, f"{k:05d}.jpg"))
    short = os.path.join(LOOP, "pred_loop.npz")
    cmd = [sys.executable, os.path.join(a.scripts, "run_lingbot.py"), "--image_folder", img_dir,
           "--stride", "1", "--use_sdpa", "--out", short]
    print("짧은 LingBot 실행:", len(end_idx), "+", len(start_idx), "장")
    r = subprocess.run(cmd, capture_output=True, text=True)
    print("\n".join(l for l in r.stdout.splitlines() if "inference" in l or "저장" in l))
    if r.returncode != 0:
        print(r.stderr[-2000:])
        raise SystemExit("!!! 짧은 LingBot 실패")

Q = np.load(short)
eq = Q["extrinsic"].astype(np.float64)
Rq = eq[:, :, :3]
cq = -np.einsum("sji,sj->si", Rq, eq[:, :, 3])
ne = len(end_idx)

# 짧은 결과의 크기 맞추기: 끝 구간의 이동 거리(지도 미터 / 짧은 결과 단위)
Lm = np.linalg.norm(np.diff(centers[end_idx], axis=0), axis=1).sum()
Ls = np.linalg.norm(np.diff(cq[:ne], axis=0), axis=1).sum()
k = Lm / Ls if Ls > 1e-9 else 1.0
Tq = [T_of(Rq[j], cq[j] * k) for j in range(len(eq))]

# 끝 프레임 몇 장 × 시작 프레임 몇 장 쌍마다 보정 Δ = (목표 끝 자세) · (지금 끝 자세)⁻¹
Ds = []
for je in range(ne - 5, ne):
    for js in range(ne, ne + 5):
        rel = np.linalg.inv(Tq[js]) @ Tq[je]                 # 끝 카메라 → 시작 카메라 (실제)
        i_e, i_s = end_idx[je], start_idx[js - ne]
        target = Tm[i_s] @ rel                               # 끝 카메라가 있어야 할 자세
        Ds.append(target @ np.linalg.inv(Tm[i_e]))
Ds = np.array(Ds)
U, _, Vt = np.linalg.svd(Ds[:, :3, :3].sum(0))               # 회전 평균
Rd = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
td = np.median(Ds[:, :3, 3], axis=0)
rv = cv2.Rodrigues(Rd)[0].ravel()
ang = float(np.degrees(np.linalg.norm(rv)))


# 이동 거리 비율로 나눠 적용
seg = np.linalg.norm(np.diff(centers, axis=0), axis=1)
w = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
Rd_all = np.stack([cv2.Rodrigues(rv * wi)[0] for wi in w])
td_all = w[:, None] * td[None]
np.savez(os.path.join(LOOP, "loop_correction.npz"), Rd=Rd_all, td=td_all)

new_end = Rd_all[-1] @ centers[-1] + td_all[-1]
rep = [f"짧은 결과 크기 맞춤 배율 {k:.3f} (끝 {a.end_sec:.0f}초 이동 {Lm:.1f} m 기준)",
       f"루프 오차(끝 지점이 있어야 할 곳과의 차이): 위치 {np.linalg.norm(Ds[:, :3, 3].mean(0)):.2f} m 수준, 회전 {ang:.2f}°",
       f"보정 적용 시 끝 지점 이동: {np.linalg.norm(new_end - centers[-1]):.2f} m",
       f"쌍 {len(Ds)}개의 위치 보정 흩어짐(표준편차): {np.std(Ds[:, :3, 3], axis=0).round(2).tolist()} m",
       f"경로 전체 길이 {seg.sum():.0f} m에 비율로 분배 → loop/loop_correction.npz"]
open(os.path.join(LOOP, "loop_report.txt"), "w").write("\n".join(rep) + "\n")
print("\n".join(rep))
