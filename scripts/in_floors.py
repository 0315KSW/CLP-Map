"""실내 여러 층 촬영 경로 바로잡기: 층마다 기울기 펴기 + 층 높이 맞추기 + 층끼리 수평 위치·방향 맞추기

왜: LingBot은 긴 실내 영상에서 조금씩 돌고 밀림 → 위에서 보면 같은 복도가 층마다 몇 m씩 어긋나 겹쳐 보임.
    건물은 층마다 복도 배치가 같으므로, 기준 층 경로에 다른 층 경로를 2D ICP(회전+이동)로 맞춘다.

방법
  1) 경로 전체 PCA로 수직축 → 높이. 높이가 빠르게 변하는 구간 = 계단, 나머지 = 층 구간 (15초 이상)
  2) 층 구간마다 경로 평면을 맞춰 기울기를 폄, 높이가 비슷한(1.8 m 이내) 구간끼리 같은 층으로 묶어 높이 통일
  3) 가장 길게 걸은 구간을 기준으로, 나머지 구간을 0.2 m 간격 경로 점으로 2D ICP (방향 ±15° 미리 훑기)
     맞춘 구간은 기준에 더해 다음 구간 맞출 때 같이 씀
  4) 계단 구간은 앞뒤 층 구간의 보정을 시간에 따라 섞음
결과: RUN/loop/loop_correction.npz (scale_and_ply.py --loop 가 읽는 형식: 프레임마다 C' = Rd C + td)
      RUN/check/floors_before_after.png, floors_report.txt
"""
import argparse, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--traj", default=None, help="기본: RUN/cloud_raw/trajectory.csv (없으면 cloud/trajectory.csv)")
ap.add_argument("--stair_rate", type=float, default=0.12, help="m/s, 이보다 빨리 높이가 변하면 계단")
ap.add_argument("--min_seg", type=float, default=15.0, help="s, 층 구간 최소 길이")
ap.add_argument("--same_floor", type=float, default=1.8, help="m, 이 안이면 같은 층")
a = ap.parse_args()
RUN = a.run
tp = a.traj or next(p for p in [f"{RUN}/cloud_raw/trajectory.csv", f"{RUN}/cloud/trajectory.csv"] if os.path.exists(p))
A = np.loadtxt(tp, delimiter=",", skiprows=1)
t, C = A[:, 1], A[:, 2:5]
N = len(C)
print(f"경로 {tp}: {N}프레임, {t[-1]:.0f}초")


def med_filter(x, k):
    h = k // 2
    xp = np.pad(x, h, mode="edge")
    return np.array([np.median(xp[i:i + k]) for i in range(len(x))])


# ---------- 1. 수직축(카메라 y 아래 방향 쪽) → 기준 회전 G: 수직축을 -y 로 (기존 규칙 유지: y 아래, 평면 = x·z)
c0 = C.mean(0)
w, V = np.linalg.eigh(np.cov((C - c0).T))
up = V[:, 0] * (-1 if V[1, 0] > 0 else 1)            # 위쪽 (y 작은 쪽)
target = np.array([0.0, -1.0, 0.0])
v = np.cross(up, target); s_ = np.linalg.norm(v); c_ = up @ target
Vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
G = np.eye(3) + Vx + Vx @ Vx * ((1 - c_) / max(s_ ** 2, 1e-12)) if s_ > 1e-9 else np.eye(3)
P = (C - c0) @ G.T                                     # 수직 = -y
h = -P[:, 1]
fps = 1.0 / np.median(np.diff(t))
hs = med_filter(h, max(3, int(fps * 3) | 1))           # 3초 중앙값
rate = np.gradient(hs, t)
stair = med_filter((np.abs(rate) > a.stair_rate).astype(float), max(3, int(fps * 4) | 1)) > 0.5

# 층 구간 = 계단 아닌 연속 구간, 너무 짧으면 계단으로
segs, i = [], 0
while i < N:
    j = i
    while j < N and stair[j] == stair[i]:
        j += 1
    if not stair[i] and t[j - 1] - t[i] >= a.min_seg:
        segs.append([i, j])
    i = j
print(f"층 구간 {len(segs)}개, 계단 등 {int(N - sum(e - b for b, e in segs))}프레임")


def Ry(th):     # 수직(-y)축 둘레 회전: 평면 x·z 에서 각도 th
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def level_rot(Q):   # 구간 경로를 평면에 맞춰 수평으로
    q = Q - Q.mean(0)
    n = np.linalg.svd(q, full_matrices=False)[2][-1]
    n = n if n[1] < 0 else -n                          # 위쪽(-y)
    tg = np.array([0.0, -1.0, 0.0])
    vv = np.cross(n, tg); ss = np.linalg.norm(vv); cc = n @ tg
    if ss < 1e-9 or np.degrees(np.arccos(np.clip(cc, -1, 1))) > 8:   # 8° 넘게 기울면 믿지 않음(직선 복도만 걸은 구간)
        return np.eye(3)
    K = np.array([[0, -vv[2], vv[1]], [vv[2], 0, -vv[0]], [-vv[1], vv[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - cc) / ss ** 2)


# ---------- 2. 구간마다 기울기 펴기 + 층 묶기
info = []
for b, e in segs:
    Q = P[b:e]
    L = level_rot(Q)
    Ql = (Q - Q.mean(0)) @ L.T + Q.mean(0)
    info.append(dict(b=b, e=e, L=L, piv=Q.mean(0), hm=float(-Ql[:, 1].mean()),
                     length=float(np.linalg.norm(np.diff(Q[::10], axis=0), axis=1).sum())))
order = np.argsort([x["hm"] for x in info])
floors = []
for k in order:
    if floors and info[k]["hm"] - floors[-1]["h"][-1] < a.same_floor:
        floors[-1]["h"].append(info[k]["hm"]); floors[-1]["k"].append(k)
    else:
        floors.append({"h": [info[k]["hm"]], "k": [k]})
for fi, f in enumerate(floors):
    hf = float(np.average(f["h"], weights=[info[k]["length"] for k in f["k"]]))
    for k in f["k"]:
        info[k]["floor"] = fi; info[k]["dh"] = hf - info[k]["hm"]


# ---------- 3. 2D ICP (x·z 평면): 기준 = 가장 긴 구간
def dens(Q2, step=0.2):
    out = [Q2[0]]
    for p in Q2[1:]:
        if np.linalg.norm(p - out[-1]) >= step:
            out.append(p)
    return np.array(out)


try:
    from scipy.spatial import cKDTree as KD
except Exception:
    KD = None


def nn_dist(ref, q):
    if KD is not None:
        return KD(ref).query(q)
    d = np.full(len(q), np.inf); idx = np.zeros(len(q), int)
    for s0 in range(0, len(q), 2000):
        D = ((q[s0:s0 + 2000, None] - ref[None]) ** 2).sum(-1)
        idx[s0:s0 + 2000] = D.argmin(1); d[s0:s0 + 2000] = np.sqrt(D.min(1))
    return d, idx


def icp2(src, ref, th0, t0):
    th, tt = th0, t0.copy()
    for it, maxd in enumerate([4, 4, 3, 2, 2, 1.5, 1.2, 1, 1, 0.8, 0.8, 0.8]):
        c, s = np.cos(th), np.sin(th)
        X = src @ np.array([[c, -s], [s, c]]).T + tt
        d, idx = nn_dist(ref, X)
        m = d < maxd
        if m.sum() < 20:
            break
        S_, D_ = src[m], ref[idx[m]]
        ms, md = S_.mean(0), D_.mean(0)
        H_ = (S_ - ms).T @ (D_ - md)
        U, _, Vt = np.linalg.svd(H_)
        R2 = Vt.T @ U.T
        if np.linalg.det(R2) < 0:
            Vt[-1] *= -1; R2 = Vt.T @ U.T
        th = np.arctan2(R2[1, 0], R2[0, 0]); tt = md - R2 @ ms
    c, s = np.cos(th), np.sin(th)
    d, _ = nn_dist(ref, src @ np.array([[c, -s], [s, c]]).T + tt)
    return th, tt, float(np.mean(d < 0.8)), float(np.median(d))


def seg_xy(k):   # 기울기 편 구간 경로의 x·z
    x = info[k]
    Ql = (P[x["b"]:x["e"]] - x["piv"]) @ x["L"].T + x["piv"]
    return Ql[:, [0, 2]]


kref = int(np.argmax([x["length"] for x in info]))
for x in info:
    x["th"], x["t2"], x["fit"], x["err"] = 0.0, np.zeros(2), 1.0, 0.0
ref = dens(seg_xy(kref))
done = {kref}
for k in sorted(range(len(info)), key=lambda k: -info[k]["length"]):
    if k in done:
        continue
    src = dens(seg_xy(k))
    best = None
    for th0 in np.radians(np.arange(-15, 16, 3)):
        ctr_s = src.mean(0); c, s = np.cos(th0), np.sin(th0)
        t0 = np.zeros(2) + (ctr_s - np.array([[c, -s], [s, c]]) @ ctr_s)   # 구간 중심 둘레로 회전
        r = icp2(src, ref, th0, t0)
        if best is None or r[2] > best[2] + 1e-6 or (abs(r[2] - best[2]) < 1e-6 and r[3] < best[3]):
            best = r
    th, tt, fit, err = best
    if fit < 0.35:          # 기준과 겹치는 데가 거의 없음 → 그대로 둠
        th, tt = 0.0, np.zeros(2)
    info[k].update(th=th, t2=tt, fit=fit, err=err)
    c, s = np.cos(th), np.sin(th)
    ref = np.vstack([ref, src @ np.array([[c, -s], [s, c]]).T + tt])
    done.add(k)


# ---------- 4. 프레임마다 보정 (C'_G = M (P - piv) + piv + d), 계단은 앞뒤 구간 섞기
def seg_transform(x):
    c, s = np.cos(x["th"]), np.sin(x["th"])
    R2 = np.array([[c, -s], [s, c]])
    Rz = np.array([[R2[0, 0], 0, R2[0, 1]], [0, 1, 0], [R2[1, 0], 0, R2[1, 1]]])
    M = Rz @ x["L"]
    off = Rz @ ((np.eye(3) - x["L"]) @ x["piv"]) + np.array([x["t2"][0], -x["dh"], x["t2"][1]])
    return M, off                                          # P' = M P + off


Ms, offs = np.zeros((N, 3, 3)), np.zeros((N, 3))
segT = [seg_transform(x) for x in info]
starts = np.array([x["b"] for x in info]); ends = np.array([x["e"] for x in info])
for i in range(N):
    inside = np.where((starts <= i) & (i < ends))[0]
    if len(inside):
        Ms[i], offs[i] = segT[inside[0]]
        continue
    prev = np.where(ends <= i)[0]; nxt = np.where(starts > i)[0]
    kp = prev[np.argmax(ends[prev])] if len(prev) else None
    kn = nxt[np.argmin(starts[nxt])] if len(nxt) else None
    if kp is None or kn is None:
        Ms[i], offs[i] = segT[kn if kp is None else kp]
        continue
    w_ = (t[i] - t[ends[kp] - 1]) / max(t[starts[kn]] - t[ends[kp] - 1], 1e-6)
    xp, xn = info[kp], info[kn]
    mix = dict(th=(1 - w_) * xp["th"] + w_ * xn["th"], t2=(1 - w_) * xp["t2"] + w_ * xn["t2"],
               dh=(1 - w_) * xp["dh"] + w_ * xn["dh"], L=xp["L"] if w_ < 0.5 else xn["L"],
               piv=xp["piv"] if w_ < 0.5 else xn["piv"])
    Ms[i], offs[i] = seg_transform(mix)

# 원래 좌표계로: C' = G^T (M (G (C - c0)) + off) + c0  → Rd = G^T M G, td = G^T off + c0 - Rd c0
Rd = np.einsum("ji,sjk,kl->sil", G, Ms, G)
td = offs @ G + c0 - np.einsum("sij,j->si", Rd, c0)
Cn = np.einsum("sij,sj->si", Rd, C) + td
os.makedirs(f"{RUN}/loop", exist_ok=True)
np.savez(f"{RUN}/loop/loop_correction.npz", Rd=Rd.astype(np.float64), td=td.astype(np.float64))

# ---------- 보고
lines = [f"경로: {tp}", f"층 구간 {len(info)}개 → 층 {len(floors)}개 (같은 층 기준 {a.same_floor} m)",
         "구간 | 시간(s) | 층 | 길이 m | 기울기 펴기 ° | 높이 이동 m | 회전 ° | 수평 이동 m | 기준 겹침 | 거리 중앙값 m"]
for k, x in enumerate(info):
    tilt = np.degrees(np.arccos(np.clip((np.trace(x["L"]) - 1) / 2, -1, 1)))
    lines.append(f"{k:3d} | {t[x['b']]:5.0f}-{t[x['e']-1]:5.0f} | {x['floor']} | {x['length']:6.1f} | {tilt:5.1f} | "
                 f"{x['dh']:+5.2f} | {np.degrees(x['th']):+6.1f} | {np.linalg.norm(x['t2']):5.2f} | "
                 f"{x['fit']*100:4.0f}% | {x['err']:.2f}" + ("  ← 기준" if k == kref else ""))
for fi, f in enumerate(floors):
    lines.append(f"층 {fi}: 높이 {np.mean(f['h']):+.1f} m, 구간 {f['k']}")
lines.append(f"끝 지점 이동 {np.linalg.norm(Cn[-1] - C[-1]):.2f} m, 최대 이동 {np.linalg.norm(Cn - C, axis=1).max():.2f} m")
rep = "\n".join(lines)
print(rep)
os.makedirs(f"{RUN}/check", exist_ok=True)
open(f"{RUN}/check/floors_report.txt", "w").write(rep + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
Pn = (Cn - c0) @ G.T
fl = np.full(N, -1)
for x in info:
    fl[x["b"]:x["e"]] = x["floor"]
fig, ax = plt.subplots(1, 3, figsize=(21, 7))
for j, (Q, ttl) in enumerate([(P, "before (top view)"), (Pn, "after (top view)")]):
    ax[j].plot(Q[:, 0], Q[:, 2], color="0.8", lw=0.6)
    for fi in range(len(floors)):
        m = fl == fi
        ax[j].scatter(Q[m, 0], Q[m, 2], s=0.5, label=f"floor {fi}")
    ax[j].set_aspect("equal"); ax[j].set_title(ttl); ax[j].legend(markerscale=10, fontsize=8)
ax[2].plot(t, h, color="0.6", lw=0.8, label="height before")
ax[2].plot(t, -Pn[:, 1], color="r", lw=0.8, label="height after")
ax[2].fill_between(t, ax[2].get_ylim()[0] if False else h.min() - 1, h.max() + 1, where=stair, color="y", alpha=0.3,
                   label="stairs")
ax[2].set_xlabel("time s"); ax[2].set_ylabel("height m"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{RUN}/check/floors_before_after.png", dpi=90)
print(f"그림: {RUN}/check/floors_before_after.png")
