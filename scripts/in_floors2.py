"""실내 여러 층 경로 바로잡기 (영상으로 확인한 층 표 사용)

in_floors.py는 높이로 층을 짐작했는데, 같은 층 안에서도 높이가 4~6 m 틀어져 층을 잘못 나눔.
여기서는 in_labels.json(영상 검수 + 촬영자 확인)의 시간 구간별 층을 정답으로 씀.

방법
  1) 경로 전체 PCA로 수직축 → 수직을 -y 로 세움 (기존 규칙: y 아래, 평면 x·z)
  2) 층 구간: 기울기 펴기 + 높이를 (층-1) × 층 높이로 고정 (층 안에서 틀어진 높이 제거)
  3) 수평: 1층 가장 긴 구간을 기준으로 다른 구간을 2D ICP(회전·이동)로 맞춤 (층마다 복도 배치가 같음)
     기준과 겹치는 데가 적으면(35% 미만) 시간상 바로 앞 구간의 보정을 그대로 씀 (계단으로 이어지므로)
  4) 계단: 앞뒤 구간 보정을 시간에 따라 섞고, 높이는 앞뒤 층 사이를 고르게
결과: RUN/loop/loop_correction.npz (scale_and_ply.py --loop), RUN/check/floor_labels.csv (프레임별 층),
      RUN/check/floors_before_after.png, floors_report.txt
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--labels", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "in_labels.json"))
ap.add_argument("--floor_h", type=float, default=4.0, help="층 높이 m")
a = ap.parse_args()
RUN = a.run
name = os.path.basename(os.path.normpath(RUN))
LAB = json.load(open(a.labels))[name]
tp = next(p for p in [f"{RUN}/cloud_raw/trajectory.csv", f"{RUN}/cloud/trajectory.csv"] if os.path.exists(p))
A = np.loadtxt(tp, delimiter=",", skiprows=1)
t, C = A[:, 1], A[:, 2:5]
N = len(C)
print(f"경로 {tp}: {N}프레임, {t[-1]:.0f}초 / 층 표 {len(LAB)}구간")

# ---------- 1. 수직축 세우기: P = G (C - c0), 수직 = -y
c0 = C.mean(0)
w, V = np.linalg.eigh(np.cov((C - c0).T))
up = V[:, 0] * (-1 if V[1, 0] > 0 else 1)


def rot_to(u, tg):
    v = np.cross(u, tg); s = np.linalg.norm(v); c = u @ tg
    if s < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


DOWN = np.array([0.0, -1.0, 0.0])
G = rot_to(up, DOWN)
P = (C - c0) @ G.T

# ---------- 프레임별 층 라벨
lab = np.full(N, np.nan); segs = []
for t0, t1, f in LAB:
    m = (t >= t0) & (t < t1)
    if f == "s":
        continue
    lab[m] = f
    idx = np.where(m)[0]
    if len(idx) > 5:
        segs.append(dict(b=int(idx[0]), e=int(idx[-1]) + 1, floor=int(f)))
print("층 구간:", [(round(t[s['b']]), round(t[s['e'] - 1]), s['floor']) for s in segs])


def level(Q):
    q = Q - Q.mean(0)
    n = np.linalg.svd(q, full_matrices=False)[2][-1]
    n = n if n[1] < 0 else -n
    ang = np.degrees(np.arccos(np.clip(n @ DOWN, -1, 1)))
    return (rot_to(n, DOWN), ang) if ang <= 8 else (np.eye(3), 0.0)   # 8° 넘으면 직선 복도뿐이라 믿지 않음


for s in segs:
    Q = P[s["b"]:s["e"]]
    s["L"], s["tilt"] = level(Q)
    s["piv"] = Q.mean(0)
    s["length"] = float(np.linalg.norm(np.diff(Q[::10], axis=0), axis=1).sum())


def seg_xy(s):
    Ql = (P[s["b"]:s["e"]] - s["piv"]) @ s["L"].T + s["piv"]
    return Ql[:, [0, 2]]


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


def nn(ref, X):
    if KD is not None:
        return KD(ref).query(X)
    d = np.empty(len(X)); i = np.empty(len(X), int)
    for k in range(0, len(X), 2000):
        D = ((X[k:k + 2000, None] - ref[None]) ** 2).sum(-1)
        i[k:k + 2000] = D.argmin(1); d[k:k + 2000] = np.sqrt(D.min(1))
    return d, i


def R2(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def icp(src, ref, th, tt):
    for maxd in [4, 4, 3, 2, 2, 1.5, 1.2, 1, 1, 0.8, 0.8, 0.8]:
        d, i = nn(ref, src @ R2(th).T + tt)
        m = d < maxd
        if m.sum() < 20:
            break
        S, D = src[m], ref[i[m]]
        ms, md = S.mean(0), D.mean(0)
        U, _, Vt = np.linalg.svd((S - ms).T @ (D - md))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1; R = Vt.T @ U.T
        th = np.arctan2(R[1, 0], R[0, 0]); tt = md - R @ ms
    d, _ = nn(ref, src @ R2(th).T + tt)
    return th, tt, float((d < 0.8).mean()), float(np.median(d))


# ---------- 3. 수평 맞추기: 기준 = 1층 가장 긴 구간 (없으면 전체에서 가장 긴 구간)
kmax = max(range(len(segs)), key=lambda k: segs[k]["length"])
cand = [k for k, s in enumerate(segs) if s["floor"] == 1 and s["length"] >= 0.5 * segs[kmax]["length"]]
kref = max(cand, key=lambda k: segs[k]["length"]) if cand else kmax   # 1층이 짧으면 가장 긴 구간
for s in segs:
    s.update(th=0.0, t2=np.zeros(2), fit=1.0, err=0.0, how="기준")
ref = dens(seg_xy(segs[kref]))
order = sorted(range(len(segs)), key=lambda k: -segs[k]["length"])
done = {kref}
for k in order:
    if k in done:
        continue
    src = dens(seg_xy(segs[k])); ctr = src.mean(0)
    best = None
    for th0 in np.radians(np.arange(-15, 16, 3)):
        r = icp(src, ref, th0, ctr - R2(th0) @ ctr)
        if best is None or r[2] > best[2] + 1e-6 or (abs(r[2] - best[2]) < 1e-6 and r[3] < best[3]):
            best = r
    segs[k].update(th=best[0], t2=best[1], fit=best[2], err=best[3], how="ICP")
    done.add(k)
    if best[2] >= 0.35:
        ref = np.vstack([ref, src @ R2(best[0]).T + best[1]])
# 겹침이 적은 구간: 시간상 가까운 '믿을 만한' 구간(기준 또는 겹침 35% 이상)의 보정을 이어받음
by_time = sorted(range(len(segs)), key=lambda k: segs[k]["b"])
good = lambda k: segs[k]["how"] == "기준" or segs[k]["fit"] >= 0.35
for j, k in enumerate(by_time):
    s = segs[k]
    if s["how"] == "ICP" and s["fit"] < 0.35:
        prev_good = [x for x in by_time[:j] if good(x) or segs[x]["how"].startswith("구간")]
        next_good = [x for x in by_time[j + 1:] if good(x)]
        nb = prev_good[-1] if prev_good else next_good[0]
        # 앞 구간 끝 위치가 이어지도록: 같은 회전, 이동은 앞 구간 끝점에서 연속
        p = segs[nb]
        e_prev = p["e"] - 1 if p["b"] < s["b"] else p["b"]
        xy_prev_raw = ((P[e_prev] - p["piv"]) @ p["L"].T + p["piv"])[[0, 2]]
        xy_prev = R2(p["th"]) @ xy_prev_raw + p["t2"]
        xy_this_raw = seg_xy(s)[0] if p["b"] < s["b"] else seg_xy(s)[-1]
        s.update(th=p["th"], t2=xy_prev - R2(p["th"]) @ xy_this_raw, how=f"구간 {nb} 이어받음(겹침 {s['fit']*100:.0f}%)")


# ---------- 4. 프레임마다 변환: P' = M P + off (M = 수평회전 · 기울기, 높이는 층으로 고정)
def FH(f):   # 층 → 높이 (1층 카메라 = 0, 0층은 없음: 지하 1층 = -1층 높이)
    return (f - 1) * a.floor_h if f > 0 else f * a.floor_h


def T_of(th, t2, L, piv, h_target, h_mean):
    Rz = np.eye(3); Rz[0, 0], Rz[0, 2], Rz[2, 0], Rz[2, 2] = np.cos(th), -np.sin(th), np.sin(th), np.cos(th)
    M = Rz @ L
    off = Rz @ ((np.eye(3) - L) @ piv) + np.array([t2[0], 0.0, t2[1]])
    return M, off


Ms, offs = np.zeros((N, 3, 3)), np.zeros((N, 3))
Hn = np.zeros(N)                                         # 바로잡은 높이 (1층 카메라 = 0)
starts = np.array([s["b"] for s in segs]); ends = np.array([s["e"] for s in segs])
for i in range(N):
    ins = np.where((starts <= i) & (i < ends))[0]
    if len(ins):
        s = segs[ins[0]]
        Ms[i], offs[i] = T_of(s["th"], s["t2"], s["L"], s["piv"], 0, 0)
        Hn[i] = FH(s["floor"])
        continue
    pv = np.where(ends <= i)[0]; nx = np.where(starts > i)[0]
    kp = pv[np.argmax(ends[pv])] if len(pv) else None
    kn = nx[np.argmin(starts[nx])] if len(nx) else None
    if kp is None or kn is None:
        s = segs[kn if kp is None else kp]
        Ms[i], offs[i] = T_of(s["th"], s["t2"], s["L"], s["piv"], 0, 0)
        Hn[i] = FH(s["floor"])
        continue
    sp, sn = segs[kp], segs[kn]
    w_ = (t[i] - t[sp["e"] - 1]) / max(t[sn["b"]] - t[sp["e"] - 1], 1e-6)
    s = sp if w_ < 0.5 else sn
    Ms[i], offs[i] = T_of((1 - w_) * sp["th"] + w_ * sn["th"], (1 - w_) * sp["t2"] + w_ * sn["t2"], s["L"], s["piv"], 0, 0)
    Hn[i] = (1 - w_) * FH(sp["floor"]) + w_ * FH(sn["floor"])

Pn = np.einsum("sij,sj->si", Ms, P) + offs
Pn[:, 1] = -Hn                                            # 높이 고정 (수직 = -y)
# C' = Rd C + td 형식으로: 수평·기울기 = M G, 높이는 td 로 맞춤
Rd = np.einsum("sij,jk->sik", Ms, G)
td = Pn - np.einsum("sij,sj->si", Rd, C)
os.makedirs(f"{RUN}/loop", exist_ok=True)
np.savez(f"{RUN}/loop/loop_correction.npz", Rd=Rd, td=td)
os.makedirs(f"{RUN}/check", exist_ok=True)
np.savetxt(f"{RUN}/check/floor_labels.csv", np.column_stack([A[:, 0], t, np.nan_to_num(lab, nan=-99)]),
           delimiter=",", header="color_idx,time_s,floor(-99=계단)", fmt="%.3f")

lines = [f"경로 {tp}", f"층 높이 {a.floor_h} m, 기준 구간 {kref} ({segs[kref]['floor']:+d}층)",
         "구간 | 시간(s) | 층 | 길이 m | 기울기 펴기 ° | 회전 ° | 수평 이동 m | 기준 겹침 | 거리 중앙값 m | 방법"]
for k, s in enumerate(segs):
    lines.append(f"{k:3d} | {t[s['b']]:4.0f}-{t[s['e']-1]:4.0f} | {s['floor']:+d} | {s['length']:6.1f} | {s['tilt']:4.1f} | "
                 f"{np.degrees(s['th']):+6.1f} | {np.linalg.norm(s['t2']):5.2f} | {s['fit']*100:4.0f}% | {s['err']:.2f} | {s['how']}")
lines.append(f"바로잡기 전 같은 층 안 높이 흔들림(최대-최소): " + ", ".join(
    f"{s['floor']:+d}층 {np.ptp(-P[s['b']:s['e'], 1]):.1f} m" for s in segs))
rep = "\n".join(lines)
print(rep)
open(f"{RUN}/check/floors_report.txt", "w").write(rep + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(21, 7))
cols = {-1: "k", 1: "tab:blue", 2: "tab:orange", 3: "tab:green", 4: "tab:red", 5: "tab:purple"}
for j, (Q, ttl) in enumerate([(P, "before (top view)"), (Pn, "after (top view)")]):
    ax[j].plot(Q[:, 0], Q[:, 2], color="0.85", lw=0.6)
    for f in sorted(set(int(x) for x in lab[~np.isnan(lab)])):
        m = lab == f
        ax[j].scatter(Q[m, 0], Q[m, 2], s=0.5, c=cols.get(f, "c"), label=f"{'B1' if f < 0 else str(f) + 'F'}")
    ax[j].set_aspect("equal"); ax[j].set_title(ttl); ax[j].legend(markerscale=10, fontsize=8)
ax[2].plot(t, -P[:, 1] - np.nanmedian(-P[lab == lab[~np.isnan(lab)][0], 1]), color="0.6", lw=0.8, label="height before")
ax[2].plot(t, Hn, color="r", lw=1.2, label="height after (floor table)")
ax[2].set_xlabel("time s"); ax[2].set_ylabel("m"); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{RUN}/check/floors_before_after.png", dpi=90)
print(f"그림: {RUN}/check/floors_before_after.png")
