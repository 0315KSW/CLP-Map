"""실내 루프 클로저: 같은 곳을 다시 지나간 구간끼리 벽 모양을 맞춰서 경로의 벌어짐(드리프트)을 바로잡음

in_floors2.py는 층끼리만 맞춤 → 한 층 안에서 갔다가 돌아온 길(예: 1층 서쪽 날개)이 3 m쯤 벌어져
같은 복도가 두 줄로 생김. 여기서 그걸 바로잡음.

방법 (층 기준 좌표: 수직 = -y, 평면 = x·z)
  1) 경로를 3 m씩 조각으로 나눔. 조각마다 깊이로 벽 점(카메라 높이 -1.0~+0.6 m)을 모아 2D 지도 조각을 만듦
  2) 같은 층에서 15초 넘게 떨어져 다시 지나간 조각 쌍(5 m 안)을 찾고, 벽 지도끼리 2D ICP(점-선)로 맞춤
     → 시선 방향이 반대(갔다 돌아옴)여도 양쪽 벽은 같으니 맞출 수 있음
     → 긴 복도는 앞뒤 방향이 안 정해지므로, ICP의 정보 행렬(J^T J)을 그대로 무게로 씀 (옆·회전만 강하게)
  3) 포즈 그래프: 조각 = 마디, 이어진 조각 = 경로 이음(오차 작게), 다시 지나간 쌍 = 루프 이음 → 최소제곱(Cauchy)
  4) 조각마다 바뀐 만큼(회전·이동)을 프레임별로 시간 보간 → loop_correction.npz 에 합침 (scale_and_ply.py --loop)
처음 실행할 때 층만 맞춘 보정을 loop/loop_correction_floors.npz 로 보관하고, 다시 돌려도 그걸 기준으로 계산함.
결과: RUN/loop/loop_correction.npz, RUN/check/loops_before_after.png, RUN/check/loops_report.txt
"""
import argparse, json, os, shutil, sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import least_squares

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--chunk_m", type=float, default=3.0)
ap.add_argument("--near_m", type=float, default=5.0)
ap.add_argument("--gap_s", type=float, default=10.0)
ap.add_argument("--conf", type=float, default=1.5)
ap.add_argument("--xfloor", type=int, default=1, help="위아래 층 복도 벽도 맞춤 (2호관은 층마다 복도 배치가 같음)")
ap.add_argument("--ref", default=None, help="기준 세트 (예: 02_runs/in1_femto) — 이 세트 모든 층을 그 벽 지도에 맞춤")
ap.add_argument("--xnear", type=float, default=8.0, help="위아래 층 맞출 때 찾는 거리 (복도 길이 방향으로 밀린 층도 갈림길·끝에서 잡히게)")
a = ap.parse_args()
RUN = a.run

# ---------- 지금 경로 (층만 맞춘 보정 기준으로 다시 계산 = 몇 번 돌려도 같은 결과)
base = f"{RUN}/loop/loop_correction_floors.npz"
if not os.path.exists(base):
    shutil.copy(f"{RUN}/loop/loop_correction.npz", base)
LC = np.load(base)
P = np.load(f"{RUN}/lingbot/pred.npz", allow_pickle=False)
ext = P["extrinsic"].astype(np.float64); dl = P["depth"]; cl = P["depth_conf"]
S, H, W = dl.shape
s_use = np.loadtxt(f"{RUN}/check/scale_per_frame.csv", delimiter=",", skiprows=1)[:, 5]
Rw = ext[:, :, :3]
c_raw = -np.einsum("sji,sj->si", Rw, ext[:, :, 3])
steps = np.diff(c_raw, axis=0) * (0.5 * (s_use[1:] + s_use[:-1]))[:, None]
C0 = np.vstack([c_raw[:1] * s_use[0], c_raw[:1] * s_use[0] + np.cumsum(steps, axis=0)])
FLt = np.loadtxt(f"{RUN}/check/floor_labels.csv", delimiter=",", skiprows=1)
t, FL = FLt[:, 1], FLt[:, 2].astype(int)
assert len(t) == S, (len(t), S)
LRd, Ltd = LC["Rd"].copy(), LC["td"].copy()


def roty(deg):
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[c, 0, -s_], [0, 1.0, 0], [s_, 0, c]])            # 평면 (x, z) 회전 (수직 = y)


# 영상으로 확인한 '돌기 오류' 바로잡기: LingBot이 한 지점에서 방향을 크게 잘못 잡은 경우 (예: 밝은 창문 앞에서 돌 때)
# in_labels.json 의 "turn_fix": {"in2_femto": [[초, 각도]]} → 그 시각 이후 경로 전체를 그 지점 중심으로 돌림
# 방향(+/-)은 돌린 뒤 경로가 앞서 지나간 길과 더 잘 겹치는 쪽으로 자동 선택
lab_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "in_labels.json")
fixes = json.load(open(lab_json)).get("turn_fix", {}).get(os.path.basename(os.path.normpath(RUN)), []) if os.path.exists(lab_json) else []
RP = np.zeros((0, 2))
if a.ref and fixes:                                                   # 기준 세트 경로 (층마다 구조가 같으니 '앞서 지나간 길'처럼 씀)
    Gr_ = np.load(f"{a.ref}/geo/indoor_enu.npz")
    Er_ = float(Gr_["s"]) * np.loadtxt(f"{a.ref}/cloud/trajectory.csv", delimiter=",", skiprows=1)[:, 2:5] @ Gr_["R"].T + Gr_["t"]
    Gc_ = np.load(f"{RUN}/geo/indoor_final.npz")
    RP = ((Er_ - Gc_["t"]) @ Gc_["R"])[:, [0, 2]]
fixes = sorted(fixes)
for fi_, (t0_, deg) in enumerate(fixes):
    Cc_ = np.einsum("sij,sj->si", LRd, C0) + Ltd
    i0 = int(np.searchsorted(t, t0_)); pv = Cc_[i0].copy()
    t_end = min(t0_ + 40, fixes[fi_ + 1][0] if fi_ + 1 < len(fixes) else 1e9)
    after = (t >= t0_ + 3) & (t < t_end); before = (t < t0_ - 3) & (t > t0_ - 150) & (FL == FL[i0])
    Bq = np.vstack([Cc_[before][:, [0, 2]], RP])                     # 겹칠 대상: 앞서 이 세트가 지나간 길 + 기준 세트 경로
    tb = cKDTree(Bq)
    best_ = None
    for sg in ((1, -1) if deg else (1,)):
        R_ = roty(sg * deg)
        Pa = (Cc_[after] - pv) @ R_.T + pv
        d_ = tb.query(Pa[:, [0, 2]])[0]
        if best_ is None or np.median(d_) < best_[0]:
            best_ = (float(np.median(d_)), sg)
    R_ = roty(best_[1] * deg)
    # 돌린 뒤 남는 어긋남(돌아온 지점이 몇 m 모자람 + 몇 도 기울어짐): 돌린 구간을 앞서 지나간 길에 2D ICP로 겹침
    #  (같은 복도를 되돌아온 경우: 옆 방향·기울기는 정해지고, 복도 길이 방향은 그대로 둠)
    Pa = ((Cc_[after] - pv) @ R_.T + pv)[:, [0, 2]]
    th_, tt_ = 0.0, np.zeros(2); c0 = pv[[0, 2]]
    for md in (6, 4, 3, 2, 1.5, 1.0, 1.0, 0.8):
        c, s_ = np.cos(th_), np.sin(th_)
        Pq = (Pa - c0) @ np.array([[c, -s_], [s_, c]]).T + c0 + tt_
        d_, j_ = tb.query(Pq); m_ = d_ < md
        if m_.sum() < 20:
            break
        A_, B_ = Pa[m_] - c0, Bq[j_[m_]] - c0
        ma, mb = A_.mean(0), B_.mean(0)
        U_, _, Vt_ = np.linalg.svd((A_ - ma).T @ (B_ - mb))
        R2_ = Vt_.T @ U_.T
        if np.linalg.det(R2_) < 0:
            Vt_[-1] *= -1; R2_ = Vt_.T @ U_.T
        th_ = np.arctan2(R2_[1, 0], R2_[0, 0]); tt_ = mb - R2_ @ ma
    if abs(np.degrees(th_)) > 12 or np.linalg.norm(tt_) > 6:
        th_, tt_ = 0.0, np.zeros(2)
    c, s_ = np.cos(th_), np.sin(th_)
    Pq = (Pa - c0) @ np.array([[c, -s_], [s_, c]]).T + c0 + tt_
    after_d = float(np.median(tb.query(Pq)[0]))
    R_ = roty(np.degrees(th_)) @ R_                                   # 평면 회전 (같은 회전 방향 정의: x' = c x - s z, z' = s x + c z)
    t3_ = np.array([tt_[0], 0.0, tt_[1]])
    LRd[i0:] = np.einsum("ij,sjk->sik", R_, LRd[i0:])
    Ltd[i0:] = (Ltd[i0:] - pv) @ R_.T + pv + t3_                      # C' = R (Rd C + td - pv) + pv + t
    print(f"돌기 오류 바로잡기: {t0_:.0f}초 이후 {best_[1] * deg:+.0f}° → 앞서 지나간 길에 겹치기 {np.degrees(th_):+.1f}°, "
          f"{np.linalg.norm(tt_):.2f} m 이동 (거리 중앙값 {best_[0]:.2f} → {after_d:.2f} m)")
    best_ = (after_d, best_[1])
    if best_[0] > 3:
        print("  !!! 돌린 뒤에도 앞서 지나간 길과 안 겹침 → 시각(초)이 맞는지, 실제로 다른 복도인지 확인")
Cc = np.einsum("sij,sj->si", LRd, C0) + Ltd                            # 층 맞춘 카메라 위치
Rcw = np.einsum("sij,skj->sik", LRd, Rw)                               # 카메라→세계 회전 (= Rd Rw^T)

cal = json.load(open(f"{RUN}/calibration.json"))["CalibrationInformation"]["Cameras"]
q = {c["Purpose"]: c for c in cal}["CALIBRATION_CameraPurposePhotoVideo"]["Intrinsics"]["ModelParameters"]
Kc = np.array([[q[2] * 1920, 0, q[0] * 1920 - 0.5], [0, q[3] * 1440, q[1] * 1440 - 180 - 0.5], [0, 0, 1]])
Kt = np.array([[Kc[0, 0] * W / 1920, 0, (Kc[0, 2] + 0.5) * W / 1920 - 0.5], [0, Kc[1, 1] * H / 1080, (Kc[1, 2] + 0.5) * H / 1080 - 0.5], [0, 0, 1]])
uu, vv = np.meshgrid(np.arange(2, W, 6), np.arange(2, H, 6))
rays = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], -1) @ np.linalg.inv(Kt).T


def yaw_of(R):
    f = R[:, 2]
    return np.arctan2(f[2], f[0])


def se2(u, v, th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, u], [s, c, v], [0, 0, 1.0]])


def inv2(T):
    R = T[:2, :2]; return np.vstack([np.hstack([R.T, -R.T @ T[:2, 2:]]), [0, 0, 1]])


def par(T):
    return np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])])


TH = np.array([yaw_of(Rcw[i]) for i in range(S)])
Tpose = [se2(Cc[i, 0], Cc[i, 2], TH[i]) for i in range(S)]           # 평면 (x, z, 방향)

# ---------- 1. 조각 나누기
chunks = []; cur = [0]; acc = 0.0
for i in range(1, S):
    same = FL[i] == FL[cur[0]]
    acc += np.linalg.norm(Cc[i, [0, 2]] - Cc[i - 1, [0, 2]])
    if acc >= a.chunk_m or not same or t[i] - t[i - 1] > 1.0:
        chunks.append(cur); cur = []; acc = 0.0
    cur.append(i)
chunks.append(cur)
nodes = []
for ch in chunks:
    k = ch[len(ch) // 2]
    nodes.append(dict(fr=ch, a=k, floor=int(np.bincount(np.clip(FL[ch], -99, 99) + 99).argmax()) - 99, t=t[k]))
print(f"{os.path.basename(RUN)}: {S}프레임 → 조각 {len(nodes)}개 ({a.chunk_m} m씩)")


def submap(nd):
    """조각의 벽 점 (조각 기준 좌표 2D)"""
    k = nd["a"]; Ti = inv2(Tpose[k]); hc = -Cc[k, 1]
    out = []
    for i in nd["fr"][::2]:
        d = dl[i, vv, uu].ravel() * s_use[i]; m = (cl[i, vv, uu].ravel() > a.conf) & (d > 0.3) & (d < 8)
        X = (rays[m] * d[m][:, None]) @ Rcw[i].T + Cc[i]
        h = -X[:, 1]
        X = X[(h > hc - 1.0) & (h < hc + 0.6)]
        if len(X):
            out.append(X[:, [0, 2]])
    if not out:
        return np.zeros((0, 2))
    Q = np.concatenate(out)
    Q = Q @ Ti[:2, :2].T + Ti[:2, 2]
    key = np.floor(Q / 0.05).astype(np.int64)
    _, f_ = np.unique(key[:, 0] * 1000003 + key[:, 1], return_index=True)
    return Q[f_]


def normals(Q, tree):
    _, nb = tree.query(Q, k=8)
    Z = Q[nb] - Q[nb].mean(1, keepdims=True)
    w_, V = np.linalg.eigh(np.einsum("nki,nkj->nij", Z, Z))
    Nn = V[:, :, 0]
    Nn = Nn * np.where((Nn * -Q).sum(1) < 0, -1.0, 1.0)[:, None]      # 법선을 카메라(조각 원점) 쪽으로 → 왼쪽 벽과 오른쪽 벽을 구분
    return Nn, w_[:, 0] < 0.25 * w_[:, 1]                             # 법선, 선처럼 생긴 곳만


SM = {}


def get_sm(k):
    if k not in SM:
        Q = submap(nodes[k])
        tr = cKDTree(Q) if len(Q) > 20 else None
        Nn, ok = normals(Q, tr) if tr is not None else (None, None)
        SM[k] = (Q, tr, Nn, ok)
    return SM[k]


def S_(x):
    """조각 번호 또는 (점, 트리, 법선, 선 여부) 묶음"""
    return get_sm(x) if isinstance(x, (int, np.integer)) else x


def shape_ok(k):
    """갈림길·막다른 끝·모서리처럼 두 방향 벽이 다 있는 조각인지 (긴 일자 복도는 앞뒤로 미끄러져서 크게 옮기는 맞춤에 못 씀)"""
    Q, tr, Nn, ok = S_(k)
    if tr is None or ok.sum() < 100:
        return False
    n = Nn[ok]; ang = np.arctan2(n[:, 1], n[:, 0])
    dom = np.angle(np.exp(2j * ang).mean()) / 2
    perp = np.abs(np.cos(ang - dom)) < 0.5
    return perp.mean() > 0.15


def near_frac(ka, kb, T, tol=0.35):
    """b 점 중 같은 쪽 벽의 a 점이 tol 안에 있는 비율 (넓게 찾을 때 0.5 m 간격이라 느슨하게)"""
    Qa, tra, Na, _ = S_(ka); Qb, _, Nb, _ = S_(kb)
    if tra is None or len(Qb) < 150:
        return 0.0
    dd, j = tra.query(Qb @ T[:2, :2].T + T[:2, 2], distance_upper_bound=tol)
    m = np.isfinite(dd)
    m[m] &= ((Nb[m] @ T[:2, :2].T) * Na[j[m]]).sum(1) > 0.5
    return float(m.mean())


def coarse(ka, kb, T0, rng_m, uniq=1.3):
    """처음 위치에서 ±rng_m 안을 0.5 m 간격으로 옮겨 보며 가장 잘 겹치는 곳 (두 번째로 좋은 곳보다 확실히 좋아야)"""
    sc = []
    for dx in np.arange(-rng_m, rng_m + 0.01, 0.5):
        for dy in np.arange(-rng_m, rng_m + 0.01, 0.5):
            T = se2(dx, dy, 0) @ T0
            sc.append((near_frac(ka, kb, T), dx, dy))
    sc.sort(reverse=True)
    b = sc[0]
    sec = next((c for c in sc[1:] if np.hypot(c[1] - b[1], c[2] - b[2]) > 1.5), (0, 0, 0))
    if b[0] <= 0 or b[0] < uniq * sec[0]:
        return None
    return se2(b[1], b[2], 0) @ T0


def icp(ka, kb, T0, r0=0.6):
    """b 조각 점을 a 조각 좌표로: 점-선 ICP. 결과 T(3x3), 맞은 비율, 정보 행렬(3x3)"""
    Qa, tra, Na, oka = S_(ka); Qb, _, Nb, _ = S_(kb)
    if tra is None or len(Qb) < 300:
        return None
    T = T0.copy()
    for it in range(30 if r0 <= 0.6 else 40):
        Pb = Qb @ T[:2, :2].T + T[:2, 2]
        dd, j = tra.query(Pb, distance_upper_bound=(r0 if it < 8 else 0.6) if it < (10 if r0 <= 0.6 else 18) else 0.25)
        m = np.isfinite(dd)
        m[m] &= oka[j[m]]
        m[m] &= ((Nb[m] @ T[:2, :2].T) * Na[j[m]]).sum(1) > 0.5          # 같은 쪽 벽끼리만 (복도 폭만큼 건너뛰는 것 막기)
        if m.sum() < 100:
            return None
        n = Na[j[m]]; p = Pb[m]; qq = Qa[j[m]]
        r = ((p - qq) * n).sum(1)
        J = np.column_stack([n[:, 0], n[:, 1], -p[:, 1] * n[:, 0] + p[:, 0] * n[:, 1]])
        w = 1.0 / (1.0 + (r / 0.05) ** 2)
        Hm = (J * w[:, None]).T @ J + np.eye(3) * 1e-6
        x = -np.linalg.solve(Hm, (J * w[:, None]).T @ r)
        T = se2(x[0], x[1], x[2]) @ T                                  # 왼쪽에서 작은 회전·이동
        if np.abs(x).max() < 1e-4:
            break
    fit, ov, nov = overlap_fit(ka, kb, T)
    return T, fit, ov, nov, Hm / 0.05 ** 2 * min(1.0, 300.0 / m.sum())   # 정보 행렬 (점이 많아도 너무 믿지 않게)


def overlap_fit(ka, kb, T):
    """b 점 중 a 지도와 겹치는 곳(0.5 m 안)의 비율, 그중 10 cm 안에 맞는 비율
    (반대 방향으로 지나가면 앞쪽 멀리 보이는 곳은 서로 안 겹침 → 겹치는 곳만 보고 판단)"""
    Qa, tra, Na, _ = S_(ka); Qb, _, Nb, _ = S_(kb)
    if tra is None or len(Qb) == 0 or Nb is None:
        return 0.0, 0.0, 0
    dd, j = tra.query(Qb @ T[:2, :2].T + T[:2, 2])
    dd = np.where(((Nb @ T[:2, :2].T) * Na[j]).sum(1) > 0.5, dd, np.inf)   # 반대쪽 벽에 맞은 건 안 맞은 것으로
    o = dd < 0.5
    return (float((dd[o] < 0.10).mean()) if o.sum() else 0.0), float(o.mean()), int(o.sum())


# ---------- 2. 다시 지나간 쌍 찾고 맞추기
ctr = np.array([Cc[nd["a"]][[0, 2]] for nd in nodes])
tr_c = cKDTree(ctr)
loops = []; tried = 0; pairs = []
for ka, nd in enumerate(nodes):
    if nd["floor"] == -99:
        continue
    near = [kb for kb in tr_c.query_ball_point(ctr[ka], a.near_m) if kb > ka and nodes[kb]["floor"] != -99]
    same = sorted([kb for kb in near if nodes[kb]["floor"] == nd["floor"] and abs(nodes[kb]["t"] - nd["t"]) > a.gap_s],
                  key=lambda kb: np.linalg.norm(ctr[kb] - ctr[ka]))[:6]
    other = sorted([kb for kb in tr_c.query_ball_point(ctr[ka], 4.0) if kb > ka and nodes[kb]["floor"] not in (-99, nd["floor"])],
                   key=lambda kb: np.linalg.norm(ctr[kb] - ctr[ka]))[:2] if a.xfloor else []
    for kb in same + other:
        xf = kb in other
        if not xf:
            pairs.append((ka, kb))
        tried += 1
        T0 = inv2(Tpose[nd["a"]]) @ Tpose[nodes[kb]["a"]]
        r = icp(ka, kb, T0)                                             # 같은 세트 안: 지금 위치 근처만 (넓게 찾으면 반복되는 문·복도에 잘못 붙음)
        if r is None:
            continue
        T, fit, ov, nov, Hi = r
        dlt = par(inv2(T0) @ T)
        ok = (fit > (0.70 if xf else 0.60)) and ov > (0.35 if xf else 0.25) and nov > 150
        ev = np.linalg.eigvalsh(Hi)
        if np.linalg.norm(dlt[:2]) > 3.0:                               # 크게 옮기는 맞춤은 갈림길·막다른 끝처럼 모양이 확실할 때만
            ok = ok and ev[0] / ev[-1] > 2e-3
        if ok and np.linalg.norm(dlt[:2]) < 3.5 and abs(np.degrees(dlt[2])) < 15:
            loops.append((ka, kb, T, Hi * (0.3 if xf else 1.0), fit, dlt, xf))
print(f"다시 지나간 쌍 {tried}개 시도 → 맞은 쌍 {len(loops)}개 (같은 층 {sum(1 for l in loops if not l[6])}, 위아래 층 벽 {sum(1 for l in loops if l[6])})")

def stair_segs(lab):
    idx = np.flatnonzero(lab == -99)
    return [g_ for g_ in np.split(idx, np.flatnonzero(np.diff(idx) > 3) + 1) if len(g_) >= 15]


# ---------- 2b. 기준 세트 지도(in1)에 맞추기: 층마다 구조가 같으니, 이 세트의 모든 층 조각을 기준 세트의 벽 지도에 맞춤
refc = []
stair_anc = []
if a.ref:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ply_io import read_ply
    Gr = np.load(f"{a.ref}/geo/indoor_enu.npz"); sr = float(Gr["s"])
    V = read_ply(f"{a.ref}/cloud/map_scaled.ply", mmap=True)
    Pr = np.stack([np.asarray(V["x"][::3]), np.asarray(V["y"][::3]), np.asarray(V["z"][::3])], 1).astype(np.float64)
    Er = sr * Pr @ Gr["R"].T + Gr["t"]
    Cr = sr * np.loadtxt(f"{a.ref}/cloud/trajectory.csv", delimiter=",", skiprows=1)[:, 2:5] @ Gr["R"].T + Gr["t"]
    dcam, jc = cKDTree(Cr).query(Er)
    band = (dcam < 8) & (Er[:, 2] > Cr[jc, 2] - 1.0) & (Er[:, 2] < Cr[jc, 2] + 0.6)    # 카메라 높이 -1.0~+0.6 m = 벽
    Er, cam_e = Er[band], Cr[jc[band]]
    Gc = np.load(f"{RUN}/geo/indoor_final.npz")                        # 이 세트의 지난번 지도 좌표 변환
    to_loc = lambda X: ((X - Gc["t"]) @ Gc["R"])[:, [0, 2]]            # ENU → 이 세트 평면 (x, z)
    Q = to_loc(Er); Qc = to_loc(cam_e)
    key = np.floor(Q / 0.05).astype(np.int64)
    _, f_ = np.unique(key[:, 0] * 1000003 + key[:, 1], return_index=True)
    Q, Qc = Q[f_], Qc[f_]
    trr = cKDTree(Q)
    _, nb = trr.query(Q, k=8)
    Z = Q[nb] - Q[nb].mean(1, keepdims=True)
    w_, V_ = np.linalg.eigh(np.einsum("nki,nkj->nij", Z, Z))
    Nr = V_[:, :, 0]; Nr = Nr * np.where((Nr * (Qc - Q)).sum(1) < 0, -1.0, 1.0)[:, None]   # 법선을 그 벽을 본 카메라 쪽으로
    REF = (Q, trr, Nr, w_[:, 0] < 0.25 * w_[:, 1])
    print(f"기준 세트 벽 지도: {len(Q):,}점 ({os.path.basename(os.path.normpath(a.ref))})")
    st = {}
    for k, nd in enumerate(nodes):
        if nd["floor"] == -99:
            continue
        T0 = Tpose[nd["a"]]
        src = get_sm(k)
        if src[1] is None:
            continue
        c_ = st.setdefault(nd["floor"], [0, 0, 0, 0])                  # 조각, 갈림길·끝, 넓게 찾기 성공, 맞춤
        c_[0] += 1
        T0c = T0
        if shape_ok(k):
            c_[1] += 1
            Tc = coarse(REF, k, T0, 5.5, uniq=1.15)
            if Tc is not None:
                T0c = Tc; c_[2] += 1
        r = icp(REF, k, T0c, r0=1.5)                                   # 같은 쪽 벽끼리만 맞추니 1.5 m부터 찾아도 반대쪽 벽에 안 붙음
        if r is None:
            continue
        T, fit, ov, nov, Hi = r
        dlt = par(T @ inv2(T0))
        ev = np.linalg.eigvalsh(Hi)
        ok = fit > 0.6 and ov > 0.3 and nov > 150 and np.linalg.norm(dlt[:2]) < 6 and abs(np.degrees(dlt[2])) < 15
        if np.linalg.norm(dlt[:2]) > 3.0:
            ok = ok and ev[0] / ev[-1] > 2e-3
        if ok:
            refc.append((k, T, Hi * 0.5, dlt)); c_[3] += 1
    print(f"기준 세트 지도에 맞춘 조각 {len(refc)}개 / {sum(1 for nd in nodes if nd['floor'] != -99)}개")
    for f, c_ in sorted(st.items()):
        print(f"  {'B1' if f < 0 else str(f) + '층'}: 조각 {c_[0]}, 갈림길·끝 {c_[1]}, 넓게 찾아 잡음 {c_[2]}, 기준에 맞춤 {c_[3]}")

    # 계단 = 층을 꿰는 수직 통로 (2호관: 서쪽·가운데·동쪽 3곳) → 같은 계단 구역을 지난 구간은 평면 위치(중심)가 같아야 함
    #  복도 길이 방향으로 밀린 층을 잡아 주는 기준점. 기준 세트에 그 계단이 있으면 그 위치로, 없으면 이 세트 안에서 서로 같게
    FLr = np.loadtxt(f"{a.ref}/check/floor_labels.csv", delimiter=",", skiprows=1)[:, 2].astype(int)
    ref_st = [to_loc(Cr[g_]).mean(0) for g_ in stair_segs(FLr)]
    my_st = []
    for g_ in stair_segs(FL):
        ks = sorted(set(k for k, nd in enumerate(nodes) if nd["floor"] == -99 and nd["a"] in set(g_.tolist())))
        if ks:
            my_st.append((Cc[g_][:, [0, 2]].mean(0), ks, g_))
    pts = [p for p in ref_st] + [m_[0] for m_ in my_st]
    zone = list(range(len(pts)))                                       # 9 m 안이면 같은 계단 구역 (구역끼리는 25 m 넘게 떨어짐)
    for i in range(len(pts)):
        for j in range(i):
            if np.linalg.norm(pts[i] - pts[j]) < 9.0:
                zi, zj = zone[i], zone[j]
                zone = [zj if z == zi else z for z in zone]
    nr_ = len(ref_st)
    zs = sorted(set(zone))
    print(f"  계단 구역 {len(zs)}곳 (기준 세트 계단 구간 {nr_}개, 이 세트 {len(my_st)}개)")
    for z in zs:
        rp = [pts[i] for i in range(nr_) if zone[i] == z]
        mine = [my_st[i - nr_] for i in range(nr_, len(pts)) if zone[i] == z]
        if not mine:
            continue
        tgt = np.mean(rp, 0) if rp else np.mean([m_[0] for m_ in mine], 0)
        for cen, ks, g_ in mine:
            for k in ks:
                stair_anc.append((k, tgt - cen))
            print(f"    구역 {zs.index(z) + 1}: {t[g_[0]]:.0f}~{t[g_[-1]]:.0f}초 계단: {np.linalg.norm(tgt - cen):.1f} m 차이 → 맞춤"
                  f" ({'기준 세트 계단' if rp else '이 세트 계단끼리'})")

# ---------- 3. 포즈 그래프
N = len(nodes)
X0 = np.array([par(Tpose[nd["a"]]) for nd in nodes])
stair_tg = [(k, X0[k][:2] + off) for k, off in stair_anc]               # 계단 조각이 가야 할 평면 위치
odo = []
for k in range(N - 1):
    Tm = inv2(Tpose[nodes[k]["a"]]) @ Tpose[nodes[k + 1]["a"]]
    L = np.linalg.norm(Tm[:2, 2])
    sig = np.array([0.03 + 0.02 * L, 0.03 + 0.02 * L, np.radians(0.3 + 0.2 * L)])
    odo.append((k, k + 1, Tm, np.diag(1 / sig)))
lp = []
for ka, kb, T, Hi, fit, _, _ in loops:
    w_, V = np.linalg.eigh(Hi)
    w_ = np.where(w_ < 1e-3 * w_.max(), w_.max() * 1e-7, w_)          # 긴 복도처럼 안 정해지는 방향은 아예 믿지 않음
    lp.append((ka, kb, T, (V * np.sqrt(w_)).T))                    # 정보 행렬의 제곱근 (앞뒤로 미끄러지는 방향은 약하게)


# 건물 축: 걷는 방향(조각 사이) 각도를 90°로 접어 가장 많은 방향 → 복도 구간은 축과 나란하도록 약하게 당김
# (갔다가 돌아온 길은 루프로 서로 맞지만, 두 길이 '같이' 휜 것은 루프로는 못 고침 → 이걸로 곧게)
mv = np.diff(X0[:, :2], axis=0); ml = np.linalg.norm(mv, axis=1); ang = np.arctan2(mv[:, 1], mv[:, 0])
hb = np.histogram(np.mod(ang[ml > 1.5], np.pi / 2), bins=180, range=(0, np.pi / 2), weights=ml[ml > 1.5])[0]
AX = (np.argmax(np.convolve(np.r_[hb[-3:], hb, hb[:3]], np.ones(7), "valid")) + 0.5) * (np.pi / 2) / 180
straight = []
for k in range(N - 1):
    if ml[k] > 1.5 and nodes[k]["floor"] != -99 and nodes[k]["floor"] == nodes[k + 1]["floor"]:
        dv_ = np.angle(np.exp(1j * (ang[k] - AX) * 4)) / 4
        if abs(dv_) < np.radians(10):
            straight.append((k, ang[k] - dv_))
print(f"건물 축 {np.degrees(AX):.1f}°, 축과 나란한 걸음 {len(straight)}/{N - 1}")


rc = []
for k, T, Hi, _ in refc:
    w_, V = np.linalg.eigh(Hi)
    w_ = np.where(w_ < 1e-3 * w_.max(), w_.max() * 1e-7, w_)
    rc.append((k, T, (V * np.sqrt(w_)).T))


def rel_err_l(xa, xb, Tm):
    """루프용: 오차를 a 조각 좌표(ICP가 정보 행렬을 구한 좌표)로 → (a⁻¹ b) Tm⁻¹"""
    return par(inv2(se2(*xa)) @ se2(*xb) @ inv2(Tm))


def rel_err(xa, xb, Tm):
    Ta = se2(*xa); Tb = se2(*xb)
    E = inv2(Tm) @ inv2(Ta) @ Tb
    return par(E)


def resid(xf):
    x = xf.reshape(N, 3)
    r = [(x[0] - X0[0]) * (1.0 if (rc or stair_tg) else 1e3)]
    for ka, kb, Tm, Wm in odo:
        r.append(Wm @ rel_err(x[ka], x[kb], Tm))
    for ka, kb, Tm, Wm in lp:
        r.append(Wm @ rel_err_l(x[ka], x[kb], Tm))
    for k, Tm, Wm in rc:
        r.append(Wm @ par(se2(*x[k]) @ inv2(Tm)))
    for k, tg in stair_tg:
        r.append((x[k, :2] - tg) / 0.4)
    if straight:
        ks = np.array([k for k, _ in straight]); tg = np.array([g_ for _, g_ in straight])
        d_ = x[ks + 1, :2] - x[ks, :2]
        r.append(np.angle(np.exp(1j * (np.arctan2(d_[:, 1], d_[:, 0]) - tg))) / np.radians(4.0))
    return np.concatenate(r)


if lp or rc or stair_tg:
    from scipy.sparse import lil_matrix
    nr = 3 + 3 * len(odo) + 3 * len(lp) + 3 * len(rc) + 2 * len(stair_tg) + len(straight)
    Js = lil_matrix((nr, 3 * N), dtype=int)
    Js[0:3, 0:3] = 1
    row = 3
    for ka, kb, _, _ in odo + lp:
        Js[row:row + 3, 3 * ka:3 * ka + 3] = 1; Js[row:row + 3, 3 * kb:3 * kb + 3] = 1; row += 3
    for k, _, _ in rc:
        Js[row:row + 3, 3 * k:3 * k + 3] = 1; row += 3
    for k, _ in stair_tg:
        Js[row:row + 2, 3 * k:3 * k + 2] = 1; row += 2
    for k, _ in straight:
        Js[row, 3 * k:3 * k + 2] = 1; Js[row, 3 * k + 3:3 * k + 5] = 1; row += 1
    e0 = resid(X0.ravel())
    sol = least_squares(resid, X0.ravel(), jac_sparsity=Js, loss="linear", max_nfev=100, x_scale="jac")    # 먼저 다 믿고 크게 당김
    sol = least_squares(resid, sol.x, jac_sparsity=Js, loss="cauchy", f_scale=3.0, max_nfev=200, x_scale="jac")  # 안 맞는 루프는 덜 믿게
    X = sol.x.reshape(N, 3)
    print(f"포즈 그래프: 오차 {np.sum(e0 ** 2):.0f} → {np.sum(sol.fun ** 2):.0f}")
else:
    X = X0.copy()
    print("루프 없음 → 그대로")

# ---------- 4. 프레임별 보정 (조각 사이는 시간 보간) → loop_correction.npz
D = np.array([par(se2(*X[k]) @ inv2(se2(*X0[k]))) for k in range(N)])   # 조각마다 세계 기준 바뀐 만큼
D[:, 2] = np.unwrap(D[:, 2])
anc = np.array([nd["a"] for nd in nodes])
fr = np.arange(S)
du = np.interp(fr, anc, D[:, 0]); dv = np.interp(fr, anc, D[:, 1]); dth = np.interp(fr, anc, D[:, 2])
c, s = np.cos(dth), np.sin(dth)
R3 = np.zeros((S, 3, 3)); R3[:, 0, 0] = c; R3[:, 0, 2] = -s; R3[:, 1, 1] = 1; R3[:, 2, 0] = s; R3[:, 2, 2] = c
t3 = np.stack([du, np.zeros(S), dv], 1)
Rd2 = np.einsum("sij,sjk->sik", R3, LRd)
td2 = np.einsum("sij,sj->si", R3, Ltd) + t3
np.savez(f"{RUN}/loop/loop_correction.npz", Rd=Rd2, td=td2)
Cn = np.einsum("sij,sj->si", Rd2, C0) + td2

# ---------- 보고
moved = np.linalg.norm(Cn[:, [0, 2]] - Cc[:, [0, 2]], axis=1)
lines = [f"{os.path.basename(RUN)}: 조각 {N}개 ({a.chunk_m} m), 다시 지나간 쌍 시도 {tried}, 맞은 쌍 {len(loops)}",
         f"프레임 위치가 옮겨진 거리: 중앙값 {np.median(moved):.2f} m, 최대 {moved.max():.2f} m, 회전 최대 {np.degrees(np.abs(dth).max()):.1f}°"]
def consist(prs, Xs):
    """다시 지나간 조각 쌍 전부(맞추기 실패한 쌍 포함)에서, 고친 자세 그대로 겹쳐 봤을 때 벽이 10 cm 안에 맞는 비율"""
    v = [overlap_fit(ka, kb, inv2(se2(*Xs[ka])) @ se2(*Xs[kb])) for ka, kb in prs]
    v = [f_ for f_, o_, n_ in v if n_ > 150]
    return (np.mean(v) * 100 if v else float("nan")), len(v)


worse = []
for f in sorted(set(nd["floor"] for nd in nodes)):
    if f == -99:
        continue
    pf = [p_ for p_ in pairs if nodes[p_[0]]["floor"] == f]
    if not pf:
        continue
    b_, n_ = consist(pf, X0); a_, _ = consist(pf, X)
    nl = sum(1 for l in loops if nodes[l[0]]["floor"] == f and not l[6])
    nx = sum(1 for l in loops if l[6] and f in (nodes[l[0]]["floor"], nodes[l[1]]["floor"]))
    lines.append(f"  {'B1' if f < 0 else str(f) + '층'}: 루프 {nl}개 + 위아래 층 {nx}개 / 다시 지나간 곳 {n_}쌍의 벽이 10 cm 안에 겹치는 비율 {b_:.0f}% → {a_:.0f}%")
    if a_ < b_ - 2:
        worse.append(f)
if worse:
    lines.append(f"  !!! 나빠진 층: {worse} → 그 층은 확인 필요")
rep = "\n".join(lines)
print(rep)
open(f"{RUN}/check/loops_report.txt", "w").write(rep + "\n")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fls = sorted(set(int(x) for x in FL if x != -99))
fig, ax = plt.subplots(len(fls), 2, figsize=(16, 6 * len(fls)), squeeze=False)
for r_, f in enumerate(fls):
    m = FL == f
    for j, (Q, ttl) in enumerate([(Cc, "before"), (Cn, "after")]):
        ax[r_, j].plot(Q[m, 0], Q[m, 2], ".", ms=0.8, color="r")
        for ka, kb, *_r in loops:
            if nodes[ka]["floor"] == f:
                pa, pb = Q[nodes[ka]["a"]], Q[nodes[kb]["a"]]
                ax[r_, j].plot([pa[0], pb[0]], [pa[2], pb[2]], "-", color="tab:green" if _r[4] else "tab:blue", lw=1.5, alpha=0.9)
        ax[r_, j].set_aspect("equal"); ax[r_, j].set_title(f"{'B1' if f < 0 else str(f) + 'F'} {ttl} (blue = loop pairs)")
plt.tight_layout(); plt.savefig(f"{RUN}/check/loops_before_after.png", dpi=80)
print(f"그림: {RUN}/check/loops_before_after.png")
