"""2호관 실내 시점 고르기 1단계 (AI 없음): 기하 점수 + 공동 가시성으로 '보여줄 시점'을 고르고, 일정 간격 방식과 비교

교수님 면담(12/2) 기준
  - 직선 복도는 느슨하게, 갈림길·코너·계단 입구에는 반드시 시점이 있어야 함 (기하 점수)
  - 같은 것을 여러 시점이 보고 있으면 지우고 하나만 남김 (ORB-SLAM 키프레임 정리: 점의 90%를 다른 시점 3개 이상이 보면 지움)
  - 관심 대상(문·창문 등)은 여러 각도에서 → --interest 로 가중치 (다음 단계)

입력
  --merged 03_merged_in (indoor_enu.ply: ENU, z 위)
  --runs   02_runs/in1_femto 02_runs/in2_femto (geo/trajectory_final.csv, check/floor_labels.csv)
방법
  1) 점구름 → 0.1 m 복셀 (점 2개 이상 = 막힘)
  2) 후보 시점: 층 구간 경로에서 1초마다
  3) 가시성: 후보 위치(카메라 높이)에서 전 방향 4000개 광선을 쏴서 처음 맞는 복셀 = 그 시점에서 보이는 것 (360 카메라와 같음)
  4) 층 평면도: 바닥+0.3~1.8 m 점 = 벽, 경로 주변 빈 공간 → 뼈대(가는 선) → 갈림길(가지 3개 이상)·막다른 끝·코너, 계단 입구는 층 표에서
  5) 우리 방식: 노드마다 가장 가까운 시점 반드시 → 새로 보이는 복셀이 가장 많은 시점을 차례로 추가(전체의 95%까지) → 공동 가시성으로 겹치는 시점 지우기
  6) 비교: 경로를 따라 1·2·3·5 m 간격으로 고른 시점
결과 (--out)
  views_ours.json, views_uniform_<d>m.json, metrics.txt, metrics.csv, floor_<층>.png
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_io import read_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--merged", required=True)
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--vox", type=float, default=0.1)
ap.add_argument("--step_s", type=float, default=1.0, help="후보 시점 간격(초)")
ap.add_argument("--stair_step_s", type=float, default=0.5, help="계단 후보 간격(초)")
ap.add_argument("--stair_gap", type=float, default=3.0, help="계단에서 고른 시점 사이 경로 거리 최대(m) — 층 사이가 끊기지 않게")
ap.add_argument("--landing_deg", type=float, default=100.0, help="계단에서 앞뒤 1.5초 방향이 이만큼 바뀌면 층참")
ap.add_argument("--rays", type=int, default=4000)
ap.add_argument("--max_range", type=float, default=20.0)
ap.add_argument("--good_range", type=float, default=10.0, help="이 거리 안에서 보인 것만 '잘 보임'으로 셈")
ap.add_argument("--cov_vox", type=float, default=0.5, help="덮는 비율을 셀 때 단위(m) — 0.1 m 복셀을 묶음")
ap.add_argument("--floor_h", type=float, default=4.0)
ap.add_argument("--cam_h", type=float, default=1.5)
ap.add_argument("--target", type=float, default=0.95, help="우리 방식이 덮을 비율")
ap.add_argument("--min_gain", type=int, default=3, help="새로 보이는 단위가 이보다 적으면 그만 추가")
ap.add_argument("--node_r", type=float, default=2.0, help="노드에서 이 거리 안에 시점이 있으면 덮음 (이 거리 안에 후보가 없는 노드는 셈에서 뺌)")
ap.add_argument("--prune", type=float, default=3.0, help="이보다 짧은 잔가지는 지움(m)")
ap.add_argument("--merge", type=float, default=3.0, help="이 거리 안 갈림길은 하나로(m)")
ap.add_argument("--uniform", default="1,2,3,5", help="비교용 일정 간격(m)")
ap.add_argument("--labels", default=None, help="라벨 이름표 json (seg_label.py, ADE20K) — 점구름에 label이 있으면 문·창문 등을 관심 대상으로")
ap.add_argument("--w_interest", type=float, default=5.0, help="관심 대상 단위의 가중치 (보통 1)")
ap.add_argument("--int_min", type=int, default=80, help="0.5 m 단위 안에 관심 라벨 점이 이만큼 있어야 관심 대상")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
t0 = time.time()

try:
    import torch
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    torch = None
    DEV = "numpy"
print(f"계산 장치: {DEV}", flush=True)


def FH(f):
    return (f - 1) * a.floor_h if f > 0 else f * a.floor_h


SG = 100          # 계단 구간 번호 = 100 + k (층 번호와 안 겹치게)
STAIRS = {}       # 100+k → dict(run, a, b)


def gname(f):
    if f >= SG:
        st = STAIRS[f]
        return f"계단{f - SG + 1}({fname(st['a'])}→{fname(st['b'])})"
    return fname(f)


def fname(f):
    return "B1" if f < 0 else f"{f}층"


# ---------- 1. 복셀
v = read_ply(f"{a.merged}/indoor_enu.ply")
P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
LB = np.array(v["label"]) if "label" in v.dtype.names else None
del v
lo = P.min(0) - 1.0
ijk = np.floor((P - lo) / a.vox).astype(np.int32)
dims = ijk.max(0) + 2
lin = (ijk[:, 0].astype(np.int64) * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
u, cnt = np.unique(lin, return_counts=True)
occ_ids = u[cnt >= 2]
print(f"점 {len(P):,}개 → 복셀 {len(u):,}개, 막힌 복셀 {len(occ_ids):,}개, 격자 {dims.tolist()}", flush=True)
if torch is not None:
    occ = torch.zeros(int(np.prod(dims)), dtype=torch.bool, device=DEV)
    occ[torch.from_numpy(occ_ids).to(DEV)] = True
else:
    occ = np.zeros(int(np.prod(dims)), bool); occ[occ_ids] = True

# ---------- 2. 후보 시점
from scipy import ndimage as ndi  # noqa: E402
cands = []
STAIR = []
SNODES = []    # 계단 구간 노드 (입구·층참)
TRAJ = []      # 층 구간 전체 경로 (E, N, 층): 평면도의 걸어간 곳
for run in a.runs:
    name = os.path.basename(os.path.normpath(run))
    T = np.loadtxt(f"{run}/geo/trajectory_final.csv", delimiter=",", skiprows=1)
    FLr = np.loadtxt(f"{run}/check/floor_labels.csv", delimiter=",", skiprows=1)[:, 2].astype(int)
    tt = T[:, 1]
    okf = FLr != -99
    TRAJ.append(np.c_[T[okf, 2], T[okf, 3], FLr[okf]])
    last = -1e9
    # 계단 구간: 층 사이를 잇는 후보 (높이는 경로의 보간값), 층참(꺾이는 곳)은 노드
    st = (FLr == -99).astype(int)
    edg = np.flatnonzero(np.diff(np.r_[0, st, 0]))
    for s0, s1 in zip(edg[::2], edg[1::2]):
        fa = int(FLr[s0 - 1]) if s0 > 0 else None
        fb = int(FLr[s1]) if s1 < len(FLr) else None
        if fa is None or fb is None or fa == fb:
            continue
        key = SG + len(STAIRS)
        STAIRS[key] = dict(run=name, a=fa, b=fb)
        lastc = -1e9
        for i in range(s0 - 1, s1 + 1):                   # 양 끝 층 프레임 하나씩 포함 (입구)
            if tt[i] - lastc >= a.stair_step_s or i in (s0 - 1, s1):
                cands.append(dict(run=name, idx=int(T[i, 0]), t=float(tt[i]), floor=key, E=float(T[i, 2]),
                                  N=float(T[i, 3]), U=float(T[i, 4])))
                lastc = tt[i]
        for i, kind in ((s0 - 1, "계단 입구"), (s1, "계단 입구")):
            SNODES.append(dict(kind=kind, E=float(T[i, 2]), N=float(T[i, 3]), U=float(T[i, 4]), floor=key))
        ang = np.zeros(s1 - s0)
        for jj, i in enumerate(range(s0, s1)):
            i0 = np.searchsorted(tt, tt[i] - 1.5); i1 = min(np.searchsorted(tt, tt[i] + 1.5), len(tt) - 1)
            v1 = T[i, 2:4] - T[i0, 2:4]; v2 = T[i1, 2:4] - T[i, 2:4]
            if np.linalg.norm(v1) > 0.5 and np.linalg.norm(v2) > 0.5:
                ang[jj] = np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1)))
        lab_, nl_ = ndi.label(ang > a.landing_deg)
        for q in range(1, nl_ + 1):
            jj = np.flatnonzero(lab_ == q); j = s0 + jj[np.argmax(ang[jj])]
            SNODES.append(dict(kind="층참", E=float(T[j, 2]), N=float(T[j, 3]), U=float(T[j, 4]), floor=key))
    for i in range(len(T)):
        if FLr[i] == -99:
            continue
        if tt[i] - last >= a.step_s:
            f = int(FLr[i])
            pos = np.array([T[i, 2], T[i, 3], FH(f) + a.cam_h])     # 높이는 층으로 고정
            cands.append(dict(run=name, idx=int(T[i, 0]), t=float(tt[i]), floor=f, E=float(pos[0]), N=float(pos[1]),
                              U=float(pos[2])))
            last = tt[i]
    # 계단 입구 노드: 층 구간 ↔ 계단이 바뀌는 곳
    for i in range(1, len(FLr)):
        if (FLr[i - 1] == -99) != (FLr[i] == -99):
            j = i - 1 if FLr[i] == -99 else i            # 층 쪽 프레임
            STAIR.append(dict(floor=int(FLr[j]), E=float(T[j, 2]), N=float(T[j, 3]), run=name, t=float(tt[j])))
ns_ = sum(1 for c in cands if c["floor"] >= SG)
print(f"후보 시점 {len(cands)}개 (층 {len(cands) - ns_}개 {a.step_s:g}초마다, 계단 {len(STAIRS)}구간 {ns_}개 {a.stair_step_s:g}초마다), "
      f"층 쪽 계단 입구 {len(STAIR)}곳, 층참 {sum(1 for n_ in SNODES if n_['kind'] == '층참')}곳", flush=True)

# ---------- 3. 가시성 (광선)
n = a.rays
k = np.arange(n) + 0.5
phi = np.arccos(1 - 2 * k / n); th = np.pi * (1 + 5 ** 0.5) * k
D = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1).astype(np.float32)
steps = np.arange(0.3, a.max_range, a.vox * 0.8, dtype=np.float32)


def visible_batch(O):
    """O: (B,3) 위치 → 시점마다 처음 맞는 복셀 번호 배열"""
    if torch is not None:
        Ot = torch.from_numpy(O.astype(np.float32)).to(DEV)
        Dt = torch.from_numpy(D).to(DEV); St = torch.from_numpy(steps).to(DEV)
        lot = torch.from_numpy(lo.astype(np.float32)).to(DEV); dm = torch.tensor(dims, device=DEV)
        X = Ot[:, None, None, :] + Dt[None, :, None, :] * St[None, None, :, None]       # B,R,S,3
        q = torch.floor((X - lot) / a.vox).long()
        inside = ((q >= 0) & (q < dm)).all(-1)
        q = torch.minimum(torch.maximum(q, torch.zeros_like(q)), dm - 1)
        li = (q[..., 0] * dims[1] + q[..., 1]) * dims[2] + q[..., 2]
        hit = occ[li] & inside
        has = hit.any(-1)
        first = hit.float().argmax(-1)
        has = has & (St[first] <= a.good_range)
        hid = torch.gather(li, 2, first[..., None])[..., 0]
        out = []
        for b in range(len(O)):
            out.append(torch.unique(hid[b][has[b]]).cpu().numpy())
        return out
    out = []
    for o in O:
        X = o[None, None, :] + D[:, None, :] * steps[None, :, None]
        q = np.floor((X - lo) / a.vox).astype(np.int64)
        inside = ((q >= 0) & (q < dims)).all(-1)
        q = np.clip(q, 0, dims - 1)
        li = (q[..., 0] * dims[1] + q[..., 1]) * dims[2] + q[..., 2]
        hit = occ[li] & inside
        has = hit.any(-1); first = hit.argmax(-1)
        has = has & (steps[first] <= a.good_range)
        out.append(np.unique(li[np.arange(len(D)), first][has]))
    return out


O = np.array([[c["E"], c["N"], c["U"]] for c in cands], np.float32)
VIS = []
B = 8 if DEV == "cuda" else 1
for s in range(0, len(O), B):
    VIS += visible_batch(O[s:s + B])
    if (s // B) % 50 == 0:
        print(f"  가시성 {min(s + B, len(O))}/{len(O)}", flush=True)
CF = max(1, int(round(a.cov_vox / a.vox)))
cd = (dims + CF - 1) // CF


def coarse(ids, uniq=True):
    k_ = ids % dims[2]; r = ids // dims[2]; j_ = r % dims[1]; i_ = r // dims[1]
    c_ = ((i_ // CF) * cd[1] + j_ // CF) * cd[2] + k_ // CF
    return np.unique(c_) if uniq else c_


def unit_xyz(cid):
    k_ = cid % cd[2]; r = cid // cd[2]; j_ = r % cd[1]; i_ = r // cd[1]
    return lo + (np.stack([i_, j_, k_], 1) * CF + CF / 2) * a.vox


VIS = [coarse(x) for x in VIS]
for c, vis in zip(cands, VIS):
    c["nvis"] = int(len(vis))
print(f"가시성 끝: 시점당 보이는 복셀 중앙값 {int(np.median([len(x) for x in VIS])):,}개 ({time.time()-t0:.0f}초)", flush=True)

# 관심 대상: 문·창문·계단·게시판 등 (ADE20K 라벨) — 교수님 '관심 점수'
# 계단은 이미 기하 노드(계단 입구)로 들어가므로 뺌 — 넣으면 계단실이 관심 대상을 독차지함 (12/4 1차 결과)
INT_KEYS = ["door", "windowpane", "window", "bulletin board", "blackboard", "signboard", "painting", "poster", "screen"]
INT_IDS = np.array([], np.int64)
INT_INFO = ""
if LB is not None and a.labels:
    L = json.load(open(a.labels))
    lid = {int(k): d["name"] for k, d in L.items() if any(kk in d["name"].lower() for kk in INT_KEYS)}
    mpt = np.isin(LB, list(lid))
    cu, cc = np.unique(coarse(lin[mpt], uniq=False), return_counts=True)
    INT_IDS = cu[cc >= a.int_min]
    labeled = (LB != 255).mean() * 100
    per = {nm: int(np.isin(LB[mpt], [k]).sum()) for k, nm in lid.items()}
    per = sorted([(v_, k_.split(",")[0]) for k_, v_ in per.items() if v_], reverse=True)[:6]
    INT_INFO = (f"관심 대상: 라벨 붙은 점 {labeled:.0f}%, 관심 라벨 점 {mpt.sum():,}개 (" +
                ", ".join(f"{n_} {v_:,}" for v_, n_ in per) + f") → 0.5 m 단위 {len(INT_IDS):,}곳")
    print(INT_INFO, flush=True)
elif LB is None and a.labels:
    print("점구름에 label 없음 → 관심 대상 없이 진행 (clp_interest.sh 먼저)", flush=True)
del lin

# ---------- 4. 층 평면도와 노드
from scipy import ndimage as ndi


from skel_nodes import find_nodes  # noqa: E402


R2D = 0.1
floors = sorted(set(c["floor"] for c in cands if c["floor"] < SG))
groups = floors + sorted(STAIRS)
NODES = []
PLAN = {}
for f in floors:
    zf = FH(f)
    m = (P[:, 2] > zf + 0.3) & (P[:, 2] < zf + 1.8)
    Pf = P[m][:, :2]
    TA = np.concatenate(TRAJ)
    tr = TA[TA[:, 2] == f][:, :2]
    x0, y0 = min(Pf[:, 0].min(), tr[:, 0].min()) - 2, min(Pf[:, 1].min(), tr[:, 1].min()) - 2
    Wd = int((max(Pf[:, 0].max(), tr[:, 0].max()) + 2 - x0) / R2D) + 1
    Hd = int((max(Pf[:, 1].max(), tr[:, 1].max()) + 2 - y0) / R2D) + 1
    gi = ((Pf[:, 0] - x0) / R2D).astype(int); gj = ((Pf[:, 1] - y0) / R2D).astype(int)
    cntg = np.zeros((Hd, Wd), np.int32); np.add.at(cntg, (gj, gi), 1)
    wall = cntg >= 3
    trg = np.zeros((Hd, Wd), bool)
    ti = ((tr[:, 0] - x0) / R2D).astype(int); tj = ((tr[:, 1] - y0) / R2D).astype(int)
    trg[tj, ti] = True
    dtr = ndi.distance_transform_edt(~trg) * R2D
    wall_d = ndi.binary_dilation(wall, iterations=2)
    free = (~wall_d) & (dtr <= 2.5)
    lab, nl = ndi.label(free)
    keep = np.unique(lab[trg & free]); keep = keep[keep > 0]
    free = np.isin(lab, keep)
    free = ndi.binary_opening(free, iterations=2)
    core = ndi.binary_dilation(trg, iterations=4)                  # 걸어간 곳 0.4 m는 무조건 빈 공간 (끊김 방지)
    free = ndi.binary_closing(free | core, iterations=3)
    free = ndi.binary_fill_holes(free)
    sk, pts = find_nodes(free, R2D, prune_m=a.prune, merge_m=a.merge)
    merged = []
    for kind, x, y in pts:
        E, N = x0 + x * R2D, y0 + y * R2D
        if any(k_ == kind and np.hypot(E - e_, N - n_) < 1.0 for k_, e_, n_, _ in merged):
            continue
        merged.append((kind, E, N, f))
    for s in STAIR:
        if s["floor"] == f and not any(k_ == "계단 입구" and np.hypot(s["E"] - e_, s["N"] - n_) < 2.0 for k_, e_, n_, _ in merged):
            merged.append(("계단 입구", s["E"], s["N"], f))
    NODES += [dict(kind=k_, E=float(e_), N=float(n_), U=FH(int(f_)) + a.cam_h, floor=int(f_)) for k_, e_, n_, f_ in merged]
    PLAN[f] = dict(wall=wall, free=free, sk=sk, x0=x0, y0=y0)
    print(f"{fname(f)}: 평면 {Wd*R2D:.0f}x{Hd*R2D:.0f} m, 노드 " +
          ", ".join(f"{kk} {sum(1 for m_ in merged if m_[0] == kk)}" for kk in ("갈림길", "코너", "막다른 끝", "계단 입구")), flush=True)


NODES += SNODES
for nd in NODES:
    cf = np.array([(c["E"], c["N"], c["U"]) for c in cands if c["floor"] == nd["floor"]])
    nd["reach"] = bool(len(cf) and np.linalg.norm(cf - [nd["E"], nd["N"], nd["U"]], axis=1).min() <= a.node_r)
print(f"노드 {len(NODES)}개 중 경로 {a.node_r:g} m 안: {sum(nd['reach'] for nd in NODES)}개", flush=True)
np.savez_compressed(f"{a.out}/plans.npz", **{f"{k}_{f}": v for f, d in PLAN.items() for k, v in d.items()})

# ---------- 5. 고르기
ALLU = np.unique(np.concatenate(VIS))
VC = [np.searchsorted(ALLU, v_) for v_ in VIS]           # 단위 번호를 0..U-1로
ISINT = np.isin(ALLU, INT_IDS)
WU = np.where(ISINT, a.w_interest, 1.0)
CXY = np.array([[c["E"], c["N"]] for c in cands])
CXYZ = np.array([[c["E"], c["N"], c["U"]] for c in cands])
# 같은 세트 안에서 경로를 따라 잰 누적 거리 (끊김 5 m 이상은 0으로)
CUM = np.zeros(len(cands))
SEG = np.zeros(len(cands), int)     # 같은 세트·같은 층(또는 계단)을 끊김 없이 지나간 구간 번호
for i in range(1, len(cands)):
    SEG[i] = SEG[i - 1] + (cands[i]["run"] != cands[i - 1]["run"] or cands[i]["floor"] != cands[i - 1]["floor"]
                           or cands[i]["t"] - cands[i - 1]["t"] > 3 * a.step_s)
    same = cands[i]["run"] == cands[i - 1]["run"] and cands[i]["floor"] == cands[i - 1]["floor"]
    d_ = np.linalg.norm(CXYZ[i] - CXYZ[i - 1]) if same else 0.0
    CUM[i] = CUM[i - 1] + (d_ if d_ < 5 else 0.0)


def max_gap(sel):
    """고른 시점 사이를 경로로 걸을 때 가장 긴 빈 구간 (같은 세트 안)"""
    g = 0.0
    by = {}
    for i in sel:
        by.setdefault(SEG[i], []).append(CUM[i])
    for v_ in by.values():
        v_ = np.sort(v_)
        if len(v_) > 1:
            g = max(g, float(np.diff(v_).max()))
    return g


def node_cover(sel, f):
    nf = [nd for nd in NODES if nd["floor"] == f and nd["reach"]]
    if not nf:
        return 1.0, 0
    hit = 0
    for nd in nf:
        if len(sel) and np.linalg.norm(CXYZ[list(sel)] - [nd["E"], nd["N"], nd["U"]], axis=1).min() <= a.node_r:
            hit += 1
    return hit / len(nf), len(nf)


def metrics(sel, f, univ):
    cnt = np.zeros(len(ALLU), int)
    for i in sel:
        cnt[VC[i]] += 1
    nc_, nn_ = node_cover(sel, f)
    iu = univ[ISINT[univ]]
    return dict(n=len(sel), coverage=float((cnt[univ] > 0).mean()), node_cover=nc_, nodes=nn_, gap=max_gap(sel),
                redundancy=float(cnt[cnt > 0].mean()) if (cnt > 0).any() else 0.0,
                int_n=len(iu), int_cover=float((cnt[iu] >= 1).mean()) if len(iu) else 1.0,
                int_multi=float((cnt[iu] >= 2).mean()) if len(iu) else 1.0)


results = {}
sel_all = {"ours": []}
for f in groups:
    idx_f = np.array([i for i, c in enumerate(cands) if c["floor"] == f])
    univ = np.unique(np.concatenate([VC[i] for i in idx_f]))
    sel, why = [], {}
    cnt = np.zeros(len(ALLU), int)
    FX = np.full((len(ALLU), 3), 1e9)                 # 그 단위를 처음 본 시점 위치

    def add(j, r_):
        sel.append(int(j)); why[int(j)] = r_; v_ = VC[j]
        new = cnt[v_] == 0
        FX[v_[new]] = CXYZ[j]; cnt[v_] += 1

    for nd in [nd for nd in NODES if nd["floor"] == f and nd["reach"]]:      # 1) 노드마다 가장 가까운 후보
        d = np.linalg.norm(CXYZ[idx_f] - [nd["E"], nd["N"], nd["U"]], axis=1)
        j = idx_f[int(np.argmin(d))]
        if d.min() <= a.node_r and j not in why:
            add(j, nd["kind"])
    target = a.target * len(univ)
    while (cnt[univ] > 0).sum() < target:                                    # 2) 새로 보이는 곳 (관심 대상은 가중치)
        g = np.array([0.0 if i in why else WU[VC[i]][cnt[VC[i]] == 0].sum() for i in idx_f])
        k = int(np.argmax(g))
        if g[k] < a.min_gain:
            break
        add(idx_f[k], "새로 보이는 곳")
    if ISINT.any():                                                          # 3) 관심 대상은 다른 위치에서 한 번 더
        while True:
            need = ISINT & (cnt < 2)
            g = np.zeros(len(idx_f))
            for k, i in enumerate(idx_f):
                if i in why:
                    continue
                v_ = VC[i]
                far = np.linalg.norm(FX[v_] - CXYZ[i], axis=1) >= 1.5   # 이미 본 시점과 1.5 m 이상 떨어진 위치 = 다른 각도
                g[k] = (need[v_] & far).sum()
            k = int(np.argmax(g))
            if g[k] < a.min_gain:
                break
            add(idx_f[k], "관심 대상 다른 각도")
    changed = True                                                           # 4) 공동 가시성으로 지우기
    while changed:
        changed = False
        for i in sorted([i for i in sel if why[i] == "새로 보이는 곳"], key=lambda i: len(VC[i])):
            v_ = VC[i]; oth = cnt[v_] - 1
            if len(v_) and (oth >= 3).mean() >= 0.9 and not (ISINT[v_] & (oth < 2)).any():
                sel.remove(i); del why[i]; cnt[v_] -= 1; changed = True
                break
    if f >= SG:                                                              # 5) 계단: 층 사이가 끊기지 않게
        while True:
            cs = np.sort(CUM[sel]); gp = np.diff(cs)
            if not len(gp) or gp.max() <= a.stair_gap:
                break
            k = int(np.argmax(gp)); mid = (cs[k] + cs[k + 1]) / 2
            j = idx_f[int(np.argmin(np.abs(CUM[idx_f] - mid)))]
            if j in why:
                break
            add(j, "계단 이어짐")
    sel_all["ours"] += [dict(i=i, why=why[i]) for i in sel]
    results[(f, "우리 방식")] = metrics(sel, f, univ)
    for dstr in a.uniform.split(","):                                        # 일정 간격
        d0 = float(dstr); key = f"{d0:g}m 간격"
        selu, acc, prev = [], 1e9, None
        for i in idx_f:
            p = CXYZ[i]
            if prev is not None:
                acc += np.linalg.norm(p - prev) if np.linalg.norm(p - prev) < 5 else 0
            prev = p
            if acc >= d0:
                selu.append(int(i)); acc = 0.0
        sel_all.setdefault(key, []).extend(dict(i=i, why="간격") for i in selu)
        results[(f, key)] = metrics(selu, f, univ)

# 같은 성능을 내려면 일정 간격 방식은 시점이 몇 개 필요한가 (간격을 0.25 m씩 바꿔 봄)
EQ = {}
for f in groups:
    idx_f = [i for i, c in enumerate(cands) if c["floor"] == f]
    univ = np.unique(np.concatenate([VC[i] for i in idx_f]))
    ro = results[(f, "우리 방식")]
    best = None
    for d0 in np.arange(10.0, 0.24, -0.25):
        selu, acc, prev = [], 1e9, None
        for i in idx_f:
            p = CXYZ[i]
            if prev is not None:
                acc += np.linalg.norm(p - prev) if np.linalg.norm(p - prev) < 5 else 0
            prev = p
            if acc >= d0:
                selu.append(i); acc = 0.0
        r = metrics(selu, f, univ)
        if (r["coverage"] >= ro["coverage"] - 1e-9 and r["node_cover"] >= ro["node_cover"] - 1e-9
                and r["int_multi"] >= ro["int_multi"] - 1e-9 and (f < SG or r["gap"] <= ro["gap"] + 1e-9)):
            best = (d0, r["n"]); break
    EQ[f] = (best[0], best[1], best[1] >= len(idx_f)) if best else None

# ---------- 6. 저장
methods = ["우리 방식"] + [f"{float(d):g}m 간격" for d in a.uniform.split(",")]
lines = ([INT_INFO] if INT_INFO else []) + ["층 | 방식 | 시점 수 | 덮는 비율 | 노드(갈림길·코너·끝·계단·층참) 덮음 | 관심 대상 1번↑ / 2번↑ | 겹침 | 가장 긴 빈 구간"]
rows = []
for f in groups:
    for mth in methods:
        r = results[(f, mth)]
        lines.append(f"{gname(f):4s} | {mth:8s} | {r['n']:4d} | {r['coverage']*100:5.1f}% | "
                     f"{r['node_cover']*100:5.1f}% ({r['nodes']}) | {r['int_cover']*100:5.1f}% / {r['int_multi']*100:5.1f}% ({r['int_n']}) | {r['redundancy']:.1f} | {r['gap']:.1f} m")
        rows.append([gname(f), mth, r["n"], r["coverage"], r["node_cover"], r["nodes"], r["redundancy"], r["int_n"], r["int_cover"], r["int_multi"], r["gap"]])
tot = {m: sum(results[(f, m)]["n"] for f in groups) for m in methods}
tst = {m: sum(results[(f, m)]["n"] for f in groups if f >= SG) for m in methods}
lines.append("전체 시점 수: " + ", ".join(f"{m} {tot[m]}" for m in methods))
if STAIRS:
    lines.append("  그중 계단: " + ", ".join(f"{m} {tst[m]}" for m in methods) +
                 f" — 계단 {len(STAIRS)}구간, 우리 방식 가장 긴 빈 구간 "
                 f"{max(results[(f, '우리 방식')]['gap'] for f in STAIRS):.1f} m")
lines.append("같은 덮는 비율·노드 덮음·관심 대상 2번↑을 내려면 일정 간격 방식에 필요한 시점 수:")
eq_tot = 0
for f in groups:
    e = EQ[f]; no = results[(f, "우리 방식")]["n"]
    if e:
        eq_tot += e[1]
        lines.append(f"  {gname(f)}: 우리 방식 {no}개 ↔ 일정 간격 {e[0]:g} m로 {e[1]}개{' (후보 전부: 1초 간격이 한계)' if e[2] else ''} ({abs(1 - no / e[1]) * 100:.0f}% {'적음' if no <= e[1] else '많음'})")
    else:
        lines.append(f"  {gname(f)}: 일정 간격으로는 0.25 m까지 줄여도 못 따라옴 (우리 방식 {no}개)")
if eq_tot:
    lines.append(f"  전체: 우리 방식 {tot['우리 방식']}개 vs 일정 간격 {eq_tot}개 → {(1 - tot['우리 방식'] / eq_tot) * 100:.0f}% 줄임")
rep = "\n".join(lines)
print(rep)
open(f"{a.out}/metrics.txt", "w").write(rep + f"\n후보 {len(cands)}개, {a.rays}광선, 복셀 {a.vox} m, 목표 덮기 {a.target*100:.0f}%\n")
with open(f"{a.out}/metrics.csv", "w") as fh:
    fh.write("group,method,n_views,coverage,node_cover,nodes,redundancy,interest_units,interest_cover,interest_multi,max_gap_m\n")
    for r in rows:
        fh.write(",".join(str(x) for x in r) + "\n")
for key, lst in sel_all.items():
    out = [dict(**{k_: cands[s["i"]][k_] for k_ in ("run", "idx", "t", "floor", "E", "N", "U", "nvis")},
                group=gname(cands[s["i"]]["floor"]), why=s["why"]) for s in lst]
    fn = "views_ours.json" if key == "ours" else f"views_uniform_{key.replace('m 간격', '')}m.json"
    json.dump(out, open(f"{a.out}/{fn}", "w"), ensure_ascii=False, indent=0)
json.dump([dict(**nd, group=gname(nd["floor"])) for nd in NODES], open(f"{a.out}/nodes.json", "w"), ensure_ascii=False, indent=0)
json.dump({gname(k_): v_ for k_, v_ in STAIRS.items()}, open(f"{a.out}/stairs.json", "w"), ensure_ascii=False, indent=0)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
for fp in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
KC = {"갈림길": "magenta", "코너": "orange", "막다른 끝": "cyan", "계단 입구": "lime"}
for f in floors:
    pl = PLAN[f]
    H_, W_ = pl["wall"].shape
    ext = [pl["x0"], pl["x0"] + W_ * R2D, pl["y0"], pl["y0"] + H_ * R2D]
    fig, ax = plt.subplots(1, 2, figsize=(22, 9))
    for j, (mth, key) in enumerate([("우리 방식", "ours"), ("2m 간격", "2m 간격")]):
        img = np.ones((H_, W_, 3))
        img[pl["free"]] = (0.85, 0.93, 1.0); img[pl["wall"]] = (0.35, 0.35, 0.35); img[pl["sk"]] = (0.2, 0.4, 1.0)
        ax[j].imshow(img, origin="lower", extent=ext)
        for nd in NODES:
            if nd["floor"] == f:
                ax[j].scatter(nd["E"], nd["N"], s=90, facecolors="none", edgecolors=KC[nd["kind"]], linewidths=2)
        if len(INT_IDS):
            Q = unit_xyz(INT_IDS); Q = Q[(Q[:, 2] > FH(f)) & (Q[:, 2] < FH(f) + 3.0)]
            ax[j].scatter(Q[:, 0], Q[:, 1], s=6, marker="s", c="gold", zorder=3)
        S = [s for s in sel_all[key] if cands[s["i"]]["floor"] == f]
        ax[j].scatter([cands[s["i"]]["E"] for s in S], [cands[s["i"]]["N"] for s in S], s=14, c="r", zorder=5)
        r = results[(f, mth)]
        ax[j].set_title(f"{'B1' if f < 0 else str(f) + '층'} {mth}: 시점 {r['n']}개, 덮는 비율 {r['coverage']*100:.0f}%, "
                        f"노드 덮음 {r['node_cover']*100:.0f}%")
        ax[j].set_aspect("equal")
    hs = [plt.Line2D([], [], marker="o", ls="", mfc="none", mec=c_, mew=2, label=k_) for k_, c_ in KC.items()]
    hs.append(plt.Line2D([], [], marker="o", ls="", color="r", label="고른 시점"))
    if len(INT_IDS):
        hs.append(plt.Line2D([], [], marker="s", ls="", color="gold", label="관심 대상(문·창문 등)"))
    ax[1].legend(handles=hs, loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"{a.out}/floor_{'B1' if f < 0 else str(f)}.png", dpi=80)
    plt.close()
# 계단 그림: 구간마다 3D (회색 = 후보 경로, 빨강 = 고른 시점, 초록 = 입구, 주황 = 층참)
if STAIRS:
    ks = sorted(STAIRS); nc_ = min(3, len(ks)); nr_ = (len(ks) + nc_ - 1) // nc_
    fig = plt.figure(figsize=(6 * nc_, 5.5 * nr_))
    for q, f in enumerate(ks):
        ax3 = fig.add_subplot(nr_, nc_, q + 1, projection="3d")
        idx = [i for i, c in enumerate(cands) if c["floor"] == f]
        ax3.plot(CXYZ[idx, 0], CXYZ[idx, 1], CXYZ[idx, 2], c="0.6", lw=1)
        S = [s_["i"] for s_ in sel_all["ours"] if cands[s_["i"]]["floor"] == f]
        ax3.scatter(CXYZ[S, 0], CXYZ[S, 1], CXYZ[S, 2], c="r", s=18)
        for nd in NODES:
            if nd["floor"] == f:
                ax3.scatter(nd["E"], nd["N"], nd["U"], s=70, facecolors="none",
                            edgecolors="lime" if nd["kind"] == "계단 입구" else "orange", linewidths=2)
        r = results[(f, "우리 방식")]; r2 = results[(f, "2m 간격")] if (f, "2m 간격") in results else None
        ax3.set_title(f"{gname(f)}: 시점 {r['n']}개, 빈 구간 최대 {r['gap']:.1f} m" +
                      (f"\n(2 m 간격: {r2['n']}개, 노드 덮음 {r2['node_cover']*100:.0f}%)" if r2 else ""), fontsize=10)
        ax3.set_xlabel("동(m)"); ax3.set_ylabel("북(m)"); ax3.set_zlabel("높이(m)")
    plt.tight_layout()
    plt.savefig(f"{a.out}/stairs.png", dpi=80)
    plt.close()
print(f"끝 ({time.time()-t0:.0f}초): {a.out}")
