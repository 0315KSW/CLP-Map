"""2호관 실내 1인칭 자유 이동 (지하 1층~5층, 계단으로 층 이동) — 서버 GPU로 그려서 브라우저로 보냄

화면: 층마다 '상자'(바닥·천장 평면 + 평면도 벽)를 만들고, 화면 픽셀마다 상자에 닿는 점을 그 점을 실제로 찍은
      Femto RGB 사진에서 가져옴 (사람 부분은 안 씀, 사진이 없는 곳은 회색 벽) — 학습 필요 없음
      가우시안 모델이 있는 층은 M 키로 가우시안 화면과 비교
이동: 방향키/WASD, 마우스 끌기로 둘러보기, 벽은 못 지나감 (사람·물건 점은 벽에서 뺌)
계단: 계단 입구 근처에서 F 키 → 실제 계단 영상을 빠르게 보여 주고 다른 층 계단 입구에 도착
실행: bash scripts/clp_indoor_view.sh → http://localhost:8090
"""
import argparse, base64, json, math, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_io import read_ply  # noqa: E402
from skel_nodes import find_nodes  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--merged", default="", help="(안 씀: 세트별 점구름 RUN/cloud/map_scaled.ply 사용)")
ap.add_argument("--labels", required=True, help="seg_labels_ade.json (사람 라벨 찾기)")
ap.add_argument("--gs", nargs="*", default=[], help="층:params.pt[@E0,E1,N0,N1] (예: 2:06_gs/f2_wing_c/dense/params.pt@-23,-14,12,44 — 학습한 구간 안에서만 3DGS, 밖은 영상 따라가기)")
ap.add_argument("--gs_dir", default="", help="구간별 3DGS 폴더 (06_gs/all): 하위 폴더마다 box.json + dense/params.pt 를 모두 읽음")
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--floor_h", type=float, default=4.0)
ap.add_argument("--cam_h", type=float, default=1.5)
ap.add_argument("--hfov", type=float, default=80.0)
ap.add_argument("--src_step", type=int, default=3, help="사진: 층 프레임 몇 장마다 하나")
ap.add_argument("--src_res", type=float, default=0.4, help="사진: 1080p 대비 크기")
ap.add_argument("--start_floor", type=int, default=1)
ap.add_argument("--views", default="05_views", help="in_views.py 결과 (views_ours.json: 1단계에서 고른 지점)")
ap.add_argument("--tour", type=int, nargs="*", default=None, help="투어 영상만 만들고 끝 (층 번호들, 비우면 전부)")
ap.add_argument("--tour_out", default="07_tour")
ap.add_argument("--tour_fps", type=int, default=24)
ap.add_argument("--tour_speed", type=float, default=1.1, help="m/s")
ap.add_argument("--tour_w", type=int, default=960)
ap.add_argument("--tour_h", type=int, default=540)
ap.add_argument("--tour_hfov", type=float, default=72.0, help="투어 화면 가로 시야 (원본보다 좁게 = 흔들림 보정 여유)")
a = ap.parse_args()
dev = "cuda"
RES = 0.1
t_start = time.time()


def FH(f):
    return (f - 1) * a.floor_h if f > 0 else f * a.floor_h


def fname(f):
    return "B1" if f < 0 else f"{f}층"


LJ = json.load(open(a.labels))
PID = [int(k) for k, d in LJ.items() if str(d.get("name", "") if isinstance(d, dict) else d).lower().startswith("person")]
print("사람 라벨:", PID)

# ---------- 세트마다 자세 (gs_train.py와 같은 계산)
RUNS = []
for run in a.runs:
    P = np.load(f"{run}/lingbot/pred.npz", allow_pickle=False)
    paths = [str(x) for x in P["frame_paths"]]
    LC = np.load(f"{run}/loop/loop_correction.npz")
    Rw = np.einsum("sij,skj->sik", P["extrinsic"].astype(np.float64)[:, :, :3], LC["Rd"])
    G3 = np.load(f"{run}/geo/indoor_final.npz"); R3 = G3["R"] / np.cbrt(np.linalg.det(G3["R"]))
    T = np.loadtxt(f"{run}/geo/trajectory_final.csv", delimiter=",", skiprows=1)
    FL = np.loadtxt(f"{run}/check/floor_labels.csv", delimiter=",", skiprows=1)[:, 2].astype(int)
    cal = json.load(open(f"{run}/calibration.json"))["CalibrationInformation"]["Cameras"]
    q = {c["Purpose"]: c for c in cal}["CALIBRATION_CameraPurposePhotoVideo"]["Intrinsics"]["ModelParameters"]
    Kc = np.array([[q[2] * 1920, 0, q[0] * 1920 - 0.5], [0, q[3] * 1440, q[1] * 1440 - 180 - 0.5], [0, 0, 1]])
    distc = np.array([q[4], q[5], q[13], q[12], q[6], q[7], q[8], q[9]])
    RUNS.append(dict(name=os.path.basename(os.path.normpath(run)), dir=run, paths=paths, Rc2w=np.einsum("ij,skj->sik", R3, Rw),
                     C=T[:, 2:5], t=T[:, 1], FL=FL,
                     MAP=cv2.initUndistortRectifyMap(Kc, distc, None, Kc, (1920, 1080), cv2.CV_32FC1), Kc=Kc))
    M_ = RUNS[-1]["MAP"]                                            # 왜곡 펴기 후 생기는 검은 테두리 (사진 밖) 표시
    RUNS[-1]["VALID"] = (M_[0] >= 1) & (M_[0] <= 1920 - 2) & (M_[1] >= 1) & (M_[1] <= 1080 - 2)
sw, sh = int(round(1920 * a.src_res)) // 2 * 2, int(round(1080 * a.src_res)) // 2 * 2
for R in RUNS:                                                       # 검은 테두리 + 3픽셀 안쪽까지 버림
    R["VM"] = cv2.erode(cv2.resize(R["VALID"].astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8)) > 0
Kc0 = RUNS[0]["Kc"]
KS = np.array([[Kc0[0, 0] * sw / 1920, 0, (Kc0[0, 2] + 0.5) * sw / 1920 - 0.5], [0, Kc0[1, 1] * sh / 1080, (Kc0[1, 2] + 0.5) * sh / 1080 - 0.5], [0, 0, 1]])


def frame_path(R, i):
    p = R["paths"][i]
    return p if os.path.exists(p) else os.path.join(R["dir"], "color", os.path.basename(p))


def load_rgb(R, i, w, h):
    im = cv2.remap(cv2.imread(frame_path(R, i)), R["MAP"][0], R["MAP"][1], cv2.INTER_LINEAR)
    return cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)


def person_mask(R, i, w, h):
    sp = f"{R['dir']}/seg/{os.path.splitext(os.path.basename(R['paths'][i]))[0]}.png"
    if not PID or not os.path.exists(sp):
        return np.zeros((h, w), bool)
    m = np.isin(cv2.imread(sp, cv2.IMREAD_UNCHANGED), PID).astype(np.uint8) * 255
    if not m.max():
        return np.zeros((h, w), bool)
    m = cv2.remap(cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST), R["MAP"][0], R["MAP"][1], cv2.INTER_NEAREST)
    return cv2.dilate(cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8)) > 0


# ---------- 계단: 세트마다 층 구간 사이 (실제 계단 영상)
STAIRS = []
for ri, R in enumerate(RUNS):
    st = (R["FL"] == -99).astype(int)
    e = np.flatnonzero(np.diff(np.r_[0, st, 0]))
    for s0, s1 in zip(e[::2], e[1::2]):
        if s0 == 0 or s1 >= len(R["FL"]):
            continue
        fa, fb = int(R["FL"][s0 - 1]), int(R["FL"][s1])
        if fa == fb:
            continue
        STAIRS.append(dict(run=ri, rows=list(range(s0 - 1, s1 + 1)), a=fa, b=fb))
print("계단:", ", ".join(f"{fname(s['a'])}→{fname(s['b'])}" for s in STAIRS))

# ---------- 층마다 상자 모델과 걸을 수 있는 곳
# 같은 층을 두 세트가 지나간 곳은 지도가 1~3 m 어긋나 있어 벽이 두 겹이 됨 → 층마다 '주 세트' 하나만 쓰고,
# 다른 세트는 주 세트가 안 간 곳(경로에서 3 m 넘게 떨어진 곳)만 씀 (벽 점·사진 둘 다)
CLOUD = []
for R in RUNS:
    vv = read_ply(f"{R['dir']}/cloud/map_scaled.ply")
    Gf = np.load(f"{R['dir']}/geo/indoor_final.npz")
    X = np.stack([vv["x"], vv["y"], vv["z"]], 1).astype(np.float32) @ Gf["R"].T.astype(np.float32) + Gf["t"].astype(np.float32)
    CLOUD.append((X, np.asarray(vv["label"]) if "label" in vv.dtype.names else None))
    del vv
FLOORS = sorted({int(f) for R in RUNS for f in np.unique(R["FL"]) if f != -99})


def dominant_angle():
    """건물 축 방향: 걸은 경로 조각들의 방향을 90°로 접어서 가장 많은 각도 (2호관은 직사각형 'ㄷ'자)"""
    ang, wt = [], []
    for R in RUNS:
        C2 = R["C"][R["FL"] != -99, :2]
        d = C2[10:] - C2[:-10]
        L = np.linalg.norm(d, axis=1)
        ok = (L > 0.5) & (L < 5)
        ang.append(np.mod(np.arctan2(d[ok, 1], d[ok, 0]), np.pi / 2)); wt.append(L[ok])
    ang = np.concatenate(ang); wt = np.concatenate(wt)
    h_, e_ = np.histogram(ang, bins=90, range=(0, np.pi / 2), weights=wt)
    h_ = np.convolve(np.r_[h_[-3:], h_, h_[:3]], np.ones(7), "valid")
    return float(e_[np.argmax(h_)] + np.pi / 360)


TH0 = dominant_angle()
print(f"건물 축 방향: {np.degrees(TH0):.1f}° (벽을 이 방향과 직각 방향 직선으로 정리)")


def manhattan(wall, th, min_len=0.8, gap=0.4):
    """벽 칸 → 건물 축과 나란한 직선 벽만 남김 (비스듬한 조각·덩어리 빼고, 짧은 틈은 이음)
    격자를 건물 축에 맞게 돌린 뒤 가로/세로 선 모양으로 열기(min_len)·닫기(gap) 하고 다시 돌려 놓음"""
    H, W = wall.shape
    Dg = int(np.ceil(np.hypot(H, W))) + 4
    M = cv2.getRotationMatrix2D((W / 2, H / 2), np.degrees(th), 1.0)   # 격자 → 축 정렬 (시험으로 확인)
    M[0, 2] += (Dg - W) / 2; M[1, 2] += (Dg - H) / 2
    rot = cv2.warpAffine(wall.astype(np.uint8), M, (Dg, Dg), flags=cv2.INTER_NEAREST)
    rot = cv2.dilate(rot, np.ones((3, 3), np.uint8))                     # 돌릴 때 생긴 틈 메움
    L, G = max(3, int(min_len / RES)), max(2, int(gap / RES))
    out = np.zeros_like(rot)
    for k_ in (np.ones((1, L), np.uint8), np.ones((L, 1), np.uint8)):
        o = cv2.morphologyEx(rot, cv2.MORPH_OPEN, k_)
        kg = np.ones((1, G), np.uint8) if k_.shape[0] == 1 else np.ones((G, 1), np.uint8)
        out |= cv2.morphologyEx(o, cv2.MORPH_CLOSE, kg)
    out = cv2.erode(out, np.ones((2, 2), np.uint8))
    Mi = cv2.invertAffineTransform(M)
    back = cv2.warpAffine(out, Mi, (W, H), flags=cv2.INTER_NEAREST) > 0
    return back | ndi.binary_closing(back, iterations=1)


FD = {}
for f in FLOORS:
    cnts = [int((R["FL"] == f).sum()) for R in RUNS]
    pri = int(np.argmax(cnts))
    trp = RUNS[pri]["C"][RUNS[pri]["FL"] == f, :2]
    allt = np.vstack([R["C"][R["FL"] == f, :2] for R in RUNS if (R["FL"] == f).any()])
    x0, y0 = allt.min(0) - 10; x1, y1 = allt.max(0) + 10
    Wg, Hg = int((x1 - x0) / RES) + 1, int((y1 - y0) / RES) + 1

    def rast(P2):
        g = np.zeros((Hg, Wg), bool)
        g[np.clip(((P2[:, 1] - y0) / RES).astype(int), 0, Hg - 1), np.clip(((P2[:, 0] - x0) / RES).astype(int), 0, Wg - 1)] = True
        return g
    dpri = ndi.distance_transform_edt(~rast(trp)) * RES               # 주 세트 경로에서 거리
    use = []                                                            # 세트마다 쓸 프레임 (층 프레임 중)
    for ri, R in enumerate(RUNS):
        on = np.flatnonzero(R["FL"] == f)
        if ri != pri and len(on):
            g = R["C"][on, :2]
            on = on[dpri[np.clip(((g[:, 1] - y0) / RES).astype(int), 0, Hg - 1), np.clip(((g[:, 0] - x0) / RES).astype(int), 0, Wg - 1)] > 3.0]
        use.append(on)
    ends = [RUNS[s_["run"]]["C"][i_, :2] for s_ in STAIRS for i_, ff in ((s_["rows"][0], s_["a"]), (s_["rows"][-1], s_["b"])) if ff == f]
    tr = np.vstack([RUNS[ri]["C"][u, :2] for ri, u in enumerate(use) if len(u)] + ([np.array(ends)] if ends else []))
    trg = rast(tr)
    dtr = ndi.distance_transform_edt(~trg) * RES
    pts, lbs = [], []
    for ri, (X, L) in enumerate(CLOUD):
        m = (X[:, 0] > x0) & (X[:, 0] < x1) & (X[:, 1] > y0) & (X[:, 1] < y1) & (X[:, 2] > FH(f) - 1.0) & (X[:, 2] < FH(f) + 7.0)
        Xm = X[m]
        if ri != pri:                                                    # 다른 세트 점은 주 세트가 안 간 곳만
            gx_ = np.clip(((Xm[:, 0] - x0) / RES).astype(int), 0, Wg - 1); gy_ = np.clip(((Xm[:, 1] - y0) / RES).astype(int), 0, Hg - 1)
            k_ = dpri[gy_, gx_] > 3.0
            Xm = Xm[k_]; Lm = L[m][k_] if L is not None else None
        else:
            Lm = L[m] if L is not None else None
        pts.append(Xm); lbs.append(Lm if Lm is not None else np.full(len(Xm), 255, np.uint8))
    Xf = np.concatenate(pts); Lf = np.concatenate(lbs)
    gx = np.clip(((Xf[:, 0] - x0) / RES).astype(int), 0, Wg - 1); gy = np.clip(((Xf[:, 1] - y0) / RES).astype(int), 0, Hg - 1); z = Xf[:, 2]
    near = dtr[gy, gx] < 1.5

    def peak(lo, hi):
        zz = z[near & (z > lo) & (z < hi)]
        if len(zz) < 1000:
            return None
        h_, e_ = np.histogram(zz, bins=np.arange(lo, hi + 0.02, 0.02))
        return float(e_[np.argmax(h_)] + 0.01)
    ZF = peak(FH(f) - 0.7, FH(f) + 0.7) or FH(f)
    ZC = peak(ZF + 1.9, ZF + 4.2) or ZF + 2.7
    person = np.isin(Lf, PID)
    wm = (z > ZF + 0.3) & (z < ZF + 1.8) & ~person
    cnt = np.zeros((Hg, Wg), np.int32); np.add.at(cnt, (gy[wm], gx[wm]), 1)
    # 벽 = 바닥에서 2 m 높이까지 거의 다 막힌 칸 (책상·의자·사람 같은 낮은 물건은 벽 아님 → 로비가 통째로 벽이 되던 문제)
    wv = (z > ZF + 0.2) & (z < ZF + 2.2) & ~person
    occ = np.zeros((Hg * Wg, 10), bool)
    occ[(gy[wv] * Wg + gx[wv]), np.clip(((z[wv] - ZF - 0.2) / 0.2).astype(int), 0, 9)] = True
    cover = occ.sum(1).reshape(Hg, Wg)
    del occ
    wall = (cnt >= 3) & (cover >= 7)
    lab, n = ndi.label(wall, structure=np.ones((3, 3)))            # 작은 덩어리(물건·사람 잔여) 빼기
    if n:
        sl = ndi.find_objects(lab)
        small = [k + 1 for k, s_ in enumerate(sl) if max(s_[0].stop - s_[0].start, s_[1].stop - s_[1].start) * RES < 0.8]
        wall &= ~np.isin(lab, small)
    wall_c = manhattan(wall, TH0)
    # 칸마다 천장 높이 (로비처럼 천장이 높은 곳): 벽이 아닌 칸의 ZF+2 m 위 점 중앙값, 없으면 이웃 값
    cm = (z > ZF + 2.0) & (z < ZF + 7.0) & ~person
    ceil = np.full((Hg, Wg), np.nan, np.float32)
    if cm.any():
        order = np.argsort(gy[cm] * Wg + gx[cm])
        key = (gy[cm] * Wg + gx[cm])[order]; zs = z[cm][order]
        uk, st_, ct_ = np.unique(key, return_index=True, return_counts=True)
        med = np.array([np.median(zs[a_:a_ + c_]) for a_, c_ in zip(st_, ct_)], np.float32)
        ok_ = ct_ >= 3
        ceil.flat[uk[ok_]] = med[ok_]
    ceil[wall_c] = np.nan
    if np.isfinite(ceil).any():
        _, (iy, ix) = ndi.distance_transform_edt(~np.isfinite(ceil), return_indices=True)
        ceil = ceil[iy, ix]
        ceil = ndi.median_filter(ceil, size=7)
        ceil = np.clip(ceil, ZF + 2.0, ZF + 7.0)
    else:
        ceil = np.full((Hg, Wg), ZC, np.float32)
    walk = (~ndi.binary_dilation(wall_c, iterations=2)) & (dtr <= 3.0)
    l2, _ = ndi.label(walk)
    keep = np.unique(l2[trg & walk]); keep = keep[keep > 0]
    walk = (np.isin(l2, keep) | (dtr <= 0.4)) & ~wall_c            # 실제로 걸은 곳은 늘 걸을 수 있음
    walk = ndi.binary_closing(walk, iterations=1) & ~ndi.binary_dilation(wall_c, iterations=1)   # 벽(과 그 10 cm 옆)은 절대 못 지나감
    # 레일: 걸을 수 있는 곳의 가운데 선(뼈대) ± 0.5 m — 복도 축을 따라 움직임 ("일자는 일자를 따라", 교수님 05:02)
    sk, spts = find_nodes(walk, RES, prune_m=2.0, merge_m=3.0)
    rail = ndi.binary_dilation(sk, iterations=5) & walk
    if ends:                                                       # 계단 입구는 가장 가까운 뼈대까지 길을 이어 줌
        skp = np.argwhere(sk)
        for ex_, ey_ in ends:
            gx_, gy_ = int((ex_ - x0) / RES), int((ey_ - y0) / RES)
            if len(skp):
                k_ = np.argmin((skp[:, 0] - gy_) ** 2 + (skp[:, 1] - gx_) ** 2)
                ln = np.zeros((Hg, Wg), np.uint8)
                cv2.line(ln, (gx_, gy_), (int(skp[k_, 1]), int(skp[k_, 0])), 1, 1)
                rail |= ndi.binary_dilation(ln > 0, iterations=5) & walk
            yy_, xx_ = np.ogrid[:Hg, :Wg]
            rail |= ((yy_ - gy_) ** 2 + (xx_ - gx_) ** 2 <= 36) & walk
    nodes = [dict(x=float(x0 + px * RES), y=float(y0 + py * RES), kind=k_) for k_, px, py in spts]
    try:                                                           # 1단계에서 고른 지점 → 가운데 선으로 옮김
        VJ = json.load(open(f"{a.views}/views_ours.json"))
        skp = np.argwhere(sk)
        for v_ in VJ:
            if v_.get("floor") != f or not len(skp):
                continue
            gx_, gy_ = (v_["E"] - x0) / RES, (v_["N"] - y0) / RES
            k_ = np.argmin((skp[:, 0] - gy_) ** 2 + (skp[:, 1] - gx_) ** 2)
            if np.hypot(skp[k_, 0] - gy_, skp[k_, 1] - gx_) * RES > 3:
                continue
            nodes.append(dict(x=float(x0 + skp[k_, 1] * RES), y=float(y0 + skp[k_, 0] * RES), kind=v_.get("why", "지점")))
    except Exception as e:
        print("지점(views_ours.json) 못 읽음:", e)
    mm = np.full((Hg, Wg, 3), 255, np.uint8); mm[walk] = (255, 235, 215); mm[rail] = (225, 235, 255); mm[wall_c] = (80, 80, 80)
    FD[f] = dict(x0=float(x0), y0=float(y0), W=Wg, H=Hg, ZF=ZF, ZC=ZC, wall=wall_c, walk=walk, use=use, pri=pri, rail=rail, sk=sk, nodes=nodes,
                 SDF=torch.tensor(ndi.gaussian_filter(ndi.distance_transform_edt(~wall_c) * RES, 1.5), dtype=torch.float32, device=dev)[None, None],   # 10 cm 계단 모양 벽면을 매끈하게
                 CEIL=torch.tensor(ceil, dtype=torch.float32, device=dev)[None, None], mapimg=mm[::-1], src=None)
    print(f"{fname(f)}: 평면 {Wg * RES:.0f}x{Hg * RES:.0f} m, 바닥 {ZF:.2f} m, 천장 {np.percentile(ceil[walk], 10):.2f}~{np.percentile(ceil[walk], 90):.2f} m, "
          f"주 세트 {RUNS[pri]['name']}" + "".join(f", {RUNS[ri]['name']} 프레임 {len(u)}장 더" for ri, u in enumerate(use) if ri != pri and len(u)), flush=True)
del CLOUD


def stair_links(f):
    out = []
    for k, s in enumerate(STAIRS):
        R = RUNS[s["run"]]
        for rev, (ff, tf, i0, i1) in enumerate([(s["a"], s["b"], s["rows"][0], s["rows"][-1]), (s["b"], s["a"], s["rows"][-1], s["rows"][0])]):
            if ff != f:
                continue
            fw = R["Rc2w"][i1][:, 2]
            yaw = math.atan2(fw[1], fw[0]) + (math.pi if rev else 0.0)
            out.append(dict(id=k, rev=rev, x=float(R["C"][i0, 0]), y=float(R["C"][i0, 1]), to=tf, to_name=fname(tf),
                            ex=float(R["C"][i1, 0]), ey=float(R["C"][i1, 1]), eyaw=yaw, n=len(s["rows"][::2])))
    return out


# ---------- 사진 (층마다 처음 갈 때 읽음)
LOCK = threading.Lock()


def cam_rays(K, w, h):
    uu, vv = torch.meshgrid(torch.arange(w, device=dev, dtype=torch.float32), torch.arange(h, device=dev, dtype=torch.float32), indexing="xy")
    return torch.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(uu)], -1).reshape(-1, 3)


def sdf_at(D, p):
    g = torch.stack([(p[:, 0] - D["x0"]) / RES / (D["W"] - 1) * 2 - 1, (p[:, 1] - D["y0"]) / RES / (D["H"] - 1) * 2 - 1], -1)
    return F.grid_sample(D["SDF"], g[None, None], mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0]


def ceil_at(D, p):
    g = torch.stack([(p[:, 0] - D["x0"]) / RES / (D["W"] - 1) * 2 - 1, (p[:, 1] - D["y0"]) / RES / (D["H"] - 1) * 2 - 1], -1)
    return F.grid_sample(D["CEIL"], g[None, None], mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]


def box_dist(D, O, Dn, tmax=25.0, iters=48):
    """바닥 평면 + 칸마다 천장 높이 + 벽 거리장"""
    dz = Dn[:, 2]
    inf = torch.full_like(dz, tmax)
    tf = torch.where(dz < -1e-4, (D["ZF"] - O[2]) / dz.clamp(max=-1e-4), inf)
    tp = torch.minimum(tf, inf)
    hz = Dn[:, :2].norm(dim=1).clamp(min=1e-4)
    t = torch.zeros_like(dz)
    for _ in range(iters):
        sd = sdf_at(D, O[:2] + Dn[:, :2] * t[:, None])
        act = (sd > 0.03) & (t < tp)
        t = torch.where(act, t + (sd - 0.02).clamp(min=0.02) / hz, t)
    t = torch.minimum(t, tp)
    up = dz > 1e-4                                                    # 위로 가는 광선: 천장에 먼저 닿는지
    if up.any():
        tu, du = t[up], Dn[up]
        n_ = 24
        ss = torch.linspace(0, 1, n_ + 1, device=dev)[1:]
        prev = torch.zeros_like(tu); hitt = tu.clone()
        found = torch.zeros_like(tu, dtype=torch.bool)
        for s_ in ss:
            tt_ = tu * s_
            pz = O[2] + du[:, 2] * tt_
            above = (pz > ceil_at(D, O[:2] + du[:, :2] * tt_[:, None])) & ~found
            if above.any():
                lo, hi = prev[above], tt_[above]
                for _ in range(5):                                     # 이분법으로 다듬기
                    mid = (lo + hi) / 2
                    pm_ = O[2] + du[above][:, 2] * mid
                    ab = pm_ > ceil_at(D, O[:2] + du[above][:, :2] * mid[:, None])
                    hi = torch.where(ab, mid, hi); lo = torch.where(ab, lo, mid)
                hitt[above] = hi; found |= above
            prev = tt_
        t[up] = hitt
    return t


def load_floor(f):
    D = FD[f]
    if D["src"] is not None:
        return D["src"]
    t0 = time.time()
    imgs, pms, bzs, Rs, Cs, info, rid, shp = [], [], [], [], [], [], [], []
    Kd = torch.tensor([[KS[0, 0] / 2, 0, (KS[0, 2] + 0.5) / 2 - 0.5], [0, KS[1, 1] / 2, (KS[1, 2] + 0.5) / 2 - 0.5], [0, 0, 1]], dtype=torch.float32, device=dev)
    rc = cam_rays(Kd, sw // 2, sh // 2); rn = rc / rc.norm(dim=1, keepdim=True)
    for ri, R in enumerate(RUNS):
        for i in D["use"][ri][::a.src_step]:
            im = load_rgb(R, i, sw, sh)[:, :, ::-1].copy()
            Rt = torch.tensor(R["Rc2w"][i], dtype=torch.float32, device=dev); Ct = torch.tensor(R["C"][i], dtype=torch.float32, device=dev)
            with torch.no_grad():
                bz = (box_dist(D, Ct, rn @ Rt.T) * rn[:, 2]).reshape(sh // 2, sw // 2)
            shp.append(float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()))   # 흔들림 정도
            imgs.append(torch.from_numpy(im).to(dev)); pms.append(torch.from_numpy(person_mask(R, i, sw // 2, sh // 2)).to(dev)); rid.append(ri)
            bzs.append(bz.half()); Rs.append(Rt); Cs.append(Ct); info.append((R["name"], float(R["t"][i])))
    S = dict(img=torch.stack(imgs), pm=torch.stack(pms), bz=torch.stack(bzs), R=torch.stack(Rs), C=torch.stack(Cs), info=info,
             K=torch.tensor(KS, dtype=torch.float32, device=dev),
             sharp=(torch.tensor(shp, device=dev) / max(float(np.median(shp)), 1e-3)).clamp(0, 1.5),
             rid=torch.tensor(rid, device=dev), VM=torch.stack([torch.from_numpy(R["VM"]).to(dev) for R in RUNS]))
    D["src"] = S
    print(f"{fname(f)} 사진 {len(imgs)}장 준비 ({time.time() - t0:.0f}초, 사람 찍힌 사진 {int(sum(int(p.any()) for p in pms))}장)", flush=True)
    return S


def pick_sources(D, S, X, Dn, hit, maxn=6, m=3000):
    idx = torch.nonzero(hit).squeeze(1)
    if len(idx) == 0:
        return []
    idx = idx[torch.randperm(len(idx), device=dev)[:m]]
    P = X[idx]; Dp = Dn[idx]
    near = torch.nonzero((S["C"][:, None, :] - P[None, ::50, :]).norm(dim=2).min(1).values < 15).squeeze(1)
    if len(near) == 0:
        return []
    Xc = torch.einsum("nmk,nkj->nmj", P[None] - S["C"][near, None], S["R"][near])
    z = Xc[..., 2]; K = S["K"]
    u = K[0, 0] * Xc[..., 0] / z.clamp(min=1e-3) + K[0, 2]; v_ = K[1, 1] * Xc[..., 1] / z.clamp(min=1e-3) + K[1, 2]
    ok = (z > 0.2) & (u >= 0) & (u <= sw - 1) & (v_ >= 0) & (v_ <= sh - 1)
    g = torch.stack([u / (sw - 1) * 2 - 1, v_ / (sh - 1) * 2 - 1], -1)[:, None]
    zb = F.grid_sample(S["bz"][near, None].float(), g, mode="nearest", padding_mode="border", align_corners=True)[:, 0, 0]
    ok &= (z - zb).abs() < 0.04 * z + 0.06
    ok &= F.grid_sample(S["pm"][near, None].float(), g, mode="nearest", padding_mode="border", align_corners=True)[:, 0, 0] < 0.5
    ds = P[None] - S["C"][near, None]; ds = ds / ds.norm(dim=2, keepdim=True)
    q = ok * (0.6 + 0.4 * (ds * Dp[None]).sum(2)) / (1 + z.clamp(min=0) / 4)
    need = torch.ones(len(idx), device=dev)
    pick = []
    for _ in range(maxn):
        sc = (q * need[None]).sum(1)
        b = int(torch.argmax(sc))
        if sc[b] < 0.02 * len(idx):
            if not pick:                                   # 진단: 왜 못 골랐나
                DBG.update(near=len(near), best_ok=float(ok.float().mean(1).max()), inimg=float(((z > 0.2) & (u >= 0) & (u <= sw - 1) & (v_ >= 0) & (v_ <= sh - 1)).float().mean(1).max()))
            break
        pick.append(int(near[b])); need = need * (1 - 0.8 * ok[b].float()); q[b] = 0
    return pick


DBG = {}


def render_box(f, C, R, K, w, h):
    D = FD[f]; S = load_floor(f)
    rc = cam_rays(K, w, h); Dn = rc @ R.T; Dn = Dn / Dn.norm(dim=1, keepdim=True)
    t = box_dist(D, C, Dn)
    X = C + Dn * t[:, None]
    hit = t < 24.9
    DBG.clear()
    cand = pick_sources(D, S, X, Dn, hit)
    if not cand:
        tq = torch.quantile(t[::97], torch.tensor([0.0, 0.5, 1.0], device=dev)).tolist()
        print(f"[사진 없음] {fname(f)} 위치 ({C[0]:.1f}, {C[1]:.1f}) 상자 거리 최소·중앙·최대 {tq[0]:.2f}/{tq[1]:.2f}/{tq[2]:.2f} m, "
              f"벽까지 {float(sdf_at(D, C[None, :2])[0]):.2f} m, 사진 {len(S['C'])}장 중 15 m 안 {DBG.get('near', 0)}장, "
              f"사진 안에 들어오는 비율 최대 {DBG.get('inimg', 0):.2f}, 가림 확인 통과 최대 {DBG.get('best_ok', 0):.2f}", flush=True)
        # 대신: 가까운 사진을 가림 확인 없이 (그래도 회색보다 나음)
        dist = (S["C"][:, :2] - C[None, :2]).norm(dim=1)
        fwd = R[:, 2]
        cosd = (S["R"][:, :, 2] * fwd[None]).sum(1)
        sc = dist + 3 * (1 - cosd)
        cand = [int(k) for k in torch.argsort(sc)[:2].tolist() if dist[k] < 6]
        DBG["fb"] = True
    zt = X[:, 2]
    shade = torch.where(zt < D["ZF"] + 0.02, 0.55, torch.where(zt > ceil_at(D, X[:, :2]) - 0.02, 0.9, 0.78 + 0.08 * Dn[:, 0].abs()))
    base = shade[:, None].repeat(1, 3).reshape(h, w, 3)
    if not cand:
        return base, []
    cols, coss, oks = [], [], []
    for k in cand:
        Xc = (X - S["C"][k]) @ S["R"][k]
        z = Xc[:, 2]
        u = S["K"][0, 0] * Xc[:, 0] / z.clamp(min=1e-3) + S["K"][0, 2]; v_ = S["K"][1, 1] * Xc[:, 1] / z.clamp(min=1e-3) + S["K"][1, 2]
        ok = (z > 0.2) & (u >= 0) & (u <= sw - 1) & (v_ >= 0) & (v_ <= sh - 1) & hit
        g = torch.stack([u / (sw - 1) * 2 - 1, v_ / (sh - 1) * 2 - 1], -1)[None, None]
        zb = F.grid_sample(S["bz"][k].float()[None, None], g, mode="nearest", padding_mode="border", align_corners=True)[0, 0, 0]
        if not DBG.get("fb"):
            ok &= (z - zb).abs() < 0.04 * z + 0.06
        ok &= F.grid_sample(S["pm"][k].float()[None, None], g, mode="nearest", padding_mode="border", align_corners=True)[0, 0, 0] < 0.5
        ok &= vm_at(S, k, g)
        cols.append(F.grid_sample(S["img"][k].permute(2, 0, 1)[None].float() / 255, g, mode="bilinear", align_corners=True)[0, :, 0].T)
        ds = X - S["C"][k]; ds = ds / ds.norm(dim=1, keepdim=True)
        coss.append((Dn * ds).sum(1) - 0.05 * (z / 4)); oks.append(ok)
    Cs_ = torch.stack(coss); Ok = torch.stack(oks)
    cmax = torch.where(Ok, Cs_, torch.full_like(Cs_, -9)).max(0).values
    W_ = torch.exp((Cs_ - cmax[None]) / 0.06) * Ok                 # 사진 사이 경계를 부드럽게
    img = (torch.stack(cols) * W_[..., None]).sum(0) / W_.sum(0).clamp(min=1e-8)[:, None]
    has = (W_.sum(0) > 1e-6).reshape(h, w, 1)
    out = torch.where(has, img.reshape(h, w, 3), base)
    hole = ~has[..., 0]
    fr = float(hole.float().mean())
    if 0 < fr < 0.6:                                               # 사진이 없는 곳은 주변 색으로 자연스럽게 메움 (회색 판 대신)
        im8 = (out * 255).byte().cpu().numpy()
        hm = hole.cpu().numpy().astype(np.uint8) * 255
        sm = cv2.inpaint(cv2.resize(im8, (w // 2, h // 2)), cv2.resize(hm, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST), 4, cv2.INPAINT_TELEA)
        sm = cv2.GaussianBlur(cv2.resize(sm, (w, h)), (0, 0), 3)
        im8[hm > 0] = sm[hm > 0]
        out = torch.from_numpy(im8).to(dev).float() / 255
    return out, [S["info"][k] for k in cand]


# ---------- 가우시안 (있는 층만, 층마다 구간 여러 개)
GS = {}


def load_gs(fl_, pth, box, prio, name):
    sd = torch.load(pth, map_location=dev)
    G = {k: v.float() for k, v in sd.items()}
    GS.setdefault(fl_, []).append(dict(q=F.normalize(G["quats"], dim=-1), s=torch.exp(G["scales"]), o=torch.sigmoid(G["opacities"]),
                                       c=torch.cat([G["sh0"], G["shN"]], 1), m=G["means"], box=box, prio=prio, name=name))
    print(f"{fname(fl_)} 가우시안 {name}: {len(G['means']):,}개" + (f" (구간 E {box[0]:g}~{box[1]:g}, N {box[2]:g}~{box[3]:g})" if box else ""), flush=True)


if a.gs or a.gs_dir:
    from gsplat import rasterization  # noqa: E402
    for spec in a.gs:                                              # 직접 지정한 모델이 우선 (예: 2층 서쪽 날개 최종 모델)
        fl_, pth = spec.split(":", 1)
        box = None
        if "@" in pth:
            pth, bs = pth.rsplit("@", 1)
            box = [float(x) for x in bs.split(",")]
        load_gs(int(fl_), pth, box, 1, os.path.basename(os.path.dirname(os.path.dirname(pth))))
    if a.gs_dir and os.path.isdir(a.gs_dir):                         # 구간별로 학습한 모델 전부
        for d in sorted(os.listdir(a.gs_dir)):
            bj, pt = os.path.join(a.gs_dir, d, "box.json"), os.path.join(a.gs_dir, d, "dense", "params.pt")
            if os.path.exists(bj) and os.path.exists(pt):
                try:
                    info = json.load(open(bj))
                    load_gs(int(info["floor"]), pt, [float(x) for x in info["box"]], 0, d)
                except Exception as e:
                    print(f"3DGS {d} 읽기 실패: {e}", flush=True)
            torch.cuda.empty_cache()


def gs_pick(f, x, y):
    """이 위치를 그릴 3DGS 구간: 상자 안인 것 중 직접 지정한 모델 우선, 그다음 상자 가장자리에서 가장 먼 것"""
    best, bk = None, None
    for g in GS.get(f, []):
        b = g["box"]
        if b is None:
            inner = 1e3
        elif b[0] <= x <= b[1] and b[2] <= y <= b[3]:
            inner = min(x - b[0], b[1] - x, y - b[2], b[3] - y)
        else:
            continue
        key = (g["prio"], inner)
        if bk is None or key > bk:
            best, bk = g, key
    return best


def gs_ok(f, x, y):
    """이 위치에서 3DGS로 그릴 수 있나 (학습한 구간 안)"""
    return gs_pick(f, x, y) is not None


def render_gs(f, V, K, w, h, x=None, y=None):
    g = gs_pick(f, x, y) if x is not None else GS[f][0]
    img, _, _ = rasterization(g["m"], g["q"], g["s"], g["o"], g["c"], V[None], K[None], w, h,
                              sh_degree=int(round(math.sqrt(g["c"].shape[1]))) - 1, packed=False,
                              near_plane=0.05, far_plane=60.0, backgrounds=torch.ones(1, 3, device=dev) * 0.85)
    return img[0].clamp(0, 1)


def vm_at(S, k, g):
    """사진 k의 (u,v) 자리가 왜곡 펴기 뒤 검은 테두리가 아닌지"""
    return F.grid_sample(S["VM"][int(S["rid"][k])].float()[None, None], g, mode="nearest", padding_mode="zeros", align_corners=True)[0, 0, 0] > 0.5


def sample_src(S, k, X, hit, loose=False):
    """사진 k에서 점 X의 색과 쓸 수 있는지 (사진 안, 앞쪽, 안 가려짐, 사람 아님)"""
    Xc = (X - S["C"][k]) @ S["R"][k]
    z = Xc[:, 2]
    u = S["K"][0, 0] * Xc[:, 0] / z.clamp(min=1e-3) + S["K"][0, 2]; v_ = S["K"][1, 1] * Xc[:, 1] / z.clamp(min=1e-3) + S["K"][1, 2]
    ok = (z > 0.2) & (u >= 0) & (u <= sw - 1) & (v_ >= 0) & (v_ <= sh - 1) & hit
    g = torch.stack([u / (sw - 1) * 2 - 1, v_ / (sh - 1) * 2 - 1], -1)[None, None]
    zb = F.grid_sample(S["bz"][k].float()[None, None], g, mode="nearest", padding_mode="border", align_corners=True)[0, 0, 0]
    ok &= (z - zb).abs() < (0.12 * z + 0.15 if loose else 0.04 * z + 0.06)
    ok &= F.grid_sample(S["pm"][k].float()[None, None], g, mode="nearest", padding_mode="border", align_corners=True)[0, 0, 0] < 0.5
    ok &= vm_at(S, k, g)
    col = F.grid_sample(S["img"][k].permute(2, 0, 1)[None].float() / 255, g, mode="bilinear", align_corners=True)[0, :, 0].T
    return col, ok


def plane_src(S, k, C, Dn, hfill=None):
    """사진 k를 평면 하나(사진 정면, 화면 가운데 깊이)로 옮겨 붙임 = 사진 전체에 같은 변환(호모그래피)
    → 직선은 직선 그대로, 물결·구부러짐 없음. 제자리에서 돌면 정확히 맞고, 앞뒤로 조금 움직이면 확대·축소처럼 보임"""
    n = S["R"][k][:, 2]; Cs = S["C"][k]
    bz = S["bz"][k].float(); hh, ww = bz.shape
    d = float(torch.quantile(bz[hh // 4:3 * hh // 4, ww // 4:3 * ww // 4].reshape(-1)[::5], 0.4).clamp(1.5, 15.0))
    de = max(d - float((C - Cs) @ n), 0.8)                         # 지금 위치에서 그 평면까지
    den = Dn @ n
    X = C + Dn * (de / den.clamp(min=1e-3))[:, None]
    Xc = (X - Cs) @ S["R"][k]
    z = Xc[:, 2]
    u = S["K"][0, 0] * Xc[:, 0] / z.clamp(min=1e-3) + S["K"][0, 2]; v_ = S["K"][1, 1] * Xc[:, 1] / z.clamp(min=1e-3) + S["K"][1, 2]
    ok = (den > 0.05) & (z > 0.1) & (u >= 0) & (u <= sw - 1) & (v_ >= 0) & (v_ <= sh - 1)
    g = torch.stack([u / (sw - 1) * 2 - 1, v_ / (sh - 1) * 2 - 1], -1)[None, None]
    ok &= vm_at(S, k, g)
    ok &= F.grid_sample(S["pm"][k].float()[None, None], g, mode="nearest", padding_mode="border", align_corners=True)[0, 0, 0] < 0.5
    col = F.grid_sample(S["img"][k].permute(2, 0, 1)[None].float() / 255, g, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T
    return col, ok, torch.stack([u, v_], 1), den > 0.05


ORB = cv2.ORB_create(2000, fastThreshold=10)
BFM = cv2.BFMatcher(cv2.NORM_HAMMING)
FEAT, HC = {}, {}


def feat(f, S, k):
    key = (f, k)
    if key not in FEAT:
        g = cv2.cvtColor(S["img"][k].cpu().numpy(), cv2.COLOR_RGB2GRAY)
        g = cv2.createCLAHE(2.0, (8, 8)).apply(g)                  # 흰 벽에서도 특징점이 나오게
        pm = cv2.resize(S["pm"][k].cpu().numpy().astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
        m = (S["VM"][int(S["rid"][k])].cpu().numpy() & (pm == 0)).astype(np.uint8) * 255   # 사람·검은 테두리 빼고
        kp, des = ORB.detectAndCompute(g, m)
        FEAT[key] = (np.float32([p.pt for p in kp]).reshape(-1, 2), des)
    return FEAT[key]


def homog(f, S, a, b):
    """사진 a의 픽셀 → 사진 b의 픽셀 (두 사진의 같은 점을 직접 맞춰서 구함 = 자세 오차와 상관없이 그림이 맞물림)"""
    key = (f, a, b)
    if key in HC:
        return HC[key]
    H = None
    pa, da = feat(f, S, a); pb, db = feat(f, S, b)
    if da is not None and db is not None and len(da) >= 30 and len(db) >= 30:
        mm = BFM.knnMatch(da, db, k=2)
        good = [m[0] for m in mm if len(m) == 2 and m[0].distance < 0.8 * m[1].distance]
        if len(good) >= 30:
            A = pa[[m.queryIdx for m in good]]; B = pb[[m.trainIdx for m in good]]
            H_, inl = cv2.findHomography(A, B, cv2.RANSAC, 4.0, maxIters=3000)
            if H_ is not None and inl is not None and int(inl.sum()) >= 30 and inl.mean() > 0.25:
                H_ = H_ / H_[2, 2]
                dt = np.linalg.det(H_[:2, :2])
                c4 = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]).reshape(-1, 1, 2)
                q4 = cv2.perspectiveTransform(c4, H_).reshape(-1, 2)
                conv = cv2.isContourConvex(q4.astype(np.float32).reshape(-1, 1, 2))
                if 0.4 < dt < 2.5 and conv and np.abs(H_[2, :2]).max() < 2e-3:
                    H = torch.tensor(H_, dtype=torch.float32, device=dev)
    HC[key] = H
    return H


def rot_h(S, a, b):
    """자세(회전)만으로 구한 사진 a → b 변환 (같은 자리에서 고개만 돌렸다고 볼 때)"""
    Kt = S["K"]
    return Kt @ S["R"][b].T @ S["R"][a] @ torch.linalg.inv(Kt)


def h_dev(H1, H2):
    c4 = torch.tensor([[0, 0, 1], [sw, 0, 1], [sw, sh, 1], [0, sh, 1], [sw / 2, sh / 2, 1]], dtype=torch.float32, device=dev)
    p1 = c4 @ H1.T; p2 = c4 @ H2.T
    if (p1[:, 2] <= 1e-6).any() or (p2[:, 2] <= 1e-6).any():
        return 1e9
    return float(((p1[:, :2] / p1[:, 2:]) - (p2[:, :2] / p2[:, 2:])).norm(dim=1).max())


def pair_h(f, S, a, b, d):
    """그림으로 맞춘 변환을 쓰되, 자세로 예상한 것과 크게 다르면(잘못 맞춘 것) 버림
    같은 자리(0.6 m 안)면 그림으로 못 맞춰도 자세 회전만으로 이어 붙임 (흰 벽처럼 특징점 없는 곳)"""
    Hr = rot_h(S, a, b)
    H = homog(f, S, a, b)
    lim = (0.12 if d < 1.2 else 0.25) * sw
    if H is not None and h_dev(H, Hr) < lim:
        return H
    return Hr if d < 0.6 else None


def stitch_src(S, k, H, uvp):
    """주 사진 평면 좌표 uvp → 사진 k 좌표 (H: 주 사진 → k) 로 색 가져오기"""
    q = torch.cat([uvp, torch.ones_like(uvp[:, :1])], 1) @ H.T
    zq = q[:, 2]
    u = q[:, 0] / zq.clamp(min=1e-6); v_ = q[:, 1] / zq.clamp(min=1e-6)
    ok = (zq > 1e-6) & (u >= 0) & (u <= sw - 1) & (v_ >= 0) & (v_ <= sh - 1)
    g = torch.stack([u / (sw - 1) * 2 - 1, v_ / (sh - 1) * 2 - 1], -1)[None, None]
    ok &= vm_at(S, k, g)
    ok &= F.grid_sample(S["pm"][k].float()[None, None], g, mode="nearest", padding_mode="border", align_corners=True)[0, 0, 0] < 0.5
    col = F.grid_sample(S["img"][k].permute(2, 0, 1)[None].float() / 255, g, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T
    ed = torch.minimum(torch.minimum(u, sw - 1 - u), torch.minimum(v_, sh - 1 - v_)).clamp(min=0)
    return col, ok, (ed / (0.08 * sw)).clamp(0, 1) + 1e-3


def render_one(f, C, R, K, w, h):
    """영상 따라가기 모드: 지금 위치·방향에 가장 가까운 실제 사진 한 장을 통째로 보여 줌
    여러 사진을 픽셀마다 섞으면 사진마다 다른 자세 오차가 조각조각 드러나고, 울퉁불퉁한 벽 모양으로 옮기면 물결처럼 휨
    → 사진 한 장 전체에 같은 변환 하나만 씀 (영상 한 프레임을 살짝 돌리고 확대한 것과 같음)
    그 사진 밖(가장자리)만 다음 사진으로 채우고, 색을 주 사진에 맞춘 뒤 경계를 부드럽게 섞음"""
    D = FD[f]; S = load_floor(f)
    rc = cam_rays(K, w, h); Dn = rc @ R.T; Dn = Dn / Dn.norm(dim=1, keepdim=True)
    fwd = R[:, 2]
    dist = (S["C"] - C[None]).norm(dim=1); cosd = (S["R"][:, :, 2] * fwd[None]).sum(1)
    score = dist + 2.5 * (1 - cosd) + 1.2 * (1 - S["sharp"].clamp(max=1))   # 흔들린 사진은 덜 고름
    score[(cosd < 0.3) | (dist > 8)] = 1e9
    order = [int(k) for k in torch.argsort(score)[:12].tolist() if score[k] < 1e9]
    near3 = torch.nonzero(dist < 3).squeeze(1)                     # 가까운 사진 중 지금 시선과 가장 비슷한 방향 (뷰어가 시선을 되돌릴 곳)
    kd = int(near3[torch.argmax(cosd[near3])]) if len(near3) else int(torch.argmin(dist))
    fwd_k = S["R"][kd][:, 2]; vdir = math.atan2(float(fwd_k[1]), float(fwd_k[0]))
    if not order:                                                  # 이 방향을 본 사진이 근처에 없음 (뒤돌아보기 등)
        out, used = render_box(f, C, R, K, w, h)
        DBG["view"] = f"0.00,{vdir:.4f}"
        return out, used
    best, bcov, bres = None, -1e9, None
    for k in order[:5]:                                            # 화면을 가장 많이 덮는 가까운 사진을 주 사진으로
        col, ok, uv, fr_ = plane_src(S, k, C, Dn)
        cov = float(ok.float().mean()) - 0.12 * float(score[k])
        if cov > bcov:
            best, bcov, bres = k, cov, (col, ok, uv, fr_)
    colp, okp, uvp, frp = bres
    DBG["one"] = ""; DBG["view"] = ""
    acc = torch.zeros_like(colp); got = torch.zeros_like(okp)
    used = [best]
    # 1) 주 사진에 없는 곳(사람이 가린 곳 + 가장자리)은 앞뒤 시간에 찍은 다른 사진을 주 사진에 "그림으로 맞춰서" 이어 붙임
    #    (두 사진의 같은 점을 찾아 맞춤 = 파노라마 잇기. 자세·벽 위치 오차가 있어도 이음새가 맞물림)
    #    벽·문은 안 움직이니, 사람이 가린 자리는 사람이 없을 때 찍은 사진의 색으로 채움
    nst, nh = 0, 0
    if float((~okp).float().mean()) > 0.003:
        dist2 = (S["C"] - S["C"][best][None]).norm(dim=1)
        cos2 = (S["R"][:, :, 2] * S["R"][best][:, 2][None]).sum(1)
        # 가장자리는 "같은 자리"(1.2 m 안)에서 고개만 돌려 찍은 사진만 씀 → 회전만 다르니 그림으로 정확히 맞물림
        # 다른 자리에서 찍은 사진은 원근이 달라 아무리 맞춰도 깨짐 → 주 사진 안쪽(사람이 가린 곳)만 채움
        pool = torch.nonzero((dist2 < 3.0) & (cos2 > 0.0)).squeeze(1).tolist()
        pool = sorted(pool, key=lambda k: float(dist2[k]) + 1.0 * (1 - float(cos2[k])) + 0.8 * (1 - float(S["sharp"][k].clamp(max=1))))[:16]
        inb = (uvp[:, 0] >= 0) & (uvp[:, 0] <= sw - 1) & (uvp[:, 1] >= 0) & (uvp[:, 1] <= sh - 1) & frp
        cs, ws_ = [], []
        for k in pool:
            if k == best:
                continue
            H = pair_h(f, S, best, k, float(dist2[k]))
            if H is None:
                continue
            nh += 1
            col, ok, wt = stitch_src(S, k, H, uvp)
            ok &= frp
            if float(dist2[k]) > 1.2:
                ok &= inb
            if int((ok & ~okp).sum()) < 50:
                continue
            ov = ok & okp
            if ov.sum() > 200:                                     # 밝기·색을 주 사진에 맞춤
                col = (col * (colp[ov].mean(0) / col[ov].mean(0).clamp(min=1e-3))).clamp(0, 1)
            cs.append(col); ws_.append(wt * ok * (0.3 + float(S["sharp"][k].clamp(max=1))) / (1 + float(dist2[k]))); used.append(k)
            if len(cs) >= 8:
                break
        nst = len(cs)
        if cs:
            Wt = torch.stack(ws_); ws = Wt.sum(0)
            bi = Wt.argmax(0)                                      # 픽셀마다 한 장만 (여러 장 평균 = 겹쳐 보이고 흐려짐)
            fillc = torch.stack(cs)[bi, torch.arange(len(bi), device=dev)]
            fill = ws > 1e-4                                       # 주 사진과 겹치는 곳도 받아 둠 (경계 섞기용)
            acc[fill] = fillc[fill]; got |= fill
    # 2) 그래도 빈 가장자리: 가까운 사진을 평면으로 옮겨 채움
    for k in order:
        if k == best or float((~(okp | got)).float().mean()) < 0.005:
            continue
        if float((S["C"][k] - S["C"][best]).norm()) > 1.2:          # 다른 자리 사진은 가장자리에 안 씀 (깨져 보임)
            continue
        col, ok, _, _ = plane_src(S, k, C, Dn)
        if (ok & ~okp & ~got).sum() < 50:                          # 주 사진 밖을 새로 채우는 게 없으면 안 씀
            continue
        ov = ok & okp
        if ov.sum() > 200:                                         # 겹치는 곳으로 밝기·색 맞춤
            col = (col * (colp[ov].mean(0) / col[ov].mean(0).clamp(min=1e-3))).clamp(0, 1)
        new = ok & ~got
        acc[new] = col[new]; got |= new; used.append(k)
        if len(used) >= 8:
            break
    a_ = okp.float().reshape(1, 1, h, w)
    r_ = max(4, w // 40)
    a_ = F.avg_pool2d(F.pad(a_, (r_, r_, r_, r_), mode="replicate"), 2 * r_ + 1, stride=1).reshape(-1)   # 경계 부드럽게
    a_ = torch.where(okp, a_.clamp(0, 1), torch.zeros_like(a_))
    a_ = torch.where(got, a_, torch.where(okp, torch.ones_like(a_), a_))  # 다음 사진이 없는 곳은 주 사진 그대로
    img = colp * a_[:, None] + acc * (1 - a_[:, None])
    has = (okp | got).reshape(h, w)
    out = img.reshape(h, w, 3)
    hole = ~has; fr = float(hole.float().mean())
    DBG["view"] = f"{float((okp | got).float().mean()):.2f},{vdir:.4f}"
    DBG["one"] = f"p{float(okp.float().mean()):.2f} f{float((got & ~okp).float().mean()):.2f} h{fr:.2f} n{len(used)} H{nh} st{nst}"
    if fr > 0:                                                     # 남은 빈 곳: 주변 색을 번지게 (회색 판·검은 판 대신)
        im8 = (out * 255).byte().cpu().numpy(); hm = hole.cpu().numpy().astype(np.uint8) * 255
        s_ = 4
        sm = cv2.inpaint(cv2.resize(im8, (w // s_, h // s_), interpolation=cv2.INTER_AREA),
                         cv2.dilate(cv2.resize(hm, (w // s_, h // s_), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8)), 6, cv2.INPAINT_TELEA)
        sm = cv2.GaussianBlur(cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 4)
        al = cv2.GaussianBlur(hm.astype(np.float32) / 255, (0, 0), 3)[..., None]
        al = np.maximum(al, (hm > 0)[..., None].astype(np.float32))
        im8 = (im8 * (1 - al) + sm * al).astype(np.uint8)
        out = torch.from_numpy(im8).to(dev).float() / 255
    return out, [S["info"][k] for k in used]


LOADLOCK = threading.Lock()


def ensure_floor(f):
    with LOADLOCK:
        load_floor(f)


def bg_preload(first):
    for f in [x for x in FLOORS if x != first]:
        try:
            ensure_floor(f)
        except Exception as e:
            print(f"{fname(f)} 준비 실패: {e}", flush=True)
    print("모든 층 사진 준비 끝", flush=True)


def render(f, x, y, yaw, pitch, w, h, mode, z=None, raw=False):
    fw = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
    xr = np.cross(fw, [0, 0, 1.0]); xr /= np.linalg.norm(xr)
    R = np.stack([xr, np.cross(fw, xr), fw], 1)
    C = np.array([x, y, FD[f]["ZF"] + a.cam_h if z is None else z])
    fx = w / 2 / math.tan(math.radians(a.hfov) / 2)
    K = torch.tensor([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    with LOCK, torch.no_grad():
        DBG["gs"] = ""
        if mode == "gs" and not gs_ok(f, x, y):
            DBG["gs"] = "out"; mode = "one"                           # 3DGS 학습 구간 밖 → 영상 따라가기로
        if mode == "gs" and f in GS:
            DBG["gs"] = "in"
            V = np.eye(4); V[:3, :3] = R.T; V[:3, 3] = -R.T @ C
            out, used = render_gs(f, torch.tensor(V, dtype=torch.float32, device=dev), K, w, h, x, y), []
        elif mode == "box":
            out, used = render_box(f, torch.tensor(C, dtype=torch.float32, device=dev), torch.tensor(R, dtype=torch.float32, device=dev), K, w, h)
        else:
            out, used = render_one(f, torch.tensor(C, dtype=torch.float32, device=dev), torch.tensor(R, dtype=torch.float32, device=dev), K, w, h)
        im = (out * 255).byte().cpu().numpy()
    if raw:
        return im[:, :, ::-1].copy(), used
    return cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(), used


def grid_json(f):
    D = FD[f]
    ok, png = cv2.imencode(".png", D["mapimg"])
    R0 = RUNS[D["pri"]]
    on = np.flatnonzero(R0["FL"] == f)
    i = on[len(on) // 10]; j = on[min(len(on) - 1, len(on) // 10 + 10)]
    d = R0["C"][j, :2] - R0["C"][i, :2]
    rp = np.argwhere(D["rail"])                                     # 시작점을 레일 위로
    sx, sy = R0["C"][i, 0], R0["C"][i, 1]
    if len(rp):
        k_ = np.argmin((rp[:, 0] - (sy - D["y0"]) / RES) ** 2 + (rp[:, 1] - (sx - D["x0"]) / RES) ** 2)
        sx, sy = D["x0"] + rp[k_, 1] * RES, D["y0"] + rp[k_, 0] * RES
    return dict(floor=f, name=fname(f), floors=[[x, fname(x)] for x in FLOORS], x0=D["x0"], y0=D["y0"], res=RES, w=D["W"], h=D["H"],
                free=base64.b64encode(np.packbits(D["walk"].astype(np.uint8)).tobytes()).decode(),
                map="data:image/png;base64," + base64.b64encode(png.tobytes()).decode(),
                start=[float(sx), float(sy), math.atan2(d[1], d[0])],
                rail=base64.b64encode(np.packbits(D["rail"].astype(np.uint8)).tobytes()).decode(),
                sk=base64.b64encode(np.packbits(D["sk"].astype(np.uint8)).tobytes()).decode(),
                nodes=D["nodes"], stairs=stair_links(f), gs=bool(GS.get(f)), gsbox=GS[f][0]["box"] if GS.get(f) else None,
                gsboxes=[g["box"] for g in GS.get(f, []) if g["box"]], axis=TH0)


PAGE = r"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>2호관 실내</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;overflow:hidden}
#v{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;cursor:grab}
#hud{position:absolute;left:12px;top:10px;background:#000a;padding:8px 12px;border-radius:8px;font-size:14px;line-height:1.6;max-width:60%}
#mm{position:absolute;right:12px;bottom:12px;background:#fff;border-radius:8px;opacity:.92}
#st{position:absolute;left:50%;bottom:40px;transform:translateX(-50%);background:#0a5c;padding:10px 18px;border-radius:10px;font-size:18px;display:none}
select,input{vertical-align:middle}</style>
<img id="v"><img id="v2" style="position:absolute;inset:0;width:100%;height:100%;object-fit:cover;opacity:0;pointer-events:none"><canvas id="mm"></canvas><div id="st"></div>
<div id="hud"><b>2호관 <span id="fl"></span></b> · 층 바로가기 <select id="sel"></select><br>
↑↓ / W S: 앞뒤 · ←→ / A D: 돌기 · Q E: 옆걸음 · 마우스 끌기: 둘러보기 · <b>N / B: 앞·뒤 지점으로</b> · <b>F: 계단</b> · <b>R: 곧게 걷기/자유</b> · <span id="mk"></span><br>
<b>미니맵 클릭: 그 자리로 이동</b> · 이동: <span id="rm"></span> · <span id="nd"></span><br>
화면: <span id="md"></span><br>
속도 <input id="sp" type="range" min="0.3" max="4" step="0.1" value="1.4"> <span id="spv"></span> m/s · <span id="pos"></span></div>
<script>
let LASTTURN=0,VCOV=1,VDIR=null,G=null,bits=null,rbits=null,skb=null,S={x:0,y:0,yaw:0,pitch:0},MODE=0,RAIL=1,TGT=null,dirty=1,busy=0,last=performance.now(),playing=0;const K={},mimg=new Image();
const dec=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));function bit(b,gx,gy){if(gx<0||gy<0||gx>=G.w||gy>=G.h)return 0;const k=gy*G.w+gx;return (b[k>>3]>>(7-(k&7)))&1}
const v=document.getElementById('v'),mm=document.getElementById('mm'),sel=document.getElementById('sel'),st=document.getElementById('st');
async function setFloor(f,pos){const r=await fetch('/grid?f='+f);G=await r.json();bits=dec(G.free);rbits=dec(G.rail);skb=dec(G.sk);TGT=null;mimg.src=G.map;
 const MS=Math.min(1.6,380/Math.max(G.w,G.h*1.2));mm.width=G.w*MS;mm.height=G.h*MS;mm.MS=MS;
 if(pos){S.x=pos[0];S.y=pos[1];S.yaw=pos[2]}else{S.x=G.start[0];S.y=G.start[1];S.yaw=G.start[2]}S.pitch=0;
 document.getElementById('fl').textContent=G.name;sel.innerHTML=G.floors.map(([k,n])=>`<option value="${k}" ${k==G.floor?'selected':''}>${n}</option>`).join('');
 document.getElementById('mk').textContent=(G.gs?'M: 영상 따라가기 ↔ 가우시안(3DGS, 지도의 초록 상자 안)':'이 층은 3DGS 없음')+' · Shift+M: 비교용 옛 방식';if(!G.gs&&MODE==2)MODE=0;dirty=1}
sel.onchange=()=>setFloor(+sel.value);
mm.style.cursor='crosshair';mm.title='지도를 누르면 그 자리로 이동';
mm.addEventListener('click',e=>{if(!G||playing)return;const r=mm.getBoundingClientRect(),MS=mm.MS;   // 미니맵 클릭 → 그 자리(가장 가까운 걸을 수 있는 곳)로 이동
 const px=(e.clientX-r.left)*mm.width/r.width,py=(e.clientY-r.top)*mm.height/r.height;
 const gx0=Math.floor(px/MS),gy0=Math.floor((mm.height-py)/MS);let b=null;
 for(let rr=0;rr<=80&&!b;rr++)for(let dy=-rr;dy<=rr&&!b;dy++)for(let dx=-rr;dx<=rr;dx++){if(Math.max(Math.abs(dx),Math.abs(dy))!==rr)continue;
  if(bit(bits,gx0+dx,gy0+dy)){b=[G.x0+(gx0+dx+0.5)*G.res,G.y0+(gy0+dy+0.5)*G.res];break}}
 if(b){S.x=b[0];S.y=b[1];TGT=null;
  // 바라보는 방향: 건물 축 네 방향 중 지금 방향과 가까우면서 앞이 트인 쪽 (벽을 보고 서지 않게)
  let by=S.yaw,bs=-1e9;for(let k=0;k<4;k++){const yw=G.axis+k*Math.PI/2;let run=0;
   for(let d=0.2;d<15;d+=0.2){if(!walk(S.x+Math.cos(yw)*d,S.y+Math.sin(yw)*d))break;run=d}
   const dd=Math.abs(Math.atan2(Math.sin(yw-S.yaw),Math.cos(yw-S.yaw)));const sc=Math.min(run,8)-dd*1.5;if(sc>bs){bs=sc;by=yw}}
  S.yaw=by;S.pitch=0;dirty=1}});
function walk(x,y){const gx=Math.floor((x-G.x0)/G.res),gy=Math.floor((y-G.y0)/G.res);return bit(bits,gx,gy)}
function tryMove(dx,dy){const n=Math.max(1,Math.ceil(Math.hypot(dx,dy)/0.04));let moved=false;   // 4 cm씩 나눠 확인 → 벽을 건너뛰지 못함
 for(let i=0;i<n;i++){const ex=dx/n,ey=dy/n;if(walk(S.x+ex,S.y+ey)){S.x+=ex;S.y+=ey;moved=true}else if(walk(S.x+ex,S.y)){S.x+=ex;moved=true}else if(walk(S.x,S.y+ey)){S.y+=ey;moved=true}else break}return moved}
function wrap(a){return ((a+Math.PI*3)%(Math.PI*2))-Math.PI}
function axisDir(yaw){let b=null,bd=0.45;for(let k=0;k<4;k++){const a=G.axis+k*Math.PI/2,d=Math.abs(wrap(yaw-a));if(d<bd){bd=d;b=a}}return b}   // 건물 축 ±25°
function sideDist(px,py){let d=0;while(d<3.0){d+=0.05;if(!walk(S.x+px*d,S.y+py*d))return d}return 99}
function center(){const gx=Math.floor((S.x-G.x0)/G.res),gy=Math.floor((S.y-G.y0)/G.res);let b=null,bd=1e9;
 for(let dy=-7;dy<=7;dy++)for(let dx=-7;dx<=7;dx++){if(bit(skb,gx+dx,gy+dy)){const d=dx*dx+dy*dy;if(d<bd){bd=d;b=[G.x0+(gx+dx+0.5)*G.res,G.y0+(gy+dy+0.5)*G.res]}}}return b}
function nextNode(dir){let b=null,bd=1e9;const fx=Math.cos(S.yaw)*dir,fy=Math.sin(S.yaw)*dir;
 for(const n of G.nodes){const dx=n.x-S.x,dy=n.y-S.y,d=Math.hypot(dx,dy);if(d<1.0||d>40)continue;const c=(dx*fx+dy*fy)/d;if(c<0.6)continue;const sc=d*(2-c);if(sc<bd){bd=sc;b=n}}return b}
function nearNode(){let b=null,bd=1.2;for(const n of G.nodes){const d=Math.hypot(n.x-S.x,n.y-S.y);if(d<bd){bd=d;b=n}}return b}
function nearStair(){let b=null,bd=1.6;for(const s of G.stairs){const d=Math.hypot(s.x-S.x,s.y-S.y);if(d<bd){bd=d;b=s}}return b}
async function useStair(s){playing=1;st.style.display='block';st.textContent=`계단으로 ${s.to_name} 이동 중… (실제 계단 영상)`;
 for(let j=0;j<s.n;j++){const k=s.rev?s.n-1-j:j;const r=await fetch(`/stair?id=${s.id}&k=${k}`);const b=await r.blob();const u=URL.createObjectURL(b);v.src=u;await new Promise(z=>setTimeout(z,60))}
 st.style.display='none';await setFloor(s.to,[s.ex,s.ey,s.eyaw]);playing=0}
addEventListener('keydown',e=>{const k=e.key.toLowerCase();if(k==='m'&&!K[k]&&G){MODE=e.shiftKey?(MODE==1?0:1):(G.gs?(MODE==2?0:2):0);dirty=1}
 if(k==='r'&&!K[k]){RAIL=1-RAIL}if((k==='n'||k==='b')&&!K[k]&&G&&!playing){const n=nextNode(k==='n'?1:-1);if(n)TGT=n}
 if(k==='f'&&!K[k]&&!playing&&G){const s=nearStair();if(s)useStair(s)}K[k]=1;if(e.key.startsWith('Arrow'))e.preventDefault()});
addEventListener('keyup',e=>K[e.key.toLowerCase()]=0);let drag=null;
v.addEventListener('mousedown',e=>{drag=[e.clientX,e.clientY];v.style.cursor='grabbing'});addEventListener('mouseup',()=>{drag=null;v.style.cursor='grab'});
addEventListener('mousemove',e=>{if(!drag)return;S.yaw-=(e.clientX-drag[0])*0.004;S.pitch=Math.max(-1.2,Math.min(1.2,S.pitch-(e.clientY-drag[1])*0.004));drag=[e.clientX,e.clientY];dirty=1});
function step(t){const dt=Math.min(0.1,(t-last)/1000);last=t;requestAnimationFrame(step);if(!G||playing)return;
 const sp=+document.getElementById('sp').value;document.getElementById('spv').textContent=sp.toFixed(1);
 let f=(K['w']||K['arrowup']?1:0)-(K['s']||K['arrowdown']?1:0),sd=(K['e']?1:0)-(K['q']?1:0),tr=(K['a']||K['arrowleft']?1:0)-(K['d']||K['arrowright']?1:0);
 if(tr){S.yaw+=tr*1.6*dt;dirty=1}
 if(tr||drag||TGT)LASTTURN=t;
 if(MODE==0&&VDIR!==null&&VCOV<0.8&&t-LASTTURN>600&&!f&&!sd){const da=wrap(VDIR-S.yaw);   // 사진이 없는 쪽을 보고 서 있으면, 사진 있는 방향으로 시선을 천천히 되돌림
  if(Math.abs(da)>0.03){S.yaw+=Math.max(-0.9*dt,Math.min(0.9*dt,da));dirty=1}}
 if(TGT){if(f||sd)TGT=null;else{const dx=TGT.x-S.x,dy=TGT.y-S.y,d=Math.hypot(dx,dy);if(d<0.08){TGT=null}else{const st=Math.min(d,sp*1.5*dt);
   const ty=Math.atan2(dy,dx);const da=wrap(ty-S.yaw);if(d>0.5)S.yaw+=Math.max(-2*dt,Math.min(2*dt,da));
   if(!tryMove(dx/d*st,dy/d*st))TGT=null;dirty=1}}}
 if(f||sd){let mv=S.yaw;const ax=(RAIL&&f&&!sd)?axisDir(f>0?S.yaw:S.yaw+Math.PI):null;
  if(ax!==null){mv=ax;if(!tr&&!drag){const da=wrap(ax+(f>0?0:Math.PI)-S.yaw);S.yaw+=Math.max(-1.2*dt,Math.min(1.2*dt,da))}}   // 직진: 건물 축 방향으로 곧게, 시선도 천천히 축에 맞춤
  const dx=(Math.cos(mv)*Math.abs(f)*(ax!==null?1:f)+Math.sin(S.yaw)*sd)*sp*dt,dy=(Math.sin(mv)*Math.abs(f)*(ax!==null?1:f)-Math.cos(S.yaw)*sd)*sp*dt;
  tryMove(dx,dy);
  if(ax!==null){const px=-Math.sin(ax),py=Math.cos(ax),dl=sideDist(px,py),dr=sideDist(-px,-py);   // 복도면 양쪽 벽 가운데로 천천히
   if(dl<3&&dr<3){const off=(dl-dr)/2;tryMove(px*off*Math.min(1,1.5*dt),py*off*Math.min(1,1.5*dt))}}
  dirty=1}
 document.getElementById('rm').textContent=RAIL?'곧게 걷기 (건물 축 방향 + 복도 가운데)':'자유';const nn=nearNode();
 document.getElementById('nd').textContent=nn?`지점: ${nn.kind}`:(TGT?`다음 지점(${TGT.kind})으로 이동 중`:'');
 if(dirty&&!busy){busy=1;dirty=0;const w=Math.min(960,innerWidth),h=Math.round(w*innerHeight/innerWidth);
  fetch(`/frame?f=${G.floor}&x=${S.x}&y=${S.y}&yaw=${S.yaw}&pitch=${S.pitch}&w=${w}&h=${h}&gs=${MODE}`).then(r=>{if(r.status==503){document.getElementById('md').textContent=G.name+' 사진 준비 중… (층마다 처음 한 번, 잠시만 기다려 주세요)';setTimeout(()=>{busy=0;dirty=1},1000);throw 'wait'}
   const us=r.headers.get('X-Used');const xv=r.headers.get('X-View');
   if(xv&&MODE==0){const p_=xv.split(',');VCOV=+p_[0];VDIR=+p_[1]}else{VCOV=1;VDIR=null}
   const nm=['영상 따라가기','상자+여러 사진','가우시안'][MODE];const prim=us?us.split(',')[0]:'';const xg=r.headers.get('X-GS');
   document.getElementById('md').textContent=MODE==2&&xg==='in'?'가우시안(3DGS): 찍지 않은 위치도 그림':
    (MODE==2&&xg==='out'?'가우시안: 학습한 구간 밖 (지도의 초록 상자 안만 3DGS) → 영상 따라가기로 보여줌':
    (us?`${nm}: 영상 ${prim}초 사진`+(us.split(',').length>1?` (가장자리 ${us.split(',').slice(1).join('초, ')}초)`:''):`${nm}: 이 방향 사진 없음`));
   return r.blob().then(b=>[b,prim])})
  .then(([b,prim])=>{const u=URL.createObjectURL(b);
   if(MODE==0&&prim&&window.PRIM&&prim!==window.PRIM){const v2=document.getElementById('v2');v2.style.transition='none';v2.style.opacity=0;   // 사진이 바뀔 때 0.25초 겹쳐 바꿈
    v2.onload=()=>{v2.style.transition='opacity .25s';v2.style.opacity=1;setTimeout(()=>{v.src=u;v2.style.transition='none';v2.style.opacity=0;busy=0},260)};v2.src=u}
   else{v.onload=()=>URL.revokeObjectURL(u);v.src=u;busy=0}window.PRIM=prim}).catch(e=>{if(e!=='wait')busy=0})}
 const s=nearStair();if(s&&!playing){st.style.display='block';st.textContent=`F: 계단으로 ${s.to_name} 가기`}else if(!playing)st.style.display='none';
 const c=mm.getContext('2d'),MS=mm.MS;c.drawImage(mimg,0,0,mm.width,mm.height);
 for(const q of G.nodes){c.fillStyle=/갈림길|코너|끝/.test(q.kind)?'#c0c':/관심/.test(q.kind)?'#e90':'#36c';c.fillRect((q.x-G.x0)/G.res*MS-1.5,mm.height-(q.y-G.y0)/G.res*MS-1.5,3,3)}
 for(const q of G.stairs){c.fillStyle='#0a5';c.fillRect((q.x-G.x0)/G.res*MS-4,mm.height-(q.y-G.y0)/G.res*MS-4,8,8)}
 for(const b of (G.gsboxes||[])){c.strokeStyle='#0b0';c.lineWidth=MODE==2?2.5:1.2;c.setLineDash(MODE==2?[]:[4,3]);
  c.strokeRect((b[0]-G.x0)/G.res*MS,mm.height-(b[3]-G.y0)/G.res*MS,(b[1]-b[0])/G.res*MS,(b[3]-b[2])/G.res*MS);c.setLineDash([])}
 const px=(S.x-G.x0)/G.res*MS,py=mm.height-(S.y-G.y0)/G.res*MS;c.fillStyle='#e22';c.beginPath();c.arc(px,py,5,0,7);c.fill();
 c.strokeStyle='#e22';c.lineWidth=2;c.beginPath();c.moveTo(px,py);c.lineTo(px+Math.cos(S.yaw)*14,py-Math.sin(S.yaw)*14);c.stroke();
 document.getElementById('pos').textContent=`동 ${S.x.toFixed(1)} 북 ${S.y.toFixed(1)} m`}
setFloor(START);requestAnimationFrame(step);
</script></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass

    def send(self, body, ctype, extra=None):
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        for k, v_ in (extra or {}).items():
            self.send_header(k, v_)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v_[0] for k, v_ in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                self.send(PAGE.replace("START", str(a.start_floor if a.start_floor in FD else FLOORS[0])).encode(), "text/html; charset=utf-8")
            elif u.path == "/grid":
                self.send(json.dumps(grid_json(int(q["f"]))).encode(), "application/json")
            elif u.path == "/frame":
                if FD[int(q["f"])]["src"] is None and not (q.get("gs") == "2" and gs_ok(int(q["f"]), float(q["x"]), float(q["y"]))):   # 그 층 사진을 아직 준비 중
                    threading.Thread(target=ensure_floor, args=(int(q["f"]),), daemon=True).start()
                    self.send_response(503); self.send_header("Content-Length", "0"); self.end_headers(); return
                w, h = int(min(1280, float(q.get("w", 960)))), int(min(960, float(q.get("h", 540))))
                body, used = render(int(q["f"]), float(q["x"]), float(q["y"]), float(q["yaw"]), float(q.get("pitch", 0)),
                                    w - w % 2, h - h % 2, {"1": "box", "2": "gs"}.get(q.get("gs"), "one"))
                self.send(body, "image/jpeg", {"X-Used": ",".join(f"{t:.0f}" for _, t in used), "X-Dbg": DBG.get("one", ""),
                                               "X-View": DBG.get("view", ""), "X-GS": DBG.get("gs", ""),
                                               "Access-Control-Expose-Headers": "X-Used, X-Dbg, X-View, X-GS"})
            elif u.path == "/stair":
                s = STAIRS[int(q["id"])]; R = RUNS[s["run"]]; i = s["rows"][::2][int(q["k"])]
                self.send(cv2.imencode(".jpg", load_rgb(R, i, 960, 540), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), "image/jpeg")
            else:
                self.send_response(404); self.end_headers()
        except Exception as e:
            print("요청 오류:", self.path[:80], e, flush=True)
            self.send_response(500); self.end_headers()



# ---------- 투어 영상: 찍은 길을 따라 흔들림 없이 (사진 한 장씩 = 원본 화질, 사람 지움)
def font_k(sz):
    from PIL import ImageFont
    for p in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    import glob
    c_ = glob.glob("/usr/share/fonts/**/*CJK*", recursive=True) + glob.glob("/usr/share/fonts/**/*anum*", recursive=True)
    return ImageFont.truetype(c_[0], sz) if c_ else None


def tour_path(f):
    """주 세트가 이 층을 걸은 길: 위치는 1초, 바라보는 방향은 0.7초로 부드럽게, 건물 축 ±10° 안이면 축으로 곧게
    출력 1장 = (걸은 거리 + 고개 돌린 각도 x 0.5 m) 가 일정하게 늘어나도록 → 서 있다 돌 때도 천천히 돌아감
    출력마다 그때 찍힌 원본 프레임 번호(소수)도 같이 → 그 프레임을 '회전만' 바로잡아 씀 (= 영상 손떨림 보정)"""
    D = FD[f]; R0 = RUNS[D["pri"]]
    on = np.flatnonzero(R0["FL"] == f)
    if len(on) < 10:
        return []
    segs = np.split(on, np.flatnonzero(np.diff(on) > 5) + 1)
    out = []
    for sg in segs:
        if len(sg) < 20:
            continue
        t = R0["t"][sg]; dt = max(float(np.median(np.diff(t))), 1e-3)
        P = ndi.gaussian_filter1d(R0["C"][sg], 1.0 / dt, axis=0, mode="nearest")
        fw = R0["Rc2w"][sg][:, :, 2]
        yw = np.unwrap(np.arctan2(fw[:, 1], fw[:, 0]))
        yw = ndi.gaussian_filter1d(yw, 0.7 / dt, mode="nearest")
        pt = ndi.gaussian_filter1d(np.arcsin(np.clip(fw[:, 2], -1, 1)), 1.0 / dt, mode="nearest") * 0.5   # 위아래는 절반만
        q = np.round((yw - TH0) / (math.pi / 2)) * (math.pi / 2) + TH0          # 건물 축 방향
        dv = yw - q; lim = math.radians(10)
        yw = np.where(np.abs(dv) < lim, q + dv * (np.abs(dv) / lim) ** 2, yw)
        prog = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) + 0.5 * np.abs(np.diff(yw)))])
        n = int(prog[-1] / (a.tour_speed / a.tour_fps))
        if n < 5:
            continue
        sp = np.linspace(0, prog[-1], n)
        out.append(dict(x=np.interp(sp, prog, P[:, 0]), y=np.interp(sp, prog, P[:, 1]), z=np.interp(sp, prog, P[:, 2]),
                        yaw=np.interp(sp, prog, yw), pitch=np.interp(sp, prog, pt), t=np.interp(sp, prog, t),
                        fi=np.interp(sp, prog, sg.astype(np.float64))))
    return out


class FrameCache:
    """원본 프레임 (왜곡 편 1920x1080) + 사람 칸 + 검은 테두리 — 최근 것만 기억"""
    def __init__(self, R, n=48):
        self.R, self.n, self.d = R, n, {}

    def get(self, i):
        if i not in self.d:
            if len(self.d) >= self.n:
                self.d.pop(next(iter(self.d)))
            R = self.R
            im = cv2.remap(cv2.imread(frame_path(R, i)), R["MAP"][0], R["MAP"][1], cv2.INTER_LINEAR)
            bad = person_mask(R, i, 1920, 1080) | ~R["VALID"]
            self.d[i] = (im, bad, R["Rc2w"][i])
        return self.d[i]


def virt_R(yaw, pitch):
    fw = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
    xr = np.cross(fw, [0, 0, 1.0]); xr /= np.linalg.norm(xr)
    return np.stack([xr, np.cross(fw, xr), fw], 1)


def warp_rot(fc, i, Rv, Ko, W_, H_):
    im, bad, Rs = fc.get(i)
    Hm = Ko @ Rv.T @ Rs @ np.linalg.inv(fc.R["Kc"])                  # 원본 픽셀 → 출력 픽셀 (회전만)
    w_ = cv2.warpPerspective(im, Hm, (W_, H_), flags=cv2.INTER_LINEAR)
    ok = cv2.warpPerspective((~bad).astype(np.uint8) * 255, Hm, (W_, H_), flags=cv2.INTER_NEAREST) > 127
    return w_, ok


def tour_frame(fc, s, k, Ko, W_, H_, nfr):
    """출력 한 장: 그 순간 원본 프레임 두 장(앞·뒤)을 회전만 바로잡아 섞음 → 원본 영상 그대로 + 흔들림 없음
    사람 칸·가장자리는 1~3초 앞뒤 프레임으로 채우고, 그래도 빈 곳만 주변 색으로"""
    Rv = virt_R(s["yaw"][k], s["pitch"][k])
    fi = s["fi"][k]; i0 = int(math.floor(fi)); a_ = fi - i0; i1 = min(i0 + 1, nfr - 1)
    im0, ok0 = warp_rot(fc, i0, Rv, Ko, W_, H_)
    if a_ > 0.05 and i1 != i0:
        im1, ok1 = warp_rot(fc, i1, Rv, Ko, W_, H_)
        both = ok0 & ok1
        out = im0.astype(np.float32)
        out[both] = im0[both] * (1 - a_) + im1[both] * a_
        out[ok1 & ~ok0] = im1[ok1 & ~ok0]
        ok = ok0 | ok1; out = out.astype(np.uint8)
    else:
        out, ok = im0.copy(), ok0
    if (~ok).mean() > 0.002:
        tt = fc.R["t"]
        dtf = max(float(np.median(np.diff(tt[max(0, i0 - 5):min(nfr, i0 + 6)]))), 1e-3)
        for ds in (1.0, -1.0, 2.0, -2.0, 3.0, -3.0):
            j = int(round(i0 + ds / dtf))
            if j < 0 or j >= nfr or (~ok).mean() < 0.002:
                continue
            imj, okj = warp_rot(fc, j, Rv, Ko, W_, H_)
            m = okj & ~ok
            out[m] = imj[m]; ok |= m
    if (~ok).mean() > 0:
        hm = (~ok).astype(np.uint8) * 255
        sm = cv2.inpaint(cv2.resize(out, (W_ // 4, H_ // 4), interpolation=cv2.INTER_AREA),
                         cv2.dilate(cv2.resize(hm, (W_ // 4, H_ // 4), interpolation=cv2.INTER_NEAREST), np.ones((3, 3), np.uint8)), 5, cv2.INPAINT_TELEA)
        sm = cv2.GaussianBlur(cv2.resize(sm, (W_, H_)), (0, 0), 3)
        al = np.maximum(cv2.GaussianBlur(hm.astype(np.float32) / 255, (0, 0), 3), (hm > 0).astype(np.float32))[..., None]
        out = (out * (1 - al) + sm * al).astype(np.uint8)
    return out


def make_tour(floors):
    import subprocess, shutil
    from PIL import Image, ImageDraw
    os.makedirs(a.tour_out, exist_ok=True)
    fk = font_k(22)
    W_, H_ = a.tour_w, a.tour_h
    fo = W_ / 2 / math.tan(math.radians(a.tour_hfov) / 2)
    Ko = np.array([[fo, 0, W_ / 2], [0, fo, H_ / 2], [0, 0, 1]])
    for f in floors:
        if f not in FD:
            print(f"{f}: 층 없음"); continue
        D = FD[f]; R0 = RUNS[D["pri"]]
        segs = tour_path(f)
        tot = sum(len(s["x"]) for s in segs)
        print(f"{fname(f)} 투어: 구간 {len(segs)}개, {tot}장 ({tot / a.tour_fps:.0f}초 영상)", flush=True)
        tmp = f"{a.tour_out}/_tour_{f}.mp4"
        vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), a.tour_fps, (W_, H_))
        nd = list(D["nodes"])
        mp = np.ascontiguousarray(D["mapimg"]); ms = min(220 / mp.shape[1], 160 / mp.shape[0])   # 작은 지도 (오른쪽 아래)
        mini = cv2.resize(mp[:, :, ::-1], (int(mp.shape[1] * ms), int(mp.shape[0] * ms)), interpolation=cv2.INTER_AREA)
        fc = FrameCache(R0); nfr = len(R0["paths"])
        t0_ = time.time(); k_ = 0
        for s in segs:
            for i in range(len(s["x"])):
                im = tour_frame(fc, s, i, Ko, W_, H_, nfr)
                mh, mw = mini.shape[:2]; ox, oy = W_ - mw - 10, H_ - mh - 10
                im[oy:oy + mh, ox:ox + mw] = (im[oy:oy + mh, ox:ox + mw] * 0.25 + mini * 0.75).astype(np.uint8)
                px = int(ox + (s["x"][i] - D["x0"]) / RES * ms); py = int(oy + mh - 1 - (s["y"][i] - D["y0"]) / RES * ms)
                cv2.circle(im, (px, py), 4, (40, 40, 230), -1)
                cv2.line(im, (px, py), (int(px + 12 * math.cos(s["yaw"][i])), int(py - 12 * math.sin(s["yaw"][i]))), (40, 40, 230), 2)
                if fk is not None:
                    pil = Image.fromarray(np.ascontiguousarray(im[:, :, ::-1])); dr = ImageDraw.Draw(pil)
                    lab = f"2호관 {fname(f)}"
                    near = [q for q in nd if math.hypot(q["x"] - s["x"][i], q["y"] - s["y"][i]) < 1.0]
                    if near:
                        lab += f"  ·  선택 시점: {near[0]['kind']}"
                    dr.rectangle([0, 0, W_, 34], fill=(0, 0, 0))
                    dr.text((10, 5), lab, font=fk, fill=(255, 220, 120) if near else (255, 255, 255))
                    im = np.asarray(pil)[:, :, ::-1].copy()
                vw.write(im); k_ += 1
                if k_ % 200 == 0:
                    print(f"  {k_}/{tot}장 ({(time.time() - t0_) / k_ * (tot - k_) / 60:.1f}분 남음)", flush=True)
        vw.release()
        dst = f"{a.tour_out}/tour_{fname(f)}.mp4"
        done = False
        for ff in [x for x in ["/usr/bin/ffmpeg", shutil.which("ffmpeg")] if x and os.path.exists(x)]:
            for enc in ["libx264", "libopenh264"]:
                cmd = [ff, "-y", "-loglevel", "error", "-i", tmp, "-c:v", enc] + (["-preset", "veryfast", "-crf", "22"] if enc == "libx264" else ["-b:v", "6M"]) + ["-pix_fmt", "yuv420p", dst]
                if subprocess.run(cmd).returncode == 0:
                    done = True; break
            if done:
                break
        if done:
            os.remove(tmp)
        else:
            os.replace(tmp, dst); print("  (H.264로 못 바꿔서 mp4v 그대로 — VLC로 열면 됨)")
        print(f"{fname(f)} 투어 끝: {dst}", flush=True)


if a.tour is not None:
    make_tour(a.tour or FLOORS)
    sys.exit(0)

f0 = a.start_floor if a.start_floor in FD else FLOORS[0]
ensure_floor(f0)
print(f"준비 끝 ({time.time() - t_start:.0f}초). 브라우저: http://localhost:{a.port}  (다른 층 사진은 뒤에서 미리 준비, 끝내려면 Ctrl+C)", flush=True)
threading.Thread(target=bg_preload, args=(f0,), daemon=True).start()
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
