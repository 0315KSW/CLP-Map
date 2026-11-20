"""두 영상 맞붙이기: 영상 B(나중 영상)의 경로를 영상 A(기준 영상)에 맞춰 바로잡는다

같은 길을 달린 두 영상에서
 1) 같은 장소를 찍은 사진 짝을 자동으로 찾고 (ORB 특징점)
 2) 짝마다 A의 깊이(미터)로 B 카메라의 정확한 위치·방향을 계산 (PnP)
 3) B의 지금 위치와의 차이를 시간에 따라 부드럽게 이어 프레임별 보정값으로 저장
→ scale_and_ply.py --georef --pair 로 B 점구름을 다시 만들면 적용됨

사용 (lingbot-map 환경):
  python pair_align.py --ref 02_runs/femto_104014_win --run 02_runs/femto_104455_win --roads 00_docs/osm_roads_enu.json
결과: RUN/pair/pair_correction.npz, pair_report.txt, pair_overlay.png, pair_matches.csv
"""
import argparse
import json
import os
import time

import cv2
import numpy as np


# ---------------------------------------------------------------- 자세 (scale_and_ply.py와 같은 계산)
def load_run(RUN, need_depth=False):
    P = np.load(os.path.join(RUN, "lingbot", "pred.npz"))
    ext = P["extrinsic"].astype(np.float64)
    paths = [str(x) for x in P["frame_paths"]]
    S = len(ext)
    s_use = np.loadtxt(os.path.join(RUN, "check", "scale_per_frame.csv"), delimiter=",", skiprows=1, ndmin=2)[:, 5]
    Rw = ext[:, :, :3]
    c_raw = -np.einsum("sji,sj->si", Rw, ext[:, :, 3])
    steps = np.diff(c_raw, axis=0) * (0.5 * (s_use[1:] + s_use[:-1]))[:, None]
    centers = np.vstack([c_raw[:1] * s_use[0], c_raw[:1] * s_use[0] + np.cumsum(steps, axis=0)])
    loop = os.path.exists(os.path.join(RUN, "loop", "loop_correction.npz"))
    if loop:
        LC = np.load(os.path.join(RUN, "loop", "loop_correction.npz"))
        centers = np.einsum("sij,sj->si", LC["Rd"], centers) + LC["td"]
        Rw = np.einsum("sij,skj->sik", Rw, LC["Rd"])
    G = np.load(os.path.join(RUN, "geo", "georef.npz"))
    gc = G["c"]
    centers = gc + float(G["s"]) * (centers - gc)
    A_enu = np.vstack([G["R2"] @ np.stack([G["e1"], G["e2"]]), G["n"][None]])
    b_enu = np.array([G["t2"][0], G["t2"][1], 0.0])
    R = np.einsum("ij,skj->sik", A_enu, Rw)            # 카메라→지도 회전 (C2W, ENU)
    c = (centers - gc) @ A_enu.T + b_enu                 # 카메라 위치 (ENU, m)
    ct = np.loadtxt(os.path.join(RUN, "color_ts.csv"), delimiter=",", ndmin=1)
    kidx = np.array([int(os.path.splitext(os.path.basename(x))[0]) for x in paths])
    out = dict(R=R, c=c, paths=paths, S=S, s_use=s_use, t=ct[kidx], kidx=kidx, loop=loop, name=os.path.basename(RUN.rstrip("/")))
    tr = os.path.join(RUN, "cloud", "trajectory_enu.csv")
    out["check_err"] = float("nan")
    if os.path.exists(tr):
        ref = c
        if "+pair" in open(tr).readline():           # 이미 맞붙이기 보정이 들어간 경로면 그 보정을 더해서 비교
            ref = c + np.load(os.path.join(RUN, "pair", "pair_correction.npz"))["dc"]
        out["check_err"] = float(np.abs(np.loadtxt(tr, delimiter=",", comments="#", ndmin=2)[:, 2:5] - ref).max())
    if need_depth:
        out["depth"] = P["depth"]
        out["conf"] = P["depth_conf"]
    return out


def true_K(RUN, W, H):
    cal = json.load(open(os.path.join(RUN, "calibration.json")))["CalibrationInformation"]["Cameras"]
    q = {c["Purpose"]: c for c in cal}["CALIBRATION_CameraPurposePhotoVideo"]["Intrinsics"]["ModelParameters"]
    fx, fy, cx, cy = q[2] * 1920, q[3] * 1440, q[0] * 1920 - 0.5, q[1] * 1440 - 180 - 0.5   # 1080p 픽셀
    return np.array([[fx * W / 1920, 0, (cx + 0.5) * W / 1920 - 0.5],
                     [0, fy * H / 1080, (cy + 0.5) * H / 1080 - 0.5], [0, 0, 1]])


# ---------------------------------------------------------------- 특징점
ORB_C = cv2.ORB_create(600)
ORB_F = cv2.ORB_create(2500)
BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def feat_coarse(path):
    g = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_4)          # 480x270
    return ORB_C.detectAndCompute(g, None)[1]


def feat_fine(path):
    g = cv2.imread(path, cv2.IMREAD_REDUCED_GRAYSCALE_2)          # 960x540
    kp, des = ORB_F.detectAndCompute(g, None)
    return (np.array([k.pt for k in kp], np.float64).reshape(-1, 2), des, g.shape[1], g.shape[0])


def good_matches(d_q, d_t, r=0.8):
    if d_q is None or d_t is None or len(d_q) < 2 or len(d_t) < 2:
        return []
    return [m for m, n in (x for x in BF.knnMatch(d_q, d_t, k=2) if len(x) == 2) if m.distance < r * n.distance]


def coarse_pairs(PA, PB, step, log=print):
    """B의 2초 간격 사진마다 가장 많이 겹치는 A 사진 (대략 짝)"""
    ca, cb = list(range(0, PA["S"], step)), list(range(0, PB["S"], step))
    FA = [feat_coarse(PA["paths"][i]) for i in ca]
    FB = [feat_coarse(PB["paths"][i]) for i in cb]
    M = np.zeros((len(cb), len(ca)))
    for i, db in enumerate(FB):
        for j, da in enumerate(FA):
            M[i, j] = len(good_matches(db, da))
    best = M.argmax(1)
    top = M.max(1)
    sec = np.array([np.delete(M[i], range(max(0, best[i] - 2), min(len(ca), best[i] + 3))).max(initial=0)
                    for i in range(len(cb))])
    ok = (top >= 40) & (top >= 2.0 * sec)
    # 이웃 짝과 순서가 안 맞는 것 버리기 (B가 앞으로 가면 A도 앞으로)
    bad = 0
    for i in np.flatnonzero(ok):
        nb = [best[k] for k in range(max(0, i - 3), min(len(cb), i + 4)) if k != i and ok[k]]
        if len(nb) >= 2 and abs(best[i] - np.median(nb)) > 3:
            ok[i] = False
            bad += 1
    log(f"대략 짝: B 사진 {len(cb)}장 중 {int(ok.sum())}장 짝 찾음 (A {len(ca)}장 대상, 순서 안 맞아 버린 것 {bad}장)")
    return [(cb[i], ca[best[i]], int(top[i])) for i in np.flatnonzero(ok)]


def anchor_guess(pb, pa, b, step):
    """B 프레임 b에 해당할 A 프레임 추정: 앞뒤 대략 짝 사이를 비율로 잇고, 없으면 가까운 짝 기준"""
    k2 = int(np.searchsorted(pb, b))
    k1 = k2 - 1
    if 0 <= k1 and k2 < len(pb) and pb[k2] - pb[k1] <= 3 * step and 0 <= pa[k2] - pa[k1] <= 6 * step:
        f = (b - pb[k1]) / max(pb[k2] - pb[k1], 1)
        return int(round(pa[k1] + f * (pa[k2] - pa[k1])))
    k = int(np.argmin(np.abs(pb - b)))
    if abs(pb[k] - b) <= step:
        return int(pa[k] + (b - pb[k]))
    return None


# ---------------------------------------------------------------- PnP: A 깊이 + B 사진 → B 자세
def pnp_pose(PA, PB, ia, ib, fa, fb, K, a, min_inl, reproj, max_depth, why=None):
    why = why if why is not None else {}
    ms = good_matches(fb[1], fa[1])
    why["orb"] = max(why.get("orb", 0), len(ms))
    if len(ms) < min_inl:
        return None
    H, W = PA["depth"].shape[1:]
    xa = fa[0][[m.trainIdx for m in ms]]
    xb = fb[0][[m.queryIdx for m in ms]]
    sa = np.array([W / fa[2], H / fa[3]])
    sb = np.array([W / fb[2], H / fb[3]])
    ua = (xa + 0.5) * sa - 0.5                       # LingBot 깊이 영상 좌표
    ub = (xb + 0.5) * sb - 0.5
    ui, vi = np.round(ua[:, 0]).astype(int), np.round(ua[:, 1]).astype(int)
    ins = (ui >= 1) & (ui < W - 1) & (vi >= 1) & (vi < H - 1)
    ui, vi, ua, ub = ui[ins], vi[ins], ua[ins], ub[ins]
    D = PA["depth"][ia].astype(np.float64) * PA["s_use"][ia]
    d = D[vi, ui]
    nb = np.stack([D[vi + dv, ui + du] for dv in (-1, 0, 1) for du in (-1, 0, 1)], 1)
    ok = (PA["conf"][ia][vi, ui].astype(np.float32) > a.conf) & (d > 1.0) & (d < max_depth) \
        & ((nb.max(1) - nb.min(1)) < 0.08 * d)      # 물체 경계(깊이가 튀는 곳) 빼기
    why["depth_ok"] = max(why.get("depth_ok", 0), int(ok.sum()))
    if ok.sum() < min_inl:
        return None
    X = np.stack([(ua[ok, 0] - K[0, 2]) / K[0, 0] * d[ok], (ua[ok, 1] - K[1, 2]) / K[1, 1] * d[ok], d[ok]], 1)
    u = np.ascontiguousarray(ub[ok]).reshape(-1, 1, 2)
    succ, rv, tv, inl = cv2.solvePnPRansac(X.reshape(-1, 1, 3), u, K, None, iterationsCount=2000,
                                           reprojectionError=reproj, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    why["inliers"] = max(why.get("inliers", 0), 0 if inl is None else len(inl))
    if not succ or inl is None or len(inl) < min_inl:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[inl].reshape(-1, 1, 3), u[inl], K, None, rv, tv)
    Rab = cv2.Rodrigues(rv)[0]                      # A 카메라 좌표 → B 카메라 좌표
    tab = tv.ravel()
    off = -Rab.T @ tab                              # A 카메라에서 본 B 카메라 위치
    ang = float(np.degrees(np.linalg.norm(rv)))
    if np.linalg.norm(off) > 25 or ang > 35:
        return None
    RA, cA = PA["R"][ia], PA["c"][ia]
    return dict(a=ia, b=ib, n=len(inl), ratio=len(inl) / ok.sum(), R=RA @ Rab.T, c=cA + RA @ off,
                off=float(np.linalg.norm(off)), ang=ang)


# ---------------------------------------------------------------- 보정값 이어 붙이기
def smooth_field(t_anc, V, w_anc, t_all, sigma):
    """앵커 값 V(n,k): 앵커 시각에서 국소 선형 회귀로 잡음을 줄이고, 그 사이(빈 구간 포함)는 직선으로 잇는다.
    양 끝 밖은 끝 값 유지"""
    Vs = local_linear(t_anc, V, w_anc, t_anc, sigma)
    return np.stack([np.interp(t_all, t_anc, Vs[:, k]) for k in range(V.shape[1])], 1)


def local_linear(t_anc, V, w_anc, t_all, sigma):
    """시간 t_all에서 국소 선형 회귀(가우시안 가중)"""
    out = np.zeros((len(t_all), V.shape[1]))
    for i, t in enumerate(t_all):
        x = t_anc - t
        w = np.exp(-0.5 * (x / sigma) ** 2) * w_anc
        sw = w.sum()
        if sw < 1e-8:
            out[i] = V[np.argmin(np.abs(x))]
            continue
        neff = sw ** 2 / (w ** 2).sum()
        mean = (w[:, None] * V).sum(0) / sw
        if neff < 3 or np.abs(x).min() > sigma:            # 가까운 앵커가 없으면 기울기로 멀리 뻗지 않음
            out[i] = mean
            continue
        xm = (w * x).sum() / sw
        vx = (w * (x - xm) ** 2).sum()
        beta = (w[:, None] * (x - xm)[:, None] * (V - mean)).sum(0) / max(vx, 1e-9)
        out[i] = mean - beta * xm
    return out


def rolling_median(V, h):
    return np.stack([np.median(V[max(0, i - h): i + h + 1], axis=0) for i in range(len(V))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True, help="기준 영상 RUN (A)")
    p.add_argument("--run", required=True, help="맞출 영상 RUN (B)")
    p.add_argument("--roads", default=None)
    p.add_argument("--coarse_step", type=int, default=20, help="대략 짝 간격 (LingBot 프레임, 10fps면 20 = 2초)")
    p.add_argument("--anchor_step", type=int, default=10, help="정밀 맞춤 간격 (10 = 1초)")
    p.add_argument("--search", type=int, default=30, help="A에서 찾는 범위 ± (30 = 3초)")
    p.add_argument("--cand_step", type=int, default=5)
    p.add_argument("--sigma", type=float, default=2.0, help="보정값을 부드럽게 잇는 시간 폭 (초)")
    p.add_argument("--max_depth", type=float, default=30.0)
    p.add_argument("--conf", type=float, default=1.5)
    p.add_argument("--reproj", type=float, default=3.0, help="PnP 허용 오차 (깊이 영상 픽셀)")
    p.add_argument("--min_inliers", type=int, default=30)
    a = p.parse_args()
    A_RUN, B_RUN = os.path.expanduser(a.ref), os.path.expanduser(a.run)
    OUT = os.path.join(B_RUN, "pair")
    os.makedirs(OUT, exist_ok=True)
    rep = []

    def log(s):
        print(s, flush=True)
        rep.append(s)

    t0 = time.time()
    PA = load_run(A_RUN, need_depth=True)
    PB = load_run(B_RUN)
    H, W = PA["depth"].shape[1:]
    K = true_K(A_RUN, W, H)
    log(f"기준 A = {PA['name']} ({PA['S']}프레임{', 루프 보정 포함' if PA['loop'] else ''}), "
        f"맞출 B = {PB['name']} ({PB['S']}프레임)")
    for P in (PA, PB):
        if not np.isnan(P["check_err"]):
            log(f"  {P['name']}: 지금 지도 경로와 계산 차이 {P['check_err'] * 100:.2f} cm (0에 가까워야 정상)")
            if P["check_err"] > 0.5:
                raise SystemExit("!!! 경로 계산이 지금 지도와 다름: clp_georef.sh를 먼저 돌렸는지 확인")

    pairs = coarse_pairs(PA, PB, a.coarse_step, log)
    if len(pairs) < 5:
        raise SystemExit("!!! 같은 장소 사진 짝을 거의 못 찾음")
    pb_arr = np.array([x[0] for x in pairs])
    log(f"  ({time.time() - t0:.0f}초)")

    pa_arr = np.array([x[1] for x in pairs])
    cacheA, res, fails = {}, [], []
    for b in range(0, PB["S"], a.anchor_step):
        a0 = anchor_guess(pb_arr, pa_arr, b, a.coarse_step)
        if a0 is None:
            continue
        fb = feat_fine(PB["paths"][b])
        cands = []
        for ia in range(max(0, a0 - a.search), min(PA["S"], a0 + a.search + 1), a.cand_step):
            if ia not in cacheA:
                cacheA[ia] = feat_fine(PA["paths"][ia])
            cands.append((len(good_matches(fb[1], cacheA[ia][1])), ia))
        cands.sort(reverse=True)
        best, why = None, {}
        for n, ia in cands[:3]:                      # 1차: 엄격한 기준
            if n < a.min_inliers:
                break
            r = pnp_pose(PA, PB, ia, b, cacheA[ia], fb, K, a, a.min_inliers, a.reproj, a.max_depth, why)
            if r and (best is None or r["n"] > best["n"]):
                best = r
        if best is None:                             # 2차: 기준을 낮추고 후보를 늘려서 한 번 더
            for n, ia in cands[:8]:
                if n < 20:
                    break
                r = pnp_pose(PA, PB, ia, b, cacheA[ia], fb, K, a, 20, a.reproj * 1.5, a.max_depth + 15, why)
                if r and (best is None or r["n"] > best["n"]):
                    best = r
            if best:
                best["relaxed"] = True
        if best:
            res.append(best)
        else:
            fails.append((b, a0, cands[0][0] if cands else 0, why.get("depth_ok", 0), why.get("inliers", 0)))
    log(f"정밀 맞춤: {a.anchor_step / 10:g}초 간격 B 사진 {len(range(0, PB['S'], a.anchor_step))}장 중 {len(res)}장 성공 "
        f"(그중 기준 낮춰 성공 {sum(1 for r in res if r.get('relaxed'))}장, {time.time() - t0:.0f}초)")
    if fails:
        np.savetxt(os.path.join(OUT, "pair_fail.csv"), np.array(fails), delimiter=",", fmt="%d",
                   header="b_idx,a_guess,orb_matches,depth_ok,pnp_inliers")
        gaps = np.diff(np.array([r["b"] for r in res])) / 10.0
        log(f"  짝 못 찾은 B 사진 {len(fails)}장 (pair_fail.csv), 가장 긴 빈 구간 {gaps.max():.0f}초")
    if len(res) < 5:
        raise SystemExit("!!! 정밀 맞춤 성공이 너무 적음")

    bi = np.array([r["b"] for r in res])
    dc = np.array([r["c"] - PB["c"][r["b"]] for r in res])
    rvs = np.array([cv2.Rodrigues(r["R"] @ PB["R"][r["b"]].T)[0].ravel() for r in res])
    med_c, med_r = rolling_median(dc, 3), rolling_median(rvs, 3)
    use = (np.linalg.norm(dc - med_c, axis=1) < 1.5) & (np.degrees(np.linalg.norm(rvs - med_r, axis=1)) < 2.0)
    log(f"튀는 값 버림: {int((~use).sum())}개, 사용 {int(use.sum())}개")
    tA = PB["t"]
    w = np.minimum(np.array([r["n"] for r in res]), 200) / 200.0 * np.array([0.5 if r.get("relaxed") else 1.0 for r in res])
    dc_all = smooth_field(tA[bi[use]], dc[use], w[use], tA, a.sigma)
    rv_all = smooth_field(tA[bi[use]], rvs[use], w[use], tA, a.sigma)
    dR_all = np.stack([cv2.Rodrigues(v)[0] for v in rv_all])
    np.savez(os.path.join(OUT, "pair_correction.npz"), dR=dR_all, dc=dc_all, ref=PA["name"])

    cB_new = PB["c"] + dc_all
    RB_new = np.einsum("sij,sjk->sik", dR_all, PB["R"])
    res_c = np.linalg.norm(cB_new[bi[use]] - np.array([r["c"] for r in res])[use], axis=1)
    res_r = [np.degrees(np.linalg.norm(cv2.Rodrigues(RB_new[r["b"]] @ r["R"].T)[0])) for r, u in zip(res, use) if u]
    mag = np.linalg.norm(dc_all, axis=1)
    log(f"보정 크기: 위치 중앙값 {np.median(mag):.2f} m, 최대 {mag.max():.2f} m, "
        f"회전 최대 {np.degrees(np.linalg.norm(rv_all, axis=1)).max():.2f}°")
    log(f"보정 후 짝 위치와 남은 차이: 위치 중앙값 {np.median(res_c):.2f} m (90% {np.percentile(res_c, 90):.2f} m), "
        f"회전 중앙값 {np.median(res_r):.2f}°")
    log(f"짝 사진에서 찾은 같은 점(인라이어) 중앙값 {int(np.median([r['n'] for r in res]))}개, "
        f"두 카메라 사이 거리 중앙값 {np.median([r['off'] for r in res]):.2f} m")

    def nn_dist(Q, Ref):                              # 가장 가까운 A 경로 점까지 거리 (scipy 없이)
        return np.concatenate([np.sqrt(((q[:, None] - Ref[None]) ** 2).sum(-1)).min(1) for q in np.array_split(Q, 20)])
    moving = np.r_[True, np.linalg.norm(np.diff(PB["c"][:, :2], axis=0), axis=1) > 0.02]
    d0 = nn_dist(PB["c"][moving, :2], PA["c"][:, :2])
    d1 = nn_dist(cB_new[moving, :2], PA["c"][:, :2])
    log(f"영상 A 경로까지 거리 (지도 평면): 보정 전 중앙값 {np.median(d0):.2f} m / 90% {np.percentile(d0, 90):.2f} m"
        f"  →  보정 후 {np.median(d1):.2f} m / {np.percentile(d1, 90):.2f} m")

    np.savetxt(os.path.join(OUT, "pair_matches.csv"),
               np.column_stack([bi, [r["a"] for r in res], [r["n"] for r in res], dc,
                                np.degrees(np.linalg.norm(rvs, axis=1)), use]),
               delimiter=",", fmt="%.4f", header="b_idx,a_idx,inliers,dx,dy,dz,rot_deg,used")

    # 그림: OSM 도로 + A(빨강) + B 보정 전(연한 주황) + B 보정 후(주황)
    allp = np.vstack([PA["c"][:, :2], PB["c"][:, :2], cB_new[:, :2]])
    lo, hi = allp.min(0) - 30, allp.max(0) + 30
    k = 1400 / float((hi - lo).max())
    Wd, Hd = int((hi[0] - lo[0]) * k) + 1, int((hi[1] - lo[1]) * k) + 1
    img = np.full((Hd, Wd, 3), 255, np.uint8)

    def px(Q):
        return np.stack([(Q[:, 0] - lo[0]) * k, Hd - 1 - (Q[:, 1] - lo[1]) * k], 1).astype(np.int32)

    if a.roads and os.path.exists(os.path.expanduser(a.roads)):
        for g in json.load(open(os.path.expanduser(a.roads))):
            cv2.polylines(img, [px(np.array(g))], False, (220, 220, 220), max(2, int(7 * k)), cv2.LINE_AA)
    cv2.polylines(img, [px(PB["c"])], False, (170, 210, 255), 2, cv2.LINE_AA)
    for r, u in zip(res, use):
        if u:
            cv2.line(img, tuple(int(v) for v in px(PB["c"][r["b"]:r["b"] + 1])[0]),
                     tuple(int(v) for v in px(r["c"][None])[0]), (200, 200, 200), 1)
    cv2.polylines(img, [px(PA["c"])], False, (0, 0, 220), 2, cv2.LINE_AA)
    cv2.polylines(img, [px(cB_new)], False, (0, 140, 255), 2, cv2.LINE_AA)
    bar = int(20 * k)
    cv2.line(img, (20, Hd - 20), (20 + bar, Hd - 20), (0, 0, 0), 3)
    cv2.putText(img, "20 m", (20, Hd - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(img, f"A {PA['name']}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)
    cv2.putText(img, f"B {PB['name']} (after)", (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 255), 2)
    cv2.putText(img, "B before", (20, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 170, 230), 2)
    cv2.imwrite(os.path.join(OUT, "pair_overlay.png"), img)
    open(os.path.join(OUT, "pair_report.txt"), "w").write("\n".join(rep) + "\n")
    print(f"저장: {OUT}/pair_correction.npz  ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
