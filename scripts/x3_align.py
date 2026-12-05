"""X3(앞/왼쪽/오른쪽) LingBot 결과를 Femto 지도 좌표(ENU)에 붙이기

X3 영상은 방향 고정(세상 기준)으로 내보내져 있어서, 잘라낸 각 방향이 차 진행 방향과 상관없이
늘 같은 방위를 봄. 그래서 방향마다, 그 방향이 차 앞쪽을 볼 때 Femto 사진과 짝이 맞음.

1) 방향마다 X3 사진 ↔ 같은 시각 근처 Femto 사진 짝(ORB) → Femto 깊이(미터)로 PnP
   → 그 순간 X3 카메라의 지도 좌표 위치·방향 (앵커) + 그 방향 LingBot 깊이의 실제 크기
2) 360 사진 자체의 방향(세상 기준)을 모든 앵커에서 모아 시간에 따라 부드럽게 (고정이면 거의 일정)
3) 위치: Femto 경로(같은 시각) + X3 장착 위치. 시간 맞춤 미세 오차도 앵커로 다시 맞춤
4) 깊이 크기: (지도 이동량 / 그 방향 LingBot 이동량) × (앵커에서 잰 이동량-깊이 비율)
5) 방향마다 점구름 → RUN/cloud/map_enu.ply

사용: python x3_align.py --femto 02_runs/femto_104014_win --x3 02_runs/x3_d1 --roads 00_docs/osm_roads_enu.json
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from pair_align import load_run, true_K, good_matches, feat_fine, smooth_field, rolling_median, ORB_F
from ply_io import write_ply


def femto_poses(RUN):
    P = load_run(RUN, need_depth=True)
    tr = os.path.join(RUN, "cloud", "trajectory_enu.csv")
    P["pair"] = os.path.exists(tr) and "+pair" in open(tr).readline()
    if P["pair"]:                                         # 영상 맞붙이기 보정이 들어간 지도면 같은 보정을 자세에도
        PC = np.load(os.path.join(RUN, "pair", "pair_correction.npz"))
        P["R"] = np.einsum("sij,sjk->sik", PC["dR"], P["R"])
        P["c"] = P["c"] + PC["dc"]
    ct = np.loadtxt(os.path.join(RUN, "color_ts.csv"), delimiter=",", ndmin=1)
    P["trel"] = P["t"] - ct[0]
    return P


def x3_view(R, need_depth=False):
    info = json.load(open(os.path.join(R, "x3_info.json")))
    P = np.load(os.path.join(R, "lingbot", "pred.npz"))
    ext = P["extrinsic"].astype(np.float64)
    paths = [str(x) for x in P["frame_paths"]]
    ct = np.loadtxt(os.path.join(R, "color_ts.csv"), delimiter=",", ndmin=1)
    kidx = np.array([int(os.path.splitext(os.path.basename(x))[0]) for x in paths])
    Rw = ext[:, :, :3]
    v = dict(info=info, run=R, Rw=Rw, c_raw=-np.einsum("sji,sj->si", Rw, ext[:, :, 3]), paths=paths,
             tX=ct[kidx], S=len(ext))
    if need_depth:
        v["depth"], v["conf"] = P["depth"], P["depth_conf"]
        if v["depth"].ndim == 4:
            v["depth"] = v["depth"][..., 0]
    return v


def rot_view(yaw, pitch):
    y, p = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Ry @ Rx                                           # 그 방향 카메라 → 360 사진 좌표


def interp_series(t, t_k, v_k, win=7):
    """앵커 값(v_k, 시각 t_k)을 튀는 값 빼고 이동 중앙값 → 전체 시각 t로 선형 보간 (양 끝은 끝 값)"""
    o = np.argsort(t_k)
    t_k, v_k = np.asarray(t_k)[o], np.asarray(v_k)[o]
    m = rolling_median(v_k[:, None], win // 2)[:, 0]
    ok = np.abs(v_k / m - 1) < 0.2
    m2 = rolling_median(v_k[ok][:, None], win // 2)[:, 0]
    return np.interp(t, t_k[ok], m2), int((~ok).sum())


def path_scale(c_metric, c_raw, t, win=20, min_move=1.0):
    """win 프레임 동안 (지도 이동 거리 / LingBot 이동 거리) → 프레임별 값"""
    n = len(c_raw)
    tt, rr = [], []
    for i in range(0, n - win):
        dm = np.linalg.norm(c_metric[i + win] - c_metric[i])
        dl = np.linalg.norm(c_raw[i + win] - c_raw[i])
        if dm > min_move and dl > 1e-9:
            tt.append(t[i + win // 2])
            rr.append(dm / dl)
    if len(rr) < 5:
        return None
    return interp_series(t, tt, rr, win=61)[0]


def pnp_x3(PA, ia, fa, fb, KA, KB, VB, nb, a):
    """Femto 사진 ia(깊이 있음) ↔ X3 앞 사진 nb → X3 카메라 지도 자세 + X3 깊이 크기"""
    ms = good_matches(fb[1], fa[1])
    if len(ms) < a.min_inliers:
        return None
    H, W = PA["depth"].shape[1:]
    xa = fa[0][[m.trainIdx for m in ms]]
    xb = fb[0][[m.queryIdx for m in ms]]
    ua = (xa + 0.5) * np.array([W / fa[2], H / fa[3]]) - 0.5
    ui, vi = np.round(ua[:, 0]).astype(int), np.round(ua[:, 1]).astype(int)
    ins = (ui >= 1) & (ui < W - 1) & (vi >= 1) & (vi < H - 1)
    ui, vi, ua, xb = ui[ins], vi[ins], ua[ins], xb[ins]
    D = PA["depth"][ia].astype(np.float64) * PA["s_use"][ia]
    d = D[vi, ui]
    nb3 = np.stack([D[vi + dv, ui + du] for dv in (-1, 0, 1) for du in (-1, 0, 1)], 1)
    ok = (PA["conf"][ia][vi, ui].astype(np.float32) > a.conf) & (d > 1.0) & (d < a.max_depth) \
        & (np.abs(d - np.median(nb3, 1)) < 0.05 * d)
    if ok.sum() < a.min_inliers:
        return None
    X = np.stack([(ua[ok, 0] - KA[0, 2]) / KA[0, 0] * d[ok], (ua[ok, 1] - KA[1, 2]) / KA[1, 1] * d[ok], d[ok]], 1)
    u = np.ascontiguousarray(xb[ok]).reshape(-1, 1, 2)
    succ, rv, tv, inl = cv2.solvePnPRansac(X.reshape(-1, 1, 3), u, KB, None, iterationsCount=2000,
                                           reprojectionError=a.reproj, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not succ or inl is None or len(inl) < a.min_inliers:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(X[inl].reshape(-1, 1, 3), u[inl], KB, None, rv, tv)
    Rab, tab = cv2.Rodrigues(rv)[0], tv.ravel()
    off = -Rab.T @ tab
    if np.linalg.norm(off) > 15 or np.degrees(np.linalg.norm(rv)) > 30:
        return None
    # X3 LingBot 깊이의 실제 크기: 인라이어 점의 X3 카메라 기준 실제 깊이 / X3 LingBot 깊이
    XB = X[inl] @ Rab.T + tab
    hb, wb = VB["depth"].shape[1:]
    ub = (xb[ok][inl] + 0.5) * np.array([wb / fb[2], hb / fb[3]]) - 0.5
    bu, bv = np.clip(np.round(ub[:, 0]).astype(int), 0, wb - 1), np.clip(np.round(ub[:, 1]).astype(int), 0, hb - 1)
    dl = VB["depth"][nb][bv, bu].astype(np.float64)
    good = (VB["conf"][nb][bv, bu].astype(np.float32) > a.conf) & (dl > 1e-6) & (XB[:, 2] > 1.0)
    sd = float(np.median(XB[good, 2] / dl[good])) if good.sum() >= 10 else float("nan")
    RA, cA = PA["R"][ia], PA["c"][ia]
    return dict(a=ia, b=nb, n=len(inl), R=RA @ Rab.T, c=cA + RA @ off, sd=sd, off_cam=off)


def make_cloud(V, Rc, cc, s, a, log):
    """방향 하나의 점구름 (지도 좌표)"""
    H, W = V["depth"].shape[1:]
    info = V["info"]
    K = np.array(info["K"], float)
    Kl = np.array([[K[0, 0] * W / info["w"], 0, (K[0, 2] + 0.5) * W / info["w"] - 0.5],
                   [0, K[1, 1] * H / info["h"], (K[1, 2] + 0.5) * H / info["h"] - 0.5], [0, 0, 1]])
    mpath = os.path.join(V["run"], "mask.png")
    mask = cv2.resize(cv2.imread(mpath, cv2.IMREAD_GRAYSCALE), (W, H), interpolation=cv2.INTER_NEAREST) > 0 \
        if os.path.exists(mpath) else np.ones((H, W), bool)
    uu, vv = np.meshgrid(np.arange(0, W, a.px_step), np.arange(0, H, a.px_step))
    ego_ids = np.zeros(256, bool)                            # 우리 차로 볼 라벨 (가까이 있을 때만)
    lj = os.path.join(V["run"], "seg", "labels.json")
    if a.seg and a.ego_dist > 0 and os.path.exists(lj):
        for i, d in json.load(open(lj)).items():
            if d["name"].lower() in ("car", "ego vehicle", "car mount"):
                ego_ids[int(i)] = True
    n_ego = 0
    rays = np.stack([uu, vv, np.ones_like(uu)], -1).astype(np.float64) @ np.linalg.inv(Kl).T
    pts, cols, labs, bp, bc, bl = np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), np.zeros(0, np.uint8), [], [], []

    def dedup(P, C, L):
        key = np.floor(P / a.voxel).astype(np.int32)
        _, first = np.unique(np.ascontiguousarray(key).view([("", np.int32)] * 3).ravel(), return_index=True)
        return P[first], C[first], L[first]

    def seg_of(path):
        sp = os.path.join(V["run"], "seg", os.path.splitext(os.path.basename(path))[0] + ".png")
        s = cv2.imread(sp, cv2.IMREAD_UNCHANGED) if (a.seg and os.path.exists(sp)) else None
        if s is None:
            return np.full((H, W), 255, np.uint8)
        return s if s.shape == (H, W) else cv2.resize(s, (W, H), interpolation=cv2.INTER_NEAREST)

    for i in range(0, V["S"], a.frame_step):
        d = V["depth"][i][vv, uu].astype(np.float64) * s[i]
        m = (V["conf"][i][vv, uu].astype(np.float32) > a.conf) & (d > 0.3) & (d < a.cloud_max_depth) & mask[vv, uu]
        if a.seg and ego_ids.any():
            lab_i = seg_of(V["paths"][i])[vv, uu]
            ego = ego_ids[lab_i] & (d < a.ego_dist) & m
            n_ego += int(ego.sum())
            m &= ~ego
        if m.any():
            Xc = rays[m] * d[m][:, None]
            bp.append((Xc @ Rc[i].T + cc[i]).astype(np.float32))
            img = cv2.resize(cv2.imread(V["paths"][i]), (W, H), interpolation=cv2.INTER_AREA)
            bc.append(img[vv[m], uu[m]][:, ::-1])
            bl.append(seg_of(V["paths"][i])[vv[m], uu[m]])
        if len(bp) >= 100 or (i + a.frame_step >= V["S"] and bp):
            pts, cols, labs = dedup(np.concatenate([pts] + bp), np.concatenate([cols] + bc), np.concatenate([labs] + bl))
            bp, bc, bl = [], [], []
    os.makedirs(os.path.join(V["run"], "cloud"), exist_ok=True)
    write_ply(os.path.join(V["run"], "cloud", "map_enu.ply"), pts, cols, labs if a.seg else None)
    write_ply(os.path.join(V["run"], "cloud", "trajectory_enu.ply"), cc.astype(np.float32),
              np.tile(np.array([[255, 0, 0]], np.uint8), (len(cc), 1)))
    np.savetxt(os.path.join(V["run"], "cloud", "trajectory_enu.csv"), np.column_stack([np.arange(V["S"]), V["tX"], cc]),
               delimiter=",", fmt="%.4f", header="frame,x3_time_s,x_m,y_m,z_m (ENU)")
    log(f"  {os.path.basename(V['run'])}: 점 {len(pts):,}개 → cloud/map_enu.ply"
        + (f" (라벨 붙은 점 {100 * (labs != 255).mean():.1f}%, 우리 차로 보고 뺀 픽셀 {n_ego:,}개)" if a.seg else ""))


def femto_at(PA, tf):
    """Femto 지도 자세를 임의 시각에서 (위치 선형, 회전 가까운 두 프레임 사이 보간)"""
    t = PA["trel"]
    tf = np.clip(tf, t[0], t[-1])
    j = np.clip(np.searchsorted(t, tf) - 1, 0, len(t) - 2)
    f = np.clip((tf - t[j]) / np.maximum(t[j + 1] - t[j], 1e-6), 0, 1)
    c = PA["c"][j] * (1 - f)[:, None] + PA["c"][j + 1] * f[:, None]
    R = []
    for jj, ff in zip(j, f):
        d = cv2.Rodrigues(PA["R"][jj + 1] @ PA["R"][jj].T)[0].ravel()
        R.append(cv2.Rodrigues(d * ff)[0] @ PA["R"][jj])
    return c, np.stack(R)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--femto", required=True, help="Femto 지도 RUN (예: 02_runs/femto_104014_win)")
    p.add_argument("--x3", required=True, help="X3 방향별 폴더 앞부분 (예: 02_runs/x3_d1 → x3_d1_front ...)")
    p.add_argument("--views", default="front,left,right")
    p.add_argument("--roads", default=None)
    p.add_argument("--anchor_step", type=int, default=5, help="앵커 간격 (X3 10fps 기준 프레임, 5 = 0.5초)")
    p.add_argument("--search", type=float, default=1.5, help="Femto에서 찾는 시간 범위 ± (초)")
    p.add_argument("--sigma", type=float, default=3.0)
    p.add_argument("--max_depth", type=float, default=30.0)
    p.add_argument("--cloud_max_depth", type=float, default=40.0)
    p.add_argument("--conf", type=float, default=1.5)
    p.add_argument("--reproj", type=float, default=5.0, help="PnP 허용 오차 (X3 사진 픽셀)")
    p.add_argument("--min_inliers", type=int, default=25)
    p.add_argument("--frame_step", type=int, default=1)
    p.add_argument("--px_step", type=int, default=2)
    p.add_argument("--voxel", type=float, default=0.03)
    p.add_argument("--seg", action="store_true", help="RUN/seg/*.png 의미 라벨을 점마다 붙임")
    p.add_argument("--ego_dist", type=float, default=4.0,
                   help="(--seg) 카메라에서 이 거리(m) 안의 Car/Ego Vehicle/Car Mount 픽셀은 우리 차 → 점구름에서 뺌. 0이면 안 뺌")
    a = p.parse_args()
    FR = os.path.expanduser(a.femto)
    XP = os.path.expanduser(a.x3).rstrip("/")
    vnames = a.views.split(",")
    OUT = os.path.join(f"{XP}_{vnames[0]}", "align")
    os.makedirs(OUT, exist_ok=True)
    rep = []

    def log(s):
        print(s, flush=True)
        rep.append(s)

    t0 = time.time()
    PA = femto_poses(FR)
    H, W = PA["depth"].shape[1:]
    KA = true_K(FR, W, H)
    VS = [x3_view(f"{XP}_{v}", need_depth=True) for v in vnames]
    S = VS[0]["S"]
    if any(V["S"] != S for V in VS):
        raise SystemExit("!!! 방향마다 프레임 수가 다름")
    tX = VS[0]["tX"]
    off = VS[0]["info"]["offset"]
    log(f"Femto {os.path.basename(FR)} ({PA['S']}프레임{', 맞붙이기 보정 포함' if PA['pair'] else ''}) ↔ "
        f"X3 {os.path.basename(XP)} ({S}프레임 x {len(VS)}방향, Femto - X3 = {off:+.2f}초)")

    # ---- 1. 앵커: 방향마다 PnP
    cacheA, anc = {}, []
    for vi, V in enumerate(VS):
        KB = np.array(V["info"]["K"], float)
        Rv = rot_view(V["info"]["yaw"], V["info"]["pitch"])
        cnt = 0
        for nb in range(0, S, a.anchor_step):
            tF = tX[nb] + off
            i0 = int(np.argmin(np.abs(PA["trel"] - tF)))
            if abs(PA["trel"][i0] - tF) > 1.0:
                continue
            g = cv2.imread(V["paths"][nb], cv2.IMREAD_GRAYSCALE)
            kp, des = ORB_F.detectAndCompute(g, None)
            fb = (np.array([k.pt for k in kp], np.float64).reshape(-1, 2), des, g.shape[1], g.shape[0])
            rng = int(round(a.search * 10))
            cands = []
            for ia in range(max(0, i0 - rng), min(PA["S"], i0 + rng + 1), 3):
                if ia not in cacheA:
                    cacheA[ia] = feat_fine(PA["paths"][ia])
                cands.append((len(good_matches(fb[1], cacheA[ia][1])), ia))
            cands.sort(reverse=True)
            best = None
            for n, ia in cands[:3]:
                if n < a.min_inliers:
                    break
                r = pnp_x3(PA, ia, cacheA[ia], fb, KA, KB, V, nb, a)
                if r and (best is None or r["n"] > best["n"]):
                    best = r
            if best:
                best.update(v=vi, t=tX[nb], Req=best["R"] @ Rv.T)
                anc.append(best)
                cnt += 1
        tt = [r["t"] for r in anc if r["v"] == vi]
        log(f"  [{vnames[vi]}] 앵커 {cnt}개" + (f" (X3 {min(tt):.0f}~{max(tt):.0f}초)" if tt else "")
            + f" ({time.time() - t0:.0f}초)")
    if len(anc) < 10:
        raise SystemExit("!!! 앵커가 너무 적음")
    anc.sort(key=lambda r: r["t"])
    ta = np.array([r["t"] for r in anc])

    # ---- 2. 360 사진의 세상 기준 방향 (모든 방향 앵커에서)
    M = sum(r["Req"] for r in anc)
    U, _, Vt = np.linalg.svd(M)
    R0 = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    rv = np.array([cv2.Rodrigues(r["Req"] @ R0.T)[0].ravel() for r in anc])
    okr = np.degrees(np.linalg.norm(rv - rolling_median(rv, 4), axis=1)) < 3.0
    spread = np.degrees(np.linalg.norm(rv[okr], axis=1))
    w = np.minimum(np.array([r["n"] for r in anc]), 200) / 200.0
    rv_all = smooth_field(ta[okr], rv[okr], w[okr], tX, a.sigma)
    Req = np.einsum("sij,jk->sik", np.stack([cv2.Rodrigues(v)[0] for v in rv_all]), R0)
    log(f"360 사진 방향(세상 기준): 앵커 {int(okr.sum())}개 사용, 평균에서 벗어난 정도 중앙값 {np.median(spread):.2f}°, "
        f"90% {np.percentile(spread, 90):.2f}° (작으면 방향 고정 내보내기가 맞음)")

    # ---- 3. 위치: Femto 경로(같은 시각 + 미세 시간 보정) + 장착 위치
    ca = np.array([r["c"] for r in anc])
    best_d, best_e = 0.0, 1e9
    for d in np.arange(-2.0, 2.001, 0.05):
        cf_, _ = femto_at(PA, ta + off + d)
        e = float(np.median(np.linalg.norm((ca - cf_)[:, :2], axis=1)))
        if e < best_e:
            best_d, best_e = float(d), e
    cfa, Rfa = femto_at(PA, ta + off + best_d)
    rig_all = np.einsum("sji,sj->si", Rfa, ca - cfa)                  # Femto 카메라 기준 (오른쪽, 아래, 앞)
    rig = np.median(rig_all, 0)
    cF, RF = femto_at(PA, tX + off + best_d)
    cmod = cF + np.einsum("sij,j->si", RF, rig)
    res_a = ca - (cfa + np.einsum("sij,j->si", Rfa, rig))
    okc = np.linalg.norm(res_a - rolling_median(res_a, 4), axis=1) < 1.0
    dc_all = smooth_field(ta[okc], res_a[okc], w[okc], tX, a.sigma)
    cx = cmod + dc_all
    log(f"시간 맞춤 미세 보정 {best_d:+.2f}초 (Femto - X3 = {off + best_d:+.2f}초), "
        f"X3 장착 위치 (Femto 카메라 기준 오른쪽/아래/앞 m) {np.round(rig, 2).tolist()}")
    rr = np.linalg.norm(res_a[okc], axis=1)
    log(f"앵커와 위치 차이 (Femto 경로 + 장착 위치 기준): 중앙값 {np.median(rr):.2f} m, 90% {np.percentile(rr, 90):.2f} m")

    # ---- 4. 깊이 크기 + 점구름 (방향마다)
    kk_all = []
    sps = []
    for vi, V in enumerate(VS):
        sp = path_scale(cx, V["c_raw"], tX)
        sps.append(sp)
        if sp is None:
            continue
        kk_all += [r["sd"] / sp[r["b"]] for r in anc if r["v"] == vi and np.isfinite(r["sd"])]
    kk_g = float(np.median(kk_all)) if kk_all else 1.0
    log(f"LingBot 이동량-깊이 비율 (앵커 전체): {kk_g:.3f}")
    log("점구름:")
    for vi, V in enumerate(VS):
        if sps[vi] is None:
            log(f"  !!! {vnames[vi]}: 이동량으로 크기를 못 구함 → 건너뜀")
            continue
        kv = [r["sd"] / sps[vi][r["b"]] for r in anc if r["v"] == vi and np.isfinite(r["sd"])]
        kk = float(np.median(kv)) if len(kv) >= 10 else kk_g
        s_v = sps[vi] * kk
        Rv = rot_view(V["info"]["yaw"], V["info"]["pitch"])
        log(f"  {vnames[vi]}: 이동량-깊이 비율 {kk:.3f} ({'이 방향 앵커 ' + str(len(kv)) + '개' if len(kv) >= 10 else '전체 값 사용'}), "
            f"깊이 크기 중앙값 {np.median(s_v):.3f}")
        make_cloud(V, np.einsum("sij,jk->sik", Req, Rv), cx, s_v, a, log)
        V.pop("depth"), V.pop("conf")

    # ---- 그림: OSM 도로 + Femto 경로(빨강) + X3 경로(파랑) + 앵커(방향별 색)
    allp = np.vstack([PA["c"][:, :2], cx[:, :2]])
    lo, hi = allp.min(0) - 30, allp.max(0) + 30
    k = 1400 / float((hi - lo).max())
    Wd, Hd = int((hi[0] - lo[0]) * k) + 1, int((hi[1] - lo[1]) * k) + 1
    img = np.full((Hd, Wd, 3), 255, np.uint8)

    def px(Q):
        return np.stack([(Q[:, 0] - lo[0]) * k, Hd - 1 - (Q[:, 1] - lo[1]) * k], 1).astype(np.int32)

    if a.roads and os.path.exists(os.path.expanduser(a.roads)):
        for g in json.load(open(os.path.expanduser(a.roads))):
            cv2.polylines(img, [px(np.array(g))], False, (220, 220, 220), max(2, int(7 * k)), cv2.LINE_AA)
    cv2.polylines(img, [px(PA["c"])], False, (0, 0, 220), 2, cv2.LINE_AA)
    cv2.polylines(img, [px(cx)], False, (220, 120, 0), 2, cv2.LINE_AA)
    VC = [(0, 160, 0), (160, 0, 160), (0, 140, 255)]
    for r in anc:
        q = px(r["c"][None])[0]
        cv2.circle(img, (int(q[0]), int(q[1])), 3, VC[r["v"] % 3], -1)
    cv2.putText(img, "Femto", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)
    cv2.putText(img, "X3", (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 120, 0), 2)
    for vi, vn in enumerate(vnames):
        cv2.putText(img, f"anchors {vn}", (20, 86 + 28 * vi), cv2.FONT_HERSHEY_SIMPLEX, 0.7, VC[vi % 3], 2)
    cv2.imwrite(os.path.join(OUT, "x3_overlay.png"), img)
    np.savetxt(os.path.join(OUT, "x3_anchors.csv"),
               np.column_stack([[r["v"] for r in anc], [r["b"] for r in anc], [r["a"] for r in anc], [r["n"] for r in anc],
                                [r["sd"] for r in anc], ca]),
               delimiter=",", fmt="%.4f", header="view,x3_frame,femto_frame,inliers,depth_scale,x,y,z")
    open(os.path.join(OUT, "x3_align_report.txt"), "w").write("\n".join(rep) + "\n")
    print(f"끝 ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
