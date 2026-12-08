"""가우시안 스플래팅 1인칭 자유 이동 뷰어 (서버 GPU로 그려서 브라우저로 보냄)

화면 3가지 (M 키로 바꿈)
  상자+사진(기본): 층을 바닥·천장 평면 + 벽(평면도)으로 된 '상자'로 보고, 화면 픽셀마다 상자에 닿는 점을
                  가까운 실제 RGB 사진에서 가져옴 → 벽·바닥이 곧고 사진처럼 선명 (벽에서 떨어진 물건은 납작해짐)
  사진: 가우시안이 그린 깊이로 실제 사진을 옮겨 그림 (빈 곳은 가우시안)
  가우시안: 가우시안만

방향키/WASD로 걷기, 마우스 끌기로 둘러보기, 벽은 못 지나감(층 평면도), 미니맵에 위치 표시
실행: python gs_view.py --model 06_gs/f2_in1_femto_dense/dense/params.pt --views 05_views --run 02_runs/in1_femto --floor 2
      → 브라우저에서 http://localhost:8090
"""
import argparse, base64, io, json, math, os, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
import cv2
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="gs_train.py가 저장한 params.pt")
ap.add_argument("--views", required=True, help="05_views (plans.npz: 층 평면도)")
ap.add_argument("--run", required=True, help="시작 위치용 경로 (geo/trajectory_final.csv, check/floor_labels.csv)")
ap.add_argument("--floor", type=int, default=2)
ap.add_argument("--port", type=int, default=8090)
ap.add_argument("--floor_h", type=float, default=4.0)
ap.add_argument("--cam_h", type=float, default=1.5)
ap.add_argument("--hfov", type=float, default=80.0, help="가로 시야각(도)")
ap.add_argument("--src_step", type=int, default=2, help="사진 모드: 층 프레임 몇 장마다 하나를 쓸지")
ap.add_argument("--src_res", type=float, default=0.5, help="사진 모드: 1080p 대비 크기")
ap.add_argument("--no_ibr", action="store_true", help="사진 모드 끄기 (가우시안만)")
ap.add_argument("--merged", default="03_merged_in", help="바닥·천장 높이 재기용 점구름 폴더")
ap.add_argument("--poses", default=None, help="gs_colmap.py poses.npz (그 모델을 COLMAP 자세로 학습했으면 같이 줌)")
a = ap.parse_args()
dev = "cuda"


def FH(f):
    return (f - 1) * a.floor_h if f > 0 else f * a.floor_h


sd = torch.load(a.model, map_location=dev)
G = {k: v.float() for k, v in sd.items()}
G["q"] = F.normalize(G["quats"], dim=-1); G["s"] = torch.exp(G["scales"]); G["o"] = torch.sigmoid(G["opacities"])
G["c"] = torch.cat([G["sh0"], G["shN"]], 1)
print(f"가우시안 {len(G['means']):,}개 불러옴")
from gsplat import rasterization  # noqa: E402

pl = np.load(f"{a.views}/plans.npz")
tag = str(a.floor)
free, x0, y0 = pl[f"free_{tag}"], float(pl[f"x0_{tag}"]), float(pl[f"y0_{tag}"])
wall = pl[f"wall_{tag}"]
T = np.loadtxt(f"{a.run}/geo/trajectory_final.csv", delimiter=",", skiprows=1)
FL = np.loadtxt(f"{a.run}/check/floor_labels.csv", delimiter=",", skiprows=1)[:, 2].astype(int)
on = np.flatnonzero(FL == a.floor)
start = T[on[len(on) // 10], 2:4]
d_ = T[on[len(on) // 10 + 10], 2:4] - start
yaw0 = math.atan2(d_[1], d_[0])
UH = FH(a.floor) + a.cam_h

# ---------- 사진 모드: 실제 RGB 사진 + 자세 (gs_train.py와 같은 계산)
SRC = None
if not a.no_ibr:
    import time as _t
    t0 = _t.time()
    P = np.load(f"{a.run}/lingbot/pred.npz", allow_pickle=False)
    paths = [str(x) for x in P["frame_paths"]]
    LC = np.load(f"{a.run}/loop/loop_correction.npz")
    Rw = np.einsum("sij,skj->sik", P["extrinsic"].astype(np.float64)[:, :, :3], LC["Rd"])
    G3 = np.load(f"{a.run}/geo/indoor_final.npz"); R3 = G3["R"] / np.cbrt(np.linalg.det(G3["R"]))
    Rc2w = np.einsum("ij,skj->sik", R3, Rw); Cw = T[:, 2:5].copy()
    if a.poses:
        PZ = np.load(a.poses)
        Rc2w[PZ["rows"]] = PZ["Rc2w"]; Cw[PZ["rows"]] = PZ["C"]
        on = np.intersect1d(on, PZ["rows"])
        start = Cw[on[len(on) // 10], :2].copy()
        d_ = Cw[on[min(len(on) - 1, len(on) // 10 + 5)], :2] - start
        yaw0 = math.atan2(d_[1], d_[0])
    cal = json.load(open(f"{a.run}/calibration.json"))["CalibrationInformation"]["Cameras"]
    q = {c["Purpose"]: c for c in cal}["CALIBRATION_CameraPurposePhotoVideo"]["Intrinsics"]["ModelParameters"]
    Kc = np.array([[q[2] * 1920, 0, q[0] * 1920 - 0.5], [0, q[3] * 1440, q[1] * 1440 - 180 - 0.5], [0, 0, 1]])
    distc = np.array([q[4], q[5], q[13], q[12], q[6], q[7], q[8], q[9]])
    MAP = cv2.initUndistortRectifyMap(Kc, distc, None, Kc, (1920, 1080), cv2.CV_32FC1)
    sw, sh = int(round(1920 * a.src_res)), int(round(1080 * a.src_res))
    Ks = np.array([[Kc[0, 0] * a.src_res, 0, (Kc[0, 2] + 0.5) * a.src_res - 0.5],
                   [0, Kc[1, 1] * a.src_res, (Kc[1, 2] + 0.5) * a.src_res - 0.5], [0, 0, 1]])
    ids = on[::a.src_step] if not a.poses else on
    uu, vv = np.meshgrid(np.arange(sw), np.arange(sh))
    RAYS = torch.tensor(np.stack([uu, vv, np.ones_like(uu)], -1).reshape(-1, 3) @ np.linalg.inv(Ks).T,
                        dtype=torch.float32, device=dev)
    imgs, deps, pms = [], [], []
    pid = []
    if os.path.exists(f"{a.run}/seg/labels.json"):
        LJ = json.load(open(f"{a.run}/seg/labels.json"))
        pid = [int(k) for k, d in LJ.items() if str(d.get("name", d) if isinstance(d, dict) else d).lower().startswith("person")]
    ker = np.ones((9, 9), np.uint8)
    for n, i in enumerate(ids):
        p_ = paths[i] if os.path.exists(paths[i]) else os.path.join(a.run, "color", os.path.basename(paths[i]))
        im = cv2.remap(cv2.imread(p_), MAP[0], MAP[1], cv2.INTER_LINEAR)
        im = cv2.resize(im, (sw, sh), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
        V = np.eye(4); V[:3, :3] = Rc2w[i].T; V[:3, 3] = -Rc2w[i].T @ Cw[i]
        with torch.no_grad():
            out, al, _ = rasterization(G["means"], G["q"], G["s"], G["o"], G["c"],
                                       torch.tensor(V, dtype=torch.float32, device=dev)[None],
                                       torch.tensor(Ks, dtype=torch.float32, device=dev)[None], sw, sh, sh_degree=1,
                                       packed=False, near_plane=0.05, far_plane=60.0, render_mode="RGB+ED")
        d = out[0, ..., 3].clone(); d[al[0, ..., 0] < 0.6] = 0            # 가우시안이 거의 없는 곳은 깊이 없음
        pm = np.zeros((sh // 2, sw // 2), bool)                    # 사람 가리개 (절반 크기)
        sp = f"{a.run}/seg/{os.path.splitext(os.path.basename(paths[i]))[0]}.png"
        if pid and os.path.exists(sp):
            lab = cv2.imread(sp, cv2.IMREAD_UNCHANGED)
            mm_ = np.isin(lab, pid).astype(np.uint8) * 255
            if mm_.max():
                mm_ = cv2.remap(cv2.resize(mm_, (1920, 1080), interpolation=cv2.INTER_NEAREST), MAP[0], MAP[1], cv2.INTER_NEAREST)
                pm = cv2.dilate(cv2.resize(mm_, (sw // 2, sh // 2), interpolation=cv2.INTER_NEAREST), ker) > 0
        imgs.append(torch.from_numpy(im).to(dev)); deps.append(d.half()); pms.append(torch.from_numpy(pm).to(dev))
        if n % 200 == 0:
            print(f"  사진 모드 준비 {n}/{len(ids)}장", flush=True)
    SRC = dict(img=torch.stack(imgs), dep=torch.stack(deps), pm=torch.stack(pms), R=torch.tensor(Rc2w[ids], dtype=torch.float32, device=dev),
               C=torch.tensor(Cw[ids], dtype=torch.float32, device=dev), Cn=Cw[ids], F=Rc2w[ids][:, :, 2], t=T[ids, 1])
    print(f"사진 모드: 실제 사진 {len(ids)}장 ({sw}x{sh}) + 깊이 준비, 사람 찍힌 사진 {int(sum(int(p_.any()) for p_ in pms))}장은 사람 부분 안 씀 "
          f"({_t.time() - t0:.0f}초)")

# 미니맵 그림 (위 = 북)
mm = np.full(free.shape + (3,), 255, np.uint8)
mm[free] = (255, 235, 215); mm[wall] = (80, 80, 80)
mm = mm[::-1]
ok, png = cv2.imencode(".png", mm)
GRID = dict(x0=x0, y0=y0, res=0.1, w=int(free.shape[1]), h=int(free.shape[0]),
            free=base64.b64encode(np.packbits(free.astype(np.uint8)).tobytes()).decode(),
            map="data:image/png;base64," + base64.b64encode(png.tobytes()).decode(),
            start=[float(start[0]), float(start[1]), float(yaw0)])
LOCK = threading.Lock()

# ---------- 상자 모델: 바닥·천장 높이 + 벽 거리장 (평면도 벽 칸에서 떨어진 거리)
import sys  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_io import read_ply  # noqa: E402
ZF, ZC = FH(a.floor), FH(a.floor) + 2.7
try:
    vp = read_ply(f"{a.merged}/indoor_enu.ply")
    gx = ((vp["x"] - x0) / 0.1).astype(np.int64); gy = ((vp["y"] - y0) / 0.1).astype(np.int64)
    inb = (gx >= 0) & (gx < free.shape[1]) & (gy >= 0) & (gy < free.shape[0])
    inb[inb] &= free[gy[inb], gx[inb]]
    zz = np.asarray(vp["z"])[inb]
    del vp
    def peak(lo, hi):
        h_, e_ = np.histogram(zz[(zz > lo) & (zz < hi)], bins=np.arange(lo, hi + 0.02, 0.02))
        return float(e_[np.argmax(h_)] + 0.01) if h_.sum() > 1000 else None
    zf_ = peak(FH(a.floor) - 0.7, FH(a.floor) + 0.7); zc_ = peak(FH(a.floor) + 1.9, FH(a.floor) + 4.2)
    ZF = zf_ if zf_ is not None else ZF; ZC = zc_ if zc_ is not None else ZC
except Exception as e:
    print("바닥·천장 높이 재기 실패, 기본값 사용:", e)
print(f"상자 모델: 바닥 {ZF:.2f} m, 천장 {ZC:.2f} m (층 높이 {FH(a.floor):.1f}, 카메라 {UH:.2f})")
wall_d = wall | ndi.binary_closing(wall, iterations=1)          # 벽 틈만 메움 (두께는 그대로)
SDF = torch.tensor(ndi.distance_transform_edt(~wall_d) * 0.1, dtype=torch.float32, device=dev)[None, None]
GH_, GW_ = wall.shape


def sdf_at(p):
    """p: [N,2] ENU → 가장 가까운 벽까지 거리(m), 평면도 밖은 0"""
    g = torch.stack([(p[:, 0] - x0) / 0.1 / (GW_ - 1) * 2 - 1, (p[:, 1] - y0) / 0.1 / (GH_ - 1) * 2 - 1], -1)
    return F.grid_sample(SDF, g[None, None], mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0]


def box_dist(O, Dn, tmax=25.0, iters=48):
    """O [3], Dn [N,3] 단위 방향 → 상자(바닥·천장·벽)에 닿는 거리"""
    dz = Dn[:, 2]
    inf = torch.full_like(dz, tmax)
    tf = torch.where(dz < -1e-4, (ZF - O[2]) / dz.clamp(max=-1e-4), inf)
    tc = torch.where(dz > 1e-4, (ZC - O[2]) / dz.clamp(min=1e-4), inf)
    tp = torch.minimum(torch.minimum(tf, tc), inf)
    hz = Dn[:, :2].norm(dim=1).clamp(min=1e-4)
    t = torch.zeros_like(dz)
    for _ in range(iters):
        sd = sdf_at(O[:2] + Dn[:, :2] * t[:, None])
        act = (sd > 0.03) & (t < tp)
        t = torch.where(act, t + (sd - 0.02).clamp(min=0.02) / hz, t)
    return torch.minimum(t, tp)


def cam_rays(K, w, h):
    uu_, vv_ = torch.meshgrid(torch.arange(w, device=dev, dtype=torch.float32), torch.arange(h, device=dev, dtype=torch.float32), indexing="xy")
    r = torch.stack([(uu_ - K[0, 2]) / K[0, 0], (vv_ - K[1, 2]) / K[1, 1], torch.ones_like(uu_)], -1).reshape(-1, 3)
    return r


if SRC is not None:      # 사진마다 상자 깊이(z) 미리 (가림 확인용, 절반 크기)
    import time as _t
    t0 = _t.time()
    dw, dh = sw // 2, sh // 2
    Kd = torch.tensor([[Ks[0, 0] / 2, 0, (Ks[0, 2] + 0.5) / 2 - 0.5], [0, Ks[1, 1] / 2, (Ks[1, 2] + 0.5) / 2 - 0.5], [0, 0, 1]],
                      dtype=torch.float32, device=dev)
    rc = cam_rays(Kd, dw, dh); rn = rc / rc.norm(dim=1, keepdim=True)
    BZ = []
    with torch.no_grad():
        for k in range(len(SRC["C"])):
            tk = box_dist(SRC["C"][k], rn @ SRC["R"][k].T)
            BZ.append((tk * rn[:, 2]).reshape(dh, dw).half())
    SRC["bz"] = torch.stack(BZ); SRC["Kd"] = Kd; SRC["dwh"] = (dw, dh)
    SRC["Ksrc"] = torch.tensor(Ks, dtype=torch.float32, device=dev)
    print(f"상자 모드 준비: 사진 {len(BZ)}장 상자 깊이 ({_t.time() - t0:.0f}초)")


def pick_sources(X, Dn, hit, maxn=6, m=3000):
    """보이는 점을 실제로 찍은 사진 고르기 (방향 상관없음: 반대쪽에서 찍은 벽도 씀)"""
    idx = torch.nonzero(hit).squeeze(1)
    if len(idx) == 0:
        return []
    idx = idx[torch.randperm(len(idx), device=dev)[:m]]
    P = X[idx]; Dp = Dn[idx]
    Cs, Rs = SRC["C"], SRC["R"]
    near = torch.nonzero((Cs[:, None, :] - P[None, ::50, :]).norm(dim=2).min(1).values < 15).squeeze(1)   # 15 m 안 사진만
    if len(near) == 0:
        return []
    Xc = torch.einsum("nmk,nkj->nmj", P[None] - Cs[near, None], Rs[near])
    z = Xc[..., 2]; Ksrc = SRC["Ksrc"]; sw_, sh_ = SRC["img"].shape[2], SRC["img"].shape[1]
    u = Ksrc[0, 0] * Xc[..., 0] / z.clamp(min=1e-3) + Ksrc[0, 2]; v = Ksrc[1, 1] * Xc[..., 1] / z.clamp(min=1e-3) + Ksrc[1, 2]
    ok = (z > 0.2) & (u >= 0) & (u <= sw_ - 1) & (v >= 0) & (v <= sh_ - 1)
    g = torch.stack([u / (sw_ - 1) * 2 - 1, v / (sh_ - 1) * 2 - 1], -1)[:, None]
    zb = F.grid_sample(SRC["bz"][near, None].float(), g, mode="nearest", padding_mode="border", align_corners=True)[:, 0, 0]
    ok &= (z - zb).abs() < 0.04 * z + 0.06
    pmv = F.grid_sample(SRC["pm"][near, None].float(), g, mode="nearest", padding_mode="border", align_corners=True)[:, 0, 0]
    ok &= pmv < 0.5                                                           # 사진 속 사람 부분은 안 씀
    ds = P[None] - Cs[near, None]; ds = ds / ds.norm(dim=2, keepdim=True)
    q = ok * (0.6 + 0.4 * (ds * Dp[None]).sum(2)) / (1 + z.clamp(min=0) / 4)      # 보임 × 비슷한 방향 × 가까움
    need = torch.ones(len(idx), device=dev)
    pick = []
    for _ in range(maxn):
        sc = (q * need[None]).sum(1)
        b = int(torch.argmax(sc))
        if sc[b] < 0.02 * len(idx):
            break
        pick.append(int(near[b])); need = need * (1 - 0.8 * ok[b].float()); q[b] = 0
    return pick


def render_box(C, R, K, w, h, out_gs, f):
    """상자+사진: 화면 픽셀 → 상자 위 점 → 그 점을 찍은 실제 사진에서 색 (같은 방향에서 본 사진일수록 큰 비중)
    어느 사진에도 안 찍힌 곳은 회색 상자 (흐린 가우시안 대신)"""
    rc = cam_rays(K, w, h); Dn = rc @ R.T; Dn = Dn / Dn.norm(dim=1, keepdim=True)
    Ct = torch.tensor(C, dtype=torch.float32, device=dev)
    t = box_dist(Ct, Dn)
    X = Ct + Dn * t[:, None]
    hit = t < 24.9
    cand = pick_sources(X, Dn, hit)
    Ksrc = SRC["Ksrc"]; sw_, sh_ = SRC["img"].shape[2], SRC["img"].shape[1]
    cols, coss, oks = [], [], []
    for k in cand:
        Xc = (X - SRC["C"][k]) @ SRC["R"][k]
        z = Xc[:, 2]
        u = Ksrc[0, 0] * Xc[:, 0] / z.clamp(min=1e-3) + Ksrc[0, 2]; v = Ksrc[1, 1] * Xc[:, 1] / z.clamp(min=1e-3) + Ksrc[1, 2]
        ok = (z > 0.2) & (u >= 0) & (u <= sw_ - 1) & (v >= 0) & (v <= sh_ - 1) & hit
        g = torch.stack([u / (sw_ - 1) * 2 - 1, v / (sh_ - 1) * 2 - 1], -1)[None, None]
        zb = F.grid_sample(SRC["bz"][k].float()[None, None], g, mode="nearest", padding_mode="border", align_corners=True)[0, 0, 0]
        ok &= (z - zb).abs() < 0.04 * z + 0.06                    # 사진에서 그 점이 가려져 있지 않음
        ok &= F.grid_sample(SRC["pm"][k].float()[None, None], g, mode="nearest", padding_mode="border", align_corners=True)[0, 0, 0] < 0.5
        cols.append(F.grid_sample(SRC["img"][k].permute(2, 0, 1)[None].float() / 255, g, mode="bilinear", align_corners=True)[0, :, 0].T)
        ds = X - SRC["C"][k]; ds = ds / ds.norm(dim=1, keepdim=True)
        coss.append((Dn * ds).sum(1) - 0.05 * (z / 4)); oks.append(ok)   # 같은 방향 + 가까운 사진 우선
    # 회색 상자 (바닥 조금 어둡게, 벽은 방향 따라 약간 음영)
    zt = X[:, 2]
    shade = torch.where(zt < ZF + 0.02, 0.55, torch.where(zt > ZC - 0.02, 0.9, 0.78 + 0.08 * Dn[:, 0].abs()))
    base = shade[:, None].repeat(1, 3).reshape(h, w, 3)
    if not cand:
        return base, []
    Cs_ = torch.stack(coss); Ok = torch.stack(oks)
    cmax = torch.where(Ok, Cs_, torch.full_like(Cs_, -9)).max(0).values
    W_ = torch.exp((Cs_ - cmax[None]) / 0.03) * Ok
    img = (torch.stack(cols) * W_[..., None]).sum(0) / W_.sum(0).clamp(min=1e-8)[:, None]
    has = (W_.sum(0) > 1e-6).reshape(h, w, 1)
    return torch.where(has, img.reshape(h, w, 3), base), cand


def warp_src(k, R_t, t_t, K, w, h, zbuf, col, filled):
    """사진 k를 목표 시점으로 옮겨 그림 (z-버퍼), 이미 채운 곳은 안 덮음"""
    d = SRC["dep"][k].float().reshape(-1)
    pmf = F.interpolate(SRC["pm"][k][None, None].float(), size=SRC["dep"].shape[1:], mode="nearest")[0, 0].reshape(-1) > 0
    ok = (d > 0.05) & ~pmf
    X = RAYS[ok] * d[ok, None]                                 # 원래 카메라 좌표
    Xw = X @ SRC["R"][k].T + SRC["C"][k]                        # 지도 좌표
    Xt = Xw @ R_t.T + t_t                                       # 목표 카메라 좌표
    z = Xt[:, 2]
    m = z > 0.1
    u = (K[0, 0] * Xt[m, 0] / z[m] + K[0, 2]).round().long(); v = (K[1, 1] * Xt[m, 1] / z[m] + K[1, 2]).round().long()
    c = SRC["img"][k].reshape(-1, 3)[ok][m]; z = z[m]
    ins = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u, v, z, c = u[ins], v[ins], z[ins], c[ins]
    idx = v * w + u
    keep = ~filled[idx]
    idx, z, c = idx[keep], z[keep], c[keep]
    zb = torch.full((w * h,), float("inf"), device=dev).scatter_reduce(0, idx, z, "amin")
    front = z <= zb[idx] * 1.01 + 0.01
    col.index_put_((idx[front],), c[front].float() / 255)
    hit = torch.zeros(w * h, dtype=torch.bool, device=dev); hit[idx[front]] = True
    return hit


def render(x, y, yaw, pitch, w, h, mode="box"):
    f = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
    up = np.array([0, 0, 1.0])
    xr = np.cross(f, up); xr /= np.linalg.norm(xr)
    yd = np.cross(f, xr)
    R = np.stack([xr, yd, f], 1)
    C = np.array([x, y, UH])
    V = np.eye(4); V[:3, :3] = R.T; V[:3, 3] = -R.T @ C
    fx = w / 2 / math.tan(math.radians(a.hfov) / 2)
    K = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]])
    used = []
    with LOCK, torch.no_grad():
        img, _, _ = rasterization(G["means"], G["q"], G["s"], G["o"], G["c"],
                                  torch.tensor(V, dtype=torch.float32, device=dev)[None],
                                  torch.tensor(K, dtype=torch.float32, device=dev)[None], w, h, sh_degree=1,
                                  packed=False, near_plane=0.05, far_plane=60.0,
                                  backgrounds=torch.ones(1, 3, device=dev) * 0.85)
        out = img[0].clamp(0, 1)
        if mode == "box" and SRC is not None:
            Rt_ = torch.tensor(R, dtype=torch.float32, device=dev)
            Kt__ = torch.tensor(K, dtype=torch.float32, device=dev)
            out, used = render_box(C, Rt_, Kt__, w, h, out, f)
        elif mode == "ibr" and SRC is not None:
            # 가까운 사진: 거리 + 바라보는 방향 차이, 70° 넘게 다른 방향은 안 씀
            dist = np.linalg.norm(SRC["Cn"] - C, axis=1)
            cosd = SRC["F"] @ f
            score = dist + 3.0 * (1 - cosd)
            score[cosd < math.cos(math.radians(70))] = 1e9
            score[dist > 6] = 1e9
            cand = np.argsort(score)[:12]
            Vt = torch.tensor(V, dtype=torch.float32, device=dev)
            Kt_ = torch.tensor(K, dtype=torch.float32, device=dev)
            col = torch.zeros(w * h, 3, device=dev); filled = torch.zeros(w * h, dtype=torch.bool, device=dev)
            for k in cand:
                if score[k] >= 1e9 or len(used) >= 3:
                    break
                hit = warp_src(int(k), Vt[:3, :3], Vt[:3, 3], Kt_, w, h, None, col, filled)
                filled |= hit
                used.append(int(k))
            if used:
                fm = filled.view(1, 1, h, w).float()
                cm = col.view(h, w, 3).permute(2, 0, 1)[None] * fm
                # 작은 구멍(점 사이 틈) 메우기: 주변 채운 픽셀 평균
                for _ in range(2):
                    ker = torch.ones(1, 1, 3, 3, device=dev)
                    n_ = F.conv2d(fm, ker, padding=1)
                    s_ = F.conv2d(cm, ker.repeat(3, 1, 1, 1), padding=1, groups=3)
                    hole = (fm == 0) & (n_ >= 4)
                    cm = torch.where(hole, s_ / n_.clamp(min=1), cm); fm = torch.where(hole, torch.ones_like(fm), fm)
                warped = cm[0].permute(1, 2, 0)
                out = torch.where(fm[0, 0, ..., None] > 0, warped, out)
        im = (out * 255).byte().cpu().numpy()
    return cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(), used


PAGE = r"""<!doctype html><html lang="ko"><meta charset="utf-8"><title>2호관 걷기</title>
<style>body{margin:0;background:#111;color:#eee;font-family:sans-serif;overflow:hidden}
#v{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;cursor:grab}
#hud{position:absolute;left:12px;top:10px;background:#000a;padding:8px 12px;border-radius:8px;font-size:14px;line-height:1.6}
#mm{position:absolute;right:12px;bottom:12px;background:#fff;border-radius:8px;opacity:.92}
input{vertical-align:middle}</style>
<img id="v"><canvas id="mm"></canvas>
<div id="hud"><b>2호관 FLOOR층 (가우시안 스플래팅)</b><br>↑↓ / W S: 앞뒤 · ←→ / A D: 돌기 · Q E: 옆걸음 · 마우스 끌기: 둘러보기 · <b>M: 화면 바꾸기 (상자+사진 → 사진 → 가우시안)</b><br>
화면: <span id="md"></span><br>
속도 <input id="sp" type="range" min="0.3" max="4" step="0.1" value="1.4"> <span id="spv"></span> m/s · <span id="pos"></span></div>
<script>
const G=GRID_JSON;const bits=Uint8Array.from(atob(G.free),c=>c.charCodeAt(0));
function walk(x,y){const gx=Math.floor((x-G.x0)/G.res),gy=Math.floor((y-G.y0)/G.res);if(gx<0||gy<0||gx>=G.w||gy>=G.h)return false;const k=gy*G.w+gx;return (bits[k>>3]>>(7-(k&7)))&1}
let S={x:G.start[0],y:G.start[1],yaw:G.start[2],pitch:0};const K={};
let GS=0;
addEventListener('keydown',e=>{const k=e.key.toLowerCase();if((k==='m'||k==='g')&&!K[k]){GS=(GS+1)%3;dirty=1}K[k]=1;if(e.key.startsWith('Arrow'))e.preventDefault()});addEventListener('keyup',e=>K[e.key.toLowerCase()]=0);
const v=document.getElementById('v');let drag=null;
v.addEventListener('mousedown',e=>{drag=[e.clientX,e.clientY];v.style.cursor='grabbing'});addEventListener('mouseup',()=>{drag=null;v.style.cursor='grab'});
addEventListener('mousemove',e=>{if(!drag)return;S.yaw-=(e.clientX-drag[0])*0.004;S.pitch=Math.max(-1.2,Math.min(1.2,S.pitch-(e.clientY-drag[1])*0.004));drag=[e.clientX,e.clientY];dirty=1});
const mm=document.getElementById('mm'),mimg=new Image();mimg.src=G.map;const MS=Math.min(1,260/G.w);mm.width=G.w*MS;mm.height=G.h*MS;
let dirty=1,busy=0,last=performance.now();
function step(t){const dt=Math.min(0.1,(t-last)/1000);last=t;const sp=+document.getElementById('sp').value;document.getElementById('spv').textContent=sp.toFixed(1);
let f=(K['w']||K['arrowup']?1:0)-(K['s']||K['arrowdown']?1:0),sd=(K['e']?1:0)-(K['q']?1:0),tr=(K['a']||K['arrowleft']?1:0)-(K['d']||K['arrowright']?1:0);
if(tr){S.yaw+=tr*1.6*dt;dirty=1}
if(f||sd){const dx=(Math.cos(S.yaw)*f+Math.sin(S.yaw)*sd)*sp*dt,dy=(Math.sin(S.yaw)*f-Math.cos(S.yaw)*sd)*sp*dt;
 if(walk(S.x+dx,S.y+dy)){S.x+=dx;S.y+=dy}else if(walk(S.x+dx,S.y)){S.x+=dx}else if(walk(S.x,S.y+dy)){S.y+=dy}dirty=1}
if(dirty&&!busy){busy=1;dirty=0;const w=Math.min(960,innerWidth),h=Math.round(w*innerHeight/innerWidth);
 fetch(`/frame?x=${S.x}&y=${S.y}&yaw=${S.yaw}&pitch=${S.pitch}&w=${w}&h=${h}&gs=${GS}`).then(r=>{const us=r.headers.get('X-Used');
  const nm=['상자+사진','사진(가우시안 깊이)','가우시안만'][GS];
  document.getElementById('md').textContent=GS==2?nm:(us?`${nm}: 실제 사진 ${us.split(',').length}장 (영상 ${us}초) + 빈 곳 가우시안`:`${nm}: 가까운 사진 없음 → 가우시안`);return r.blob()})
 .then(b=>{const u=URL.createObjectURL(b);v.onload=()=>URL.revokeObjectURL(u);v.src=u;busy=0}).catch(()=>busy=0)}
const c=mm.getContext('2d');c.drawImage(mimg,0,0,mm.width,mm.height);const px=(S.x-G.x0)/G.res*MS,py=mm.height-(S.y-G.y0)/G.res*MS;
c.fillStyle='#e22';c.beginPath();c.arc(px,py,5,0,7);c.fill();c.strokeStyle='#e22';c.lineWidth=2;c.beginPath();c.moveTo(px,py);c.lineTo(px+Math.cos(S.yaw)*14,py-Math.sin(S.yaw)*14);c.stroke();
document.getElementById('pos').textContent=`동 ${S.x.toFixed(1)} 북 ${S.y.toFixed(1)} m`;requestAnimationFrame(step)}
requestAnimationFrame(step);
</script></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/":
            body = PAGE.replace("GRID_JSON", json.dumps(GRID)).replace("FLOOR", "B1" if a.floor < 0 else str(a.floor)).encode()
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        elif u.path == "/frame":
            q = {k: float(v[0]) for k, v in parse_qs(u.query).items()}
            w, h = int(min(1600, q.get("w", 960))), int(min(1200, q.get("h", 540)))
            mode = ["box", "ibr", "gs"][int(q.get("gs", 0.0)) % 3]
            body, used = render(q["x"], q["y"], q["yaw"], q.get("pitch", 0.0), w - w % 2, h - h % 2, mode)
            self.send_response(200); self.send_header("Content-Type", "image/jpeg"); self.send_header("Cache-Control", "no-store")
            self.send_header("X-Used", ",".join(f"{SRC['t'][k]:.1f}" for k in used) if used else "")
            self.send_header("Access-Control-Expose-Headers", "X-Used")
        else:
            self.send_response(404); self.end_headers(); return
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)


render(start[0], start[1], yaw0, 0.0, 64, 36)    # 처음 한 번 (CUDA 준비)
print(f"뷰어 준비: http://localhost:{a.port}  (끝내려면 Ctrl+C)")
ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
