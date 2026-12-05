"""Femto 깊이로 LingBot 결과의 실제 크기(스케일)를 구하고, 미터 단위 점구름 PLY를 만든다.

사용 (conda lingbot-map 환경):
  python scale_and_ply.py --run ~/Desktop/CLP/02_runs/drive01

입력 (RUN 폴더):
  lingbot/pred.npz, calibration.json, color_ts.csv, depth_ts.csv, color/*.jpg, depth/*.png
출력:
  cloud/map_scaled.ply      미터 단위 점구름 (복셀 다운샘플)
  cloud/trajectory.ply      카메라 경로 (빨간 점)
  cloud/trajectory.csv      프레임별 카메라 위치 (m)
  check/scale_report.txt    스케일, 경로 길이, 평균 속도
  check/overlay_*.jpg       Femto 깊이를 컬러 영상에 겹친 그림 (정렬 확인용)
  check/topview.png         위에서 본 점구름
"""
import argparse
import json
import os

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--npz", default=None)
p.add_argument("--conf", type=float, default=1.5, help="LingBot depth_conf 최소값")
p.add_argument("--femto_min", type=float, default=0.5, help="m")
p.add_argument("--femto_max", type=float, default=5.0, help="m (NFOV binned 측정 한계)")
p.add_argument("--max_depth", type=float, default=60.0, help="점구름에 넣을 최대 깊이 (m, 스케일 적용 후)")
p.add_argument("--frame_step", type=int, default=2)
p.add_argument("--px_step", type=int, default=2)
p.add_argument("--voxel", type=float, default=0.05, help="m")
p.add_argument("--scale_mode", default="height", choices=["height", "fused", "femto_local", "femto_global"],
               help="fused(기본): Femto로 카메라 높이를 구한 뒤 매 프레임 도로면 높이로 스케일 / "
                    "femto_local: Femto 비율의 이동 중앙값 / femto_global: 한 값 / height: --cam_height 실측값 기준")
p.add_argument("--femto_filter", action="store_true", help="외톨이 깊이 픽셀 제거 (실외에서는 유효 픽셀을 너무 많이 버려서 기본 꺼짐)")
p.add_argument("--cam_height", type=float, default=None,
               help="도로면~컬러 카메라 높이 (m). 안 주면 check/femto_height.txt(Femto만으로 잰 값)를 읽음")
p.add_argument("--loop", action="store_true", help="loop/loop_correction.npz(루프 클로저 보정) 적용")
p.add_argument("--georef", action="store_true",
               help="geo/georef.npz(OSM 지도 정렬) 적용: 이동 거리 크기 보정 + 지도 좌표(ENU)로 저장 (map_enu.ply)")
p.add_argument("--pair", action="store_true",
               help="pair/pair_correction.npz(다른 영상에 맞춘 프레임별 보정, pair_align.py) 적용. --georef 필요")
p.add_argument("--seg", action="store_true", help="RUN/seg/*.png 의미 라벨을 점마다 붙임 (seg_label.py)")
p.add_argument("--lingbot_K", action="store_true", help="LingBot이 추정한 초점거리 사용 (기본: Femto 캘리브레이션의 실제 초점거리)")
p.add_argument("--win", type=int, default=61, help="스케일 이동 중앙값 창 (LingBot 프레임 수, 10fps면 61 = 약 6초)")
a = p.parse_args()

RUN = os.path.expanduser(a.run)
npz = a.npz or os.path.join(RUN, "lingbot", "pred.npz")
os.makedirs(os.path.join(RUN, "cloud"), exist_ok=True)
os.makedirs(os.path.join(RUN, "check"), exist_ok=True)

P = np.load(npz, allow_pickle=False)
ext, Kl, dl, cl = P["extrinsic"], P["intrinsic"], P["depth"], P["depth_conf"].astype(np.float32)
paths = [str(x) for x in P["frame_paths"]]
S, H, W = dl.shape
import re
if a.cam_height is None and os.path.exists(os.path.join(RUN, "check", "femto_height.txt")):
    mm = re.search(r"중앙값 ([0-9.]+) m", open(os.path.join(RUN, "check", "femto_height.txt")).read())
    if mm:
        a.cam_height = float(mm.group(1))
        print(f"카메라 높이: femto_height.txt에서 {a.cam_height:.2f} m 읽음")
print(f"LingBot: {S}프레임, {W}x{H}, depth_conf 분포 p10/p50/p90 = {np.percentile(cl, [10, 50, 90]).round(2)}")

# ---------------- Femto 캘리브레이션 (K4A JSON → 모드별 픽셀 단위) ----------------
cal = json.load(open(os.path.join(RUN, "calibration.json")))["CalibrationInformation"]["Cameras"]
cam = {c["Purpose"]: c for c in cal}


def mode_intr(c, binned_res, crop):
    q = c["Intrinsics"]["ModelParameters"]
    bw, bh = binned_res
    K = np.array([[q[2] * bw, 0, q[0] * bw - crop[0] - 0.5],
                  [0, q[3] * bh, q[1] * bh - crop[1] - 0.5],
                  [0, 0, 1]], dtype=np.float64)
    dist = np.array([q[4], q[5], q[13], q[12], q[6], q[7], q[8], q[9]], dtype=np.float64)  # k1 k2 p1 p2 k3 k4 k5 k6
    return K, dist


Kd, distd = mode_intr(cam["CALIBRATION_CameraPurposeDepth"], (512, 512), (96, 112))      # NFOV 2x2 binned 320x288
Kc, distc = mode_intr(cam["CALIBRATION_CameraPurposePhotoVideo"], (1920, 1440), (0, 180))  # 1080p
Kt = np.array([[Kc[0, 0] * W / 1920, 0, (Kc[0, 2] + 0.5) * W / 1920 - 0.5],
               [0, Kc[1, 1] * H / 1080, (Kc[1, 2] + 0.5) * H / 1080 - 0.5], [0, 0, 1]])
Kuse = Kl if a.lingbot_K else np.repeat(Kt[None], S, 0)
print(f"점 만들 때 쓰는 초점거리: {'LingBot 추정' if a.lingbot_K else '실제(캘리브레이션)'} fy={Kuse[0,1,1]:.1f} (LingBot 중앙값 {np.median(Kl[:,1,1]):.1f})")
rt = cam["CALIBRATION_CameraPurposePhotoVideo"]["Rt"]
R_dc = np.array(rt["Rotation"], dtype=np.float64).reshape(3, 3)
t_dc = np.array(rt["Translation"], dtype=np.float64)  # m, X_color = R X_depth + t
print("깊이 K:\n", Kd.round(1), "\n컬러 K (1080p):\n", Kc.round(1), "\n깊이→컬러 t (mm):", (t_dc * 1000).round(1))

ct = np.loadtxt(os.path.join(RUN, "color_ts.csv"), delimiter=",", ndmin=1)
dt = np.loadtxt(os.path.join(RUN, "depth_ts.csv"), delimiter=",", ndmin=1)
n_depth_png = len(os.listdir(os.path.join(RUN, "depth")))
dt = dt[:n_depth_png]

# 깊이 픽셀 격자의 정규화 좌표 (한 번만 계산)
du, dv = np.meshgrid(np.arange(320), np.arange(288))
grid = np.stack([du, dv], -1).reshape(-1, 1, 2).astype(np.float64)
norm = cv2.undistortPoints(grid, Kd, distd).reshape(288, 320, 2)

sx, sy = W / 1920.0, H / 1080.0
FSTAT = [0, 0]  # Femto 유효 픽셀 수 (필터 전, 후)


def femto_in_color(j):
    """깊이 프레임 j → 컬러 1080p 픽셀 (u, v)과 컬러 카메라 기준 z(m)"""
    d16 = cv2.imread(os.path.join(RUN, "depth", f"{j:05d}.png"), cv2.IMREAD_UNCHANGED)
    d = d16.astype(np.float64) / 1000.0
    m = (d >= a.femto_min) & (d <= a.femto_max)
    # 외톨이 잡음 제거: 3x3 이웃 중 5개 이상 유효 + 이웃 중앙값과 5% 이내
    nb = cv2.boxFilter((d16 > 0).astype(np.float32), -1, (3, 3), normalize=False)
    med = cv2.medianBlur(d16, 3).astype(np.float64) / 1000.0
    if a.femto_filter:
        m &= (nb >= 5) & (np.abs(d - med) <= 0.05 * d)
    FSTAT[0] += int(((d16 > 0)).sum()); FSTAT[1] += int(m.sum())
    if m.sum() < 30:
        return None
    z = d[m]
    Xd = np.stack([norm[..., 0][m] * z, norm[..., 1][m] * z, z], -1)
    Xc = Xd @ R_dc.T + t_dc
    ok = Xc[:, 2] > 0.1
    Xc = Xc[ok]
    uv, _ = cv2.projectPoints(Xc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), Kc, distc)
    uv = uv.reshape(-1, 2)
    inb = (uv[:, 0] >= 0) & (uv[:, 0] < 1920) & (uv[:, 1] >= 0) & (uv[:, 1] < 1080)
    return uv[inb], Xc[inb, 2]


# ---------------- 1. 스케일 ----------------
per_frame, all_r = [], []
overlay_ids = {int(S * f) for f in (0.1, 0.5, 0.9)}
for i in range(S):
    k = int(os.path.splitext(os.path.basename(paths[i]))[0])
    tc = ct[k]
    j = int(np.argmin(np.abs(dt - tc)))
    if abs(dt[j] - tc) > 0.02:
        continue
    r = femto_in_color(j)
    if r is None:
        continue
    uv, zf = r
    ui = np.clip((uv[:, 0] * sx).astype(int), 0, W - 1)
    vi = np.clip((uv[:, 1] * sy).astype(int), 0, H - 1)
    zl = dl[i, vi, ui]
    good = (cl[i, vi, ui] > a.conf) & (zl > 1e-6)
    if good.sum() < 30:
        continue
    ratio = zf[good] / zl[good]
    per_frame.append((i, k, j, int(good.sum()), float(np.median(ratio))))
    all_r.append(ratio)
    if i in overlay_ids:
        img = cv2.imread(paths[i])
        zc = np.clip((zf - a.femto_min) / (a.femto_max - a.femto_min), 0, 1)
        col = cv2.applyColorMap((zc * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
        for (x, y), c in zip(uv.astype(int), col):
            cv2.circle(img, (int(x), int(y)), 2, tuple(int(v) for v in c), -1)
        cv2.imwrite(os.path.join(RUN, "check", f"overlay_{k:05d}.jpg"), cv2.resize(img, (960, 540)))

if not per_frame:
    raise SystemExit("!!! 스케일 계산에 쓸 픽셀이 없음 (Femto 유효 깊이 또는 시각 짝 맞추기 확인 필요)")
pfa = np.array(per_frame, dtype=np.float64)  # i, k, j, n, ratio
pf, cnt = pfa[:, 4], pfa[:, 3]
allr = np.concatenate(all_r)
use = cnt >= 50
h = a.win // 2


def rolling(x, minn=3):
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        w = x[max(0, i - h): i + h + 1]
        w = w[~np.isnan(w)]
        if w.size >= minn:
            out[i] = np.median(w)
    return out


def robust_smooth(x, fallback):
    """이동 중앙값에서 25% 넘게 벗어난 값을 버리고 다시 이동 중앙값 → 빈 곳은 보간"""
    x = x.copy()
    r1 = rolling(x)
    bad = ~np.isnan(x) & ~np.isnan(r1) & (np.abs(x / r1 - 1) > 0.25)
    x[bad] = np.nan
    r = rolling(x)
    ok = ~np.isnan(r)
    return (np.interp(np.arange(len(x)), np.flatnonzero(ok), r[ok]) if ok.any() else np.full(len(x), fallback)), int(bad.sum())


def nmed(x):
    x = x[~np.isnan(x)]
    return float(np.median(x)) if x.size else float("nan")


# Femto 비율 (프레임별)
raw = np.full(S, np.nan)
raw[pfa[use, 0].astype(int)] = pf[use]
s_glob = nmed(raw) if np.isfinite(nmed(raw)) else float(np.median(allr))
s_loc, drop_f = robust_smooth(raw, s_glob)

# 도로면까지 거리 (LingBot 단위): 화면 아래 가운데 도로 점에 평면 맞춤
gv, gu = np.meshgrid(np.arange(int(H * 0.78), H, 2), np.arange(int(W * 0.35), int(W * 0.65), 2), indexing="ij")
h_l = np.full(S, np.nan)
for i in range(S):
    m = cl[i, gv, gu] > a.conf
    if m.sum() < 50:
        continue
    X = (np.stack([gu[m], gv[m], np.ones(m.sum())], -1) @ np.linalg.inv(Kuse[i]).T) * dl[i, gv, gu][m][:, None]
    for _ in range(2):
        c0 = X.mean(0)
        n = np.linalg.svd(X - c0, full_matrices=False)[2][-1]
        res = np.abs((X - c0) @ n)
        X = X[res <= max(2.5 * np.median(res), 1e-9)]
        if len(X) < 30:
            break
    if len(X) >= 30 and abs(n[1]) > 0.8:
        h_l[i] = abs(float(n @ X.mean(0)))

# Femto로 카메라 높이 추정: 두 값이 같이 있는 프레임에서 (도로면 거리 × Femto 비율)
both = ~np.isnan(raw) & ~np.isnan(h_l)
H_est = nmed(h_l[both] * raw[both]) if both.any() else float("nan")
H_ref = a.cam_height if a.cam_height else H_est
s_fused, drop_h = robust_smooth(H_ref / h_l, s_glob) if np.isfinite(H_ref) else (s_loc, 0)

if a.scale_mode == "height" and not a.cam_height:
    raise SystemExit("!!! height 모드는 카메라 높이가 필요함: femto_check.py를 먼저 돌리거나 --cam_height를 주세요")
s_use = {"fused": s_fused, "height": s_fused, "femto_local": s_loc, "femto_global": np.full(S, s_glob)}[a.scale_mode]
s = float(np.median(s_use))


def path_len(sc):
    c = -np.einsum("sji,sj->si", ext[:, :, :3], ext[:, :, 3])
    return float((np.linalg.norm(np.diff(c, axis=0), axis=1) * 0.5 * (sc[1:] + sc[:-1])).sum())


lines = [f"Femto로 추정한 카메라 높이 = {H_est:.2f} m (프레임 {int(both.sum())}개)"
         + (f", 기준 높이 {a.cam_height:.2f} m 사용 (LingBot 비교 방식 추정값은 참고용)" if a.cam_height else ""),
         "구간 | Femto 비율 | 높이(한 값) | 높이(Femto 구간) | 사용 스케일"]
for lo in range(0, S, 150):
    sl = slice(lo, min(lo + 150, S))
    hh = h_l[sl]
    lines.append(f"{lo:5d}-{min(lo+149, S-1):5d} | {nmed(raw[sl]):6.2f} | {nmed(hh * s_glob):5.2f} m | "
                 f"{nmed(hh * s_loc[sl]):5.2f} m | {np.median(s_use[sl]):6.2f}")
ct_k = [int(os.path.splitext(os.path.basename(x))[0]) for x in paths]
dur_ = float(ct[ct_k[-1]] - ct[ct_k[0]])
for name, sc in [("femto_global", np.full(S, s_glob)), ("femto_local", s_loc), ("fused", s_fused)]:
    L = path_len(sc)
    lines.append(f"  {name:13s}: 이동 거리 {L:6.1f} m, 평균 {L / dur_ * 3.6:5.1f} km/h")
lines.append(f"  이상치로 버린 프레임: Femto {drop_f}개, 도로면 {drop_h}개 / 도로면 평면을 못 맞춘 프레임 {int(np.isnan(h_l).sum())}개")
np.savetxt(os.path.join(RUN, "check", "scale_per_frame.csv"),
           np.column_stack([np.arange(S), raw, s_loc, h_l, s_fused, s_use]), delimiter=",",
           header="lingbot_idx,femto_ratio,femto_local,ground_dist_lingbot,fused,scale_used", fmt="%.6g")

# ---------------- 2. 카메라 경로 ----------------
Rw = ext[:, :, :3]
tw = ext[:, :, 3]
c_raw = -np.einsum("sji,sj->si", Rw, tw)  # C = -R^T t (LingBot 단위)
steps = np.diff(c_raw, axis=0) * (0.5 * (s_use[1:] + s_use[:-1]))[:, None]
centers = np.vstack([c_raw[:1] * s_use[0], c_raw[:1] * s_use[0] + np.cumsum(steps, axis=0)])
if a.loop:
    LC = np.load(os.path.join(RUN, "loop", "loop_correction.npz"))
    centers = np.einsum("sij,sj->si", LC["Rd"], centers) + LC["td"]
    Rw = np.einsum("sij,skj->sik", Rw, LC["Rd"])  # W2C 회전도 같이 보정
    print(f"루프 클로저 보정 적용: 끝 지점 {np.linalg.norm(LC['td'][-1]):.2f} m 이동")
if a.georef:
    G = np.load(os.path.join(RUN, "geo", "georef.npz"))
    gc = G["c"]
    centers = gc + float(G["s"]) * (centers - gc)   # 이동 거리만 지도 크기에 맞춤 (깊이는 카메라 높이 기준 그대로)
    A_enu = np.vstack([G["R2"] @ np.stack([G["e1"], G["e2"]]), G["n"][None]])
    b_enu = np.array([G["t2"][0], G["t2"][1], 0.0])
    print(f"OSM 지도 정렬 적용: 이동 거리 x{float(G['s']):.3f}, 지도 좌표(ENU, 원점 36.1688N 128.4668E)로 저장")
    # 프레임별 카메라 자세를 지도 좌표로: 회전(카메라→지도), 위치
    R_enu = np.einsum("ij,skj->sik", A_enu, Rw)
    c_enu = (centers - gc) @ A_enu.T + b_enu
    if a.pair:
        PC = np.load(os.path.join(RUN, "pair", "pair_correction.npz"))
        R_enu = np.einsum("sij,sjk->sik", PC["dR"], R_enu)
        c_enu = c_enu + PC["dc"]
        print(f"영상 맞붙이기 보정 적용 (기준 {PC['ref']}): 위치 이동 중앙값 {np.median(np.linalg.norm(PC['dc'], axis=1)):.2f} m, "
              f"최대 {np.linalg.norm(PC['dc'], axis=1).max():.2f} m")
    centers = c_enu
elif a.pair:
    raise SystemExit("!!! --pair는 --georef와 같이 써야 함")
# 이동 거리는 1초(10프레임) 간격으로 잼: 프레임마다 떨린 값이 거리에 더해지지 않게
length = float(np.linalg.norm(np.diff(centers[::(10 if len(centers) > 20 else 1)], axis=0), axis=1).sum())
k_idx = [int(os.path.splitext(os.path.basename(x))[0]) for x in paths]
dur = float(ct[k_idx[-1]] - ct[k_idx[0]])
speed = length / dur * 3.6 if dur > 0 else float("nan")
TRAJ_NAME = "trajectory_enu.csv" if a.georef else "trajectory.csv"
np.savetxt(os.path.join(RUN, "cloud", TRAJ_NAME),
           np.column_stack([k_idx, ct[k_idx], centers]),
           delimiter=",", header="color_idx,time_s,x_m,y_m,z_m" + (" (ENU: 동,북,위)" if a.georef else "")
           + (" +pair" if a.pair else ""), fmt="%.4f")

# ---------------- 3. 점구름 ----------------
uu, vv = np.meshgrid(np.arange(0, W, a.px_step), np.arange(0, H, a.px_step))


def dedup(P, Cc, Lb):
    key = np.floor(P / a.voxel).astype(np.int32)
    _, first = np.unique(np.ascontiguousarray(key).view([("", np.int32)] * 3).ravel(), return_index=True)
    return P[first], Cc[first], Lb[first]


def seg_of(path):
    sp = os.path.join(RUN, "seg", os.path.splitext(os.path.basename(path))[0] + ".png")
    s = cv2.imread(sp, cv2.IMREAD_UNCHANGED) if os.path.exists(sp) else None
    if s is None:
        return np.full((H, W), 255, np.uint8)               # 라벨 없음 = 255
    return s if s.shape == (H, W) else cv2.resize(s, (W, H), interpolation=cv2.INTER_NEAREST)


pts = np.zeros((0, 3), np.float32)
cols = np.zeros((0, 3), np.uint8)
labs = np.zeros(0, np.uint8)
buf_p, buf_c, buf_l = [], [], []
for i in range(0, S, a.frame_step):
    d = dl[i, vv, uu] * s_use[i]
    m = (cl[i, vv, uu] > a.conf) & (d > 0.3) & (d < a.max_depth)
    if m.any():
        rays = np.stack([uu[m], vv[m], np.ones(m.sum())], -1) @ np.linalg.inv(Kuse[i]).T
        Xc = rays * d[m][:, None]
        Xw = Xc @ R_enu[i].T + centers[i] if a.georef else Xc @ Rw[i] + centers[i]  # 카메라 → 지도
        img = cv2.resize(cv2.imread(paths[i]), (W, H), interpolation=cv2.INTER_AREA)
        buf_p.append(Xw.astype(np.float32))
        buf_c.append(img[vv[m], uu[m]][:, ::-1])
        buf_l.append(seg_of(paths[i])[vv[m], uu[m]] if a.seg else np.full(int(m.sum()), 255, np.uint8))
    if len(buf_p) >= 100 or (i + a.frame_step >= S and buf_p):  # 100프레임마다 복셀로 줄여 메모리 절약
        pts, cols, labs = dedup(np.concatenate([pts] + buf_p), np.concatenate([cols] + buf_c),
                                np.concatenate([labs] + buf_l))
        buf_p, buf_c, buf_l = [], [], []
        print(f"  점구름 {i+1}/{S}프레임: {len(pts):,}점", flush=True)


from ply_io import write_ply  # noqa: E402


if a.georef:  # 점과 경로는 이미 지도 좌표(ENU)
    AX, HSORT = [0, 1], pts[:, 2]          # 평면 = 동·북, 높은 점 = U 큼
else:
    AX, HSORT = [0, 2], -pts[:, 1]         # 평면 = x·z, 높은 점 = y 작음
SUF = "_enu" if a.georef else ""
write_ply(os.path.join(RUN, "cloud", "map_enu.ply" if a.georef else "map_scaled.ply"), pts, cols,
          labs if a.seg else None)
if a.seg:
    print(f"라벨: 점 {100 * (labs != 255).mean():.1f}%에 라벨 붙음")
write_ply(os.path.join(RUN, "cloud", f"trajectory{SUF}.ply"), centers.astype(np.float32),
          np.tile(np.array([[255, 0, 0]], np.uint8), (len(centers), 1)))

# ---------------- 4. 위에서 본 그림 (x-z 평면, y는 아래 방향) ----------------
lo = np.percentile(pts[:, AX], 0.5, axis=0)
hi = np.percentile(pts[:, AX], 99.5, axis=0)
span = float((hi - lo).max())
N = 1600
px = ((pts[:, AX] - lo) / span * (N - 1)).astype(int)
inb = (px >= 0).all(1) & (px < N).all(1)
order = np.argsort(HSORT[inb])  # 높은 점이 나중에 그려지게
canvas = np.full((N, N, 3), 255, np.uint8)
pp = px[inb][order]
canvas[N - 1 - pp[:, 1], pp[:, 0]] = cols[inb][order][:, ::-1]
tp = ((centers[:, AX] - lo) / span * (N - 1)).astype(int)
for x, z in tp:
    if 0 <= x < N and 0 <= z < N:
        cv2.circle(canvas, (int(x), int(N - 1 - z)), 2, (0, 0, 255), -1)
bar = int(10.0 / span * (N - 1))
cv2.line(canvas, (40, N - 40), (40 + bar, N - 40), (0, 0, 0), 4)
cv2.putText(canvas, "10 m", (40, N - 55), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
cv2.imwrite(os.path.join(RUN, "check", f"topview{SUF}.png"), canvas)

rep = [
    f"스케일 모드 {a.scale_mode}: 사용 스케일 중앙값 {s:.3f} (범위 {s_use.min():.2f}~{s_use.max():.2f}), 전체 한 값이면 {s_glob:.3f}",
    f"Femto: 유효 픽셀 {FSTAT[1]:,} ({FSTAT[1]/max(FSTAT[0],1):.1%}, 필터 {'켬' if a.femto_filter else '끔'}), 스케일에 쓴 프레임 {int(use.sum())}개",
    *lines,
    f"구간 길이 {dur:.1f}초, 카메라 이동 거리 {length:.1f} m, 평균 속도 {speed:.1f} km/h",
    f"점구름: {len(pts):,}개 (복셀 {a.voxel} m), 범위 x {np.ptp(pts[:,0]):.1f} m, y {np.ptp(pts[:,1]):.1f} m, z {np.ptp(pts[:,2]):.1f} m",
]
open(os.path.join(RUN, "check", "scale_report.txt"), "w").write("\n".join(rep) + "\n")
print("\n".join(rep))
