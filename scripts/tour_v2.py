"""360 가상 투어 v2: 여러 촬영(11/18 차 2주행 + 11/25 도보)을 GPS 좌표 하나로 합친 투어 + 3D 모드

화면에 보이는 것은 360 사진, 뒤에서 쓰는 것은 3D·GPS
  위치   : GPS로 보정한 Femto 경로에서 같은 시각 위치 (1~2 m)
  방위   : X3 채우기에서 LingBot 구간마다 GPS 경로에 맞춘 회전 → 360 사진 가운데가 동서남북 어디를 보는지
           (X3 '방향 고정'은 8분 동안 100° 넘게 돌아서 그대로는 못 씀). 두 방향 사진이 있으면 둘의 차이로 정확도 확인
  시점 간격: 합친 점구름으로 '가장 가까운 벽·나무·기둥까지 거리'를 구해서 간격 = 그 거리 (2~8 m)
           = 가려지는 곳은 촘촘히, 트인 곳은 띄엄띄엄. 다른 촬영이 이미 시점을 둔 곳 근처는 건너뜀
  지도   : 합친 점구름을 위에서 본 컬러 그림 + OSM 건물 윤곽
  3D 모드: 점구름을 줄여서(기본 300만 점) 브라우저에서 돌려 보고, 시점을 누르면 360으로 들어감

사용: python tour_v2.py --shoot "이름|360영상|Femto-X3초|path_geo.csv|fill폴더1,fill폴더2" ... --cloud merged_geo.ply --out DIR
"""
import argparse
import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_io import read_ply  # noqa: E402

LAT0, LON0 = 36.1675, 128.4675


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def circ_mean(deg, w=None):
    r = np.radians(deg)
    w = np.ones_like(r) if w is None else w
    return float(np.degrees(np.arctan2((np.sin(r) * w).sum(), (np.cos(r) * w).sum())))


def load_osm_en(path):
    if not path or not os.path.exists(path):
        return []
    from walk_geo import load_osm
    return [(k, p.tolist(), n) for k, p, n in load_osm(path) if k == "b"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shoot", action="append", required=True)
    p.add_argument("--cloud", required=True)
    p.add_argument("--osm", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--gap_min", type=float, default=2.0)
    p.add_argument("--gap_max", type=float, default=8.0)
    p.add_argument("--pano_w", type=int, default=4096)
    p.add_argument("--points_3d", type=int, default=3_000_000)
    p.add_argument("--obst_pts", type=int, default=60, help="0.25 m 칸에 이만큼 점이 있으면 장애물")
    p.add_argument("--gap_k", type=float, default=1.0, help="시점 간격 = 주변 물체까지 거리 × 이 값")
    p.add_argument("--self_r", type=float, default=1.5, help="경로에서 이 거리(m) 안의 점은 우리 차·장비·팀원으로 보고 뺌")
    a = p.parse_args()
    out = a.out
    os.makedirs(os.path.join(out, "pano"), exist_ok=True)
    rep = []

    def log(s):
        print(s, flush=True)
        rep.append(s)

    # ---------- 점구름: 장애물 거리, 지도 그림, 3D용 줄인 점
    v = read_ply(a.cloud)
    xyz = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float32)
    rgb = np.stack([v["r"], v["g"], v["b"]], -1).astype(np.uint8)
    del v
    lo = np.percentile(xyz[:, :2], 0.2, axis=0) - 10
    hi = np.percentile(xyz[:, :2], 99.8, axis=0) + 10
    log(f"점구름 {len(xyz):,}점, 범위 동 {lo[0]:.0f}~{hi[0]:.0f} m, 북 {lo[1]:.0f}~{hi[1]:.0f} m")

    cell = 0.25
    gw, gh = int((hi[0] - lo[0]) / cell) + 1, int((hi[1] - lo[1]) / cell) + 1
    ij = np.floor((xyz[:, :2] - lo) / cell).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < gw) & (ij[:, 1] >= 0) & (ij[:, 1] < gh)
    flat = ij[ok, 1] * gw + ij[ok, 0]
    zmin = np.full(gw * gh, np.inf, np.float32)
    np.minimum.at(zmin, flat, xyz[ok, 2])
    # 지도 그림 (위에서 본 컬러, 0.1 m)
    mc = 0.1
    mw, mh = int((hi[0] - lo[0]) / mc) + 1, int((hi[1] - lo[1]) / mc) + 1
    if max(mw, mh) > 4000:
        mc = max(hi - lo) / 4000
        mw, mh = int((hi[0] - lo[0]) / mc) + 1, int((hi[1] - lo[1]) / mc) + 1
    q = np.floor((xyz[:, :2] - lo) / mc).astype(np.int64)
    ok = (q[:, 0] >= 0) & (q[:, 0] < mw) & (q[:, 1] >= 0) & (q[:, 1] < mh)
    zg = zmin.reshape(gh, gw)[np.clip(((xyz[:, 1] - lo[1]) / cell).astype(int), 0, gh - 1),
                              np.clip(((xyz[:, 0] - lo[0]) / cell).astype(int), 0, gw - 1)]
    ok &= xyz[:, 2] < zg + 2.5                                       # 나무 꼭대기가 길을 덮지 않게
    o = np.argsort(xyz[ok, 2])
    img = np.full((mh, mw, 3), 245, np.uint8)
    qq, cc = q[ok][o], rgb[ok][o]
    img[mh - 1 - qq[:, 1], qq[:, 0]] = cc[:, ::-1]
    cv2.imwrite(os.path.join(out, "map.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # 3D용 줄인 점 (가운데 기준 좌표, float32 xyz + uint8 rgb)
    rng = np.random.default_rng(0)
    k = min(a.points_3d, len(xyz))
    sel = rng.choice(len(xyz), k, replace=False)
    ctr = np.r_[(lo + hi) / 2, np.median(xyz[:, 2])].astype(np.float32)
    with open(os.path.join(out, "points.bin"), "wb") as f:
        f.write((xyz[sel] - ctr).astype(np.float32).tobytes())
        f.write(rgb[sel].tobytes())
    log(f"3D 모드용 점 {k:,}개 (points.bin {k * 15 / 2**20:.0f} MB)")
    del xyz, rgb

    # ---------- 촬영마다: 위치·방위 → 후보
    shoots, cand = [], []
    for si, spec in enumerate(a.shoot):
        name, video, off, geo, fills = spec.split("|")
        off = float(off)
        G = np.loadtxt(geo, delimiter=",", ndmin=2)
        gt, GP = G[:, 1], G[:, 2:5]
        # 방위: fill 폴더마다 사진 가운데 방위 = 잘라낸 사진 앞 방향 방위 - 잘라낸 yaw
        per = []
        for fd in [f for f in fills.split(",") if f]:
            pf = os.path.join(fd, "poses_x3.npz")
            if not os.path.exists(pf):
                log(f"[{name}] {pf} 없음 → 건너뜀")
                continue
            P = np.load(pf)
            okp = P["ok"]
            fwd = P["R_c2w"][:, :, 2]
            b = np.degrees(np.arctan2(fwd[:, 0], fwd[:, 1]))
            nq = wrap(float(P["yaw"]) - b)                         # 360 사진 yaw = 방위 + nq
            nr = P["near"][okp] if "near" in P.files else np.full(okp.sum(), np.nan)
            per.append((P["x3_t"][okp], nq[okp], os.path.basename(fd.rstrip("/")), nr))
        if not per:
            log(f"[{name}] 방위 정보 없음 → 이 촬영은 뺌")
            continue
        T = np.concatenate([x[0] for x in per])
        Q = np.concatenate([x[1] for x in per])
        grid = np.arange(T.min(), T.max() + 0.25, 0.5)
        gq, gv = [], []
        for g in grid:
            m = np.abs(T - g) <= 3.0
            if m.sum() >= 5:
                gq.append(circ_mean(Q[m]))
                gv.append(g)
        gv, gq = np.array(gv), np.degrees(np.unwrap(np.radians(gq)))
        if len(per) >= 2:                                           # 두 방향 사진의 방위 차이 = 정확도
            t0, q0 = per[0][0], per[0][1]
            t1, q1 = per[1][0], per[1][1]
            com = np.intersect1d(np.round(t0, 2), np.round(t1, 2))
            if len(com):
                d0 = dict(zip(np.round(t0, 2), q0))
                d1 = dict(zip(np.round(t1, 2), q1))
                dd = np.abs(wrap(np.array([d0[t] - d1[t] for t in com])))
                log(f"[{name}] 방위 정확도: {per[0][2]}와 {per[1][2]}가 따로 구한 방위 차이 중앙값 {np.median(dd):.1f}° "
                    f"(90% {np.percentile(dd, 90):.1f}°)")
        drift = gq.max() - gq.min()
        log(f"[{name}] 360 영상 방위 변화 폭 {drift:.0f}° (방향 고정이어도 이만큼 돌아감 → 시각마다 보정)")
        ts = np.arange(max(gv.min(), gt.min() - off), min(gv.max(), gt.max() - off), 0.5)
        E = np.interp(ts + off, gt, GP[:, 0])
        N = np.interp(ts + off, gt, GP[:, 1])
        U = np.interp(ts + off, gt, GP[:, 2])
        nq = wrap(np.interp(ts, gv, gq))
        # 주변 거리: 방향별 사진 중 가장 가까운 값(min), 앞뒤 2초 중앙값으로 잡음 줄임
        nears = []
        for x in per:
            ok_ = np.isfinite(x[3])
            if ok_.sum() > 10:
                nears.append(np.interp(ts, x[0][ok_], x[3][ok_]))
        if nears:
            nr = np.min(np.stack(nears), axis=0)
            nr = np.array([np.median(nr[max(0, k - 4):k + 5]) for k in range(len(nr))])
        else:
            nr = np.full(len(ts), np.nan)
        shoots.append(dict(name=name, video=video))
        for t, e, n_, u, q_, r_ in zip(ts, E, N, U, nq, nr):
            cand.append((si, t, e, n_, u, q_, r_))
        log(f"[{name}] 후보 {len(ts)}개 (0.5초 간격, {ts[0]:.0f}~{ts[-1]:.0f}초)")
    cand = np.array(cand)

    # ---------- 장애물 거리: 카메라 높이 기준 -1.0~+1.0 m(땅에서 약 0.5~3 m)에 점이 빽빽한 0.25 m 칸 = 벽·나무·기둥
    # 칸마다 '가장 가까운 촬영 위치의 카메라 높이'를 기준으로 씀 (캠퍼스는 경사가 있어서 한 높이로 자르면 안 됨)
    cs = 1.0
    cw, ch = int((hi[0] - lo[0]) / cs) + 1, int((hi[1] - lo[1]) / cs) + 1
    PE = cand[::4, 2:5]
    cx = lo[0] + (np.arange(cw) + 0.5) * cs
    cy = lo[1] + (np.arange(ch) + 0.5) * cs
    ucell = np.zeros((ch, cw), np.float32)
    for r in range(ch):
        d = (cx[:, None] - PE[None, :, 0]) ** 2 + (cy[r] - PE[None, :, 1]) ** 2
        ucell[r] = PE[np.argmin(d, axis=1), 2]
    v2 = read_ply(a.cloud)
    zz = v2["z"].astype(np.float32)
    ex, ny = v2["x"], v2["y"]
    del v2
    ucam = ucell[np.clip(((ny - lo[1]) / cs).astype(int), 0, ch - 1), np.clip(((ex - lo[0]) / cs).astype(int), 0, cw - 1)]
    band = (zz - ucam > -1.0) & (zz - ucam < 1.0)
    jj = np.floor((np.stack([ex, ny], -1)[band] - lo) / cell).astype(np.int64)
    okb = (jj[:, 0] >= 0) & (jj[:, 0] < gw) & (jj[:, 1] >= 0) & (jj[:, 1] < gh)
    cnt = np.bincount(jj[okb, 1] * gw + jj[okb, 0], minlength=gw * gh).reshape(gh, gw)
    del zz, ex, ny, ucam, band, jj
    obst = cnt >= a.obst_pts
    # 경로 바로 옆(1.5 m 안)의 점은 우리 차 몸체·들고 다닌 장비·옆에서 같이 걸은 팀원 → 장애물에서 뺌
    pm = np.zeros((gh, gw), np.uint8)
    pc = np.clip(((cand[:, 2] - lo[0]) / cell).astype(int), 0, gw - 1)
    pr = np.clip(((cand[:, 3] - lo[1]) / cell).astype(int), 0, gh - 1)
    pm[pr, pc] = 1
    pm = cv2.dilate(pm, np.ones((3, 3), np.uint8))
    dpath = cv2.distanceTransform(1 - pm, cv2.DIST_L2, 5) * cell
    self_cells = obst & (dpath < a.self_r)
    obst &= ~self_cells
    log(f"경로 {a.self_r} m 안의 장애물 칸 {self_cells.sum():,}개는 우리 차·장비·팀원으로 보고 뺌")
    dist = cv2.distanceTransform((~obst).astype(np.uint8), cv2.DIST_L2, 5) * cell
    log(f"장애물 칸 {obst.mean() * 100:.1f}% (0.25 m 칸에 높이 띠 점 {a.obst_pts}개 이상)")

    def obst_dist(E, N):
        c = np.clip(((E - lo[0]) / cell).astype(int), 0, gw - 1)
        r = np.clip(((N - lo[1]) / cell).astype(int), 0, gh - 1)
        return dist[r, c]

    od = obst_dist(cand[:, 2], cand[:, 3])
    log(f"후보 위치에서 가장 가까운 장애물까지: 10% {np.percentile(od, 10):.1f} m, 중앙값 {np.median(od):.1f} m, "
        f"90% {np.percentile(od, 90):.1f} m")
    nr = cand[:, 6]
    if np.isfinite(nr).mean() > 0.5:
        nr = np.where(np.isfinite(nr), nr, od)
        log(f"후보 위치에서 둘러본 주변 물체까지 거리(360 깊이): 10% {np.percentile(nr, 10):.1f} m, "
            f"중앙값 {np.median(nr):.1f} m, 90% {np.percentile(nr, 90):.1f} m → 이 값으로 시점 간격을 정함")
        gap = np.clip(nr * a.gap_k, a.gap_min, a.gap_max)
    else:
        log("360 깊이 정보 없음 → 점구름 장애물 거리로 간격을 정함")
        gap = np.clip(od, a.gap_min, a.gap_max)

    # ---------- 시점 고르기 (촬영 순서대로, 다른 촬영이 이미 둔 곳 근처는 건너뜀)
    picked = []
    for si in range(len(shoots)):
        last = None
        for i in np.where(cand[:, 0] == si)[0]:
            xy = cand[i, 2:4]
            if last is not None and np.linalg.norm(xy - cand[last, 2:4]) < gap[i]:
                continue
            last = i
            if picked and np.min(np.linalg.norm(cand[picked, 2:4] - xy, axis=1)) < 0.7 * gap[i]:
                continue
            picked.append(i)
    picked = np.array(picked)
    for si, s in enumerate(shoots):
        log(f"[{s['name']}] 시점 {int((cand[picked, 0] == si).sum())}개")
    g = gap[picked]
    log(f"전체 시점 {len(picked)}개, 간격 2~3 m {np.mean(g < 3) * 100:.0f}% / 3~6 m {np.mean((g >= 3) & (g < 6)) * 100:.0f}% "
        f"/ 6~8 m {np.mean(g >= 6) * 100:.0f}%")

    # ---------- 360 사진 꺼내기
    H = a.pano_w // 2
    fname = lambda i: f"{shoots[int(cand[i, 0])]['name']}_{cand[i, 1]:06.1f}.jpg"
    for q_, i in enumerate(picked):
        f = os.path.join(out, "pano", fname(i))
        if os.path.exists(f):
            continue
        si, t = int(cand[i, 0]), cand[i, 1]
        subprocess.run([a.ffmpeg, "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", shoots[si]["video"], "-frames:v", "1",
                        "-vf", f"scale={a.pano_w}:{H}", "-q:v", "3", f], check=True)
        if q_ % 25 == 0:
            print(f"  360 사진 {q_}/{len(picked)}", flush=True)

    # ---------- 이웃 화살표
    XY = cand[picked, 2:4]
    scenes = []
    for q_, i in enumerate(picked):
        d = np.linalg.norm(XY - XY[q_], axis=1)
        d[q_] = np.inf
        lim = max(12.0, 1.8 * gap[i])
        order = [int(j) for j in np.argsort(d) if d[j] <= lim][:8]
        hs, used_dir = [], []
        for j in order:
            dx, dy = XY[j] - XY[q_]
            b = float(np.degrees(np.arctan2(dx, dy)))
            if any(abs(wrap(b - u)) < 20 for u in used_dir):     # 같은 방향 화살표는 가까운 것 하나만
                continue
            used_dir.append(b)
            hs.append(dict(to=j, yaw=round(float(wrap(b + cand[i, 5])), 1), dist=round(float(d[j]), 1)))
            if len(hs) >= 5:
                break
        scenes.append(dict(id=q_, file=fname(i), shoot=shoots[int(cand[i, 0])]["name"], t=round(float(cand[i, 1]), 1),
                           x=round(float(cand[i, 2]), 2), y=round(float(cand[i, 3]), 2), z=round(float(cand[i, 4]), 2),
                           nq=round(float(cand[i, 5]), 1), gap=round(float(gap[i]), 1), hot=hs))
    data = dict(origin=[LAT0, LON0], map=dict(lo=lo.round(2).tolist(), hi=hi.round(2).tolist(), w=mw, h=mh),
                center=ctr.round(3).tolist(), npts=int(k), scenes=scenes,
                osm=[[round(c, 1) for xy in poly for c in xy] for _, poly, _ in load_osm_en(a.osm)])
    json.dump(data, open(os.path.join(out, "tour.json"), "w"))
    html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tour_v2_viewer.html"), encoding="utf-8").read()
    open(os.path.join(out, "index.html"), "w", encoding="utf-8").write(html)
    open(os.path.join(out, "report.txt"), "w").write("\n".join(rep) + "\n")
    print("저장:", out)


if __name__ == "__main__":
    main()
