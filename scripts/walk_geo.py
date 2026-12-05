"""도보 촬영 경로를 GPS로 바로잡고 실제 지도(동-북-위, 미터) 위에 올리기

왜: Femto 경로(LingBot + Femto 깊이)는 1분 안쪽 모양은 정확하지만(GPS와 1~2 m),
    LingBot이 128장씩 끊어 처리해서 구간마다 크기가 0.8~1.3배로 달라짐 → 전체로는 10 m 넘게 어긋나고 벽이 겹쳐 보임
    GPS는 한 점 한 점은 3~5 m 오차가 있지만 오차가 쌓이지 않음
방법: 5초마다 앞뒤 30초 구간의 Femto 경로를 GPS에 맞춤(크기·회전·이동, Umeyama) → 값을 부드럽게 이어서 매 프레임에 적용
      = 모양은 Femto, 큰 위치·크기·방향은 GPS
확인: GPS와의 위치 차이, 보정 전/후 벽 높이 점구름 칸 수(줄면 겹친 벽이 모인 것), OSM 건물 윤곽과 겹쳐 보기

출력: OUT/path_geo.csv, OUT/poses_geo.npz, OUT/compare.png, OUT/geo_report.txt
"""
import argparse
import os
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

LAT0, LON0 = 36.1675, 128.4675          # CLP 공통 원점 (모든 촬영을 같은 좌표에 올리기 위함)
KST = timezone(timedelta(hours=9))


def to_en(lat, lon):
    return np.stack([(np.asarray(lon) - LON0) * 111320 * np.cos(np.radians(LAT0)),
                     (np.asarray(lat) - LAT0) * 110540], -1)


def sim2(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[1, 1] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / Xc.var(0).sum()
    return s, np.arctan2(R[1, 0], R[0, 0]), my - s * R @ mx


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def windowed(tg, G, tp, P2, half, step):
    grid = np.arange(max(tg.min(), tp.min()), min(tg.max(), tp.max()) + step, step)
    rows = []
    for g in grid:
        m = np.abs(tg - g) <= half
        if m.sum() < 12:
            continue
        X = np.stack([np.interp(tg[m], tp, P2[:, 0]), np.interp(tg[m], tp, P2[:, 1])], 1)
        if np.linalg.norm(X.std(0)) < 2.0:          # 거의 안 움직인 구간은 회전을 못 정함
            continue
        s, th, t = sim2(X, G[m])
        rows.append((g, s, th, t[0], t[1]))
    return np.array(rows)


def load_osm(path):
    """OSM 파일 읽기: XML(.osm)과 openstreetmap.org JSON 둘 다"""
    with open(path, "rb") as f:
        head = f.read(64).lstrip()
    if head.startswith(b"{"):
        import json
        el = json.load(open(path, encoding="utf-8"))["elements"]
        nodes = {e["id"]: (e["lat"], e["lon"]) for e in el if e["type"] == "node"}
        ways = []
        for e in el:
            if e["type"] != "way":
                continue
            tags = e.get("tags", {})
            kind = "b" if "building" in tags else ("r" if "highway" in tags else None)
            if kind and all(i in nodes for i in e["nodes"]):
                ll = np.array([nodes[i] for i in e["nodes"]])
                ways.append((kind, to_en(ll[:, 0], ll[:, 1]), tags.get("name", "")))
        return ways
    nodes, ways = {}, []
    for ev, el in ET.iterparse(path, events=("end",)):
        if el.tag == "node":
            nodes[el.get("id")] = (float(el.get("lat")), float(el.get("lon")))
        elif el.tag == "way":
            tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
            ids = [nd.get("ref") for nd in el.findall("nd")]
            kind = "b" if "building" in tags else ("r" if "highway" in tags else None)
            if kind and all(i in nodes for i in ids):
                ll = np.array([nodes[i] for i in ids])
                ways.append((kind, to_en(ll[:, 0], ll[:, 1]), tags.get("name", "")))
            el.clear()
    return ways


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--femto", required=True)
    p.add_argument("--path", default="", help="walk_path/path_femto.csv (없으면 Femto 경로에서 직접 만듦, 시각 = Femto 시각)")
    p.add_argument("--traj", default="cloud/trajectory.csv", help="Femto 실행 폴더 안의 미터 경로 파일")
    p.add_argument("--gps", required=True)
    p.add_argument("--x3_start", required=True, help="경로 시각 0초의 시각(한국) YYYYmmdd_HHMMSS (X3 insv 또는 Femto mkv 파일 이름)")
    p.add_argument("--dt_range", type=float, default=6.0, help="GPS와 시계 차이를 찾을 범위 (초)")
    p.add_argument("--osm", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--half", type=float, default=30.0)
    p.add_argument("--step", type=float, default=5.0)
    p.add_argument("--frame_step", type=int, default=4)
    p.add_argument("--pix_step", type=int, default=6)
    p.add_argument("--max_depth", type=float, default=15.0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = []

    def log(s):
        print(s, flush=True)
        rep.append(s)

    # ---- 입력
    ct = np.loadtxt(os.path.join(a.femto, "color_ts.csv"), delimiter=",", ndmin=1)
    T = np.loadtxt(os.path.join(a.femto, a.traj), delimiter=",", ndmin=2)
    z = np.load(os.path.join(a.femto, "lingbot", "pred.npz"), allow_pickle=True)
    ext = z["extrinsic"].astype(np.float64)
    n = min(len(T), len(ext))
    T, ext = T[:n], ext[:n]
    Pf = T[:, 2:5]
    down_cam = np.median(ext[:, 1, :3], axis=0)                  # walk_path.py와 같은 지도 축
    up = np.linalg.svd(Pf - Pf.mean(0), full_matrices=False)[2][-1]
    if up @ down_cam > 0:
        up = -up
    e1 = np.cross(up, [0, 0, 1.0]) if abs(up[2]) < 0.9 else np.cross(up, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    B = np.stack([e1, np.cross(up, e1), up])
    if a.path:
        P = np.loadtxt(a.path, delimiter=",", ndmin=2)[:n]   # x3_t, femto_t, x, y, z (임의 지도 좌표)
    else:
        ft = T[:, 1] - ct[0]
        P = np.column_stack([ft, ft, (Pf - Pf[0]) @ B.T])
    tp, P3 = P[:, 0], P[:, 2:5]
    g = np.genfromtxt(a.gps, delimiter=",", skip_header=1, usecols=(0, 2, 3, 7))
    g = g[g[:, 3] == 1]
    t0 = datetime.strptime(a.x3_start, "%Y%m%d_%H%M%S").replace(tzinfo=KST).timestamp()
    G = to_en(g[:, 1], g[:, 2])

    # ---- 시간 차이 (X3 시계 vs GPS 시계): 구간별로 맞췄을 때 차이가 가장 작은 값
    best = None
    for d in np.arange(-a.dt_range, a.dt_range + 0.01, 0.5):
        W = windowed(g[:, 0] - t0 + d, G, tp, P3[:, :2], a.half, 15.0)
        if len(W) < 5:
            continue
        res = []
        for (c, s, th, tx, ty) in W:
            m = np.abs(g[:, 0] - t0 + d - c) <= a.half
            X = np.stack([np.interp(g[m, 0] - t0 + d, tp, P3[:, 0]), np.interp(g[m, 0] - t0 + d, tp, P3[:, 1])], 1)
            res.append(np.median(np.linalg.norm((s * (rot(th) @ X.T)).T + [tx, ty] - G[m], axis=1)))
        if best is None or np.median(res) < best[0]:
            best = (np.median(res), d)
    dt_ = best[1]
    tg = g[:, 0] - t0 + dt_
    log(f"GPS {len(g)}개, X3 시각 = GPS 시각 - 시작({a.x3_start}) {dt_:+.1f}초 (구간 맞춤 차이가 가장 작은 값)")

    # ---- 구간별 맞춤 → 부드럽게 → 매 프레임
    W = windowed(tg, G, tp, P3[:, :2], a.half, a.step)
    th = np.unwrap(W[:, 2])
    ker = np.ones(5) / 5
    sm = lambda v: np.convolve(np.pad(v, 2, mode="edge"), ker, mode="valid")
    Ws, Wth, Wtx, Wty = sm(np.log(W[:, 1])), sm(th), sm(W[:, 3]), sm(W[:, 4])
    s_f = np.exp(np.interp(tp, W[:, 0], Ws))
    th_f = np.interp(tp, W[:, 0], Wth)
    tr_f = np.stack([np.interp(tp, W[:, 0], Wtx), np.interp(tp, W[:, 0], Wty)], 1)
    E2 = np.einsum("sij,sj->si", np.stack([rot(v) for v in th_f]), P3[:, :2]) * s_f[:, None] + tr_f
    U = (P3[:, 2] - P3[0, 2]) * s_f
    geo = np.column_stack([E2, U])
    log(f"구간 맞춤 {len(W)}개: 크기 {W[:, 1].min():.2f}~{W[:, 1].max():.2f}배, "
        f"방향 {np.degrees(th.min()):.0f}~{np.degrees(th.max()):.0f}° (변화 폭 {np.degrees(np.ptp(th)):.0f}°)")

    # ---- 결과 확인: GPS와의 차이
    m = (tg >= tp.min()) & (tg <= tp.max())
    X = np.stack([np.interp(tg[m], tp, geo[:, 0]), np.interp(tg[m], tp, geo[:, 1])], 1)
    r = np.linalg.norm(X - G[m], axis=1)
    s1, th1, t1 = sim2(np.stack([np.interp(tg[m], tp, P3[:, 0]), np.interp(tg[m], tp, P3[:, 1])], 1), G[m])
    X0 = np.stack([np.interp(tg[m], tp, P3[:, 0]), np.interp(tg[m], tp, P3[:, 1])], 1)
    r0 = np.linalg.norm((s1 * (rot(th1) @ X0.T)).T + t1 - G[m], axis=1)
    Lg = np.linalg.norm(np.diff(G[m], axis=0), axis=1).sum()
    Lp = np.linalg.norm(np.diff(geo[:, :2], axis=0), axis=1).sum()
    log(f"GPS와 위치 차이: 보정 전(전체 한 번에 맞춤) 중앙값 {np.median(r0):.1f} m / 90% {np.percentile(r0, 90):.1f} m "
        f"→ 보정 후 {np.median(r):.1f} m / {np.percentile(r, 90):.1f} m")
    log(f"이동 거리: GPS {Lg:.0f} m, 보정 후 경로 {Lp:.0f} m (보정 전 Femto {np.linalg.norm(np.diff(P3[:, :2], axis=0), axis=1).sum():.0f} m)")
    c0 = geo[0, :2] / [111320 * np.cos(np.radians(LAT0)), 110540] + [LON0, LAT0]
    log(f"출발점 위도·경도 {c0[1]:.6f}, {c0[0]:.6f}")

    # ---- 카메라 자세: 지도 축 → 동북위 (z축 회전 + 크기)
    Rmap = np.einsum("ij,sjk->sik", B, np.transpose(ext[:, :, :3], (0, 2, 1)))     # 카메라 → 임의 지도
    Rz = np.zeros((n, 3, 3))
    Rz[:, :2, :2] = np.stack([rot(v) for v in th_f[:n]])
    Rz[:, 2, 2] = 1
    Rgeo = np.einsum("sij,sjk->sik", Rz, Rmap)                                         # 카메라 → 동북위
    sc = np.loadtxt(os.path.join(a.femto, "check", "scale_per_frame.csv"), delimiter=",", ndmin=2)[:, -1]

    # ---- 점구름 비교 (같은 깊이를 보정 전/후 자세로)
    K = z["intrinsic"].astype(np.float64)
    dep = z["depth"]
    if dep.ndim == 4:
        dep = dep[..., 0]
    conf = z["depth_conf"] if "depth_conf" in z.files else None
    ps = a.pix_step
    vv, uu = np.mgrid[0:dep.shape[1]:ps, 0:dep.shape[2]:ps]
    before, after, colz = [], [], []
    for i in range(0, n, a.frame_step):
        d = dep[i, ::ps, ::ps].astype(np.float64) * sc[i]
        ok = (d > 0.3) & (d < a.max_depth)
        if conf is not None:
            c = conf[i, ::ps, ::ps]
            ok &= c > np.percentile(c, 30)
        if not ok.any():
            continue
        u, v, dd = uu[ok], vv[ok], d[ok]
        Xc = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0] * dd, (v - K[i, 1, 2]) / K[i, 1, 1] * dd, dd], 1)
        Pb = (Rmap[i] @ Xc.T).T + P3[i]
        Pa = (Rgeo[i] @ (Xc * s_f[i]).T).T + geo[i]
        band = (Pb[:, 2] - P3[i, 2] > -1.0) & (Pb[:, 2] - P3[i, 2] < 1.5)          # 벽·기둥·줄기 높이
        before.append(Pb[band])
        after.append(Pa[band])
    before, after = np.vstack(before), np.vstack(after)

    def cells(Q, cell=0.1):
        return len(np.unique(np.floor(Q[:, :2] / cell).astype(np.int64), axis=0))

    # 보정 전은 크기가 다르므로 GPS에 한 번에 맞춘 크기로 바꿔 같은 단위로 셈
    cb, ca = cells(before * s1), cells(after)
    log(f"벽 높이 점이 차지한 10 cm 칸 수: 보정 전 {cb:,} → 후 {ca:,} ({(ca - cb) / cb * 100:+.1f}%, 줄면 겹친 벽이 모인 것)")

    # ---- 그림: 왼쪽 보정 전(전체 한 번에 GPS에 맞춤), 오른쪽 보정 후 + GPS + OSM
    B0 = (s1 * (rot(th1) @ before[:, :2].T)).T + t1
    path0 = (s1 * (rot(th1) @ P3[:, :2].T)).T + t1
    ways = load_osm(a.osm) if a.osm and os.path.exists(a.osm) else []
    allxy = np.vstack([after[:, :2], G])
    lo, hi = np.percentile(allxy, 1, axis=0) - 15, np.percentile(allxy, 99, axis=0) + 15
    S = 900 / max(hi - lo)
    Wd, Hd = int((hi[0] - lo[0]) * S), int((hi[1] - lo[1]) * S)
    px = lambda Q: np.stack([(Q[:, 0] - lo[0]) * S, (hi[1] - Q[:, 1]) * S], 1).astype(np.int32)

    def panel(Q, path, title):
        img = np.zeros((Hd, Wd), np.float32)
        q = px(Q)
        ok = (q[:, 0] >= 0) & (q[:, 0] < Wd) & (q[:, 1] >= 0) & (q[:, 1] < Hd)
        np.add.at(img, (q[ok, 1], q[ok, 0]), 1)
        img = np.log1p(img)
        img = (255 - np.clip(img / (np.percentile(img[img > 0], 99) + 1e-9), 0, 1) * 200).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for kind, poly, name in ways:
            col = (0, 140, 255) if kind == "b" else (200, 200, 200)
            cv2.polylines(img, [px(poly)], kind == "b", col, 2 if kind == "b" else 1, cv2.LINE_AA)
        cv2.polylines(img, [px(G)], False, (255, 120, 0), 1, cv2.LINE_AA)
        cv2.polylines(img, [px(path[::3])], False, (40, 40, 230), 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (Wd, 30), (255, 255, 255), -1)
        cv2.putText(img, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.line(img, (10, Hd - 15), (10 + int(10 * S), Hd - 15), (0, 0, 0), 3)
        cv2.putText(img, "10 m  N up", (14 + int(10 * S), Hd - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return img

    img = np.hstack([panel(B0, path0, f"BEFORE (one fit)  {np.median(r0):.1f} m"),
                     np.full((Hd, 6, 3), 255, np.uint8),
                     panel(after, geo, f"AFTER (GPS windows)  {np.median(r):.1f} m")])
    leg = np.full((26, img.shape[1], 3), 255, np.uint8)
    cv2.putText(leg, "gray = wall-height points   red = camera path   blue = GPS   orange = OSM buildings",
                (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(a.out, "compare.png"), np.vstack([img, leg]))

    np.savetxt(os.path.join(a.out, "path_geo.csv"), np.column_stack([tp, P[:, 1], geo]), delimiter=",", fmt="%.4f",
               header=f"x3_t,femto_t,east_m,north_m,up_m (원점 {LAT0},{LON0})")
    np.savez(os.path.join(a.out, "poses_geo.npz"), R_c2w=Rgeo.astype(np.float32), C=geo[:n].astype(np.float32),
             scale=(sc[:n] * s_f[:n]).astype(np.float32), x3_t=tp[:n], femto_t=P[:n, 1], origin=[LAT0, LON0],
             gps_dt=dt_)
    open(os.path.join(a.out, "geo_report.txt"), "w").write("\n".join(rep) + "\n")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
