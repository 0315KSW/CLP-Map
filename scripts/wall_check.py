"""점구름에 OSM 건물 윤곽을 겹쳐서 벽이 어디까지 찍혔는지 확인

- 땅 높이: 2 m 칸마다 낮은 쪽 10% 높이
- 벽 점: 땅보다 0.5~8 m 높은 점
- 건물 윤곽의 각 변을 1 m 간격으로 나눠, 변에서 1 m 안에 벽 점이 충분하면 "찍힘"
결과: OUT/wall_topview.png (색 점구름 + 윤곽), OUT/wall_height.png (벽 점만, 변마다 초록=찍힘/빨강=빔),
      OUT/wall_report.txt (건물·변마다 찍힌 비율)

사용: python wall_check.py --ply 03_merged_x3/merged_enu.ply --buildings 00_docs/osm_buildings_enu.json --out 03_merged_x3/wall_check
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

from ply_io import read_ply as _read

LABEL = {"2호관": "No.2", "벽강중앙도서관": "Library", "본관": "Main", "벽강아트센터": "Art", "7호관": "No.7",
         "3호관": "No.3", "11호": "No.11", "6호관": "No.6", "8호관": "No.8", "산동글로벌센터": "Global"}


def read_ply(path):
    return _read(path, mmap=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ply", required=True)
    p.add_argument("--buildings", required=True)
    p.add_argument("--roads", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--range", default="-40,-260,220,120", help="그릴 범위 xmin,ymin,xmax,ymax (m)")
    p.add_argument("--ppm", type=float, default=4.0, help="1 m당 픽셀")
    p.add_argument("--near", type=float, default=1.0, help="벽에서 이 거리 안의 점을 셈 (m)")
    p.add_argument("--min_pts", type=int, default=30, help="1 m 구간마다 이만큼 있으면 찍힘")
    a = p.parse_args()
    OUT = os.path.expanduser(a.out)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    V = read_ply(os.path.expanduser(a.ply))
    x0, y0, x1, y1 = [float(v) for v in a.range.split(",")]
    sel = np.flatnonzero((V["x"] >= x0) & (V["x"] < x1) & (V["y"] >= y0) & (V["y"] < y1))
    P = np.stack([V["x"][sel], V["y"][sel], V["z"][sel]], 1).astype(np.float32)
    C = np.stack([V["b"][sel], V["g"][sel], V["r"][sel]], 1)
    print(f"점 {len(V):,}개 중 범위 안 {len(P):,}개 ({time.time() - t0:.0f}초)")

    # 땅 높이: 2 m 칸마다 낮은 쪽 10%
    G = 2.0
    gx, gy = int(np.ceil((x1 - x0) / G)), int(np.ceil((y1 - y0) / G))
    ci = np.clip(((P[:, 0] - x0) / G).astype(int), 0, gx - 1) * gy + np.clip(((P[:, 1] - y0) / G).astype(int), 0, gy - 1)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(P), min(len(P), 8_000_000), replace=False)
    o = np.lexsort((P[sub, 2], ci[sub]))
    cs, zs = ci[sub][o], P[sub, 2][o]
    starts = np.r_[0, np.flatnonzero(np.diff(cs)) + 1]
    ends = np.r_[starts[1:], len(cs)]
    ground = np.full(gx * gy, np.nan, np.float32)
    ok = (ends - starts) >= 20
    ground[cs[starts[ok]]] = zs[(starts + (ends - starts) // 10)[ok]]
    gimg = ground.reshape(gx, gy)
    fill = np.isnan(gimg)
    if fill.any():                                          # 빈 칸은 주변 값으로
        med = float(np.nanmedian(gimg))
        g8 = np.where(fill, med, gimg).astype(np.float32)
        for _ in range(20):
            bl = cv2.blur(g8, (5, 5))
            g8 = np.where(fill, bl, gimg)
        gimg = g8
    hz = P[:, 2] - gimg.ravel()[ci]
    wall = (hz > 0.5) & (hz < 8.0)
    print(f"벽 점(땅보다 0.5~8 m 위): {int(wall.sum()):,}개 ({time.time() - t0:.0f}초)")

    # 벽 점 밀도 격자 (0.25 m)
    R = 0.25
    wx, wy = int(np.ceil((x1 - x0) / R)), int(np.ceil((y1 - y0) / R))
    di = np.clip(((P[wall, 0] - x0) / R).astype(np.int64), 0, wx - 1) * wy \
        + np.clip(((P[wall, 1] - y0) / R).astype(np.int64), 0, wy - 1)
    dens = np.bincount(di, minlength=wx * wy).astype(np.float32).reshape(wx, wy)
    rr = int(np.ceil(a.near / R))
    near = cv2.boxFilter(dens, -1, (2 * rr + 1, 2 * rr + 1), normalize=False)   # 각 칸 주변 ±near m 안의 벽 점 수

    B = json.load(open(os.path.expanduser(a.buildings)))
    W, H = int((x1 - x0) * a.ppm), int((y1 - y0) * a.ppm)

    def px(Q):
        Q = np.asarray(Q, float)
        return np.stack([(Q[:, 0] - x0) * a.ppm, H - 1 - (Q[:, 1] - y0) * a.ppm], 1).astype(np.int32)

    # 그림 1: 색 점구름
    img = np.full((H, W, 3), 255, np.uint8)
    q = px(P[:, :2])
    okq = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
    order = np.argsort(P[okq, 2])
    img[q[okq][order, 1], q[okq][order, 0]] = C[okq][order]
    # 그림 2: 벽 점 밀도 (진할수록 많음)
    qw = q[okq & wall]
    hm = np.bincount(qw[:, 1].astype(np.int64) * W + qw[:, 0], minlength=H * W).astype(np.float32).reshape(H, W)
    hm = 255 - np.clip(np.log1p(hm) * 60, 0, 230).astype(np.uint8)
    img2 = cv2.cvtColor(hm, cv2.COLOR_GRAY2BGR)
    if a.roads and os.path.exists(os.path.expanduser(a.roads)):
        for g in json.load(open(os.path.expanduser(a.roads))):
            cv2.polylines(img2, [px(g)], False, (225, 225, 225), max(2, int(6 * a.ppm)), cv2.LINE_AA)
        img2 = np.where(hm[..., None] < 250, cv2.cvtColor(hm, cv2.COLOR_GRAY2BGR), img2)

    rep = [f"벽 확인: 변에서 {a.near} m 안, 땅보다 0.5~8 m 위 점이 1 m 구간마다 {a.min_pts}개 이상이면 찍힘", ""]
    for b in B:
        if b.get("t") in ("pitch", "park"):
            for im in (img, img2):
                cv2.polylines(im, [px(b["p"])], True, (60, 160, 60), 2)
            continue
        pts = np.array(b["p"], float)
        if (pts[:, 0].max() < x0) or (pts[:, 0].min() > x1) or (pts[:, 1].max() < y0) or (pts[:, 1].min() > y1):
            continue
        name = b.get("n") or "?"
        lab = LABEL.get(name, name if name.isascii() else "?")
        tot_len, tot_cov, sides = 0.0, 0.0, []
        for i in range(len(pts) - 1):
            A_, B_ = pts[i], pts[i + 1]
            L = float(np.linalg.norm(B_ - A_))
            if L < 0.5:
                continue
            ns = max(1, int(round(L)))
            ss = A_ + (B_ - A_) * ((np.arange(ns) + 0.5) / ns)[:, None]
            gi = np.clip(((ss[:, 0] - x0) / R).astype(int), 0, wx - 1)
            gj = np.clip(((ss[:, 1] - y0) / R).astype(int), 0, wy - 1)
            cnt = near[gi, gj]
            cov = cnt >= a.min_pts
            tot_len += L
            tot_cov += L * cov.mean()
            d = B_ - A_
            nrm = np.array([d[1], -d[0]]) / L                       # 윤곽이 반시계면 바깥쪽
            sides.append((L, cov.mean(), nrm))
            for k in range(ns):                                       # 1 m 조각마다 색
                s0 = A_ + (B_ - A_) * (k / ns)
                s1 = A_ + (B_ - A_) * ((k + 1) / ns)
                col = (0, 170, 0) if cov[k] else (0, 0, 230)
                for im in (img, img2):
                    cv2.line(im, tuple(int(v) for v in px(s0[None])[0]), tuple(int(v) for v in px(s1[None])[0]), col, 3)
        c = pts[:-1].mean(0)
        qc = px(c[None])[0]
        for im in (img, img2):
            cv2.putText(im, lab, (int(qc[0]) - 20, int(qc[1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        if tot_len > 0:
            rep.append(f"{name or '?'}: 둘레 {tot_len:.0f} m 중 {100 * tot_cov / tot_len:.0f}% 찍힘")
            area = 0.5 * np.sum(pts[:-1, 0] * pts[1:, 1] - pts[1:, 0] * pts[:-1, 1])
            for L, cv_, nrm in sides:
                if L < 5:
                    continue
                n2 = nrm if area > 0 else -nrm
                ang = (np.degrees(np.arctan2(n2[0], n2[1])) + 360) % 360  # 0=북쪽 면, 90=동쪽 면
                face = ["북", "북동", "동", "남동", "남", "남서", "서", "북서"][int(((ang + 22.5) % 360) // 45)]
                rep.append(f"    {face}쪽 면 {L:5.1f} m: {100 * cv_:3.0f}%")
    for im in (img, img2):
        cv2.line(im, (20, H - 20), (20 + int(20 * a.ppm), H - 20), (0, 0, 0), 3)
        cv2.putText(im, "20 m", (20, H - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(im, "N", (W - 40, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    cv2.putText(img2, "walls: green = captured, red = missing", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.imwrite(os.path.join(OUT, "wall_topview.png"), img)
    cv2.imwrite(os.path.join(OUT, "wall_height.png"), img2)
    open(os.path.join(OUT, "wall_report.txt"), "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"저장: {OUT} ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
