"""GPS로 같은 좌표(CLP 공통 원점, 동-북-위 미터)에 올린 점구름들을 하나로 합치기

각 촬영을 GPS에 따로 맞췄으므로 서로 붙이는 계산(PnP, ICP)이 필요 없음 → 겹쳐 놓고 3 cm 칸 중복만 제거
겹치는 곳에서 두 촬영의 벽이 얼마나 어긋나는지도 잼 (같은 칸을 양쪽이 다 채운 비율, 가까운 점까지 거리)

사용: python merge_geo.py --runs 이름=폴더 ... --out DIR [--osm map.osm]
출력: DIR/merged_geo.ply, DIR/trajectory_<이름>.ply, DIR/topview.png, DIR/merge_report.txt
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_io import read_ply, write_ply  # noqa: E402
from walk_geo import load_osm  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="이름=폴더 (폴더 안에 cloud/map_geo.ply, cloud/trajectory.ply)")
    p.add_argument("--out", required=True)
    p.add_argument("--osm", default="")
    p.add_argument("--voxel", type=float, default=0.03)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = []

    def log(s):
        print(s, flush=True)
        rep.append(s)

    clouds, trajs = [], {}
    for r in a.runs:
        name, d = r.split("=", 1)
        v = read_ply(os.path.join(d, "cloud", "map_geo.ply"))
        xyz = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float32)
        rgb = np.stack([v["r"], v["g"], v["b"]], -1).astype(np.uint8)
        t = read_ply(os.path.join(d, "cloud", "trajectory.ply"))
        trajs[name] = np.stack([t["x"], t["y"], t["z"]], -1)
        clouds.append((name, xyz, rgb))
        L = np.linalg.norm(np.diff(trajs[name][:, :2], axis=0), axis=1).sum()
        log(f"[{name}] {len(xyz):,}점, 경로 {L:.0f} m, 범위 동 {xyz[:, 0].min():.0f}~{xyz[:, 0].max():.0f} m, "
            f"북 {xyz[:, 1].min():.0f}~{xyz[:, 1].max():.0f} m")

    # ---- 겹치는 곳 비교 (벽 높이 0.5~3 m 점, 20 cm 칸)
    names = [c[0] for c in clouds]

    def wall_cells(xyz, traj, cell=0.2):
        ground = np.median(traj[:, 2]) - 1.5
        m = (xyz[:, 2] > ground + 0.5) & (xyz[:, 2] < ground + 3.0)
        return set(map(tuple, np.floor(xyz[m, :2] / cell).astype(np.int64)))

    cells = {n: wall_cells(x, trajs[n]) for n, x, _ in clouds}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            A, B = cells[names[i]], cells[names[j]]
            # 두 촬영이 다 지나간 구역(2 m 칸 기준)만 봄
            ra = {(x // 10, y // 10) for x, y in A}
            rb = {(x // 10, y // 10) for x, y in B}
            common = ra & rb
            Ai = {c for c in A if (c[0] // 10, c[1] // 10) in common}
            Bi = {c for c in B if (c[0] // 10, c[1] // 10) in common}
            if not Ai or not Bi:
                log(f"  {names[i]} ↔ {names[j]}: 겹치는 구역 없음")
                continue
            near = lambda S, T: np.mean([any((c[0] + dx, c[1] + dy) in T for dx in (-1, 0, 1) for dy in (-1, 0, 1))
                                         for c in S])
            log(f"  {names[i]} ↔ {names[j]}: 겹치는 구역 {len(common) * 4:.0f} m², 벽 점이 서로 40 cm 안에 있는 비율 "
                f"{near(Ai, Bi) * 100:.0f}% / {near(Bi, Ai) * 100:.0f}% (높을수록 잘 겹침)")

    # ---- 합치기
    xyz = np.concatenate([c[1] for c in clouds])
    rgb = np.concatenate([c[2] for c in clouds])
    q = np.floor(xyz / a.voxel).astype(np.int64) + (1 << 20)
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    _, first = np.unique(key, return_index=True)
    xyz, rgb = xyz[first], rgb[first]
    write_ply(os.path.join(a.out, "merged_geo.ply"), xyz, rgb)
    allt = np.concatenate(list(trajs.values()))
    write_ply(os.path.join(a.out, "trajectory.ply"), allt.astype(np.float32),
              np.tile([[230, 30, 30]], (len(allt), 1)).astype(np.uint8))
    log(f"합친 점구름 {len(xyz):,}점 ({a.voxel * 100:.0f} cm 칸 중복 제거)")

    # ---- 위에서 본 그림 + OSM
    top = xyz[:, 2] < np.median(allt[:, 2]) + 3.0
    X, C = xyz[top], rgb[top]
    lo, hi = np.percentile(X[:, :2], 0.3, axis=0) - 10, np.percentile(X[:, :2], 99.7, axis=0) + 10
    cell = max(0.08, max(hi - lo) / 2600)
    Wd, Hd = int((hi[0] - lo[0]) / cell) + 1, int((hi[1] - lo[1]) / cell) + 1
    ij = np.floor((X[:, :2] - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < Wd) & (ij[:, 1] >= 0) & (ij[:, 1] < Hd)
    ij, Z, C = ij[ok], X[ok, 2], C[ok]
    o = np.argsort(Z)
    img = np.full((Hd, Wd, 3), 255, np.uint8)
    img[Hd - 1 - ij[o, 1], ij[o, 0]] = C[o, ::-1]
    px = lambda Q: np.ascontiguousarray(np.stack([(Q[:, 0] - lo[0]) / cell, Hd - 1 - (Q[:, 1] - lo[1]) / cell], 1)
                                        .astype(np.int32))
    if a.osm and os.path.exists(a.osm):
        for kind, poly, nm in load_osm(a.osm):
            if kind == "b":
                cv2.polylines(img, [px(poly)], True, (0, 140, 255), 2, cv2.LINE_AA)
    cols = [(30, 30, 230), (200, 60, 20), (20, 160, 20), (160, 20, 160)]
    for k, (n, t) in enumerate(trajs.items()):
        cv2.polylines(img, [px(t[::5])], False, cols[k % 4], 3, cv2.LINE_AA)
        cv2.putText(img, n, (20, 40 + 34 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.0, cols[k % 4], 2, cv2.LINE_AA)
    bar = int(50 / cell)
    cv2.line(img, (20, Hd - 30), (20 + bar, Hd - 30), (0, 0, 0), 5)
    cv2.putText(img, "50 m  N up  orange = OSM buildings", (30 + bar, Hd - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 0, 0), 2)
    cv2.imwrite(os.path.join(a.out, "topview.png"), img)
    open(os.path.join(a.out, "merge_report.txt"), "w").write("\n".join(rep) + "\n")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
