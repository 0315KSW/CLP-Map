"""도보 촬영 → 360 가상 투어 (시연본)

1) 위치: 두 카메라를 한 몸으로 들고 다녔으므로 360 사진 위치 = 같은 시각 Femto 위치 (Femto 경로는 Femto 깊이로 미터 단위)
2) 시점 고르기: 주변이 가까울수록(= 가려지는 게 많을수록) 촘촘히, 트인 곳은 띄엄띄엄
     간격 = 0.4 × (그 지점 앞쪽 깊이 중앙값), 2~8 m로 제한. 이미 고른 시점 근처를 다시 지나가면 건너뜀
3) 방향: X3 영상은 방향 고정으로 내보내져 있어서 360 사진의 방위가 내내 같음
     → Femto와 짝이 맞은 시각마다 "Femto가 본 방향(지도) = 360 사진 yaw 25°"에서 한 값의 차이를 구함
4) 360 사진을 꺼내고 Pannellum 투어(index.html) + 지도 위 촬영 지점을 만듦

사용: python walk_tour.py --femto 02_runs/walk_femto --path 02_runs/walk_path/path_femto.csv \
        --matches 02_runs/walk_sync/X_matches.csv --video X3.mp4 --offset 8.58 --sync_yaw 25 --out 04_tour/walk1125
"""
import argparse
import json
import os
import subprocess

import numpy as np


def map_basis(Pf, ext):
    """walk_path.py와 같은 지도 축 (e1, e2 = 바닥, up = 위)"""
    down_cam = np.median(ext[:, 1, :3], axis=0)
    up = np.linalg.svd(Pf - Pf.mean(0), full_matrices=False)[2][-1]
    if up @ down_cam > 0:
        up = -up
    e1 = np.cross(up, [0, 0, 1.0]) if abs(up[2]) < 0.9 else np.cross(up, [1.0, 0, 0])
    e1 /= np.linalg.norm(e1)
    return np.stack([e1, np.cross(up, e1), up])


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--femto", required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--matches", required=True)
    p.add_argument("--video", required=True)
    p.add_argument("--offset", type=float, required=True, help="Femto 시각 - X3 시각 (초)")
    p.add_argument("--sync_yaw", type=float, required=True, help="x3_sync가 찾은 Femto 방향 (360 사진 yaw)")
    p.add_argument("--out", required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--k", type=float, default=0.4)
    p.add_argument("--dmin", type=float, default=2.0)
    p.add_argument("--dmax", type=float, default=8.0)
    p.add_argument("--pano_w", type=int, default=4096)
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, "pano"), exist_ok=True)
    rep = []

    def log(s):
        print(s, flush=True)
        rep.append(s)

    # ---- Femto 경로와 방향
    P = np.loadtxt(a.path, delimiter=",", ndmin=2)              # x3_t, femto_t, x, y, z
    T = np.loadtxt(os.path.join(a.femto, "cloud", "trajectory.csv"), delimiter=",", ndmin=2)
    z = np.load(os.path.join(a.femto, "lingbot", "pred.npz"), allow_pickle=True)
    ext = z["extrinsic"].astype(np.float64)
    B = map_basis(T[:, 2:5], ext)
    fwd = ext[:, 2, :3] @ B.T                                   # Femto 앞 방향 (지도)
    head = np.degrees(np.arctan2(fwd[:, 0], fwd[:, 1]))         # 지도 +y에서 시계 방향
    x3_t, f_t, XY = P[:, 0], P[:, 1], P[:, 2:4]

    # ---- 앞쪽 깊이 (미터) → 시점 간격
    sc = np.loadtxt(os.path.join(a.femto, "check", "scale_per_frame.csv"), delimiter=",", ndmin=2)[:, -1]
    dep = z["depth"][:, ::6, ::6]
    if dep.ndim == 4:
        dep = dep[..., 0]
    dmed = np.array([np.median(d[d > 0]) if (d > 0).any() else np.nan for d in dep]) * sc[:len(dep)]
    dmed = np.where(np.isfinite(dmed), dmed, np.nanmedian(dmed))
    gap = np.clip(a.k * dmed, a.dmin, a.dmax)
    log(f"앞쪽 깊이 중앙값: p10 {np.percentile(dmed, 10):.1f} m, p50 {np.median(dmed):.1f} m, p90 {np.percentile(dmed, 90):.1f} m")

    # ---- 360 사진 방위 맞추기 (방향 고정 확인 겸)
    M = np.loadtxt(a.matches, delimiter=",", ndmin=2)            # x3_t, drive, femto_t, score, second
    good = (M[:, 3] >= 30) & (M[:, 3] >= 1.8 * M[:, 4]) & (np.abs(M[:, 2] - M[:, 0] - a.offset) < 3)
    offs, tt = [], []
    for xt in M[good, 0]:
        i = int(np.argmin(np.abs(x3_t - xt)))
        offs.append(wrap(a.sync_yaw - head[i]))
        tt.append(xt)
    offs, tt = np.array(offs), np.array(tt)
    ang = np.radians(offs)
    north = float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())))
    dev = np.abs(wrap(offs - north))
    log(f"360 사진 방위: 짝 {len(offs)}개, 한 값이면 지도 +y = 360 사진 yaw {north:.1f}°, "
        f"차이 중앙값 {np.median(dev):.1f}° (90% {np.percentile(dev, 90):.1f}°)")
    # 시간에 따라 천천히 변하는 값으로 (60초 창 원형 평균) → 시점마다 그 시각의 값을 씀
    grid = np.arange(0, x3_t.max() + 1, 5.0)
    gv = []
    for g in grid:
        m = np.abs(tt - g) <= 30
        if m.sum() < 3:
            m = np.argsort(np.abs(tt - g))[:5]
        gv.append(np.degrees(np.arctan2(np.sin(ang[m]).mean(), np.cos(ang[m]).mean())))
    gv = np.degrees(np.unwrap(np.radians(gv)))
    off_t = lambda t: float(wrap(np.interp(t, grid, gv)))
    res = np.abs(wrap(offs - np.array([off_t(t) for t in tt])))
    log(f"  시간에 따라 바뀌는 값으로 맞추면: 차이 중앙값 {np.median(res):.1f}° (90% {np.percentile(res, 90):.1f}°), "
        f"처음 {gv[0]:.0f}° → 끝 {gv[-1]:.0f}° (총 {gv[-1] - gv[0]:+.0f}° 변함)")
    log("  → 방위가 천천히 돌아감 = Femto 경로의 방향이 조금씩 틀어진 것(LingBot 회전 누적) 또는 X3 방향 고정의 흔들림."
        " 투어 화살표는 시점마다 그 시각의 값으로 맞춤")

    # ---- 시점 고르기
    valid = (x3_t >= 0.5) & (x3_t <= x3_t.max() - 0.5)
    pts, last = [], None
    for i in np.where(valid)[0]:
        if last is not None and np.linalg.norm(XY[i] - XY[last]) < gap[i]:
            continue
        if pts and min(np.linalg.norm(XY[i] - XY[j]) for j in pts) < 0.6 * gap[i]:
            last = i                                            # 이미 고른 곳 근처를 다시 지나감
            continue
        pts.append(i)
        last = i
    log(f"시점 {len(pts)}개 (간격 {a.dmin:.0f}~{a.dmax:.0f} m, 앞쪽 깊이 × {a.k})")

    # ---- 이웃 (화살표): 가까운 시점 최대 4개, 10 m 이내
    XYp = XY[pts]
    nb = []
    for q in range(len(pts)):
        d = np.linalg.norm(XYp - XYp[q], axis=1)
        d[q] = np.inf
        cand = [int(j) for j in np.argsort(d)[:4] if d[j] <= 10.0]
        for j in (q - 1, q + 1):                                # 앞뒤 시점은 꼭 잇기
            if 0 <= j < len(pts) and j not in cand and d[j] <= 15.0:
                cand.append(j)
        nb.append(cand)

    # ---- 360 사진 꺼내기
    H = a.pano_w // 2
    for q, i in enumerate(pts):
        f = os.path.join(a.out, "pano", f"{q:03d}.jpg")
        if os.path.exists(f):
            continue
        subprocess.run([a.ffmpeg, "-v", "error", "-y", "-ss", f"{x3_t[i]:.2f}", "-i", a.video, "-frames:v", "1",
                        "-vf", f"scale={a.pano_w}:{H}", "-q:v", "3", f], check=True)
        if q % 20 == 0:
            print(f"  360 사진 {q}/{len(pts)}", flush=True)

    # ---- 같은 시각 Femto 사진 (컬러 + 깊이)
    import cv2
    ct = np.loadtxt(os.path.join(a.femto, "color_ts.csv"), delimiter=",", ndmin=1)
    os.makedirs(os.path.join(a.out, "femto"), exist_ok=True)
    for q, i in enumerate(pts):
        k = int(np.argmin(np.abs(ct - ct[0] - f_t[i])))
        fc = os.path.join(a.out, "femto", f"{q:03d}.jpg")
        if not os.path.exists(fc):
            im = cv2.imread(os.path.join(a.femto, "color", f"{k:05d}.jpg"))
            if im is not None:
                cv2.imwrite(fc, cv2.resize(im, (640, 360)), [cv2.IMWRITE_JPEG_QUALITY, 85])
            d = cv2.imread(os.path.join(a.femto, "depth", f"{k:05d}.png"), cv2.IMREAD_UNCHANGED)
            if d is not None:
                v = np.clip((d.astype(np.float32) - 300) / (5000 - 300), 0, 1)
                col = cv2.applyColorMap((255 * (1 - v)).astype(np.uint8), cv2.COLORMAP_TURBO)
                col[d == 0] = 0
                cv2.imwrite(os.path.join(a.out, "femto", f"{q:03d}_d.jpg"), col, [cv2.IMWRITE_JPEG_QUALITY, 85])

    scenes = []
    for q, i in enumerate(pts):
        nq = off_t(x3_t[i])
        hs = []
        for j in nb[q]:
            dx, dy = XYp[j] - XYp[q]
            bearing = float(np.degrees(np.arctan2(dx, dy)))
            hs.append(dict(to=j, yaw=round(wrap(bearing + nq), 1), dist=round(float(np.hypot(dx, dy)), 1)))
        scenes.append(dict(id=q, x=round(float(XY[i, 0]), 2), y=round(float(XY[i, 1]), 2),
                           t=round(float(x3_t[i]), 2), north=round(nq, 1), gap=round(float(gap[i]), 1), hot=hs))
    step = max(1, len(XY) // 1500)
    data = dict(north=round(north, 1), path=np.round(XY[::step], 2).tolist(), scenes=scenes)
    json.dump(data, open(os.path.join(a.out, "tour.json"), "w"))
    open(os.path.join(a.out, "index.html"), "w").write(HTML.replace("__DATA__", json.dumps(data)))
    open(os.path.join(a.out, "report.txt"), "w").write("\n".join(rep) + "\n")
    print("저장:", a.out)


HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>2호관 360 투어 (11/25 도보 촬영)</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/pannellum@2.5.6/build/pannellum.css">
<script src="https://cdn.jsdelivr.net/npm/pannellum@2.5.6/build/pannellum.js"></script>
<style>
 body{margin:0;font-family:sans-serif;display:flex;height:100vh}
 #pano{flex:1}
 #side{width:420px;display:flex;flex-direction:column;border-left:1px solid #ccc}
 #map{flex:1;cursor:pointer}
 #info{padding:8px 12px;font-size:14px;line-height:1.5;border-top:1px solid #ccc}
 #femto{display:flex;gap:4px;padding:4px;border-top:1px solid #ccc;background:#111}
 #femto img{width:50%;height:auto;object-fit:contain}
</style></head><body>
<div id="pano"></div>
<div id="side"><canvas id="map"></canvas>
<div id="femto"><img id="fc" alt="Femto 컬러"><img id="fd" alt="Femto 깊이"></div><div id="info"></div></div>
<script>
const D = __DATA__;
const scenes = {};
D.scenes.forEach(s => {
  scenes[String(s.id)] = {type: "equirectangular", panorama: "pano/" + String(s.id).padStart(3, "0") + ".jpg",
    northOffset: s.north, hotSpots: s.hot.map(h => ({pitch: -12, yaw: h.yaw, type: "scene",
      sceneId: String(h.to), text: h.dist + " m"}))};
});
const viewer = pannellum.viewer("pano", {default: {firstScene: "0", autoLoad: true, compass: true,
  sceneFadeDuration: 400}, scenes: scenes});
const cv = document.getElementById("map"), ctx = cv.getContext("2d");
let cur = 0, tf = null;
function fit() {
  cv.width = cv.clientWidth; cv.height = cv.clientHeight;
  const xs = D.path.map(p => p[0]), ys = D.path.map(p => p[1]);
  const x0 = Math.min(...xs) - 3, x1 = Math.max(...xs) + 3, y0 = Math.min(...ys) - 3, y1 = Math.max(...ys) + 3;
  const s = Math.min(cv.width / (x1 - x0), cv.height / (y1 - y0));
  tf = {f: p => [(p[0] - x0) * s, cv.height - (p[1] - y0) * s], s: s};
}
function draw() {
  if (!tf) fit();
  ctx.clearRect(0, 0, cv.width, cv.height);
  ctx.strokeStyle = "#bbb"; ctx.lineWidth = 1.5; ctx.beginPath();
  D.path.forEach((p, i) => { const q = tf.f(p); i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]); });
  ctx.stroke();
  D.scenes.forEach(s => { const q = tf.f([s.x, s.y]); ctx.fillStyle = s.id == cur ? "#d00" : "#1565c0";
    ctx.beginPath(); ctx.arc(q[0], q[1], s.id == cur ? 6 : 3.5, 0, 7); ctx.fill(); });
  const c = D.scenes[cur], q = tf.f([c.x, c.y]);
  let yaw = 0, hfov = 100;
  try { yaw = viewer.getYaw(); hfov = viewer.getHfov(); } catch (e) {}
  const b = (yaw - c.north) * Math.PI / 180, hf = hfov * Math.PI / 360, r = 40;
  ctx.fillStyle = "rgba(220,0,0,0.25)"; ctx.beginPath(); ctx.moveTo(q[0], q[1]);
  ctx.arc(q[0], q[1], r, b - hf - Math.PI / 2, b + hf - Math.PI / 2); ctx.closePath(); ctx.fill();
  document.getElementById("info").innerHTML = "시점 " + c.id + " / " + D.scenes.length +
    " · 영상 " + c.t.toFixed(1) + "초 · 위치 (" + c.x.toFixed(1) + ", " + c.y.toFixed(1) + ") m · 이 근처 간격 " + c.gap + " m<br>" +
    "지도: 회색 = 걸은 길(Femto), 파랑 = 360 시점, 빨강 = 지금 보는 곳과 방향. 점을 누르면 이동<br>" +\n    "아래 사진: 같은 순간 Femto 컬러 / 깊이 (빨강 가까움 → 파랑 5 m, 검정 = 못 잼)";
  requestAnimationFrame(draw);
}
function femto() { const n = String(cur).padStart(3, "0");
  document.getElementById("fc").src = "femto/" + n + ".jpg"; document.getElementById("fd").src = "femto/" + n + "_d.jpg"; }
viewer.on("scenechange", id => { cur = +id; femto(); });
femto();
cv.addEventListener("click", e => {
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  let best = -1, bd = 1e9;
  D.scenes.forEach(s => { const q = tf.f([s.x, s.y]), d = Math.hypot(q[0] - mx, q[1] - my); if (d < bd) { bd = d; best = s.id; } });
  if (best >= 0 && bd < 20) viewer.loadScene(String(best));
});
window.addEventListener("resize", () => { tf = null; });
draw();
</script></body></html>
"""

if __name__ == "__main__":
    main()
