"""층마다 복도를 몇 m 걷는 3DGS 영상 (발표용, 구간 모델 중 그 자리를 가장 안쪽에 둔 모델 사용)
   결과: 06_gs/walk/<이름>.mp4"""
import os, json, glob, math
import numpy as np, torch
import torch.nn.functional as F
import cv2
from PIL import Image
from gsplat import rasterization
C = os.path.expanduser("~/Desktop/CLP")
OUT = f"{C}/06_gs/walk"; os.makedirs(OUT, exist_ok=True)
dev = "cuda"
FLH = {-1: -4.16, 1: -0.16, 2: 3.64, 3: 7.84, 4: 11.84, 5: 15.84}
SEGS = [  # 이름, 층, 동, 북, 방향(도), 걷는 거리(m)
    ("B1", -1, -3.2, 41.1, 0, 3.0), ("1F", 1, 21.2, 40.9, 0, 3.0),
    ("2F_a", 2, -18.85, 21.0, 90, 3.0), ("2F_b", 2, -12.9, 41.6, 0, 3.0),
    ("3F_a", 3, 20.6, 40.7, 0, 3.0), ("3F_b", 3, -17.9, 41.6, 0, 3.0),
    ("4F", 4, 28.7, 39.3, 180, 3.0), ("5F", 5, 12.3, 40.5, 0, 3.0),
]
models = []
for d in sorted(glob.glob(f"{C}/06_gs/all/f*")):
    bj = f"{d}/box.json"; pt = f"{d}/dense/params.pt"
    if os.path.exists(bj) and os.path.exists(pt):
        i = json.load(open(bj)); models.append((int(i["floor"]), i["box"], pt, 0))
models.append((2, [-23, -14, 12, 44], f"{C}/06_gs/f2_wing_g_sh3/dense/params.pt", 1))
cache = {}
def get(pt):
    if pt not in cache:
        cache.clear(); torch.cuda.empty_cache()
        sd = torch.load(pt, map_location=dev); cache[pt] = {k: v.float() for k, v in sd.items()}
    return cache[pt]
def pick(f, x, y):
    best, bk = None, None
    for fl, b, pt, pr in models:
        if fl != f or not (b[0] <= x <= b[1] and b[2] <= y <= b[3]): continue
        k = (pr, min(x - b[0], b[1] - x, y - b[2], b[3] - y))
        if bk is None or k > bk: best, bk = pt, k
    return best
W, H, HF, FPS, SEC = 960, 544, 75, 24, 3.5
fx = W / 2 / math.tan(math.radians(HF) / 2)
K = torch.tensor([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
for nm, f, x, y, yaw, dist in SEGS:
    pt = pick(f, x, y)
    if pt is None: print(nm, "구간 없음"); continue
    G = get(pt); c = torch.cat([G["sh0"], G["shN"]], 1)
    ya = math.radians(yaw); fw = np.array([math.cos(ya), math.sin(ya), 0.0])
    xr = np.cross(fw, [0, 0, 1.0]); xr /= np.linalg.norm(xr); R = np.stack([xr, np.cross(fw, xr), fw], 1)
    vw = cv2.VideoWriter(f"{OUT}/{nm}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    n = int(FPS * SEC)
    for k in range(n):
        s = k / (n - 1); s = s * s * (3 - 2 * s)   # 천천히 출발·멈춤
        Cc = np.array([x, y, FLH[f] + 1.5]) + fw * dist * s
        V = np.eye(4); V[:3, :3] = R.T; V[:3, 3] = -R.T @ Cc
        with torch.no_grad():
            img, _, _ = rasterization(G["means"], F.normalize(G["quats"], dim=-1), torch.exp(G["scales"]), torch.sigmoid(G["opacities"]), c,
                                      torch.tensor(V, dtype=torch.float32, device=dev)[None], K[None], W, H,
                                      sh_degree=int(round(math.sqrt(c.shape[1]))) - 1, packed=False, near_plane=0.05, far_plane=80.0,
                                      backgrounds=torch.ones(1, 3, device=dev) * 0.85)
        fr = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        if k == n // 2: cv2.imwrite(f"{OUT}/{nm}.jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    vw.release()
    print(nm, os.path.basename(os.path.dirname(os.path.dirname(pt))), n, "장", flush=True)
