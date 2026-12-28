"""정해진 자리·방향에서 3DGS 장면 그리기 (구간 모델 중 그 자리를 가장 안쪽에 둔 모델 사용)
   결과: 06_gs/views_pick/<이름>.jpg"""
import os, json, glob, math
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
C = os.path.expanduser("~/Desktop/CLP")
OUT = f"{C}/06_gs/views_pick"; os.makedirs(OUT, exist_ok=True)
dev = "cuda"
FLH = {-1: -4.16, 1: -0.16, 2: 3.64, 3: 7.84, 4: 11.84, 5: 15.84}
POSES = [  # 이름, 층, 동, 북, 방향(도, 동=0 북=90)
    ("B1_j1_n", -1, -19.3, 27.9, 90), ("B1_j1_s", -1, -19.3, 27.9, -90),
    ("1F_j1_w", 1, 21.2, 40.9, 180), ("1F_j1_e", 1, 21.2, 40.9, 0), ("1F_j2_w", 1, 8.9, 41.0, 180),
    ("2F_j1_e", 2, -12.9, 41.6, 0), ("2F_wing_n", 2, -18.85, 26.0, 90), ("2F_wing_s", 2, -18.85, 36.0, -90), ("2F_j2_w", 2, 48.0, 39.9, 180),
    ("3F_j1_w", 3, 20.6, 40.7, 180), ("3F_j1_e", 3, 20.6, 40.7, 0), ("3F_j2_e", 3, -17.9, 41.6, 0),
    ("4F_j1_w", 4, 28.7, 39.3, 180), ("4F_j1_e", 4, 28.7, 39.3, 0),
    ("5F_j1_w", 5, 12.3, 40.5, 180), ("5F_j1_e", 5, 12.3, 40.5, 0),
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
W, H, HF = 1280, 800, 75
info = {}
for nm, f, x, y, yaw in POSES:
    pt = pick(f, x, y)
    if pt is None: print(nm, "구간 없음"); continue
    G = get(pt); c = torch.cat([G["sh0"], G["shN"]], 1)
    ya = math.radians(yaw); fw = np.array([math.cos(ya), math.sin(ya), 0.0])
    xr = np.cross(fw, [0, 0, 1.0]); xr /= np.linalg.norm(xr); R = np.stack([xr, np.cross(fw, xr), fw], 1)
    Cc = np.array([x, y, FLH[f] + 1.5])
    V = np.eye(4); V[:3, :3] = R.T; V[:3, 3] = -R.T @ Cc
    fx = W / 2 / math.tan(math.radians(HF) / 2)
    K = torch.tensor([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    with torch.no_grad():
        img, _, _ = rasterization(G["means"], F.normalize(G["quats"], dim=-1), torch.exp(G["scales"]), torch.sigmoid(G["opacities"]), c,
                                  torch.tensor(V, dtype=torch.float32, device=dev)[None], K[None], W, H,
                                  sh_degree=int(round(math.sqrt(c.shape[1]))) - 1, packed=False, near_plane=0.05, far_plane=80.0,
                                  backgrounds=torch.ones(1, 3, device=dev) * 0.85)
    Image.fromarray((img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)).save(f"{OUT}/{nm}.jpg", quality=92)
    info[nm] = dict(floor=f, E=x, N=y, yaw=yaw, z=float(Cc[2]), hfov=HF, model=os.path.basename(os.path.dirname(os.path.dirname(pt))))
    print(nm, info[nm]["model"], flush=True)
json.dump(info, open(f"{OUT}/poses.json", "w"), ensure_ascii=False, indent=1)
