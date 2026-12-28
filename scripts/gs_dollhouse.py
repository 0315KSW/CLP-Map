"""3DGS 모델을 위에서 비스듬히 내려다본 '모형' 그림으로 그림 (천장을 잘라 안이 보이게)
   층마다 구간 모델을 겹치지 않게 합쳐서 한 장으로, + 2층 서쪽 날개 최종 모델 가까이 보기
   결과: 06_gs/dollhouse/*.jpg"""
import os, json, glob, math, argparse
import numpy as np, torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.path.expanduser("~/Desktop/CLP/06_gs"))
ap.add_argument("--out", default=os.path.expanduser("~/Desktop/CLP/06_gs/dollhouse"))
ap.add_argument("--cut", type=float, default=2.0, help="바닥에서 이 높이 위는 잘라냄 (천장)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"

def load(p):
    sd = torch.load(p, map_location=dev)
    return {k: v.float() for k, v in sd.items()}

def floor_z(z):
    h, e = np.histogram(z, bins=200)
    lo = np.quantile(z, 0.01); hi = np.quantile(z, 0.6)
    sel = (e[:-1] >= lo) & (e[:-1] <= hi)
    i = np.argmax(np.where(sel, h, 0)); return float(e[i])

def crop(G, keep):
    return {k: v[keep] for k, v in G.items()}

def render(G, eye, tgt, W=2400, H=1500, fov=38, bg=1.0):
    eye = np.array(eye, float); tgt = np.array(tgt, float)
    f = tgt - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r); u = np.cross(r, f)
    R = np.stack([r, -u, f]); t = -R @ eye
    V = np.eye(4); V[:3, :3] = R; V[:3, 3] = t
    fx = W / 2 / math.tan(math.radians(fov) / 2)
    K = torch.tensor([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    V = torch.tensor(V, dtype=torch.float32, device=dev)
    c = torch.cat([G["sh0"], G["shN"]], 1)
    img, _, _ = rasterization(G["means"], F.normalize(G["quats"], dim=-1), torch.exp(G["scales"]), torch.sigmoid(G["opacities"]), c,
                              V[None], K[None], W, H, sh_degree=int(round(math.sqrt(c.shape[1]))) - 1, packed=False,
                              near_plane=0.1, far_plane=500.0, backgrounds=torch.ones(1, 3, device=dev) * bg)
    im = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return im

def tight(im, pad=30):
    m = (im < 245).any(2); ys, xs = np.where(m)
    if len(ys) == 0: return im
    return im[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad]

def oblique(G, name, az=-60, el=50, fov=38, W=2400, H=1500, scale=1.0, tgt=None):
    m = G["means"].cpu().numpy()
    if tgt is None:
        lo, hi = np.quantile(m, 0.01, 0), np.quantile(m, 0.99, 0); tgt = (lo + hi) / 2; ext = np.linalg.norm(hi[:2] - lo[:2])
    else:
        ext = 30
    d = scale * ext * 0.62 / math.tan(math.radians(fov) / 2)
    A, E = math.radians(az), math.radians(el)
    eye = np.array(tgt) + d * np.array([math.cos(E) * math.cos(A), math.cos(E) * math.sin(A), math.sin(E)])
    im = tight(render(G, eye, tgt, W, H, fov))
    Image.fromarray(im).save(os.path.join(a.out, name + ".jpg"), quality=92)
    print(name, im.shape, flush=True)

# ---- 층마다 구간 모델 합치기
tiles = {}
for d in sorted(glob.glob(os.path.join(a.root, "all", "f*"))):
    bj, pt = os.path.join(d, "box.json"), os.path.join(d, "dense", "params.pt")
    if os.path.exists(bj) and os.path.exists(pt):
        info = json.load(open(bj)); tiles.setdefault(int(info["floor"]), []).append((info["box"], pt))
for fl in sorted(tiles):
    parts = []; boxes = [b for b, _ in tiles[fl]]
    for k, (b, pt) in enumerate(tiles[fl]):
        G = load(pt); m = G["means"]; x, y = m[:, 0], m[:, 1]
        mar = []
        for bb in boxes:
            mar.append(torch.minimum(torch.minimum(x - bb[0], bb[1] - x), torch.minimum(y - bb[2], bb[3] - y)))
        mar = torch.stack(mar, 1)
        keep = (mar[:, k] >= 0) & (mar.argmax(1) == k) & (torch.sigmoid(G["opacities"]).squeeze(-1) > 0.05)
        parts.append(crop(G, keep)); del G; torch.cuda.empty_cache()
    G = {k: torch.cat([p[k] for p in parts], 0) for k in parts[0]}
    z = G["means"][:, 2].cpu().numpy(); zf = floor_z(z)
    G = crop(G, (G["means"][:, 2] < zf + a.cut) & (G["means"][:, 2] > zf - 0.6))
    print(f"{fl}층: 가우시안 {len(G['means']):,}개, 바닥 {zf:.2f} m", flush=True)
    nm = "B1" if fl == -1 else f"{fl}F"
    oblique(G, f"floor_{nm}_a", az=-62, el=48)
    oblique(G, f"floor_{nm}_b", az=-118, el=42)
    del G; torch.cuda.empty_cache()

# ---- 2층 서쪽 날개 최종 모델 가까이
p = os.path.join(a.root, "f2_wing_g_sh3", "dense", "params.pt")
if os.path.exists(p):
    G = load(p); m = G["means"]
    box = (m[:, 0] > -23) & (m[:, 0] < -14) & (m[:, 1] > 12) & (m[:, 1] < 44)
    G = crop(G, box & (torch.sigmoid(G["opacities"]).squeeze(-1) > 0.05))
    zf = floor_z(G["means"][:, 2].cpu().numpy())
    G = crop(G, (G["means"][:, 2] < zf + a.cut) & (G["means"][:, 2] > zf - 0.6))
    for nm, tg, az, el, sc in [("wing_close_a", [-18.8, 24, zf + 0.3], -35, 52, 0.55), ("wing_close_b", [-18.8, 34, zf + 0.3], -150, 45, 0.5),
                               ("wing_whole", None, -40, 55, 1.0)]:
        oblique(G, nm, az=az, el=el, tgt=tg, scale=sc)
print("끝", flush=True)
