"""층마다 브라우저 시작 자리 후보: 1단계에서 고른 실제 촬영 지점(views_ours.json)에서 8방향으로 그려
   빈 곳이 적고 또렷한 장면을 점수로 골라 위 6개를 묶어 저장 → 06_gs/starts/<층>.jpg, starts.json"""
import os, json, glob, math
import numpy as np, torch, cv2
import torch.nn.functional as F
from PIL import Image, ImageDraw
from gsplat import rasterization
C = os.path.expanduser("~/Desktop/CLP"); OUT = f"{C}/06_gs/starts"; os.makedirs(OUT, exist_ok=True)
dev = "cuda"; FLH = {-1: -4.16, 1: -0.16, 2: 3.64, 3: 7.84, 4: 11.84, 5: 15.84}
models = []
for d in sorted(glob.glob(f"{C}/06_gs/all/f*")):
    bj, pt = f"{d}/box.json", f"{d}/dense/params.pt"
    if os.path.exists(bj) and os.path.exists(pt):
        i = json.load(open(bj)); models.append((int(i["floor"]), i["box"], pt, 0))
models.append((2, [-23, -14, 12, 44], f"{C}/06_gs/f2_wing_g_sh3/dense/params.pt", 1))
def pick(f, x, y):
    best, bk = None, None
    for fl, b, pt, pr in models:
        if fl != f or not (b[0] <= x <= b[1] and b[2] <= y <= b[3]): continue
        k = (pr, min(x - b[0], b[1] - x, y - b[2], b[3] - y))
        if bk is None or k > bk: best, bk = pt, k
    return best, (bk[1] if bk else -1)
cache = {}
def get(pt):
    if pt not in cache:
        cache.clear(); torch.cuda.empty_cache()
        cache[pt] = {k: v.float() for k, v in torch.load(pt, map_location=dev).items()}
    return cache[pt]
def render(G, x, y, z, yaw, W, H, HF=75):
    col = torch.cat([G["sh0"], G["shN"]], 1)
    ya = math.radians(yaw); f3 = np.array([math.cos(ya), math.sin(ya), 0.0])
    xr = np.cross(f3, [0, 0, 1.0]); xr /= np.linalg.norm(xr); R = np.stack([xr, np.cross(f3, xr), f3], 1)
    Cc = np.array([x, y, z]); V = np.eye(4); V[:3, :3] = R.T; V[:3, 3] = -R.T @ Cc
    fx = W / 2 / math.tan(math.radians(HF) / 2)
    K = torch.tensor([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
    with torch.no_grad():
        img, al, _ = rasterization(G["means"], F.normalize(G["quats"], dim=-1), torch.exp(G["scales"]), torch.sigmoid(G["opacities"]), col,
                                   torch.tensor(V, dtype=torch.float32, device=dev)[None], K[None], W, H,
                                   sh_degree=int(round(math.sqrt(col.shape[1]))) - 1, packed=False, near_plane=0.05, far_plane=80.0,
                                   backgrounds=torch.ones(1, 3, device=dev) * 0.85)
    return (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), float(al[0].mean())
V = json.load(open(f"{C}/05_views/views_ours.json"))
J = {}
for fl in [-1, 1, 2, 3, 4, 5]:
    pts = [(v["E"], v["N"]) for v in V if v.get("floor") == fl]
    cand = []
    for x, y in pts:
        pt, mar = pick(fl, x, y)
        if pt is None or mar < 1.0: continue
        cand.append((pt, x, y, mar))
    cand.sort(key=lambda c: c[0])
    sc = []
    for pt, x, y, mar in cand:
        G = get(pt)
        for yaw in range(0, 360, 45):
            im, al = render(G, x, y, FLH[fl] + 1.6, yaw, 256, 160)
            g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
            sharp = float(cv2.Laplacian(g, cv2.CV_32F).var())
            sat = float((cv2.cvtColor(im, cv2.COLOR_RGB2HSV)[..., 1] > 120).mean())   # 이상한 색 번짐
            s = al * min(sharp, 400) / 400 * (1 - sat)
            sc.append((s, pt, x, y, yaw, al, sharp, sat))
    sc.sort(key=lambda t: -t[0])
    top, seen = [], []
    for t in sc:
        if any(math.hypot(t[2] - u[2], t[3] - u[3]) < 4 for u in seen): continue
        seen.append(t); top.append(t)
        if len(top) == 6: break
    nm = "B1" if fl == -1 else f"{fl}F"
    W, H = 640, 400
    S = Image.new("RGB", (W * 2, (H + 22) * 3), "white"); dr = ImageDraw.Draw(S); L = []
    for k, (s, pt, x, y, yaw, al, sharp, sat) in enumerate(top):
        im, _ = render(get(pt), x, y, FLH[fl] + 1.6, yaw, W, H)
        ox, oy = (k % 2) * W, (k // 2) * (H + 22)
        S.paste(Image.fromarray(im), (ox, oy + 22))
        dr.text((ox + 6, oy + 5), f"{k}: E{x:.1f} N{y:.1f} yaw{yaw}  score{s:.2f} a{al:.2f} {os.path.basename(os.path.dirname(os.path.dirname(pt)))}", fill="black")
        L.append(dict(k=k, E=round(x, 2), N=round(y, 2), yaw=yaw, score=round(s, 3), alpha=round(al, 3), sharp=round(sharp, 1), sat=round(sat, 3)))
    S.save(f"{OUT}/{nm}.jpg", quality=85); J[nm] = L
    print(nm, f"후보 지점 {len(cand)}곳 × 8방향 →", [(l["E"], l["N"], l["yaw"], l["score"]) for l in L], flush=True)
json.dump(J, open(f"{OUT}/starts.json", "w"), indent=1)
