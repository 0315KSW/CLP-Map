"""층마다 구간 3DGS 모델을 겹치지 않게 합쳐서 브라우저용 .splat 파일로 저장
   (2층은 서쪽 날개 최종 모델이 그 구간에서 우선)
   결과: <out>/floor_<층>.splat (선명), floor_<층>_lite.splat (가볍게)"""
import os, json, glob, argparse
import numpy as np, torch
ap = argparse.ArgumentParser()
ap.add_argument("--gs", default=os.path.expanduser("~/Desktop/CLP/06_gs"))
ap.add_argument("--out", default=os.path.expanduser("~/Desktop/CLP-Map/indoor_tour/gs"))
ap.add_argument("--full", type=int, default=2_500_000)
ap.add_argument("--lite", type=int, default=900_000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
C0 = 0.28209479177387814
models = {}
for d in sorted(glob.glob(f"{a.gs}/all/f*")):
    if os.path.exists(f"{d}/box.json") and os.path.exists(f"{d}/dense/params.pt"):
        i = json.load(open(f"{d}/box.json")); models.setdefault(int(i["floor"]), []).append([i["box"], f"{d}/dense/params.pt", 0])
FIN = f"{a.gs}/f2_wing_g_sh3/dense/params.pt"
if os.path.exists(FIN): models.setdefault(2, []).append([[-23, -14, 12, 44], FIN, 1])
info = {}
for fl in sorted(models):
    L = models[fl]; boxes = [b for b, _, _ in L]; prio = np.array([p for _, _, p in L])
    parts = []
    for k, (b, pt, pr) in enumerate(L):
        G = {kk: v.float().numpy() for kk, v in torch.load(pt, map_location="cpu").items()}
        x, y = G["means"][:, 0], G["means"][:, 1]
        mar = np.stack([np.minimum(np.minimum(x - bb[0], bb[1] - x), np.minimum(y - bb[2], bb[3] - y)) for bb in boxes], 1)
        inside = mar >= 0
        score = np.where(inside, prio[None, :] * 1000 + mar, -1e9)   # 우선 모델 > 안쪽 여유
        keep = inside[:, k] & (score.argmax(1) == k)
        op = 1 / (1 + np.exp(-G["opacities"].reshape(-1)))
        sc = np.exp(G["scales"])
        keep &= (op > 0.03) & (sc.max(1) < 3.0)
        q = G["quats"][keep]; q = q / np.linalg.norm(q, axis=1, keepdims=True)
        parts.append(dict(m=G["means"][keep], s=sc[keep], o=op[keep], c=G["sh0"][keep].reshape(-1, 3), q=q))
        del G
    P = {kk: np.concatenate([p[kk] for p in parts]) for kk in parts[0]}
    imp = P["o"] * np.cbrt(P["s"].prod(1)) ** 2
    order = np.argsort(-imp)
    nm = "B1" if fl == -1 else f"{fl}F"
    for tag, N in [("", a.full), ("_lite", a.lite)]:
        idx = order[:N]; n = len(idx)
        buf = np.zeros(n, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("r", "u1", 4)])
        buf["p"] = P["m"][idx]; buf["s"] = P["s"][idx]
        rgb = np.clip((0.5 + C0 * P["c"][idx]) * 255, 0, 255)
        buf["c"][:, :3] = rgb; buf["c"][:, 3] = np.clip(P["o"][idx] * 255, 0, 255)
        buf["r"] = np.clip(P["q"][idx] * 128 + 128, 0, 255)
        fn = f"{a.out}/floor_{nm}{tag}.splat"; buf.tofile(fn)
        print(f"{nm}{tag}: {n:,}개 / 전체 {len(order):,}개, {os.path.getsize(fn) / 1e6:.0f} MB", flush=True)
    z = P["m"][:, 2]; h, e = np.histogram(z, bins=300); 
    info[nm] = dict(total=int(len(order)), zlo=float(np.quantile(z, 0.02)), zhi=float(np.quantile(z, 0.98)),
                    e=[float(np.quantile(P["m"][:, 0], q)) for q in (0.01, 0.99)], n=[float(np.quantile(P["m"][:, 1], q)) for q in (0.01, 0.99)])
json.dump(info, open(f"{a.out}/floors_gs.json", "w"), indent=1)
print(json.dumps(info, indent=1))
