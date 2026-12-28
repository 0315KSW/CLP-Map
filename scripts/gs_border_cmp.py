"""검은 테두리 빼기 전(C)·후(최종) 모델을 같은 자리에서 그려 비교 (발표용, 구간 모델 중 그 자리를 가장 안쪽에 둔 모델 사용)
   결과: 06_gs/walk/<이름>.mp4"""
import os, json, glob, math
import numpy as np, torch
import torch.nn.functional as F
import cv2
from PIL import Image
from gsplat import rasterization
C = os.path.expanduser("~/Desktop/CLP")
OUT = f"{C}/06_gs/border_cmp"; os.makedirs(OUT, exist_ok=True)
dev = "cuda"
FLH = {-1: -4.16, 1: -0.16, 2: 3.64, 3: 7.84, 4: 11.84, 5: 15.84}
FLH2 = 3.64 + 1.5
W, H, HF = 960, 540, 75
fx = W / 2 / math.tan(math.radians(HF) / 2)
K = torch.tensor([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], dtype=torch.float32, device=dev)
MODELS = [("C", f"{C}/06_gs/f2_wing_c/dense/params.pt"), ("G", f"{C}/06_gs/f2_wing_g_sh3/dense/params.pt")]
POS = [(-18.85, y, yaw) for y in (16, 18, 20, 22, 24, 26, 28, 30) for yaw in (90, -90)]
for tag, pt in MODELS:
    G = {k: v.float() for k, v in torch.load(pt, map_location=dev).items()}; c = torch.cat([G["sh0"], G["shN"]], 1)
    for x, y, yaw in POS:
        ya = math.radians(yaw); fw = np.array([math.cos(ya), math.sin(ya), 0.0])
        xr = np.cross(fw, [0, 0, 1.0]); xr /= np.linalg.norm(xr); R = np.stack([xr, np.cross(fw, xr), fw], 1)
        Cc = np.array([x, y, FLH2]); V = np.eye(4); V[:3, :3] = R.T; V[:3, 3] = -R.T @ Cc
        with torch.no_grad():
            img, _, _ = rasterization(G["means"], F.normalize(G["quats"], dim=-1), torch.exp(G["scales"]), torch.sigmoid(G["opacities"]), c,
                                      torch.tensor(V, dtype=torch.float32, device=dev)[None], K[None], W, H,
                                      sh_degree=int(round(math.sqrt(c.shape[1]))) - 1, packed=False, near_plane=0.05, far_plane=80.0,
                                      backgrounds=torch.ones(1, 3, device=dev) * 0.85)
        fr = (img[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        cv2.imwrite(f"{OUT}/{tag}_{int(y)}_{yaw}.jpg", cv2.cvtColor(fr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
    del G; torch.cuda.empty_cache(); print(tag, "끝", flush=True)
