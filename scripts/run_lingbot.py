"""LingBot-Map 추론 → 결과를 NPZ로 저장 (뷰어 없이)

사용 (conda lingbot-map 환경):
  python run_lingbot.py --image_folder RUN/color --out RUN/lingbot/pred.npz --stride 3 --use_sdpa

저장 내용 (S = 프레임 수, H×W = 294×518):
  extrinsic  (S,3,4)  W2C, OpenCV 축 (x 오른쪽, y 아래, z 앞)
  intrinsic  (S,3,3)  518×294 기준 픽셀
  depth      (S,H,W)  LingBot 깊이 (스케일 미정)
  depth_conf (S,H,W)
  frame_paths (S,)    입력 jpg 경로
"""
import argparse
import os
import sys
import time
from types import SimpleNamespace

p = argparse.ArgumentParser()
p.add_argument("--image_folder", required=True)
p.add_argument("--out", required=True)
p.add_argument("--lb", default=os.path.expanduser("~/Desktop/CLP/tools/lingbot-map"))
p.add_argument("--model_path", default=None)
p.add_argument("--stride", type=int, default=3)
p.add_argument("--first_k", type=int, default=None)
p.add_argument("--mode", default="streaming", choices=["streaming", "windowed"])
p.add_argument("--keyframe_interval", type=int, default=None)
p.add_argument("--window_size", type=int, default=128)
p.add_argument("--overlap_keyframes", type=int, default=8)
p.add_argument("--use_sdpa", action="store_true")
p.add_argument("--compile", action="store_true", help="torch.compile + CUDA graph (streaming 전용, 준비 30~60초 추가)")
p.add_argument("--camera_num_iterations", type=int, default=4)
p.add_argument("--offload", default="auto", choices=["auto", "on", "off"],
               help="windowed: 입력 사진과 구간별 결과를 CPU 메모리에 둠 (긴 영상 GPU 메모리 부족 방지). auto = 5000장 넘으면 켬")
a = p.parse_args()

sys.path.insert(0, a.lb)
import demo as D  # noqa: E402  (LingBot demo.py의 함수 재사용)
import numpy as np  # noqa: E402
import torch  # noqa: E402

model_path = a.model_path or os.path.join(a.lb, "checkpoints", "lingbot-map.pt")
device = torch.device("cuda")

t0 = time.time()
images, paths, _ = D.load_images(image_folder=a.image_folder, first_k=a.first_k, stride=a.stride,
                                 image_size=518, patch_size=14)
ns = SimpleNamespace(mode=a.mode, image_size=518, patch_size=14, enable_3d_rope=True,
                     max_frame_num=1024, kv_cache_sliding_window=64, num_scale_frames=8,
                     use_sdpa=a.use_sdpa, camera_num_iterations=a.camera_num_iterations, model_path=model_path)
model = D.load_model(ns, device)
dtype = torch.bfloat16
model.aggregator = model.aggregator.to(dtype=dtype)
S = images.shape[0]
offload = a.mode == "windowed" and (a.offload == "on" or (a.offload == "auto" and S > 5000))
if not offload:
    images = images.to(device)   # offload면 사진은 CPU에 두고 구간마다 GPU로 옮김
kf = a.keyframe_interval
if kf is None:
    kf = (S + 319) // 320 if (a.mode == "streaming" and S > 320) else 1
print(f"frames={S}, mode={a.mode}, keyframe_interval={kf}, offload={'on' if offload else 'off'}, load {time.time()-t0:.1f}s")
if a.compile and a.mode == "streaming":
    tw = time.time()
    sc = min(8, S - 1)
    wn = min(10, max(1, S - sc))
    D._warm_streaming(model, images, sc, wn, dtype, passes=1, keyframe_interval=kf)
    D.compile_model(model)
    D._warm_streaming(model, images, sc, wn, dtype, passes=3, keyframe_interval=kf)
    print(f"compile warmup {time.time()-tw:.1f}s")

t0 = time.time()
with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
    if a.mode == "streaming":
        pred = model.inference_streaming(images, num_scale_frames=8, keyframe_interval=kf)
    else:
        pred = model.inference_windowed(images, window_size=a.window_size, overlap_size=16,
                                        overlap_keyframes=a.overlap_keyframes, num_scale_frames=8,
                                        keyframe_interval=kf,
                                        output_device=torch.device("cpu") if offload else None)
print(f"inference {time.time()-t0:.1f}s, GPU peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB")

pred, _ = D.postprocess(pred, images)
ext = pred["extrinsic"].float().numpy()
K = pred["intrinsic"].float().numpy()
depth = pred["depth"].float().numpy()
if depth.ndim == 4:
    depth = depth[..., 0]
conf = pred["depth_conf"].float().numpy()
print("shapes:", {k: tuple(v.shape) for k, v in pred.items() if hasattr(v, "shape")})

# 깊이 → 월드 역투영 규칙 확인 (LingBot의 world_points와 비교)
if "world_points" in pred:
    wp = pred["world_points"].float().numpy()
    H, W = depth.shape[1:]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    for i in [0, S // 2, S - 1]:
        Ki = np.linalg.inv(K[i])
        rays = np.stack([u, v, np.ones_like(u)], -1).reshape(-1, 3) @ Ki.T
        Xc = rays * depth[i].reshape(-1, 1)
        R, t = ext[i][:, :3], ext[i][:, 3]
        Xw = (Xc - t) @ R  # = R^T (Xc - t)
        err = np.median(np.linalg.norm(Xw - wp[i].reshape(-1, 3), axis=1))
        print(f"  역투영 확인 frame {i}: world_points와 중앙 차이 {err:.4f} (깊이 중앙값 {np.median(depth[i]):.3f})")

os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.savez(a.out, extrinsic=ext.astype(np.float32), intrinsic=K.astype(np.float32),
         depth=depth.astype(np.float32), depth_conf=conf.astype(np.float16),
         frame_paths=np.array(paths), keyframe_interval=kf, stride=a.stride)
print("저장:", a.out, f"{os.path.getsize(a.out)/1e9:.2f} GB")
