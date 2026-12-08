"""COLMAP(pycolmap)으로 카메라 자세를 사진끼리 픽셀 단위로 다시 구하고 지도 좌표(ENU)에 붙이기 → gs_train.py --poses

왜: LingBot 자세 + 크기·루프·층 높이 보정은 지도에는 충분하지만 사진끼리 몇 cm·1° 어긋나서
    가우시안 스플래팅이 흐려짐 (12/6 2층 전부 학습해도 PSNR 18.8 dB)
방법
  1) 층(또는 시간 구간)의 Femto 컬러에서 0.5초마다 가장 선명한 사진 1장 (흔들린 사진 빼기), 렌즈 왜곡 편 960x540
  2) SIFT 특징점 → 앞뒤 15장끼리 맞추기 → 증분 복원 (초점거리·중심은 Femto 보정값으로 고정)
  3) 복원된 카메라 위치를 기존 경로(ENU)에 닮음 변환으로 맞춤 → 같은 지도 좌표, 실제 크기
결과 (--out): images/, database.db, sparse/, poses.npz (rows, Rc2w, C, 점 xyz·rgb, 크기), report.txt, align.png
"""
import argparse, json, os, shutil, time
import numpy as np
import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--floor", type=int, default=2)
ap.add_argument("--t0", type=float, default=None, help="이 시간(초)부터 (경로 시간)")
ap.add_argument("--t1", type=float, default=None)
ap.add_argument("--bucket", type=float, default=0.5, help="이 시간마다 가장 선명한 사진 1장")
ap.add_argument("--res", type=float, default=0.5)
ap.add_argument("--overlap", type=int, default=15)
ap.add_argument("--max_features", type=int, default=8192)
ap.add_argument("--out", required=True)
a = ap.parse_args()
RUN = os.path.expanduser(a.run)
os.makedirs(a.out, exist_ok=True)
LOG = []
t_all = time.time()


def log(s):
    print(s, flush=True); LOG.append(s)


import pycolmap  # noqa: E402

T = np.loadtxt(f"{RUN}/geo/trajectory_final.csv", delimiter=",", skiprows=1)
FL = np.loadtxt(f"{RUN}/check/floor_labels.csv", delimiter=",", skiprows=1)[:, 2].astype(int)
tt = T[:, 1]; kidx = T[:, 0].astype(int)
rows = np.flatnonzero(FL == a.floor)
if a.t0 is not None:
    rows = rows[tt[rows] >= a.t0]
if a.t1 is not None:
    rows = rows[tt[rows] <= a.t1]
rows = np.array([r for r in rows if os.path.exists(f"{RUN}/color/{kidx[r]:05d}.jpg")])
assert len(rows) > 10, "사진이 너무 적음"

cal = json.load(open(f"{RUN}/calibration.json"))["CalibrationInformation"]["Cameras"]
q = {c["Purpose"]: c for c in cal}["CALIBRATION_CameraPurposePhotoVideo"]["Intrinsics"]["ModelParameters"]
Kc = np.array([[q[2] * 1920, 0, q[0] * 1920 - 0.5], [0, q[3] * 1440, q[1] * 1440 - 180 - 0.5], [0, 0, 1]])
distc = np.array([q[4], q[5], q[13], q[12], q[6], q[7], q[8], q[9]])
MAP = cv2.initUndistortRectifyMap(Kc, distc, None, Kc, (1920, 1080), cv2.CV_32FC1)
W, H = int(round(1920 * a.res)), int(round(1080 * a.res))
K = np.array([[Kc[0, 0] * a.res, 0, (Kc[0, 2] + 0.5) * a.res - 0.5], [0, Kc[1, 1] * a.res, (Kc[1, 2] + 0.5) * a.res - 0.5], [0, 0, 1]])

# 1) 구간마다 가장 선명한 사진
IMD = f"{a.out}/images"
if os.path.exists(IMD):
    shutil.rmtree(IMD)
os.makedirs(IMD)
b = np.floor((tt[rows] - tt[rows[0]]) / a.bucket).astype(int)
pick, sharp = [], []
for g in np.unique(b):
    best, bv = None, -1
    for r in rows[b == g]:
        im = cv2.imread(f"{RUN}/color/{kidx[r]:05d}.jpg", cv2.IMREAD_GRAYSCALE)
        v = cv2.Laplacian(cv2.resize(im, (480, 270)), cv2.CV_64F).var()
        if v > bv:
            best, bv = r, v
    pick.append(best); sharp.append(bv)
sharp = np.array(sharp)
ok = sharp >= np.percentile(sharp, 10) * 0.5                       # 아주 흔들린 것만 뺌
pick = [p for p, o in zip(pick, ok) if o]
names = []
for r in pick:
    im = cv2.remap(cv2.imread(f"{RUN}/color/{kidx[r]:05d}.jpg"), MAP[0], MAP[1], cv2.INTER_LINEAR)
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    n = f"{kidx[r]:05d}.jpg"; cv2.imwrite(f"{IMD}/{n}", im, [cv2.IMWRITE_JPEG_QUALITY, 95]); names.append(n)
log(f"{os.path.basename(RUN)} {a.floor}층 {tt[rows[0]]:.0f}~{tt[rows[-1]]:.0f}초: 프레임 {len(rows)}장 → {a.bucket:g}초마다 가장 선명한 사진 {len(pick)}장 ({W}x{H})")

# 2) COLMAP
db = f"{a.out}/database.db"
if os.path.exists(db):
    os.remove(db)
ro = pycolmap.ImageReaderOptions()
ro.camera_model = "PINHOLE"
ro.camera_params = f"{K[0, 0]},{K[1, 1]},{K[0, 2]},{K[1, 2]}"
eo = pycolmap.FeatureExtractionOptions()
try:
    eo.sift.max_num_features = a.max_features
except Exception:
    pass
t0 = time.time()
pycolmap.extract_features(db, IMD, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro, extraction_options=eo)
log(f"특징점 뽑기 끝 ({time.time() - t0:.0f}초)")
po = pycolmap.SequentialPairingOptions()
po.overlap = a.overlap; po.quadratic_overlap = True
t0 = time.time()
pycolmap.match_sequential(db, pairing_options=po)
log(f"앞뒤 {a.overlap}장 맞추기 끝 ({time.time() - t0:.0f}초)")
mo = pycolmap.IncrementalPipelineOptions()
mo.ba_refine_focal_length = False; mo.ba_refine_principal_point = False; mo.ba_refine_extra_params = False
mo.min_model_size = 10
SP = f"{a.out}/sparse"
if os.path.exists(SP):
    shutil.rmtree(SP)
os.makedirs(SP)
t0 = time.time()
recs = pycolmap.incremental_mapping(db, IMD, SP, options=mo)
assert recs, "복원 실패 (사진끼리 맞는 점이 부족)"
sizes = {k: r.num_reg_images() for k, r in recs.items()}
best = max(sizes, key=sizes.get); rec = recs[best]
log(f"복원 끝 ({time.time() - t0:.0f}초): 모델 {len(recs)}개 {sorted(sizes.values(), reverse=True)}, 가장 큰 모델 사진 {sizes[best]}/{len(names)}장, "
    f"3D 점 {rec.num_points3D():,}개, 재투영 오차 평균 {rec.compute_mean_reprojection_error():.2f} px")

# 3) ENU에 닮음 변환으로 맞추기 (COLMAP 카메라 중심 ↔ 기존 경로)
n2r = {f"{kidx[r]:05d}.jpg": r for r in pick}
reg_rows, Cc, Rc = [], [], []
for im in rec.images.values():
    if not im.has_pose:
        continue
    cw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    Rcw = np.array(cw.rotation.matrix()); tcw = np.array(cw.translation)
    reg_rows.append(n2r[im.name]); Rc.append(Rcw.T); Cc.append(-Rcw.T @ tcw)
o = np.argsort(reg_rows)
reg_rows = np.array(reg_rows)[o]; Cc = np.array(Cc)[o]; Rc = np.array(Rc)[o]
Ce = T[reg_rows, 2:5]


def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (Xc ** 2).sum(1).mean()
    return s, R, my - s * R @ mx


inl = np.ones(len(Cc), bool)
for _ in range(5):                                                   # 크게 어긋난 것 빼며 다시
    s, R, t = umeyama(Cc[inl], Ce[inl])
    err = np.linalg.norm(s * Cc @ R.T + t - Ce, axis=1)
    inl = err < max(0.3, 2.5 * np.median(err))
Cn = s * Cc @ R.T + t
Rn = np.einsum("ij,sjk->sik", R, Rc)                                 # 카메라→ENU 회전
log(f"지도에 맞춤: COLMAP 단위 → m 크기 x{s:.3f}, 기존 경로와 위치 차이 중앙값 "
    f"{np.median(err) * 100:.1f} cm, 90% {np.percentile(err, 90) * 100:.1f} cm")
# 기존 자세와 방향 차이
P = None
X3 = np.array([p.xyz for p in rec.points3D.values()]); C3 = np.array([p.color for p in rec.points3D.values()])
X3 = s * X3 @ R.T + t
np.savez(f"{a.out}/poses.npz", rows=reg_rows, Rc2w=Rn, C=Cn, K=K, W=W, H=H, pts=X3.astype(np.float32), rgb=C3.astype(np.uint8),
         scale=s, err=err)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
fig, ax = plt.subplots(figsize=(9, 7))
ax.plot(T[rows, 2], T[rows, 3], c="0.6", lw=1, label="LingBot 경로 (기존)")
ax.scatter(Cn[:, 0], Cn[:, 1], s=6, c="r", label="COLMAP 자세 (지도에 맞춘 뒤)")
ax.scatter(X3[::5, 0], X3[::5, 1], s=0.3, c="k", alpha=0.3)
ax.set_aspect("equal"); ax.legend(); ax.set_title(f"사진 {len(reg_rows)}/{len(names)}장 복원, 위치 차이 중앙값 {np.median(err) * 100:.0f} cm")
plt.savefig(f"{a.out}/align.png", dpi=90); plt.close()
log(f"끝 ({(time.time() - t_all) / 60:.1f}분): {a.out}/poses.npz")
open(f"{a.out}/report.txt", "w").write("\n".join(LOG) + "\n")
