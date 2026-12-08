"""사진끼리 같은 점을 맞춰 카메라 자세를 픽셀 단위로 다듬기 (번들 조정, 기존 자세에서 출발) → gs_train.py --poses

왜: 3DGS는 사진마다 자세가 1픽셀 안으로 맞아야 선명해짐. 지금 자세(LingBot + 루프 보정)는 지도에는 충분하지만
    사진끼리 몇 cm·0.7°(= 960px 사진에서 7픽셀) 어긋나서 PSNR 16 dB에 머묾 (학습 중 자세 보정도 3 cm·0.7°를 움직임)
    COLMAP을 처음부터 돌리면(12/6) 흰 벽에서 조각조각 끊겼음 → 이번엔 '처음부터 복원'이 아니라
    루프 보정한 자세를 출발점으로 두고, 그 자세로 점을 만든 뒤(삼각측량) 자세·점을 같이 다듬음(번들 조정)
방법
  1) 층 사진 중 0.25초마다 가장 선명한 1장 (흔들린 사진 빼기), 렌즈 왜곡 편 960x540
  2) SIFT → 맞출 쌍: 앞뒤 12장 + 다시 지나간 곳(3 m 안, 시선 60° 안, 5초 넘게 떨어진 것, 사진당 8쌍)
  3) 기존 자세로 삼각측량 → 번들 조정(초점거리 고정) 2번 (사이에 다시 삼각측량)
  4) 다듬은 카메라 위치를 기존 경로에 닮음 변환으로 맞춤 (같은 지도 좌표·크기 유지)
결과 (--out): images/, database.db, sparse/, poses.npz (gs_train.py --poses 형식), report.txt, change.png
"""
import argparse, json, os, shutil, time
import numpy as np
import cv2

LOG = []


def log(s):
    print(s, flush=True); LOG.append(s)


def to_rigid(Rc2w, C):
    import pycolmap
    Rcw = Rc2w.T
    return pycolmap.Rigid3d(pycolmap.Rotation3d(Rcw), -Rcw @ C)


def from_image(im):
    cw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
    Rcw = np.array(cw.rotation.matrix()); tcw = np.array(cw.translation)
    return Rcw.T, -Rcw.T @ tcw


def umeyama(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (Xc ** 2).sum(1).mean()
    return s, R, my - s * R @ mx


def align_rt(Rn, Cn, Ro, Co):
    """번들 조정 결과(떠다니는 좌표) → 기존 지도 좌표: 회전은 카메라 방향들로(긴 복도처럼 일직선 경로여도 정해짐), 크기·이동은 위치로"""
    M = np.einsum("sij,skj->ik", Ro, Rn)                                # Σ Ro Rn^T
    U, _, Vt = np.linalg.svd(M)
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    X = Cn @ R.T
    mx, my = X.mean(0), Co.mean(0)
    s = ((X - mx) * (Co - my)).sum() / ((X - mx) ** 2).sum()
    return s, R, my - s * mx


def make_pairs(names, Rc2w, C, tt, seq=12, near=3.0, cosmin=0.5, gap=5.0, per=8):
    P = set()
    n = len(names)
    for i in range(n):
        for j in range(i + 1, min(n, i + 1 + seq)):
            P.add((i, j))
    fw = Rc2w[:, :, 2]
    for i in range(n):
        d = np.linalg.norm(C - C[i], axis=1)
        cand = np.flatnonzero((d < near) & (np.abs(tt - tt[i]) > gap) & ((fw @ fw[i]) > cosmin))
        for j in cand[np.argsort(d[cand])][:per]:
            P.add((min(i, j), max(i, j)))
    return sorted(P)


def refine(img_dir, names, K, W, H, Rc2w, C, tt, out, max_features=8192, rounds=2):
    """names[i]의 사진, 기존 자세 (Rc2w[i], C[i]) → 다듬은 자세 (Rc2w', C'), 3D 점, 보고"""
    import pycolmap
    db = f"{out}/database.db"
    if os.path.exists(db):
        os.remove(db)
    ro = pycolmap.ImageReaderOptions()
    ro.camera_model = "PINHOLE"
    ro.camera_params = f"{K[0, 0]},{K[1, 1]},{K[0, 2]},{K[1, 2]}"
    eo = pycolmap.FeatureExtractionOptions()
    try:
        eo.sift.max_num_features = max_features
    except Exception:
        pass
    t0 = time.time()
    pycolmap.extract_features(db, img_dir, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=ro, extraction_options=eo)
    pairs = make_pairs(names, Rc2w, C, tt)
    pf = f"{out}/pairs.txt"
    open(pf, "w").write("".join(f"{names[i]} {names[j]}\n" for i, j in pairs))
    po = pycolmap.ImportedPairingOptions(); po.match_list_path = pf
    pycolmap.match_image_pairs(db, pairing_options=po)
    log(f"특징점·맞추기 끝 ({time.time() - t0:.0f}초): 쌍 {len(pairs):,}개")

    dbo = pycolmap.Database.open(db)
    ims = {im.name: im for im in dbo.read_all_images()}
    cams = dbo.read_all_cameras()
    dbo.close()
    rec = pycolmap.Reconstruction()
    for cam in cams:
        rec.add_camera_with_trivial_rig(cam)
    idx = {n: i for i, n in enumerate(names)}
    for nm, im in ims.items():
        i = idx[nm]
        img = pycolmap.Image(name=nm, camera_id=im.camera_id, image_id=im.image_id)
        rec.add_image_with_trivial_frame(img, to_rigid(Rc2w[i], C[i]))
    SP = f"{out}/sparse"
    shutil.rmtree(SP, ignore_errors=True); os.makedirs(SP)
    mo = pycolmap.IncrementalPipelineOptions()
    for r in range(rounds):
        t0 = time.time()
        rec = pycolmap.triangulate_points(rec, db, img_dir, SP, clear_points=True, options=mo)
        om = pycolmap.ObservationManager(rec)
        nf = om.filter_all_points3D(4.0, 1.5)                           # 잘못 맞은 점(재투영 4 px↑, 각도 1.5°↓) 먼저 버림
        e0 = rec.compute_mean_reprojection_error()
        bo = pycolmap.BundleAdjustmentOptions()
        bo.refine_focal_length = False; bo.refine_principal_point = False; bo.refine_extra_params = False
        bo.ceres.loss_function_type = pycolmap.LossFunctionType.CAUCHY   # 남은 이상한 점에 끌려가지 않게 (지난번 발산)
        bo.ceres.loss_function_scale = 1.0
        pycolmap.bundle_adjustment(rec, bo)
        pycolmap.ObservationManager(rec).filter_all_points3D(4.0, 1.5)
        log(f"  {r + 1}번째: 3D 점 {rec.num_points3D():,}개, 재투영 오차 {e0:.2f} → {rec.compute_mean_reprojection_error():.2f} px ({time.time() - t0:.0f}초)")
    rows, R2, C2 = [], [], []
    for im in rec.images.values():
        if im.has_pose and im.num_points3D > 15:
            Rr, Cr = from_image(im)
            rows.append(idx[im.name]); R2.append(Rr); C2.append(Cr)
    o = np.argsort(rows)
    rows = np.array(rows)[o]; R2 = np.array(R2)[o]; C2 = np.array(C2)[o]
    # 기존 경로에 닮음 변환 (번들 조정은 전체 위치·크기가 떠다닐 수 있음)
    s, R, t = align_rt(R2, C2, Rc2w[rows], C[rows])
    C2 = s * C2 @ R.T + t; R2 = np.einsum("ij,sjk->sik", R, R2)
    X3 = np.array([p.xyz for p in rec.points3D.values()]); RGB = np.array([p.color for p in rec.points3D.values()])
    X3 = s * X3 @ R.T + t if len(X3) else np.zeros((0, 3))
    dC = np.linalg.norm(C2 - C[rows], axis=1)
    dA = np.degrees(np.arccos(np.clip((np.einsum("sij,sij->s", R2, Rc2w[rows]) - 1) / 2, -1, 1)))
    log(f"다듬은 사진 {len(rows)}/{len(names)}장: 기존 자세에서 바뀐 양 위치 중앙값 {np.median(dC) * 100:.1f} cm (90% {np.percentile(dC, 90) * 100:.1f}), "
        f"방향 중앙값 {np.median(dA):.2f}° (90% {np.percentile(dA, 90):.2f}°)")
    return rows, R2, C2, X3, RGB, dC, dA


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--floor", type=int, default=2)
    ap.add_argument("--bucket", type=float, default=0.25, help="이 시간마다 가장 선명한 사진 1장")
    ap.add_argument("--res", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    RUN = os.path.expanduser(a.run)
    os.makedirs(a.out, exist_ok=True)
    t_all = time.time()

    # 지금 자세 (gs_train.py와 같은 계산: 루프 보정 + 지도 좌표)
    P = np.load(f"{RUN}/lingbot/pred.npz", allow_pickle=False)
    ext = P["extrinsic"].astype(np.float64)
    LC = np.load(f"{RUN}/loop/loop_correction.npz")
    Rw = np.einsum("sij,skj->sik", ext[:, :, :3], LC["Rd"])
    G = np.load(f"{RUN}/geo/indoor_final.npz")
    R3 = G["R"] / np.cbrt(np.linalg.det(G["R"]))
    T = np.loadtxt(f"{RUN}/geo/trajectory_final.csv", delimiter=",", skiprows=1)
    FL = np.loadtxt(f"{RUN}/check/floor_labels.csv", delimiter=",", skiprows=1)[:, 2].astype(int)
    Rc2w_all = np.einsum("ij,skj->sik", R3, Rw); Cw_all = T[:, 2:5]; tt = T[:, 1]; kidx = T[:, 0].astype(int)

    cal = json.load(open(f"{RUN}/calibration.json"))["CalibrationInformation"]["Cameras"]
    q = {c["Purpose"]: c for c in cal}["CALIBRATION_CameraPurposePhotoVideo"]["Intrinsics"]["ModelParameters"]
    Kc = np.array([[q[2] * 1920, 0, q[0] * 1920 - 0.5], [0, q[3] * 1440, q[1] * 1440 - 180 - 0.5], [0, 0, 1]])
    distc = np.array([q[4], q[5], q[13], q[12], q[6], q[7], q[8], q[9]])
    MAP = cv2.initUndistortRectifyMap(Kc, distc, None, Kc, (1920, 1080), cv2.CV_32FC1)
    W, H = int(round(1920 * a.res)), int(round(1080 * a.res))
    K = np.array([[Kc[0, 0] * a.res, 0, (Kc[0, 2] + 0.5) * a.res - 0.5], [0, Kc[1, 1] * a.res, (Kc[1, 2] + 0.5) * a.res - 0.5], [0, 0, 1]])

    rows = np.flatnonzero(FL == a.floor)
    rows = np.array([r for r in rows if os.path.exists(f"{RUN}/color/{kidx[r]:05d}.jpg")])
    IMD = f"{a.out}/images"
    shutil.rmtree(IMD, ignore_errors=True); os.makedirs(IMD)
    b = np.floor((tt[rows] - tt[rows[0]]) / a.bucket).astype(int)
    pick, sharp = [], []
    for g in np.unique(b):
        best, bv = None, -1
        for r in rows[b == g]:
            v = cv2.Laplacian(cv2.resize(cv2.imread(f"{RUN}/color/{kidx[r]:05d}.jpg", cv2.IMREAD_GRAYSCALE), (480, 270)), cv2.CV_64F).var()
            if v > bv:
                best, bv = r, v
        pick.append(best); sharp.append(bv)
    sharp = np.array(sharp)
    pick = [p for p, s_ in zip(pick, sharp) if s_ >= np.percentile(sharp, 10) * 0.5]
    names = []
    for r in pick:
        im = cv2.remap(cv2.imread(f"{RUN}/color/{kidx[r]:05d}.jpg"), MAP[0], MAP[1], cv2.INTER_LINEAR)
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        n = f"{kidx[r]:05d}.jpg"; cv2.imwrite(f"{IMD}/{n}", im, [cv2.IMWRITE_JPEG_QUALITY, 95]); names.append(n)
    pick = np.array(pick)
    log(f"{os.path.basename(os.path.normpath(RUN))} {a.floor}층: 프레임 {len(rows)}장 → {a.bucket:g}초마다 가장 선명한 사진 {len(pick)}장 ({W}x{H})")

    rr, R2, C2, X3, RGB, dC, dA = refine(IMD, names, K, W, H, Rc2w_all[pick], Cw_all[pick], tt[pick], a.out)
    np.savez(f"{a.out}/poses.npz", rows=pick[rr], Rc2w=R2, C=C2, K=K, W=W, H=H, pts=X3.astype(np.float32),
             rgb=RGB.astype(np.uint8) if len(RGB) else np.zeros((0, 3), np.uint8), scale=1.0, err=dC)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(tt[pick[rr]], dC * 100, ".", ms=2); ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("position change (cm)")
    ax[1].plot(tt[pick[rr]], dA, ".", ms=2); ax[1].set_xlabel("time (s)"); ax[1].set_ylabel("rotation change (deg)")
    plt.tight_layout(); plt.savefig(f"{a.out}/change.png", dpi=80)
    log(f"끝 ({(time.time() - t_all) / 60:.1f}분): {a.out}/poses.npz")
    open(f"{a.out}/report.txt", "w").write("\n".join(LOG) + "\n")
