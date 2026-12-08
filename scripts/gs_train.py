"""2호관 한 층을 가우시안 스플래팅으로 학습 → 찍지 않은 위치(복도 중앙 축)에서 보기 + 시점 고르기 방식 비교 (교수님 2단계)

같은 층, 같은 시험 사진으로 학습 사진 세트만 바꿔서 비교
  ours      : 시점 고르기(in_views.py) 결과 views_ours.json 중 이 층
  uniform2m : 경로 2 m 간격 views_uniform_2m.json 중 이 층
  uniform1m : 경로 1 m 간격 (우리 방식의 약 2배 사진)
시험 사진: 이 층 LingBot 프레임 5장마다 하나 중 어느 세트의 학습 사진과도 --test_gap초 이상 떨어진 것 (모든 세트 공통)
평가: PSNR·SSIM (그대로 / 밝기 보정 후: 시험 사진마다 색 3x4 맞춤 — Femto 자동 노출 때문)

입력 (RUN = 02_runs/in1_femto 등)
  RUN/lingbot/pred.npz (extrinsic, frame_paths), RUN/loop/loop_correction.npz, RUN/geo/indoor_final.npz,
  RUN/geo/trajectory_final.csv, RUN/check/floor_labels.csv, RUN/calibration.json
  03_merged_in/indoor_enu.ply (처음 가우시안 위치·색), 05_views/views_*.json, 05_views/plans.npz (복도 중앙 축)
결과 (--out): <세트>/gaussians.ply (3DGS 표준 형식), <세트>/test_*.jpg, <세트>/cams.pt (학습 사진 자세·밝기·흔들림 보정),
             report.txt, metrics.json, axis_<세트>.mp4 (복도 중앙 축을 따라 한 방향으로 걷는 영상), axis_frames.jpg (그 영상 9장),
             axis_compare.jpg (찍은 위치 vs 중앙 축)
흔들림 모델 (--blur K): 사진마다 노출 동안 카메라 움직임 v(6)를 배워서, 가상 시점 K개를 그려 평균한 것을 흔들린 사진과 비교
  → 가우시안 자체는 선명하게 남음 (BAD-Gaussians와 같은 생각, 처음 v는 앞뒤 프레임 자세에서)
"""
import argparse, json, math, os, sys, time
import numpy as np
import cv2
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_io import read_ply  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--floor", type=int, default=2)
ap.add_argument("--views", required=True, help="05_views 폴더")
ap.add_argument("--merged", required=True, help="03_merged_in 폴더")
ap.add_argument("--out", required=True)
ap.add_argument("--sets", default="ours,uniform2m,uniform1m")
ap.add_argument("--edge_s", type=float, default=0.0, help="층 구간 시작·끝(계단 쪽) 이 시간(초)은 뺌 — 그 근처는 높이를 층 높이로 고정해서 자세가 틀림")
ap.add_argument("--keep_people", action="store_true", help="사람 지우기 끄기 (기본: RUN/seg 라벨의 사람 픽셀은 학습·평가에서 뺌)")
ap.add_argument("--poses", default=None, help="gs_colmap.py의 poses.npz: 그 사진들만 쓰고 자세를 COLMAP 것으로")
ap.add_argument("--pose_src", default="colmap", choices=["colmap", "ours"], help="--poses 사진들에 어떤 자세를 쓸지 (ours = 같은 사진, 기존 자세: 공정 비교)")
ap.add_argument("--dense", action="store_true", help="세트 비교 대신 품질 최대: 층 프레임 전부(2장마다)로 학습, 8장마다 1장은 시험")
ap.add_argument("--test_gap", type=float, default=0.4, help="시험 사진은 학습 사진과 이 시간(초) 이상 떨어진 것만")
ap.add_argument("--steps", type=int, default=7000)
ap.add_argument("--res", type=float, default=0.5, help="1080p 대비 크기 (0.5 = 960x540)")
ap.add_argument("--init_vox", type=float, default=0.04)
ap.add_argument("--floor_h", type=float, default=4.0)
ap.add_argument("--cam_h", type=float, default=1.5)
ap.add_argument("--box", type=float, nargs=4, default=None, help="E0 E1 N0 N1 로 영역 제한 (기본: 층 전체)")
ap.add_argument("--video_m", type=float, default=0, help="복도 축 영상 길이 제한(m), 0 = 층 경로 전체")
ap.add_argument("--depth_w", type=float, default=0.2, help="Femto 깊이 손실 가중치 (0 = 안 씀)")
ap.add_argument("--pose_lr", type=float, default=1e-4, help="학습 사진 자세 미세 보정 학습률 (0 = 안 함)")
ap.add_argument("--sharp", type=float, default=0.0, help="흔들린 사진 빼기: 선명도(라플라시안 분산)가 앞뒤 15장 중앙값의 이 비율보다 낮으면 뺌 (0 = 안 함, 예: 0.6)")
ap.add_argument("--tto", type=int, default=100, help="시험 사진마다 자세·밝기 맞추는 반복 수 (가우시안은 고정)")
ap.add_argument("--blur", type=int, default=0, help="흔들림(모션 블러) 모델: 셔터가 열린 동안의 카메라 움직임을 가상 시점 이 수만큼 그려 평균해서 흔들린 사진과 비교 (0 = 안 함, 예: 4)")
ap.add_argument("--exp_s", type=float, default=0.04, help="흔들림 모델: 처음 노출 시간 추정(초) — 앞뒤 프레임 자세로 구한 속도 x 이 값이 처음 흔들림 크기")
ap.add_argument("--vel_lr", type=float, default=3e-4, help="흔들림 모델: 사진마다 흔들림(속도) 학습률")
ap.add_argument("--needle", type=float, default=0.0, help="바늘 모양 가우시안 벌점 (가장 긴 축이 두 번째 축의 6배 넘으면, 0 = 안 함, 예: 0.1)")
ap.add_argument("--absgrad", action="store_true", help="AbsGS 쪼개기: 흐릿하게 넓게 퍼진 가우시안을 더 잘 쪼갬")
ap.add_argument("--sh", type=int, default=1, help="색의 보는 방향 의존(구면 조화) 차수: 1 (기본) / 3 (반짝이는 바닥·유리 반사를 더 담음)")
ap.add_argument("--every", type=int, default=2, help="--dense 학습 세트: 시험 아닌 프레임 몇 장마다 하나 (1 = 전부)")
ap.add_argument("--rs", action="store_true", help="롤링 셔터 모델: 화면 줄마다 찍힌 시각이 달라 자세가 조금씩 다름 → 가상 시점 K개를 줄 위치에 따라 섞음 (흔들림 모델 대신)")
ap.add_argument("--tto_blur", type=int, default=1, help="평가 때 흔들림까지 맞춘 점수·학습 사진 점수도 계산 (0 = 자세·밝기만, 빠름)")
ap.add_argument("--no_video", action="store_true", help="복도 중앙 축 영상·axis_compare 안 만듦 (세트 비교만 빠르게)")
ap.add_argument("--show_views", action="store_true", help="1단계에서 고른 시점(구간 안)을 3DGS로 다듬어 그림: 복도 가운데 + 건물 축 방향, 갈림길·막다른 끝은 열린 방향마다 → views_ours/, views_ours.jpg, nodes_ours.jpg")
ap.add_argument("--views_only", action="store_true", help="학습해 둔 모델로 --show_views만 (평가·영상 건너뜀)")
ap.add_argument("--axis_m", type=float, default=0, help="복도 중앙 축 영상을 이 길이(m)까지만 (0 = 한 방향 전부)")
ap.add_argument("--near_node", type=float, default=3.0, help="시험 사진 나누기: 갈림길·코너·막다른 끝·계단 입구에서 이 거리(m) 안 = 노드 근처")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda"
t_all = time.time()
LOG = []


def log(s):
    print(s, flush=True); LOG.append(s)


def FH(f):
    return (f - 1) * a.floor_h if f > 0 else f * a.floor_h


RUN = os.path.expanduser(a.run)
name = os.path.basename(os.path.normpath(RUN))

# ---------- 카메라 (ENU, OpenCV: x 오른쪽, y 아래, z 앞)
P = np.load(f"{RUN}/lingbot/pred.npz", allow_pickle=False)
ext = P["extrinsic"].astype(np.float64)
paths = [str(x) for x in P["frame_paths"]]
LC = np.load(f"{RUN}/loop/loop_correction.npz")
Rw = np.einsum("sij,skj->sik", ext[:, :, :3], LC["Rd"])           # W2C 회전 (루프·수평 보정 후)
G = np.load(f"{RUN}/geo/indoor_final.npz")
R3 = G["R"] / np.cbrt(np.linalg.det(G["R"]))
T = np.loadtxt(f"{RUN}/geo/trajectory_final.csv", delimiter=",", skiprows=1)
FL = np.loadtxt(f"{RUN}/check/floor_labels.csv", delimiter=",", skiprows=1)[:, 2].astype(int)
S = len(T)
assert len(Rw) == S == len(FL), (len(Rw), S, len(FL))
Rc2w = np.einsum("ij,skj->sik", R3, Rw)                               # 카메라 → ENU 회전
Cw = T[:, 2:5]
tt = T[:, 1]
kidx = T[:, 0].astype(int)


def resolve(p):
    if os.path.exists(p):
        return p
    q = os.path.join(RUN, "color", os.path.basename(p))
    return q


# Femto 컬러 1080p 보정값 (scale_and_ply.py와 같은 계산)
cal = json.load(open(f"{RUN}/calibration.json"))["CalibrationInformation"]["Cameras"]
cam = {c["Purpose"]: c for c in cal}
q = cam["CALIBRATION_CameraPurposePhotoVideo"]["Intrinsics"]["ModelParameters"]
Kc = np.array([[q[2] * 1920, 0, q[0] * 1920 - 0.5], [0, q[3] * 1440, q[1] * 1440 - 180 - 0.5], [0, 0, 1]])
distc = np.array([q[4], q[5], q[13], q[12], q[6], q[7], q[8], q[9]])
Wd, Hd = int(round(1920 * a.res)), int(round(1080 * a.res))
K = np.array([[Kc[0, 0] * a.res, 0, (Kc[0, 2] + 0.5) * a.res - 0.5],
              [0, Kc[1, 1] * a.res, (Kc[1, 2] + 0.5) * a.res - 0.5], [0, 0, 1]])
MAP = cv2.initUndistortRectifyMap(Kc, distc, None, Kc, (1920, 1080), cv2.CV_32FC1)
# 왜곡 편 뒤 원래 사진 밖에서 온 픽셀(검은 테두리) — 학습·평가에서 뺌 (12/8: 이 테두리가 점수를 20 dB 근처로 묶고, 가장자리 검은 얼룩을 만들었음)
_v = cv2.remap(np.full((1080, 1920), 255, np.uint8), MAP[0], MAP[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
_v = cv2.resize(_v, (Wd, Hd), interpolation=cv2.INTER_AREA) >= 254
VALID_NP = cv2.erode(_v.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

# Femto 깊이 → (왜곡 편) 컬러 사진 좌표의 희소 깊이 지도 (scale_and_ply.py femto_in_color와 같은 계산)
qd = cam["CALIBRATION_CameraPurposeDepth"]["Intrinsics"]["ModelParameters"]
Kdp = np.array([[qd[2] * 512, 0, qd[0] * 512 - 96 - 0.5], [0, qd[3] * 512, qd[1] * 512 - 112 - 0.5], [0, 0, 1]])
distd = np.array([qd[4], qd[5], qd[13], qd[12], qd[6], qd[7], qd[8], qd[9]])
rt = cam["CALIBRATION_CameraPurposePhotoVideo"]["Rt"]
R_dc = np.array(rt["Rotation"], dtype=np.float64).reshape(3, 3); t_dc = np.array(rt["Translation"], dtype=np.float64)
du, dv = np.meshgrid(np.arange(320), np.arange(288))
NORM = cv2.undistortPoints(np.stack([du, dv], -1).reshape(-1, 1, 2).astype(np.float64), Kdp, distd).reshape(288, 320, 2)
CT = np.loadtxt(f"{RUN}/color_ts.csv", delimiter=",", ndmin=1)
DT = np.loadtxt(f"{RUN}/depth_ts.csv", delimiter=",", ndmin=1)[:len(os.listdir(f"{RUN}/depth"))]


def load_depth(i):
    k = int(os.path.splitext(os.path.basename(paths[i]))[0])
    j = int(np.argmin(np.abs(DT - CT[k])))
    if abs(DT[j] - CT[k]) > 0.02:
        return None
    d16 = cv2.imread(f"{RUN}/depth/{j:05d}.png", cv2.IMREAD_UNCHANGED)
    if d16 is None:
        return None
    d = d16.astype(np.float64) / 1000.0
    nb = cv2.boxFilter((d16 > 0).astype(np.float32), -1, (3, 3), normalize=False)
    med = cv2.medianBlur(d16, 3).astype(np.float64) / 1000.0
    m = (d >= 0.5) & (d <= 5.0) & (nb >= 5) & (np.abs(d - med) <= 0.05 * d)
    if m.sum() < 100:
        return None
    z = d[m]
    Xc = np.stack([NORM[..., 0][m] * z, NORM[..., 1][m] * z, z], -1) @ R_dc.T + t_dc
    Xc = Xc[Xc[:, 2] > 0.1]
    uv = Xc @ Kc.T; uv = uv[:, :2] / uv[:, 2:]
    u = np.round((uv[:, 0] + 0.5) * a.res - 0.5).astype(int); v_ = np.round((uv[:, 1] + 0.5) * a.res - 0.5).astype(int)
    ok = (u >= 0) & (u < Wd) & (v_ >= 0) & (v_ < Hd)
    D = np.full((Hd, Wd), np.inf, np.float32)
    np.minimum.at(D, (v_[ok], u[ok]), Xc[ok, 2].astype(np.float32))
    D[~np.isfinite(D)] = 0
    return D


def load_img(i):
    im = cv2.imread(resolve(paths[i]))
    im = cv2.remap(im, MAP[0], MAP[1], cv2.INTER_LINEAR)
    im = cv2.resize(im, (Wd, Hd), interpolation=cv2.INTER_AREA)
    return im[:, :, ::-1].copy()


def viewmat(Rcw, C):
    V = np.eye(4)
    V[:3, :3] = Rcw.T
    V[:3, 3] = -Rcw.T @ C
    return V


def vel0(i):
    """흔들림 처음값: 앞뒤 프레임 자세 차이 / 시간 x 노출 시간 → 카메라 좌표 [회전 축각 3, 이동 3]
    (0에서 시작하면 앞뒤 대칭이라 기울기가 0 — 그래서 실제 움직임 방향으로 시작)"""
    j0, j1 = max(i - 1, 0), min(i + 1, len(tt) - 1)
    if FL[j0] != FL[i]:
        j0 = i
    if FL[j1] != FL[i]:
        j1 = i
    dt = tt[j1] - tt[j0]
    if j1 == j0 or dt <= 1e-3:
        return np.zeros(6)
    Rel = viewmat(Rc2w0[j1], Cw0[j1]) @ np.linalg.inv(viewmat(Rc2w0[j0], Cw0[j0]))
    w_, _ = cv2.Rodrigues(Rel[:3, :3])
    v_ = np.r_[w_.ravel(), Rel[:3, 3]] * (a.exp_s / dt)
    if not np.all(np.isfinite(v_)) or np.linalg.norm(v_[3:]) > 0.2 or np.linalg.norm(v_[:3]) > 0.1:
        return np.zeros(6)
    return v_


# ---------- 층 프레임, 학습 세트, 시험 세트
onf = np.flatnonzero(FL == a.floor)
Rc2w0, Cw0 = Rc2w.copy(), Cw.copy()      # 시간 순서로 이어진 원래 자세 (흔들림 속도 처음값용 — COLMAP 자세는 몇 장 건너뛰어서)
PZ = None
if a.poses:
    PZ = np.load(a.poses)
    if a.pose_src == "colmap":
        Rc2w = Rc2w.copy(); Cw = Cw.copy()
        Rc2w[PZ["rows"]] = PZ["Rc2w"]; Cw[PZ["rows"]] = PZ["C"]
    onf = np.intersect1d(onf, PZ["rows"])
    log(f"자세: {a.poses} 의 사진 {len(onf)}장만, 자세는 {'COLMAP' if a.pose_src == 'colmap' else '기존(LingBot)'}")
if a.edge_s > 0:
    edge = np.flatnonzero(np.diff((FL == a.floor).astype(int)) != 0)
    keep = np.ones(len(onf), bool)
    for e_ in edge:
        keep &= np.abs(tt[onf] - tt[e_]) > a.edge_s
    log(f"층 구간 끝 {a.edge_s:g}초 뺌: 프레임 {len(onf)} → {keep.sum()}")
    onf = onf[keep]
if a.box:
    e0, e1, n0, n1 = a.box
    onf = onf[(Cw[onf, 0] >= e0) & (Cw[onf, 0] <= e1) & (Cw[onf, 1] >= n0) & (Cw[onf, 1] <= n1)]
if a.sharp > 0:
    from scipy.ndimage import median_filter
    lv = np.array([cv2.Laplacian(cv2.resize(cv2.imread(resolve(paths[i]), cv2.IMREAD_GRAYSCALE), (480, 270),
                                            interpolation=cv2.INTER_AREA), cv2.CV_32F).var() for i in onf])
    keep = lv >= a.sharp * median_filter(lv, 15, mode="nearest")
    log(f"흔들린 사진 뺌 (선명도 < 주변 중앙값 x{a.sharp:g}): 프레임 {len(onf)} → {keep.sum()}")
    onf = onf[keep]
assert len(onf), "이 층(영역)에 프레임이 없음"
k2row = {k: r for r, k in enumerate(kidx)}


def from_json(fn):
    J = json.load(open(f"{a.views}/{fn}"))
    rows = [k2row[v["idx"]] for v in J if v["run"] == name and v["floor"] == a.floor and v["idx"] in k2row]
    return sorted(set(r for r in rows if r in set(onf.tolist())))


SETS = {}
for sname in ([] if a.dense else a.sets.split(",")):
    if sname == "ours":
        SETS[sname] = from_json("views_ours.json")
    elif sname.startswith("uniform"):
        SETS[sname] = from_json(f"views_uniform_{sname[7:]}.json")
if a.dense:
    test = [int(i) for i in onf[4::8]]
    ts_ = set(test)
    SETS["dense"] = [int(i) for i in onf if int(i) not in ts_][::a.every]
    train_all = SETS["dense"]
else:
    train_all = sorted(set().union(*[set(v) for v in SETS.values()]))
    tr_t = tt[train_all]
    test = [int(i) for i in onf[::5] if np.abs(tr_t - tt[i]).min() >= a.test_gap]
assert len(test) >= 10, f"시험 사진이 {len(test)}장뿐 — --test_gap을 줄이세요"
log(f"{name} {a.floor}층: 프레임 {len(onf)}장, 학습 세트 " + ", ".join(f"{k} {len(v)}장" for k, v in SETS.items())
    + f", 시험 {len(test)}장 ({'8장마다 1장, 학습에서 뺌' if a.dense else f'학습 사진과 {a.test_gap:g}초 이상 떨어진 것'}), 해상도 {Wd}x{Hd}")

# ---------- 처음 가우시안: 합친 점구름에서 이 층만
v = read_ply(f"{a.merged}/indoor_enu.ply")
X = np.stack([v["x"], v["y"], v["z"]], 1)
zf = FH(a.floor)
lo_ = Cw[onf].min(0) - 8; hi_ = Cw[onf].max(0) + 8
m = (X[:, 2] > zf - 1.7) & (X[:, 2] < zf + 2.6) & (X[:, 0] > lo_[0]) & (X[:, 0] < hi_[0]) & (X[:, 1] > lo_[1]) & (X[:, 1] < hi_[1])
X = X[m]; RGB = np.stack([v["r"], v["g"], v["b"]], 1)[m].astype(np.float32) / 255
del v
key = np.floor(X / a.init_vox).astype(np.int64)
_, first = np.unique(key, axis=0, return_index=True)
X0, C0 = X[first].astype(np.float32), RGB[first]
if PZ is not None and a.pose_src == "colmap" and len(PZ["pts"]):
    X0 = np.vstack([X0, PZ["pts"].astype(np.float32)]); C0 = np.vstack([C0, PZ["rgb"].astype(np.float32) / 255])
log(f"처음 가우시안: 층 점 {len(X):,}개 → {a.init_vox * 100:.0f} cm로 줄여 {len(X0):,}개")
del X, RGB
from scipy.spatial import cKDTree  # noqa: E402
d3, _ = cKDTree(X0).query(X0, k=4)
s0 = np.clip(d3[:, 1:].mean(1), 0.005, 0.3).astype(np.float32)

# 학습·시험 사진 읽기 (GPU에 uint8로)
need = sorted(set(train_all) | set(test))
t0 = time.time()
IMG = {i: torch.from_numpy(load_img(i)).to(dev) for i in need}

# 사람 가리개: seg_label.py 라벨(ADE20K)의 person → 렌즈 왜곡 편 뒤 학습 크기로, 조금 넓힘
PM = {}
if not a.keep_people and os.path.exists(f"{RUN}/seg/labels.json"):
    LJ = json.load(open(f"{RUN}/seg/labels.json"))
    pid = [int(k) for k, d in LJ.items() if str(d.get("name", d) if isinstance(d, dict) else d).lower().startswith("person")]
    ker = np.ones((9, 9), np.uint8)
    for i in need:
        sp = f"{RUN}/seg/{os.path.splitext(os.path.basename(paths[i]))[0]}.png"
        if not os.path.exists(sp):
            continue
        lab = cv2.imread(sp, cv2.IMREAD_UNCHANGED)
        m = np.isin(lab, pid).astype(np.uint8) * 255
        if m.max() == 0:
            continue
        m = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
        m = cv2.remap(m, MAP[0], MAP[1], cv2.INTER_NEAREST)
        m = cv2.dilate(cv2.resize(m, (Wd, Hd), interpolation=cv2.INTER_NEAREST), ker) > 0
        PM[i] = torch.from_numpy(m).to(dev)
    log(f"사람 지우기: 라벨 {pid}, 사람이 찍힌 사진 {len(PM)}/{len(need)}장 (그 픽셀은 학습·평가에서 뺌)")


# 1단계 검증용: 시험 사진을 '노드 근처'(갈림길·코너·끝·계단 입구) / '직선 복도'로 나누고, 관심 대상(문·창문·간판·게시판·포스터·그림) 픽셀만 점수도
INTEREST = ("door", "windowpane", "window", "bulletin board", "blackboard", "signboard", "painting", "poster", "screen")   # in_views.py INT_KEYS와 같음
IM = {}
NEAR = set()
if not a.dense:
    if os.path.exists(f"{RUN}/seg/labels.json"):
        LJ2 = json.load(open(f"{RUN}/seg/labels.json"))
        def _nm(d):
            return str(d.get("name", d) if isinstance(d, dict) else d).lower()
        iid = [int(k) for k, d in LJ2.items() if any(kk in _nm(d) for kk in INTEREST)]
        for i in test:
            sp = f"{RUN}/seg/{os.path.splitext(os.path.basename(paths[i]))[0]}.png"
            if not os.path.exists(sp):
                continue
            lab = cv2.imread(sp, cv2.IMREAD_UNCHANGED)
            m = np.isin(lab, iid).astype(np.uint8) * 255
            m = cv2.resize(m, (1920, 1080), interpolation=cv2.INTER_NEAREST)
            m = cv2.remap(m, MAP[0], MAP[1], cv2.INTER_NEAREST)
            m = cv2.resize(m, (Wd, Hd), interpolation=cv2.INTER_NEAREST) > 0
            if m.mean() >= 0.02:
                IM[i] = torch.from_numpy(m).to(dev)
        log(f"관심 대상 픽셀 점수: 라벨 {len(iid)}개, 관심 대상이 2% 넘게 보이는 시험 사진 {len(IM)}/{len(test)}장")
    if os.path.exists(f"{a.views}/nodes.json"):
        ND = np.array([[n["E"], n["N"]] for n in json.load(open(f"{a.views}/nodes.json")) if n["floor"] == a.floor])
        if len(ND):
            NEAR = {i for i in test if np.min(np.linalg.norm(ND - Cw[i, :2], axis=1)) <= a.near_node}
        log(f"노드 근처 시험 사진 ({a.near_node:g} m 안): {len(NEAR)}/{len(test)}장 (이 층 노드 {len(ND)}개)")


BAD = torch.from_numpy(~VALID_NP).to(dev)
log(f"왜곡 편 검은 테두리 (학습·평가에서 뺌): 화면의 {BAD.float().mean() * 100:.1f}%")


def gt_of(i, pred):
    """정답 사진 (사람·검은 테두리 픽셀은 예측값으로 바꿔 손실·점수에서 빠지게)"""
    gt = IMG[i].float() / 255
    gt = torch.where(BAD[..., None], pred.detach(), gt)
    if i in PM:
        gt = torch.where(PM[i][..., None], pred.detach(), gt)
    return gt
DEP = {}
if a.depth_w > 0:
    for i in train_all:
        d_ = load_depth(i)
        if d_ is not None:
            DEP[i] = torch.from_numpy(d_).to(dev)
    log(f"Femto 깊이: 학습 사진 {len(train_all)}장 중 {len(DEP)}장 (사진당 유효 픽셀 중앙값 "
        f"{int(np.median([float((v_ > 0).sum()) for v_ in DEP.values()])) if DEP else 0:,})")
VM = {i: torch.tensor(viewmat(Rc2w[i], Cw[i]), dtype=torch.float32, device=dev) for i in need}
Kt = torch.tensor(K, dtype=torch.float32, device=dev)
log(f"사진 {len(need)}장 읽음 ({time.time() - t0:.0f}초)")

# 자세 확인: 점을 첫 학습 사진에 찍어 봄
i0 = SETS[list(SETS)[0]][len(SETS[list(SETS)[0]]) // 2]
Vc = (X0 - Cw[i0]) @ Rc2w[i0]
ok = Vc[:, 2] > 0.3
uv = (Vc[ok] @ K.T); uv = uv[:, :2] / uv[:, 2:]
im = IMG[i0].cpu().numpy()[:, :, ::-1].copy()
inb = (uv[:, 0] >= 0) & (uv[:, 0] < Wd) & (uv[:, 1] >= 0) & (uv[:, 1] < Hd)
sel = np.flatnonzero(inb)[:: max(1, inb.sum() // 20000)]
ov = im.copy()
for (x_, y_), c_ in zip(uv[sel].astype(int), (C0[ok][sel] * 255).astype(int)):
    cv2.circle(ov, (x_, y_), 1, (int(c_[2]), int(c_[1]), int(c_[0])), -1)
cv2.imwrite(f"{a.out}/pose_check.jpg", np.hstack([im, ov]))

from gsplat import rasterization  # noqa: E402
from gsplat.strategy import DefaultStrategy  # noqa: E402


def ssim_t(x, y):
    """x, y: [1,3,H,W] 0~1"""
    g = torch.exp(-((torch.arange(11, device=x.device) - 5) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None]).expand(3, 1, 11, 11)
    mu1 = F.conv2d(x, w, padding=5, groups=3); mu2 = F.conv2d(y, w, padding=5, groups=3)
    s11 = F.conv2d(x * x, w, padding=5, groups=3) - mu1 ** 2
    s22 = F.conv2d(y * y, w, padding=5, groups=3) - mu2 ** 2
    s12 = F.conv2d(x * y, w, padding=5, groups=3) - mu1 * mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2))).mean()


SH0 = 0.28209479177387814


def render_multi(pr, Vs, sh_deg, w=Wd, h=Hd, Km=None, mode="RGB"):
    """Vs: [C,4,4] 여러 시점을 한 번에 → 그림 [C,H,W,3] (+ 깊이 [C,H,W])"""
    cols = torch.cat([pr["sh0"], pr["shN"]], 1)
    Km_ = (Kt if Km is None else Km)[None].repeat(len(Vs), 1, 1)
    img, alpha, info = rasterization(pr["means"], F.normalize(pr["quats"], dim=-1), torch.exp(pr["scales"]),
                                     torch.sigmoid(pr["opacities"]), cols, Vs, Km_,
                                     w, h, sh_degree=sh_deg, packed=False, near_plane=0.05, far_plane=60.0, render_mode=mode,
                                     absgrad=a.absgrad)
    if mode == "RGB+ED":
        return img[..., :3].clamp(0, 1), img[..., 3], info
    return img.clamp(0, 1), info


def render(pr, V, sh_deg, w=Wd, h=Hd, Km=None, mode="RGB"):
    out = render_multi(pr, V[None], sh_deg, w, h, Km, mode)
    if mode == "RGB+ED":
        return out[0][0], out[1][0], out[2]
    return out[0][0], out[1]


BLUR_K = a.blur if a.blur > 1 else 4                     # 가상 시점 수 (흔들림 모델 안 쓴 모델도 평가 때는 4개로 맞춤)
SK = torch.linspace(-0.5, 0.5, BLUR_K)                   # 노출 시작~끝 (가운데가 사진 시각)


def shd(pr):
    """학습한 가우시안의 SH 차수"""
    return int(round(math.sqrt(pr["shN"].shape[1] + 1))) - 1


RSW = torch.clamp(1 - (torch.linspace(-0.5, 0.5, Hd)[None] - SK[:, None]).abs() * (BLUR_K - 1), min=0)   # [K,H] 줄마다 가상 시점 섞는 비율
RSW = (RSW / RSW.sum(0, keepdim=True)).to(dev)


def compose(imgs):
    """가상 시점 K개 → 한 장: 흔들림 = 평균, 롤링 셔터 = 줄 위치에 따라 이웃 시점 섞기"""
    if a.rs:
        return (RSW[:, :, None, None] * imgs).sum(0)
    return imgs.mean(0)


def blur_views(V, d, v):
    """사진 자세 V에 보정 d, 노출 동안 움직임 v → 가상 시점들 [K,4,4]"""
    return torch.stack([se3(d + float(s) * v) @ V for s in SK])


def se3(d):
    """d: [6] (회전 축각, 이동) → 4x4, 카메라 좌표에서 작은 보정"""
    w_, t_ = d[:3], d[3:]
    Wm = torch.zeros(3, 3, device=d.device)
    Wm[0, 1], Wm[0, 2], Wm[1, 2] = -w_[2], w_[1], -w_[0]
    Wm = Wm - Wm.T
    M = torch.eye(4, device=d.device)
    M = M.index_put((torch.arange(3, device=d.device)[:, None], torch.arange(3, device=d.device)[None]), torch.matrix_exp(Wm))
    M = M.index_put((torch.arange(3, device=d.device), torch.full((3,), 3, device=d.device)), t_)
    return M


def expose(img, e):
    """사진마다 밝기·색 (3x3 + 더하기), e: [12], 0이면 그대로"""
    A = torch.eye(3, device=img.device) + e[:9].view(3, 3)
    return (img @ A.T + e[9:]).clamp(0, 1)


def write_3dgs_ply(fn, pr):
    xyz = pr["means"].detach().cpu().numpy()
    f_dc = pr["sh0"].detach().cpu().numpy().reshape(len(xyz), -1)
    f_rest = pr["shN"].detach().cpu().numpy().transpose(0, 2, 1).reshape(len(xyz), -1)
    op = pr["opacities"].detach().cpu().numpy()[:, None]
    sc = pr["scales"].detach().cpu().numpy()
    rot = F.normalize(pr["quats"].detach(), dim=-1).cpu().numpy()
    cols = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(f_dc.shape[1])] + \
        [f"f_rest_{i}" for i in range(f_rest.shape[1])] + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    arr = np.concatenate([xyz, np.zeros_like(xyz), f_dc, f_rest, op, sc, rot], 1).astype("<f4")
    with open(fn, "wb") as fh:
        fh.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(xyz)
                  + "".join(f"property float {c}\n" for c in cols) + "end_header\n").encode())
        fh.write(arr.tobytes())


def color_fit(pred, gt):
    """시험 사진마다 밝기·색 3x4 맞춤 (자동 노출 차이 빼기)"""
    p3 = pred.reshape(-1, 3)
    A = torch.cat([p3, torch.ones(len(p3), 1, device=p3.device)], 1)
    M = torch.linalg.lstsq(A, gt.reshape(-1, 3)).solution
    return (A @ M).reshape(pred.shape).clamp(0, 1)


def train(sname, rows):
    torch.manual_seed(0); np.random.seed(0)
    os.makedirs(f"{a.out}/{sname}", exist_ok=True)
    ck = f"{a.out}/{sname}/params.pt"
    if os.path.exists(ck):                       # 이미 학습한 세트는 다시 안 함 (평가만)
        sd = torch.load(ck, map_location=dev)
        pr = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in sd.items()})
        log(f"  [{sname}] 학습해 둔 것 불러옴: 가우시안 {len(pr['means']):,}개")
        if a.views_only:
            for p_ in pr.values():
                p_.requires_grad_(False)
            return None, pr
        return evaluate(sname, rows, pr, 0.0)
    N = len(X0)
    shN_dim = (a.sh + 1) ** 2 - 1   # SH a.sh차
    pr = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(X0, device=dev)),
        "scales": torch.nn.Parameter(torch.log(torch.tensor(s0, device=dev))[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(N, 1)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.1, device=dev))),
        "sh0": torch.nn.Parameter(((torch.tensor(C0, device=dev) - 0.5) / SH0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(N, shN_dim, 3, device=dev)),
    })
    scene_scale = 10.0
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    opt = {k: torch.optim.Adam([{"params": pr[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in pr}
    sch = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / a.steps))
    stg = DefaultStrategy(refine_stop_iter=int(a.steps * 0.7), reset_every=3000, verbose=False,
                          absgrad=a.absgrad, grow_grad2d=0.0008 if a.absgrad else 0.0002)
    stg.check_sanity(pr, opt)
    st = stg.initialize_state(scene_scale=scene_scale)
    dpose = torch.nn.Parameter(torch.zeros(len(rows), 6, device=dev))      # 학습 사진 자세 미세 보정
    expo = torch.nn.Parameter(torch.zeros(len(rows), 12, device=dev))      # 학습 사진 밝기 (자동 노출)
    vel = torch.nn.Parameter(torch.tensor(np.stack([vel0(i) for i in rows]), dtype=torch.float32, device=dev))  # 노출 동안 움직임
    groups = [{"params": [dpose], "lr": max(a.pose_lr, 1e-12)}, {"params": [expo], "lr": 1e-3}]
    if a.blur > 1 or a.rs:
        groups.append({"params": [vel], "lr": a.vel_lr})
        v_ = vel.detach()
        log(f"  [{sname}] {'롤링 셔터' if a.rs else '흔들림'} 모델: 가상 시점 {BLUR_K}개, 처음 흔들림 중앙값 회전 {torch.rad2deg(v_[:, :3].norm(dim=1)).median():.2f}° "
            f"/ 이동 {v_[:, 3:].norm(dim=1).median() * 100:.1f} cm (노출 {a.exp_s * 1000:.0f} ms 가정)")
    opt_c = torch.optim.Adam(groups)
    t0 = time.time()
    ld_last = 0.0
    zero6 = torch.zeros(6, device=dev)
    for step in range(a.steps):
        n = np.random.randint(len(rows)); i = rows[n]
        gt = IMG[i].float() / 255
        sh_deg = min(a.sh, step // 1000)
        d_ = dpose[n] if a.pose_lr > 0 else zero6
        if a.blur > 1 or a.rs:
            imgs, deps, info = render_multi(pr, blur_views(VM[i], d_, vel[n]), sh_deg, mode="RGB+ED")
            img, dep = compose(imgs), compose(deps[..., None])[..., 0]
        else:
            img, dep, info = render(pr, se3(d_) @ VM[i], sh_deg, mode="RGB+ED")
        stg.step_pre_backward(pr, opt, st, step, info)
        img_e = expose(img, expo[n])
        gt = gt_of(i, img_e)
        l1 = (img_e - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim_t(img_e.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))
        if a.depth_w > 0 and i in DEP:
            gd = DEP[i]; mk = ((gd > 0) & ~BAD) if i not in PM else ((gd > 0) & ~PM[i] & ~BAD)
            ld = ((dep[mk] - gd[mk]).abs() / gd[mk]).mean()
            loss = loss + a.depth_w * ld; ld_last = float(ld.detach())
        loss = loss + 1e-3 * (expo[n] ** 2).sum()
        if a.needle > 0:                      # 바늘 모양(한 축만 긴) 가우시안 벌점 — 새 시점에서 줄무늬가 됨
            ls_ = torch.sort(pr["scales"], dim=1, descending=True).values
            loss = loss + a.needle * F.relu(ls_[:, 0] - ls_[:, 1] - math.log(6.0)).mean()
        loss.backward()
        for o in opt.values():
            o.step(); o.zero_grad(set_to_none=True)
        opt_c.step(); opt_c.zero_grad(set_to_none=True)
        sch.step()
        stg.step_post_backward(pr, opt, st, step, info, packed=False)
        if step % 1000 == 0 or step == a.steps - 1:
            dp = dpose.detach()
            log(f"  [{sname}] {step}/{a.steps} 손실 {loss.item():.4f} (깊이 {ld_last:.3f}), 가우시안 {len(pr['means']):,}개, "
                f"자세 보정 평균 {dp[:, 3:].norm(dim=1).mean() * 100:.1f} cm / {torch.rad2deg(dp[:, :3].norm(dim=1)).mean():.2f}°"
                + (f", 흔들림 중앙값 {torch.rad2deg(vel.detach()[:, :3].norm(dim=1)).median():.2f}°" if a.blur > 1 else "")
                + f" ({time.time() - t0:.0f}초)")
    torch.save({k: v.detach() for k, v in pr.items()}, ck)
    torch.save(dict(rows=rows, dpose=dpose.detach(), expo=expo.detach(), vel=vel.detach(), blur=a.blur), f"{a.out}/{sname}/cams.pt")
    return evaluate(sname, rows, pr, (time.time() - t0) / 60)


def tto(pr, i, blur=False):
    """가우시안은 그대로 두고 이 사진의 자세(6)·밝기(12) [+ 노출 동안 흔들림(6)]만 맞춤 — 사진마다 자세 오차·흔들림 빼기"""
    d = torch.zeros(6, device=dev, requires_grad=True); e = torch.zeros(12, device=dev, requires_grad=True)
    v = torch.tensor(vel0(i), dtype=torch.float32, device=dev).requires_grad_(blur)
    o = torch.optim.Adam([{"params": [d], "lr": 1e-3}, {"params": [e], "lr": 3e-3}] + ([{"params": [v], "lr": 1e-3}] if blur else []))

    def draw():
        if blur:
            im, _ = render_multi(pr, blur_views(VM[i], d, v), shd(pr))
            return expose(compose(im), e)
        im, _ = render(pr, se3(d) @ VM[i], shd(pr))
        return expose(im, e)
    for _ in range(a.tto):
        ie = draw()
        loss = (ie - gt_of(i, ie)).abs().mean()
        o.zero_grad(); loss.backward(); o.step()
    with torch.no_grad():
        return draw(), float(d[3:].norm()), float(torch.rad2deg(d[:3].norm()))


def psnr_of(img, i):
    gt = gt_of(i, img)
    return float(-10 * torch.log10(((img - gt) ** 2).mean())), gt


def evaluate(sname, rows, pr, minutes):
    ps, ss, psc, ssc, pt, st_, mv, pb, ptr = [], [], [], [], [], [], [], [], []
    pim = {}                                                   # 관심 대상 픽셀만 PSNR (자세·밝기 맞춘 뒤)
    emap = torch.zeros(Hd, Wd, device=dev); band = []           # 틀린 곳 지도, 화면 위·가운데·아래 1/3 점수
    for p_ in pr.values():
        p_.requires_grad_(False)
    if a.tto > 0:
        for i in test:
            it, dm, dg = tto(pr, i)
            p_, gt = psnr_of(it, i)
            pt.append(p_); st_.append(float(ssim_t(it.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]))); mv.append((dm, dg))
            er = ((it - gt) ** 2).mean(-1)
            emap += er.sqrt()
            band.append([float(-10 * torch.log10(b_.mean())) for b_ in torch.chunk(er, 3, 0)])
            if i in IM:
                mk = (IM[i] & ~PM[i] if i in PM else IM[i]) & ~BAD
                if int(mk.sum()) > 100:
                    pim[i] = float(-10 * torch.log10(((it - gt)[mk] ** 2).mean()))
            if a.tto_blur:
                pb.append(psnr_of(tto(pr, i, blur=True)[0], i)[0])
        # 학습 사진도 똑같은 방법으로 → 시험과의 차이 = 찍지 않은 시점에서 나빠지는 정도, 학습 사진 점수 자체 = 얼마나 배웠나
        ptr = [psnr_of(tto(pr, i, blur=bool(a.tto_blur))[0], i)[0] for i in rows[::max(1, len(rows) // 30)]]
    with torch.no_grad():
        for n_, i in enumerate(test):
            img, _ = render(pr, VM[i], shd(pr))
            gt = gt_of(i, img)
            mse = ((img - gt) ** 2).mean()
            ps.append(float(-10 * torch.log10(mse))); ss.append(float(ssim_t(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])))
            ic = color_fit(img, gt)
            gt = gt_of(i, ic)
            psc.append(float(-10 * torch.log10(((ic - gt) ** 2).mean())))
            ssc.append(float(ssim_t(ic.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])))
            if n_ % max(1, len(test) // 6) == 0:
                both = torch.cat([gt, img], 1).cpu().numpy()
                cv2.imwrite(f"{a.out}/{sname}/test_{n_:03d}.jpg", (both[:, :, ::-1] * 255).astype(np.uint8))
    # 정답 사진이 흔들려 있으면 잘 그려도 점수가 깎임 → 선명한 시험 사진(위 1/3)만 따로
    lv = np.array([cv2.Laplacian(cv2.cvtColor(IMG[i].cpu().numpy(), cv2.COLOR_RGB2GRAY), cv2.CV_32F).var() for i in test])
    sh = lv >= np.quantile(lv, 2 / 3)
    nan = float("nan")
    ptt = np.array(pt) if pt else np.full(len(test), nan)
    nm_ = np.array([i in NEAR for i in test])
    cat = dict(near=float(ptt[nm_].mean()) if nm_.any() else nan, straight=float(ptt[~nm_].mean()) if (~nm_).any() else nan,
               n_near=int(nm_.sum()), interest=float(np.mean(list(pim.values()))) if pim else nan, n_interest=len(pim),
               per_test_interest={str(k): v for k, v in pim.items()})
    if band:
        bm = np.array(band).mean(0)
        log(f"[{sname}] 자세·밝기 맞춘 뒤 화면 위 1/3 (천장) {bm[0]:.2f} dB / 가운데 (벽·복도 끝) {bm[1]:.2f} dB / 아래 1/3 (바닥) {bm[2]:.2f} dB")
        em = (emap / len(band)).cpu().numpy()
        em8 = cv2.applyColorMap(np.clip(em / max(np.percentile(em, 99), 1e-6) * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.imwrite(f"{a.out}/{sname}/err_map.jpg", em8)
    write_3dgs_ply(f"{a.out}/{sname}/gaussians.ply", pr)
    r = dict(set=sname, n_train=len(rows), n_test=len(test), psnr=float(np.mean(ps)), ssim=float(np.mean(ss)),
             psnr_cc=float(np.mean(psc)), ssim_cc=float(np.mean(ssc)), gaussians=len(pr["means"]),
             minutes=minutes, per_test_psnr_cc=psc,
             psnr_tto=float(np.mean(pt)) if pt else nan, ssim_tto=float(np.mean(st_)) if st_ else nan,
             per_test_psnr_tto=pt, tto_move_cm=float(np.median([m_[0] for m_ in mv]) * 100) if mv else 0.0,
             tto_move_deg=float(np.median([m_[1] for m_ in mv])) if mv else 0.0,
             psnr_ttob=float(np.mean(pb)) if pb else nan, psnr_ttob_sharp=float(np.mean(np.array(pb)[sh])) if pb else nan,
             psnr_ttob_blurry=float(np.mean(np.array(pb)[~sh])) if pb else nan,
             train_ttob=float(np.mean(ptr)) if ptr else nan, per_test_psnr_ttob=pb, per_test_sharpness=lv.tolist(), **cat)
    log(f"[{sname}] 학습 {len(rows)}장 → 시험 {len(test)}장 PSNR {r['psnr']:.2f} dB (밝기 보정 {r['psnr_cc']:.2f}, "
        f"자세·밝기 맞춘 뒤 {r['psnr_tto']:.2f}, 흔들림까지 맞춘 뒤 {r['psnr_ttob']:.2f}), SSIM {r['ssim']:.3f} ({r['ssim_cc']:.3f}, {r['ssim_tto']:.3f}), "
        f"시험 자세 보정 중앙값 {r['tto_move_cm']:.1f} cm / {r['tto_move_deg']:.2f}°, 가우시안 {r['gaussians']:,}개, {r['minutes']:.1f}분")
    log(f"[{sname}] 흔들림까지 맞춘 뒤: 선명한 시험 사진 {int(sh.sum())}장 {r['psnr_ttob_sharp']:.2f} dB / 흔들린 시험 사진 {int((~sh).sum())}장 "
        f"{r['psnr_ttob_blurry']:.2f} dB / 학습 사진 {len(ptr)}장 {r['train_ttob']:.2f} dB (시험과 차이 {r['train_ttob'] - r['psnr_ttob']:+.2f} dB)")
    if not a.dense:
        log(f"[{sname}] 자세·밝기 맞춘 뒤: 노드 근처 시험 사진 {r['n_near']}장 {r['near']:.2f} dB / 직선 복도 {len(test) - r['n_near']}장 {r['straight']:.2f} dB"
            f" / 관심 대상 픽셀만 ({r['n_interest']}장) {r['interest']:.2f} dB")
    return r, pr


# ---------- 복도 중앙 축 경로 (찍지 않은 위치)
def corridor_axis():
    pl = np.load(f"{a.views}/plans.npz")
    tag = str(a.floor)
    free, x0, y0 = pl[f"free_{tag}"], float(pl[f"x0_{tag}"]), float(pl[f"y0_{tag}"])
    from scipy import ndimage as ndi
    dt = ndi.distance_transform_edt(free)
    path = Cw[onf, :2]
    out = []
    r = 15   # 1.5 m 안에서 벽에서 가장 먼 곳
    for p in path[::3]:
        gx, gy = int((p[0] - x0) / 0.1), int((p[1] - y0) / 0.1)
        ys, xs = slice(max(gy - r, 0), gy + r + 1), slice(max(gx - r, 0), gx + r + 1)
        win = dt[ys, xs]
        if win.size == 0 or win.max() == 0:
            out.append(p); continue
        jy, jx = np.unravel_index(np.argmax(win), win.shape)
        out.append([x0 + (xs.start + jx) * 0.1, y0 + (ys.start + jy) * 0.1])
    Q = np.array(out)
    k = 9
    Qs = np.array([Q[max(0, i - k):i + k + 1].mean(0) for i in range(len(Q))])
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Qs, axis=0), axis=1))]
    L = seg[-1] if a.video_m <= 0 else min(seg[-1], a.video_m)
    s_ = np.arange(0, L, 0.08)
    Pp = np.stack([np.interp(s_, seg, Qs[:, 0]), np.interp(s_, seg, Qs[:, 1])], 1)
    # 원래 경로가 복도 중앙에서 얼마나 떨어져 있었나
    off = np.linalg.norm(Q - path[::3][:len(Q)], axis=1)
    return Pp, off


def one_way(Pp):
    """복도 축을 따라 가다 되돌아오는(U턴) 곳에서 끊고 가장 긴 한 방향 구간만 → (위치, 진행 방향)"""
    hd = np.arctan2(np.gradient(Pp[:, 1]), np.gradient(Pp[:, 0]))
    hd = np.unwrap(hd); hd = np.convolve(np.pad(hd, 12, mode="edge"), np.ones(25) / 25, "valid")
    w = 25                                                   # 앞뒤 2 m 사이에 방향이 140° 넘게 바뀌면 U턴
    if len(Pp) <= 2 * w + 10:
        return Pp, hd
    turn = np.zeros(len(Pp), bool)
    turn[w:-w] = np.abs(hd[2 * w:] - hd[:-2 * w]) > 2.4
    segs = np.split(np.arange(len(Pp)), np.flatnonzero(np.diff(turn.astype(int)) != 0) + 1)
    segs = [g for g in segs if not turn[g[0]]]
    best = max(segs, key=len)
    if len(best) > 60:
        best = best[12:-12]                                  # 끝 1 m는 벽 앞이라 뺌
    return Pp[best], hd[best]


def look(P2, hd):
    """위치(E,N)와 진행 방향 → 수평으로 앞을 보는 카메라 (OpenCV)"""
    f = np.array([np.cos(hd), np.sin(hd), 0.0]); up = np.array([0, 0, 1.0])
    x = np.cross(f, up); x /= np.linalg.norm(x)
    y = np.cross(f, x)
    Rcw = np.stack([x, y, f], 1)
    C = np.array([P2[0], P2[1], FH(a.floor) + a.cam_h])
    return torch.tensor(viewmat(Rcw, C), dtype=torch.float32, device=dev)


results = {}
models = {}
for sname, rows in SETS.items():
    if len(rows) < 5:
        log(f"[{sname}] 학습 사진 {len(rows)}장 — 너무 적어 건너뜀"); continue
    r, pr = train(sname, rows)
    models[sname] = pr
    if r is None:
        continue
    results[sname] = r
    # 복도 중앙 축 영상
    if a.no_video:
        torch.cuda.empty_cache(); continue
    try:
        import imageio.v2 as iio
        Pp, off = corridor_axis()
        Pp, hd = one_way(Pp)
        if a.axis_m > 0:
            Pp, hd = Pp[:int(a.axis_m / 0.08)], hd[:int(a.axis_m / 0.08)]
        wr = iio.get_writer(f"{a.out}/axis_{sname}.mp4", fps=30, codec="libx264", quality=7, macro_block_size=8)
        # 발표용 나란히 영상: 왼쪽 = 그 근처에서 같은 쪽을 보고 실제로 찍은 사진, 오른쪽 = 3DGS로 복도 가운데에서 새로 그린 장면
        wr2 = iio.get_writer(f"{a.out}/axis_side_{sname}.mp4", fps=30, codec="libx264", quality=7, macro_block_size=8)
        fwo = Rc2w[onf][:, :, 2]; hdo = np.arctan2(fwo[:, 1], fwo[:, 0]); phc = {}
        snaps = set(np.linspace(0, len(Pp) - 1, 9).astype(int).tolist()); shots = []
        with torch.no_grad():
            for j in range(len(Pp)):
                img, _ = render(pr, look(Pp[j], hd[j]), shd(pr))
                fr_ = (img.cpu().numpy() * 255).astype(np.uint8)
                wr.append_data(fr_)
                dh = np.abs(np.angle(np.exp(1j * (hdo - hd[j]))))
                k_ = int(onf[np.argmin(np.linalg.norm(Cw[onf, :2] - Pp[j], axis=1) + 3.0 * (dh > np.pi / 4))])
                if k_ not in phc:
                    phc = {k_: (IMG[k_].cpu().numpy() if k_ in IMG else load_img(k_))}
                L_ = phc[k_].copy(); R_ = fr_.copy()
                cv2.putText(L_, "captured photo (nearest)", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
                cv2.putText(R_, "3DGS: new view at corridor center", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
                wr2.append_data(np.hstack([L_, R_]))
                if j in snaps:
                    sm = cv2.resize(fr_[:, :, ::-1], (Wd // 2, Hd // 2))
                    cv2.putText(sm, f"{j * 0.08:.1f} m", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    shots.append(sm)
        wr.close(); wr2.close()
        while len(shots) % 3:
            shots.append(np.zeros_like(shots[0]))
        cv2.imwrite(f"{a.out}/axis_frames.jpg", np.vstack([np.hstack(shots[k:k + 3]) for k in range(0, len(shots), 3)]))
        log(f"[{sname}] 복도 중앙 축 영상 {len(Pp)}장 ({len(Pp) * 0.08:.0f} m, 한 방향, 되돌아오는 곳 뺌), 원래 찍은 위치는 중앙에서 평균 {off.mean():.2f} m (최대 {off.max():.2f} m) 떨어져 있었음")
    except Exception as e:
        log(f"[{sname}] 영상 만들기 실패: {e}")
    torch.cuda.empty_cache()

# 1단계에서 고른 시점 → 3DGS로 다듬기 (1단계와 2단계 잇기)
if models and a.show_views:
    from scipy import ndimage as ndi
    pr = models[list(models)[0]]
    pl = np.load(f"{a.views}/plans.npz"); tag = str(a.floor)
    free, gx0, gy0 = pl[f"free_{tag}"], float(pl[f"x0_{tag}"]), float(pl[f"y0_{tag}"])
    dtm = ndi.distance_transform_edt(free) * 0.1                 # 벽까지 거리 (m)

    def center_of(p, r=15):
        """1.5 m 안에서 벽에서 가장 먼 곳 = 복도 가운데"""
        gx, gy = int((p[0] - gx0) / 0.1), int((p[1] - gy0) / 0.1)
        ys, xs = slice(max(gy - r, 0), gy + r + 1), slice(max(gx - r, 0), gx + r + 1)
        win = dtm[ys, xs]
        if win.size == 0 or win.max() == 0:
            return np.array(p[:2], float)
        jy, jx = np.unravel_index(np.argmax(win), win.shape)
        return np.array([gx0 + (xs.start + jx) * 0.1, gy0 + (ys.start + jy) * 0.1])

    def open_m(p, th, mx=8.0):
        """p에서 th 방향으로 벽까지 몇 m 트였나"""
        for d in np.arange(0.2, mx, 0.1):
            q = p + d * np.array([math.cos(th), math.sin(th)])
            gx, gy = int((q[0] - gx0) / 0.1), int((q[1] - gy0) / 0.1)
            if not (0 <= gy < free.shape[0] and 0 <= gx < free.shape[1]) or not free[gy, gx]:
                return d
        return mx

    fw_ = Rc2w[onf][:, :, 2]; th_ = np.arctan2(fw_[:, 1], fw_[:, 0])
    TH = 0.25 * math.atan2(np.sin(4 * th_).sum(), np.cos(4 * th_).sum())   # 건물 축 (복도 방향, 90° 단위)
    def snap(th):
        k = round((th - TH) / (math.pi / 2)); return TH + k * math.pi / 2

    EN = {"새로 보이는 곳": "new area", "관심 대상 다른 각도": "interest object", "막다른 끝": "dead end", "갈림길": "junction", "계단 입구": "stair entrance"}
    J = json.load(open(f"{a.views}/views_ours.json"))
    sel = [v for v in J if v["run"] == name and v["floor"] == a.floor and v["idx"] in k2row]
    if a.box:
        e0, e1, n0, n1 = a.box
        sel = [v for v in sel if e0 <= Cw[k2row[v["idx"]], 0] <= e1 and n0 <= Cw[k2row[v["idx"]], 1] <= n1]
    sel.sort(key=lambda v: v["t"])
    os.makedirs(f"{a.out}/views_ours", exist_ok=True)
    pairs = []; moved = []
    TW, THh = Wd // 2, Hd // 2
    with torch.no_grad():
        for k, v in enumerate(sel):
            r_ = k2row[v["idx"]]
            ph = load_img(r_)
            fwd = Rc2w[r_][:, 2]; th0 = math.atan2(fwd[1], fwd[0])
            P = center_of(Cw[r_, :2]); thn = snap(th0)
            img, _ = render(pr, look(P, thn), shd(pr))
            gsi = (img.cpu().numpy() * 255).astype(np.uint8)
            tilt = math.degrees(math.asin(np.clip(-Rc2w[r_][2, 1], -1, 1)))      # 카메라가 옆으로 기운 정도(대략)
            moved.append((np.linalg.norm(P - Cw[r_, :2]), abs(math.degrees(math.atan2(math.sin(th0 - thn), math.cos(th0 - thn))))))
            L_ = ph.copy(); R_ = gsi.copy()
            cv2.putText(L_, f"#{k + 1} captured ({EN.get(v['why'], v['why'])})", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
            cv2.putText(R_, f"3DGS: moved {moved[-1][0]:.1f} m to center, turned {moved[-1][1]:.0f} deg", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
            both = np.hstack([L_, R_])
            cv2.imwrite(f"{a.out}/views_ours/v{k + 1:02d}.jpg", both[:, :, ::-1])
            pairs.append(cv2.resize(both, (TW * 2, THh))[:, :, ::-1])
        if pairs:
            while len(pairs) % 2:
                pairs.append(np.zeros_like(pairs[0]))
            cv2.imwrite(f"{a.out}/views_ours.jpg", np.vstack([np.hstack(pairs[i:i + 2]) for i in range(0, len(pairs), 2)]))
        # 갈림길·막다른 끝: 가운데에서 열린 방향마다
        rows_n = []
        if os.path.exists(f"{a.views}/nodes.json"):
            for n in json.load(open(f"{a.views}/nodes.json")):
                if n["floor"] != a.floor or (a.box and not (a.box[0] <= n["E"] <= a.box[1] and a.box[2] <= n["N"] <= a.box[3])):
                    continue
                P = center_of(np.array([n["E"], n["N"]]))
                tiles = []
                for kq in range(4):
                    th = TH + kq * math.pi / 2
                    om = open_m(P, th)
                    if om < 1.5:
                        continue
                    img, _ = render(pr, look(P, th), shd(pr))
                    t_ = (img.cpu().numpy() * 255).astype(np.uint8).copy()
                    cv2.putText(t_, f"{EN.get(n['kind'], n['kind'])}: direction {kq * 90} deg, open {om:.1f} m", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
                    tiles.append(cv2.resize(t_, (TW, THh)))
                if tiles:
                    while len(tiles) < 4:
                        tiles.append(np.zeros_like(tiles[0]))
                    rows_n.append(np.hstack(tiles)[:, :, ::-1])
        if rows_n:
            cv2.imwrite(f"{a.out}/nodes_ours.jpg", np.vstack(rows_n))
    mv_ = np.array(moved) if moved else np.zeros((1, 2))
    log(f"1단계 시점 → 3DGS: 구간 안 고른 시점 {len(sel)}개를 복도 가운데·건물 축 방향으로 다듬어 그림 "
        f"(옮긴 거리 중앙값 {np.median(mv_[:, 0]):.2f} m, 돌린 각도 중앙값 {np.median(mv_[:, 1]):.0f}°), 갈림길·막다른 끝 {len(rows_n)}곳은 열린 방향마다"
        f" → views_ours.jpg, views_ours/v*.jpg, nodes_ours.jpg")

# 찍은 위치 vs 중앙 축 (첫 번째 세트 모델로)
if models and not a.no_video and results:
    s0n = list(models)[0]; pr = models[s0n]
    Pp, off = corridor_axis()
    tiles = []
    with torch.no_grad():
        for i in [int(x) for x in np.linspace(0, len(onf) - 1, 4)]:
            row = onf[i]
            gt = IMG[row].cpu().numpy() if row in IMG else load_img(row)
            gt = gt.astype(np.float32) / 255 if gt.dtype == np.uint8 else gt
            j = int(np.argmin(np.linalg.norm(Pp - Cw[row, :2], axis=1)))
            fwd = Rc2w[row][:, 2]; hd = math.atan2(fwd[1], fwd[0])
            img, _ = render(pr, look(Pp[j], hd), shd(pr))
            img_o, _ = render(pr, VM[row] if row in VM else torch.tensor(viewmat(Rc2w[row], Cw[row]), dtype=torch.float32, device=dev), shd(pr))
            tiles.append(np.hstack([gt, img_o.cpu().numpy(), img.cpu().numpy()]))
    big = (np.vstack(tiles)[:, :, ::-1] * 255).astype(np.uint8)
    big = cv2.resize(big, (big.shape[1] // 2, big.shape[0] // 2))
    cv2.imwrite(f"{a.out}/axis_compare.jpg", big)
    log("axis_compare.jpg: 왼쪽 = 찍은 사진, 가운데 = 같은 자리에서 다시 그림, 오른쪽 = 복도 중앙 축에서 수평으로 본 장면 (찍지 않은 위치)")

lines = ["", f"== {name} {a.floor}층 가우시안 스플래팅: 같은 시험 사진 {len(test)}장 =="]
lines.append("세트 | 학습 사진 | PSNR(dB) | 밝기 보정 | 자세·밝기 맞춘 뒤 | +흔들림 | 선명한 시험만 | 학습 사진(같은 방법) | SSIM (맞춘 뒤) | 가우시안")
for k, r in results.items():
    lines.append(f"{k:10s} | {r['n_train']:4d} | {r['psnr']:.2f} | {r['psnr_cc']:.2f} | {r['psnr_tto']:.2f} | {r['psnr_ttob']:.2f} | "
                 f"{r['psnr_ttob_sharp']:.2f} | {r['train_ttob']:.2f} | {r['ssim_tto']:.3f} | {r['gaussians']:,}")
if not a.dense and results:
    lines.append("")
    lines.append("1단계 검증 (자세·밝기 맞춘 뒤 PSNR): 세트 | 시점 수 | 전체 | 노드 근처 | 직선 복도 | 관심 대상 픽셀")
    for k, r in results.items():
        lines.append(f"  {k:10s} | {r['n_train']:4d} | {r['psnr_tto']:.2f} | {r['near']:.2f} ({r['n_near']}장) | {r['straight']:.2f} | {r['interest']:.2f} ({r['n_interest']}장)")
for b_ in [k for k in results if k != "ours"]:
    if "ours" in results and results["ours"]["per_test_psnr_tto"]:
        d = np.array(results["ours"]["per_test_psnr_tto"]) - np.array(results[b_]["per_test_psnr_tto"])
        lines.append(f"우리 방식 − {b_} (맞춘 뒤 PSNR, 시험 사진마다): 평균 {d.mean():+.2f} dB, 우리 방식이 나은 사진 {np.mean(d > 0) * 100:.0f}%")
        nm_ = np.array([i in NEAR for i in test])
        if nm_.any():
            lines.append(f"    노드 근처만: 평균 {d[nm_].mean():+.2f} dB, 나은 사진 {np.mean(d[nm_] > 0) * 100:.0f}% / 직선 복도만: 평균 {d[~nm_].mean():+.2f} dB")
        ki = sorted(set(results["ours"]["per_test_interest"]) & set(results[b_]["per_test_interest"]))
        if ki:
            di = np.array([results["ours"]["per_test_interest"][k] - results[b_]["per_test_interest"][k] for k in ki])
            lines.append(f"    관심 대상 픽셀만: 평균 {di.mean():+.2f} dB, 나은 사진 {np.mean(di > 0) * 100:.0f}% ({len(ki)}장)")
lines.append(f"전체 {(time.time() - t_all) / 60:.1f}분")
for l_ in lines:
    log(l_)
if a.views_only:                                   # 학습해 둔 모델의 점수 보고서는 그대로 두기
    open(f"{a.out}/views_report.txt", "w").write("\n".join(LOG) + "\n")
else:
    open(f"{a.out}/report.txt", "w").write("\n".join(LOG) + "\n")
    json.dump({k: {kk: vv for kk, vv in r.items()} for k, r in results.items()}, open(f"{a.out}/metrics.json", "w"), indent=1)
