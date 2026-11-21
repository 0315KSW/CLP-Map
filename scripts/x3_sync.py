"""X3 360 영상과 Femto 주행 영상 맞추기: 차 앞 방향(yaw)과 시간 차이 찾기

1) X3 360 영상을 1초에 1장씩 꺼내서, 여러 방향으로 Femto와 같은 시야(가로 81°)로 잘라냄
2) 방향마다 Femto 사진(2초 간격, 두 주행 모두)과 같은 장소 사진 짝(ORB)을 찾아 가장 잘 맞는 방향을 고름
3) 그 방향으로 모든 X3 사진의 짝을 찾아 "X3 몇 초 = Femto 몇 번째 주행 몇 초"를 구함

사용: python x3_sync.py --videos 01_raw/x3_360/*.mp4 --femto 02_runs/femto_104014 02_runs/femto_104455 --out 02_runs/x3_sync
결과: OUT/x3_sync_report.txt, OUT/<영상>_matches.csv, 확인용 그림(방향별 사진, 짝 사진)
"""
import argparse
import glob
import os
import subprocess
import time

import cv2
import numpy as np

ORB = cv2.ORB_create(700)
BF = cv2.BFMatcher(cv2.NORM_HAMMING)


def good_count(d1, d2, r=0.8):
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return 0
    return sum(1 for x in BF.knnMatch(d1, d2, k=2) if len(x) == 2 and x[0].distance < r * x[1].distance)


def persp_map(Weq, Heq, yaw, pitch, w, h, hfov, vfov):
    """360 사진(가로 Weq) → 원근 사진(w x h). yaw +는 오른쪽, pitch +는 위. yaw 0 = 360 사진 가로 가운데"""
    fx = (w / 2) / np.tan(np.radians(hfov) / 2)
    fy = (h / 2) / np.tan(np.radians(vfov) / 2)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    d = np.stack([(u - (w - 1) / 2) / fx, (v - (h - 1) / 2) / fy, np.ones_like(u, float)], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    y, p = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    d = d @ (Ry @ Rx).T
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = -np.arcsin(np.clip(d[..., 1], -1, 1))
    mx = ((lon / (2 * np.pi) + 0.5) * Weq - 0.5).astype(np.float32)
    my = ((0.5 - lat / np.pi) * Heq - 0.5).astype(np.float32)
    return mx, my


def read_frames(video, fps, ffmpeg, W=2048, H=1024):
    """1초에 fps장: (시각, 흑백 W x H, 컬러 W/2 x H/2)"""
    out = []
    if ffmpeg:
        cmd = [ffmpeg, "-v", "error", "-threads", "0", "-i", video, "-vf", f"fps={fps},scale={W}:{H}",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 2)
        n = 0
        while True:
            buf = pr.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break
            im = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            out.append((n / fps, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.resize(im, (W // 2, H // 2))))
            n += 1
        pr.wait()
    else:                                                    # ffmpeg가 없으면 OpenCV로 (느림)
        cap = cv2.VideoCapture(video)
        vf = cap.get(cv2.CAP_PROP_FPS) or 59.94
        i, nxt = 0, 0.0
        while True:
            ok = cap.grab()
            if not ok:
                break
            t = i / vf
            if t + 1e-6 >= nxt:
                ok, im = cap.retrieve()
                if ok:
                    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
                    out.append((nxt, cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.resize(im, (W // 2, H // 2))))
                nxt += 1.0 / fps
            i += 1
    return out


def offset_cluster(tx, tf, tol=3.0):
    """시간 차이(tf - tx)가 같은 짝이 가장 많은 묶음: (차이, 짝 개수, 짝 표시)"""
    off = np.asarray(tf) - np.asarray(tx)
    if len(off) == 0:
        return float("nan"), 0, np.zeros(0, bool)
    cnt = [(np.abs(off - o) < tol).sum() for o in off]
    o0 = off[int(np.argmax(cnt))]
    inl = np.abs(off - o0) < tol
    return float(np.median(off[inl])), int(inl.sum()), inl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--videos", nargs="+", required=True)
    p.add_argument("--femto", nargs="+", required=True, help="Femto 추출 폴더 (color/*.jpg, color_ts.csv)")
    p.add_argument("--out", required=True)
    p.add_argument("--ffmpeg", default="")
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--femto_step", type=int, default=60, help="Femto 컬러 프레임 간격 (30fps면 60 = 2초)")
    p.add_argument("--hfov", type=float, default=81.0, help="Femto 컬러 가로 시야 (도)")
    p.add_argument("--vfov", type=float, default=51.0)
    a = p.parse_args()
    OUT = os.path.expanduser(a.out)
    os.makedirs(OUT, exist_ok=True)
    rep = []

    def log(s):
        print(s, flush=True)
        rep.append(s)

    t0 = time.time()
    # ---- Femto 사진 (2초 간격, 1/4 크기)
    F = []                                                   # (주행 번호, 주행 이름, 시각, 경로, 특징)
    for di, R in enumerate(a.femto):
        R = os.path.expanduser(R)
        ct = np.loadtxt(os.path.join(R, "color_ts.csv"), delimiter=",", ndmin=1)
        ps = sorted(glob.glob(os.path.join(R, "color", "*.jpg")))
        for pth in ps:
            k = int(os.path.splitext(os.path.basename(pth))[0])
            if k % a.femto_step == 0 and k < len(ct):
                g = cv2.imread(pth, cv2.IMREAD_REDUCED_GRAYSCALE_4)
                F.append((di, os.path.basename(R.rstrip("/")), float(ct[k] - ct[0]), pth, ORB.detectAndCompute(g, None)[1]))
    log(f"Femto 사진 {len(F)}장 (주행 {len(a.femto)}개, {a.femto_step / 30:.0f}초 간격) ({time.time() - t0:.0f}초)")
    FD = [f[4] for f in F]
    w, h = 480, int(round(480 * np.tan(np.radians(a.vfov) / 2) / np.tan(np.radians(a.hfov) / 2)))

    # ---- X3 사진
    X = []
    for V in a.videos:
        V = os.path.expanduser(V)
        fr = read_frames(V, a.fps, a.ffmpeg)
        X.append((os.path.splitext(os.path.basename(V))[0], fr))
        log(f"X3 {os.path.basename(V)}: {len(fr)}장 ({len(fr) / a.fps:.0f}초) ({time.time() - t0:.0f}초)")
        if not fr:
            raise SystemExit("!!! X3 영상에서 사진을 못 꺼냄 (H.264 디코더 확인)")
    Heq, Weq = X[0][1][0][1].shape
    maps = {}

    def crop(gray, yaw, pitch):
        key = (yaw, pitch)
        if key not in maps:
            maps[key] = persp_map(Weq, Heq, yaw, pitch, w, h, a.hfov, a.vfov)
        return cv2.remap(gray, maps[key][0], maps[key][1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)

    def score_dir(frames, yaw, pitch, cand=None):
        """(시간 차이가 일정한 짝 수, 같은 점 합계, 후보) — 맞는 방향이면 X3와 Femto 시간 차이가 일정해야 함"""
        tot, best, pr = 0, [], []
        for j, (vi, t, g) in enumerate(frames):
            d = ORB.detectAndCompute(crop(g, yaw, pitch), None)[1]
            idx = range(len(FD)) if cand is None else cand[j]
            s = [(good_count(d, FD[i]), i) for i in idx]
            s.sort(reverse=True)
            tot += s[0][0]
            best.append([i for _, i in s[:5]])
            if s[0][0] >= 30:
                pr.append((vi, F[s[0][1]][0], t, F[s[0][1]][2]))
        cons = 0
        for key in {(q[0], q[1]) for q in pr}:
            sel = [q for q in pr if (q[0], q[1]) == key]
            cons += offset_cluster([q[2] for q in sel], [q[3] for q in sel])[1]
        return cons, tot, best

    # ---- 1. 방향 찾기: 5초 간격 사진으로 45° 간격 8방향
    subf = [(vi, t, g) for vi, (_, fr) in enumerate(X) for (t, g, _) in fr[::max(1, int(4 * a.fps))]]
    res = {}
    for yaw in range(0, 360, 45):
        res[yaw] = score_dir(subf, yaw, 0)
        log(f"  방향 {yaw:3d}°: 시간 차이가 일정한 짝 {res[yaw][0]:3d}개 / {len(subf)}장, 같은 점 합계 {res[yaw][1]}")
    y0 = max(res, key=lambda k: (res[k][0], res[k][1]))
    cand = res[y0][2]
    fine = {}
    for dy in range(-30, 31, 10):
        for pt in (-10, 0, 10):
            fine[(y0 + dy, pt)] = score_dir(subf, y0 + dy, pt, cand)[1]
    YAW, PIT = max(fine, key=fine.get)
    YAW %= 360
    log(f"차 앞 방향: yaw {YAW}° (360 사진 가로 가운데 기준, +는 오른쪽), pitch {PIT}°  "
        f"(대략 {y0}°에서 세밀 조정) ({time.time() - t0:.0f}초)")

    # 방향 확인 그림: 영상마다 가운데 시점, 8방향
    for name, fr in X:
        t, g, c = fr[len(fr) // 2]
        tiles = []
        for yaw in range(0, 360, 45):
            mx, my = persp_map(c.shape[1], c.shape[0], yaw, 0, 320, int(320 * h / w), a.hfov, a.vfov)
            im = cv2.remap(c, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            cv2.putText(im, f"yaw {yaw}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(im)
        grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
        cv2.imwrite(os.path.join(OUT, f"{name}_yaw_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
        cv2.imwrite(os.path.join(OUT, f"{name}_equirect_mid.jpg"), c, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # ---- 2. 시간 맞추기: 모든 X3 사진 vs 모든 Femto 사진
    log("")
    for name, fr in X:
        rows = []
        for t, g, _ in fr:
            d = ORB.detectAndCompute(crop(g, YAW, PIT), None)[1]
            s = np.array([good_count(d, fd) for fd in FD], float)
            b = int(s.argmax())
            far = [i for i in range(len(F)) if F[i][0] != F[b][0] or abs(F[i][2] - F[b][2]) > 4.5]
            sec = s[far].max() if far else 0
            rows.append((t, F[b][0], F[b][2], s[b], sec))
        R = np.array(rows)
        np.savetxt(os.path.join(OUT, f"{name}_matches.csv"), R, delimiter=",", fmt="%.2f",
                   header="x3_t,drive_idx,femto_t,score,second")
        good = (R[:, 3] >= 30) & (R[:, 3] >= 1.8 * R[:, 4])
        log(f"[{name}] X3 사진 {len(R)}장 중 확실한 짝 {int(good.sum())}장 ({time.time() - t0:.0f}초)")
        pairs_img = []
        for di in range(len(a.femto)):
            m = good & (R[:, 1] == di)
            if m.sum() < 5:
                continue
            off = R[m, 2] - R[m, 0]
            o, ninl, inl = offset_cluster(R[m, 0], R[m, 2])
            if ninl < 5:
                continue
            xs = R[m, 0][inl]
            sl = np.polyfit(R[m, 0][inl], R[m, 2][inl], 1)[0] if inl.sum() >= 3 else float("nan")
            dname = F[[i for i in range(len(F)) if F[i][0] == di][0]][1]
            log(f"  → {dname}: X3 {xs.min():.0f}~{xs.max():.0f}초 = Femto {xs.min() + o:.0f}~{xs.max() + o:.0f}초 "
                f"(시간 차이 Femto - X3 = {o:+.2f}초, 짝 {int(inl.sum())}장, 기울기 {sl:.3f}, "
                f"흩어짐 {np.std(off[inl]):.2f}초)")
            # 짝 사진 3장
            for t in np.quantile(xs, [0.15, 0.5, 0.85]):
                j = int(np.argmin(np.abs(R[:, 0] - t)))
                ft = R[j, 0] + o
                fi = min((i for i in range(len(F)) if F[i][0] == di), key=lambda i: abs(F[i][2] - ft))
                xc = cv2.remap(fr[j][2], *persp_map(fr[j][2].shape[1], fr[j][2].shape[0], YAW, PIT, 480, 270,
                                                    a.hfov, a.vfov), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
                fc = cv2.resize(cv2.imread(F[fi][3]), (480, 270))
                cv2.putText(xc, f"X3 {fr[j][0]:.0f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.putText(fc, f"{F[fi][1]} {F[fi][2]:.0f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                pairs_img.append(np.hstack([xc, np.full((270, 6, 3), 255, np.uint8), fc]))
        if pairs_img:
            cv2.imwrite(os.path.join(OUT, f"{name}_pairs.jpg"), np.vstack(pairs_img), [cv2.IMWRITE_JPEG_QUALITY, 85])
    open(os.path.join(OUT, "x3_sync_report.txt"), "w").write("\n".join(rep) + "\n")
    print(f"저장: {OUT} ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
