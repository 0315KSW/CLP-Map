"""X3 360 영상 → 방향별(앞/왼쪽/오른쪽) 일반 사진 (LingBot 입력용)

- Femto 주행과 겹치는 시간만 꺼냄 (x3_sync 결과의 시간 차이 사용)
- 방향마다 RUN 폴더: color/%05d.jpg (10fps), color_ts.csv (X3 영상 기준 초), x3_info.json, mask.png
- mask.png: 영상 내내 안 변하는 곳(차 보닛 등)은 0 → 점구름에서 뺌

사용: python x3_extract.py --video X.mp4 --femto 02_runs/femto_104014 --offset -19.99 --name d1 --out 02_runs --ffmpeg FF
"""
import argparse
import json
import os
import subprocess

import cv2
import numpy as np

from x3_sync import persp_map


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--femto", required=True, help="같이 찍은 Femto 추출 폴더 (color_ts.csv)")
    p.add_argument("--offset", type=float, required=True, help="Femto 시각 - X3 시각 (초)")
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--views", default="front:180:5,left:90:5,right:270:5", help="이름:yaw:pitch,...")
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--hfov", type=float, default=90.0)
    p.add_argument("--w", type=int, default=960)
    p.add_argument("--h", type=int, default=540)
    p.add_argument("--eqw", type=int, default=3840)
    a = p.parse_args()

    ct = np.loadtxt(os.path.join(os.path.expanduser(a.femto), "color_ts.csv"), delimiter=",", ndmin=1)
    fdur = float(ct[-1] - ct[0])
    # 영상 길이 (ffmpeg 출력에서)
    info = subprocess.run([a.ffmpeg, "-hide_banner", "-i", a.video], capture_output=True, text=True).stderr
    hh, mm, ss = info.split("Duration:")[1].split(",")[0].strip().split(":")
    dur = int(hh) * 3600 + int(mm) * 60 + float(ss)
    t0 = max(0.0, -a.offset + 0.5)
    t1 = min(dur, fdur - a.offset - 0.5)
    print(f"[{a.name}] X3 {dur:.1f}초 중 {t0:.1f}~{t1:.1f}초 사용 (= Femto {t0 + a.offset:.1f}~{t1 + a.offset:.1f}초)")

    vfov = float(np.degrees(2 * np.arctan(np.tan(np.radians(a.hfov) / 2) * a.h / a.w)))
    fx = (a.w / 2) / np.tan(np.radians(a.hfov) / 2)
    fy = (a.h / 2) / np.tan(np.radians(vfov) / 2)
    K = [[fx, 0, (a.w - 1) / 2], [0, fy, (a.h - 1) / 2], [0, 0, 1]]
    views = []
    for v in a.views.split(","):
        nm, yaw, pit = v.split(":")
        R = os.path.join(os.path.expanduser(a.out), f"x3_{a.name}_{nm}")
        os.makedirs(os.path.join(R, "color"), exist_ok=True)
        mx, my = persp_map(a.eqw, a.eqw // 2, float(yaw), float(pit), a.w, a.h, a.hfov, vfov)
        views.append(dict(name=nm, yaw=float(yaw), pitch=float(pit), run=R, mx=mx, my=my))
        json.dump(dict(video=os.path.abspath(a.video), femto=os.path.abspath(os.path.expanduser(a.femto)),
                       offset=a.offset, view=nm, yaw=float(yaw), pitch=float(pit), hfov=a.hfov, vfov=vfov,
                       w=a.w, h=a.h, fps=a.fps, K=K, t0=t0),
                  open(os.path.join(R, "x3_info.json"), "w"), indent=1)

    W, H = a.eqw, a.eqw // 2
    cmd = [a.ffmpeg, "-v", "error", "-threads", "0", "-ss", f"{t0:.3f}", "-i", a.video, "-t", f"{t1 - t0:.3f}",
           "-vf", f"fps={a.fps},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=W * H * 3 * 2)
    n, samples = 0, {v["name"]: [] for v in views}
    while True:
        buf = pr.stdout.read(W * H * 3)
        if len(buf) < W * H * 3:
            break
        eq = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        for v in views:
            im = cv2.remap(eq, v["mx"], v["my"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            cv2.imwrite(os.path.join(v["run"], "color", f"{n:05d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if n % int(2 * a.fps) == 0:
                samples[v["name"]].append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (a.w // 4, a.h // 4)).astype(np.float32))
        n += 1
        if n % 500 == 0:
            print(f"  {n}장", flush=True)
    pr.wait()
    for v in views:
        np.savetxt(os.path.join(v["run"], "color_ts.csv"), t0 + np.arange(n) / a.fps, delimiter=",", fmt="%.4f")
        S = np.stack(samples[v["name"]])
        static = (S.std(0) < 8).astype(np.uint8)            # 영상 내내 거의 안 변함 = 차 보닛 등
        static = cv2.morphologyEx(static, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        static = cv2.dilate(static, np.ones((5, 5), np.uint8))
        mask = cv2.resize((1 - static) * 255, (a.w, a.h), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(v["run"], "mask.png"), mask)
        print(f"  {v['name']}: {n}장, 안 변하는 영역(가림) {100 * static.mean():.1f}% → {v['run']}")


if __name__ == "__main__":
    main()
