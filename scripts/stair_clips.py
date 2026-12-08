"""계단 확인 영상: 여러 구간의 원본 영상을 이어 붙이고, 오른쪽에 위치 지도(두 세트 경로 + 지금 위치)를 붙임
사용: python stair_clips.py --out 07_tour/stairs_east_check.mp4 \
        --clip "02_runs/in1_femto:265:300:1세트 1층→2층 (동쪽 계단)" --clip ...
"""
import argparse, glob, os
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--clip", action="append", required=True, help="RUN:시작초:끝초:설명")
ap.add_argument("--out", required=True)
ap.add_argument("--fps", type=int, default=15)
a = ap.parse_args()


def font(sz):
    for p in ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"]:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    c = glob.glob("/usr/share/fonts/**/*CJK*", recursive=True) + glob.glob("/usr/share/fonts/**/*anum*", recursive=True)
    return ImageFont.truetype(c[0], sz) if c else ImageFont.load_default()


F1, F2 = font(26), font(18)
clips = []
for c in a.clip:
    run, t0, t1, lab = c.split(":", 3)
    T = np.loadtxt(f"{run}/geo/trajectory_final.csv", delimiter=",", skiprows=1)
    clips.append((run, float(t0), float(t1), lab, T))

# 지도 범위: 모든 세트 경로
allp = np.concatenate([c[4][:, 2:4] for c in clips])
lo, hi = allp.min(0) - 3, allp.max(0) + 3
MW = 420; sc = MW / (hi[0] - lo[0]); MH = int((hi[1] - lo[1]) * sc)
W_, H_ = 960, 540
OW, OH = W_ + MW, max(H_, MH + 60)


def mp(e, n):
    return int((e - lo[0]) * sc), int(MH - (n - lo[1]) * sc) + 50


base = Image.new("RGB", (MW, OH), (245, 245, 245)); d0 = ImageDraw.Draw(base)
runs_seen = {}
for run, _, _, _, T in clips:
    if run in runs_seen:
        continue
    col = (230, 120, 120) if "in1" in run else (120, 190, 120)
    runs_seen[run] = col
    pts = [mp(e, n) for e, n in T[::5, 2:4]]
    d0.line(pts, fill=col, width=1)
d0.text((10, 8), "빨강 = 1세트 경로, 초록 = 2세트 경로", font=F2, fill=(40, 40, 40))

vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (OW, OH))
for ci, (run, t0, t1, lab, T) in enumerate(clips):
    m = (T[:, 1] >= t0) & (T[:, 1] <= t1)
    rows = T[m]
    mapimg = base.copy(); dm = ImageDraw.Draw(mapimg)
    dm.line([mp(e, n) for e, n in rows[:, 2:4]], fill=(20, 20, 220), width=3)
    # 제목 카드 1초
    card = Image.new("RGB", (OW, OH), (20, 20, 20)); dc = ImageDraw.Draw(card)
    dc.text((40, OH // 2 - 40), f"{ci + 1}/{len(clips)}  {lab}", font=F1, fill=(255, 230, 120))
    dc.text((40, OH // 2 + 10), f"{os.path.basename(os.path.normpath(run))}  영상 {t0:.0f}~{t1:.0f}초", font=F2, fill=(220, 220, 220))
    for _ in range(a.fps):
        vw.write(cv2.cvtColor(np.asarray(card), cv2.COLOR_RGB2BGR))
    # 원본 프레임 (경로 행마다 1장, 영상 속도 그대로 맞춤)
    tt = np.arange(t0, t1, 1.0 / a.fps)
    for t in tt:
        i = int(np.argmin(np.abs(rows[:, 1] - t)))
        fi = int(rows[i, 0])
        p = f"{run}/color/{fi:05d}.jpg"
        im = cv2.imread(p)
        if im is None:
            continue
        im = cv2.resize(im, (W_, H_), interpolation=cv2.INTER_AREA)
        canvas = Image.new("RGB", (OW, OH), (0, 0, 0))
        canvas.paste(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), (0, (OH - H_) // 2))
        mi = mapimg.copy(); dmi = ImageDraw.Draw(mi)
        x, y = mp(rows[i, 2], rows[i, 3])
        dmi.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(255, 140, 0), outline=(0, 0, 0))
        dmi.text((10, OH - 60), f"동 {rows[i, 2]:.1f} m, 북 {rows[i, 3]:.1f} m, 높이 {rows[i, 4]:.1f} m", font=F2, fill=(20, 20, 20))
        canvas.paste(mi, (W_, 0))
        dc2 = ImageDraw.Draw(canvas)
        dc2.rectangle([0, 0, W_, 36], fill=(0, 0, 0))
        dc2.text((10, 6), f"{lab}  ·  {t:.0f}초", font=F2, fill=(255, 230, 120))
        vw.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
vw.release()
print("끝:", a.out)
