#!/usr/bin/env python3
"""촬영본 확인: Femto(mkv)와 X3(insv/mp4)를 같은 시각끼리 한 장면씩 뽑아 한 장으로 비교.

결과: <out>/sheet.jpg (비교 사진), <out>/durations.txt (길이·짝·겹치는 구간)
"""
import argparse, glob, os, re, shutil, subprocess, sys
from datetime import datetime, timedelta

from PIL import Image, ImageDraw, ImageFont


def ffmpeg_exe():
    # 서버의 /usr/bin/ffmpeg는 h264·mjpeg 디코더가 없어서 imageio_ffmpeg 쪽을 먼저 씀
    cands = []
    try:
        import imageio_ffmpeg
        cands.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    if shutil.which("ffmpeg"):
        cands.append(shutil.which("ffmpeg"))
    for p in cands:
        r = subprocess.run([p, "-hide_banner", "-decoders"], capture_output=True, text=True)
        if " h264 " in r.stdout and " mjpeg " in r.stdout:
            print(f"ffmpeg: {p}")
            return p
    sys.exit("h264·mjpeg를 풀 수 있는 ffmpeg가 없음: conda activate lingbot-map 후 pip install imageio-ffmpeg")


FF = ffmpeg_exe()


def duration(path):
    r = subprocess.run([FF, "-hide_banner", "-i", path], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    if not m:
        return None
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def start_time(path):
    m = re.search(r"(\d{8})_(\d{6})", os.path.basename(path))
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S") if m else None


def grab(path, t, out, w=360):
    cmd = [FF, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{max(t, 0):.2f}", "-i", path,
           "-map", "0:v:0", "-frames:v", "1", "-vf", f"scale={w}:-2", out]
    try:
        subprocess.run(cmd, timeout=120, check=True)
        return Image.open(out).convert("RGB")
    except Exception as e:
        print(f"  [경고] {os.path.basename(path)} {t:.1f}s 프레임 실패: {e}")
        return None


def row(label, imgs, h=200, label_w=330):
    tiles = []
    for im in imgs:
        if im is None:
            im = Image.new("RGB", (int(h * 16 / 9), h), (60, 60, 60))
        tiles.append(im.resize((max(1, int(im.width * h / im.height)), h)))
    W = label_w + sum(t.width for t in tiles) + 6 * len(tiles)
    canvas = Image.new("RGB", (W, h), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    y = 8
    for line in label.split("\n"):
        d.text((8, y), line, fill=(0, 0, 0), font=font)
        y += 16
    x = label_w
    for t in tiles:
        canvas.paste(t, (x, 0))
        x += t.width + 6
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20261125")
    ap.add_argument("--out", default=os.path.expanduser("~/Desktop/CLP/00_docs/check_20261125"))
    ap.add_argument("--n", type=int, default=4, help="파일마다 뽑을 장면 수")
    a = ap.parse_args()
    D = os.path.expanduser("~/Desktop")
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "_frames")
    os.makedirs(tmp, exist_ok=True)

    femto = sorted(set(glob.glob(f"{D}/drive_{a.date}_*.mkv") +
                       glob.glob(f"{D}/femto/drive_{a.date}_*.mkv") +
                       glob.glob(f"{D}/CLP/01_raw/femto/{a.date}/drive_{a.date}_*.mkv") +
                       glob.glob(f"{D}/CLP/01_raw/femto/drive_{a.date}_*.mkv")))
    x3 = sorted(set(glob.glob(f"{D}/*/DCIM/Camera01/VID_{a.date}_*.insv")))
    mp4 = sorted(glob.glob(f"{D}/{a.date}_*.mp4"))

    info = {}
    for p in femto + x3 + mp4:
        info[p] = (start_time(p), duration(p))
        print(f"{os.path.basename(p):45s} 시작 {info[p][0]:%H:%M:%S}  길이 {info[p][1] or 0:7.1f}s")

    lines, rows, used = [], [], set()
    for f in femto:
        fs, fd = info[f]
        if fd is None:
            continue
        best = None
        for x in x3:
            xs, xd = info[x]
            if xd and abs((xs - fs).total_seconds()) <= 60:
                best = x
                break
        if best is None:
            ts = [fd * (i + 0.5) / a.n for i in range(a.n)]
            rows.append(row(f"FEMTO {os.path.basename(f)}\n{fd:.0f}s, no X3 pair",
                            [grab(f, t, f"{tmp}/{os.path.basename(f)}_{i}.jpg") for i, t in enumerate(ts)]))
            lines.append(f"{os.path.basename(f)}: 짝 없음, 길이 {fd:.1f}s")
            continue
        used.add(best)
        xs, xd = info[best]
        off = (xs - fs).total_seconds()  # X3 시작이 Femto보다 몇 초 늦은지
        a0, a1 = max(0, off), min(fd, off + xd)  # Femto 시간축 기준 겹치는 구간
        ts = [a0 + (a1 - a0) * (i + 0.5) / a.n for i in range(a.n)]
        fi = [grab(f, t, f"{tmp}/{os.path.basename(f)}_{i}.jpg") for i, t in enumerate(ts)]
        xi = [grab(best, t - off, f"{tmp}/{os.path.basename(best)}_{i}.jpg") for i, t in enumerate(ts)]
        tl = ", ".join(f"{t:.0f}" for t in ts)
        rows.append(row(f"FEMTO {os.path.basename(f)}\n{fd:.0f}s  frames at {tl}s", fi))
        rows.append(row(f"X3 {os.path.basename(best)}\n{xd:.0f}s  offset +{off:.0f}s (same moments)", xi))
        rows.append(Image.new("RGB", (10, 14), (255, 255, 255)))
        lines.append(f"{os.path.basename(f)} ↔ {os.path.basename(best)}: Femto {fd:.1f}s, X3 {xd:.1f}s, "
                     f"X3 {off:+.0f}s 늦게 시작, 겹침 {a1 - a0:.1f}s")

    for p in [x for x in x3 if x not in used] + mp4:
        s, d = info[p]
        if d is None:
            continue
        ts = [d * (i + 0.5) / a.n for i in range(a.n)]
        rows.append(row(f"{'X3' if p.endswith('.insv') else 'MP4'} {os.path.basename(p)}\n{d:.0f}s, unpaired",
                        [grab(p, t, f"{tmp}/{os.path.basename(p)}_{i}.jpg") for i, t in enumerate(ts)]))
        lines.append(f"{os.path.basename(p)}: 짝 없음, 길이 {d:.1f}s")

    W = max(r.width for r in rows)
    H = sum(r.height for r in rows)
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    if W > 2400:
        sheet = sheet.resize((2400, int(H * 2400 / W)))
    sheet.save(f"{a.out}/sheet.jpg", quality=80)
    with open(f"{a.out}/durations.txt", "w") as fp:
        fp.write("\n".join(lines) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n".join(lines))
    print(f"\n완료: {a.out}/sheet.jpg")


if __name__ == "__main__":
    main()
