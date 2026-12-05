#!/usr/bin/env python3
"""영상 검수용 사진 만들기: 모든 촬영본을 일정 간격(기본 10초)으로 뽑아 Femto·X3 같은 시각끼리 한 칸에 놓은 모음 사진

결과
  <out>/<날짜>/<Femto 파일>__sheetNN.jpg   칸마다: 위 = Femto, 아래 = X3 원본(어안 2개), 라벨 = 영상 시각(초)·실제 시각
  <out>/<날짜>/files.txt                    파일 목록, 길이, 짝, 시간 차이
  <out>/tour/tour_sheetNN.jpg               (--tour) 투어 360 사진(사람 지운 것) 24장씩, 라벨 = 장면 번호·촬영·영상 시각
원본 영상은 읽기만 함.
"""
import argparse, glob, json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont


def ffmpeg_exe():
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
            return p
    sys.exit("h264·mjpeg를 풀 수 있는 ffmpeg가 없음 (conda activate lingbot-map)")


FF = ffmpeg_exe()
try:
    FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
except Exception:
    FONT = ImageFont.load_default()


def duration(p):
    r = subprocess.run([FF, "-hide_banner", "-i", p], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else None


def start_time(p):
    m = re.search(r"(\d{8})_(\d{6})", os.path.basename(p))
    return datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S") if m else None


def grab(p, t, w):
    if p is None or t < 0:
        return None
    try:
        r = subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", p, "-map", "0:v:0",
                            "-frames:v", "1", "-vf", f"scale={w}:-2", "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
                           capture_output=True, timeout=180)
        from io import BytesIO
        return Image.open(BytesIO(r.stdout)).convert("RGB") if r.stdout else None
    except Exception:
        return None


def label(im, text):
    d = ImageDraw.Draw(im)
    w = d.textlength(text, font=FONT) + 10
    d.rectangle([0, 0, w, 26], fill=(0, 0, 0))
    d.text((5, 2), text, fill=(255, 255, 0), font=FONT)


def sheets(cells, out_prefix, cols=5, per=15):
    n = 0
    for s in range(0, len(cells), per):
        sub = cells[s:s + per]
        cw = max(c.width for c in sub); ch = max(c.height for c in sub)
        rows = (len(sub) + cols - 1) // cols
        g = Image.new("RGB", (cols * (cw + 4), rows * (ch + 4)), "white")
        for j, c in enumerate(sub):
            g.paste(c, ((j % cols) * (cw + 4), (j // cols) * (ch + 4)))
        g.save(f"{out_prefix}__sheet{n:02d}.jpg", quality=80)
        n += 1
    return n


def uniq(paths):   # 같은 파일 이름이면 하나만 (CLP/01_raw 쪽 우선)
    out = {}
    for p in sorted(paths, key=lambda x: ("/CLP/01_raw/" not in x, x)):
        out.setdefault(os.path.basename(p), p)
    return sorted(out.values(), key=os.path.basename)


def do_date(date, a, D, C):
    femto = uniq(glob.glob(f"{D}/drive_{date}_*.mkv") + glob.glob(f"{D}/femto/drive_{date}_*.mkv") +
                 glob.glob(f"{C}/01_raw/femto/{date}/drive_*.mkv") + glob.glob(f"{C}/01_raw/femto/drive_{date}_*.mkv"))
    x3 = uniq(glob.glob(f"{D}/*/DCIM/Camera01/VID_{date}_*.insv") + glob.glob(f"{C}/01_raw/x3_insv/{date}/VID_*.insv"))
    if not femto and not x3:
        return
    od = f"{a.out}/{date}"
    os.makedirs(od, exist_ok=True)
    info = {p: (start_time(p), duration(p)) for p in femto + x3}
    pairs, used = [], set()
    for f in femto:
        best = next((x for x in x3 if info[x][1] and abs((info[x][0] - info[f][0]).total_seconds()) <= 60), None)
        if best:
            used.add(best)
        pairs.append((f, best))
    pairs += [(None, x) for x in x3 if x not in used]
    lines = []
    for f, x in pairs:
        base = f or x
        t0 = info[base][0]
        off = (info[x][0] - t0).total_seconds() if (f and x) else 0.0      # X3가 Femto보다 늦게 시작한 초
        fd = info[f][1] if f else 0.0
        xd = info[x][1] if x else 0.0
        end = max(fd, off + xd)
        lines.append(f"{os.path.basename(f) if f else '-':40s} {os.path.basename(x) if x else '-':40s} "
                     f"Femto {fd:7.1f}s  X3 {xd:7.1f}s  X3 시작 {off:+.1f}s")
        print(lines[-1], flush=True)
        ts = [t for t in [i * a.step for i in range(int(end // a.step) + 1)]]

        def cell(t):
            fi = grab(f, t, 400) if f and t <= fd else None
            xi = grab(x, t - off, 400) if x and 0 <= t - off <= xd else None
            top = fi.resize((400, 225)) if fi else Image.new("RGB", (400, 225), (70, 70, 70))
            bot = xi.resize((400, 200)) if xi else Image.new("RGB", (400, 200), (70, 70, 70))
            c = Image.new("RGB", (400, 427), "white"); c.paste(top, (0, 0)); c.paste(bot, (0, 227))
            clock = (t0.timestamp() + t)
            label(c, f"{t:.0f}s  {datetime.fromtimestamp(clock):%H:%M:%S}")
            return c

        with ThreadPoolExecutor(a.jobs) as ex:
            cells = list(ex.map(cell, ts))
        name = os.path.splitext(os.path.basename(base))[0]
        n = sheets(cells, f"{od}/{name}")
        print(f"   → 장면 {len(ts)}개, 모음 사진 {n}장", flush=True)
    open(f"{od}/files.txt", "w").write("\n".join(lines) + "\n")


def do_tour(a, C):
    T = f"{C}/04_tour/{a.tour}"
    J = json.load(open(f"{T}/tour.json"))
    pdir = f"{T}/{J.get('pano_dir', 'pano')}"
    od = f"{a.out}/tour"
    os.makedirs(od, exist_ok=True)

    def cell(s):
        p = f"{pdir}/{s['file']}"
        im = Image.open(p).convert("RGB").resize((480, 240)) if os.path.exists(p) else Image.new("RGB", (480, 240), (70, 70, 70))
        label(im, f"#{s['id']} {s['shoot']} {s['t']}s")
        return im

    with ThreadPoolExecutor(a.jobs) as ex:
        cells = list(ex.map(cell, J["scenes"]))
    n = sheets(cells, f"{od}/tour", cols=4, per=24)
    print(f"투어 장면 {len(cells)}개 → 모음 사진 {n}장 ({pdir})")


ap = argparse.ArgumentParser()
ap.add_argument("--dates", default="20261118,20261124,20261125,20261202")
ap.add_argument("--step", type=float, default=10.0, help="초")
ap.add_argument("--out", default=os.path.expanduser("~/Desktop/CLP/00_docs/review"))
ap.add_argument("--tour", default="campus_v3", help="투어 폴더 이름 (빈 값이면 건너뜀)")
ap.add_argument("--jobs", type=int, default=6)
a = ap.parse_args()
D = os.path.expanduser("~/Desktop")
C = f"{D}/CLP"
for d in a.dates.split(","):
    if d.strip():
        print(f"\n===== {d}", flush=True)
        do_date(d.strip(), a, D, C)
if a.tour:
    print("\n===== 투어", flush=True)
    do_tour(a, C)
print(f"\n끝: {a.out}")
