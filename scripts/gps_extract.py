"""Insta360 영상 파일에서 GPS 꺼내기

Insta360 공식 앱을 폰에 연결한 채 찍으면 폰 GPS가 원본 insv 파일 끝부분(트레일러)에 같이 저장됨.
GPS 한 칸은 53바이트: 시각(u64 초) + 밀리초(u16) + 'A'/'V'(수신 여부) + 위도(f64) + 'N'/'S' + 경도(f64) + 'E'/'W'
                     + 속도(f64) + 진행 방향(f64) + 고도(f64)
트레일러 구조를 따라가는 대신, 파일 끝 몇백 MB에서 이 모양(A/V, N/S, E/W 글자 위치)을 직접 찾음 → 형식 버전이 달라도 동작

사용: python gps_extract.py --files A.insv [B.mp4 ...] --out DIR
출력: DIR/<파일이름>_gps.csv (unix_t, kst, lat, lon, alt, speed, track, fix), DIR/<파일이름>_gps.png, 화면에 요약
"""
import argparse
import os
import struct
from datetime import datetime, timedelta, timezone

import numpy as np

KST = timezone(timedelta(hours=9))


def scan(path, tail_mb):
    size = os.path.getsize(path)
    n = min(size, tail_mb * 1024 * 1024)
    with open(path, "rb") as f:
        f.seek(size - n)
        raw = f.read(n)
    b = np.frombuffer(raw, np.uint8)
    L = len(b) - 53
    if L <= 0:
        return []
    m = (((b[10:L + 10] == 65) | (b[10:L + 10] == 86)) &          # 'A' / 'V'
         ((b[19:L + 19] == 78) | (b[19:L + 19] == 83)) &          # 'N' / 'S'
         ((b[28:L + 28] == 69) | (b[28:L + 28] == 87)))           # 'E' / 'W'
    out = []
    t_lo, t_hi = datetime(2020, 1, 1).timestamp(), datetime(2035, 1, 1).timestamp()
    for i in np.nonzero(m)[0]:
        sec, ms, fix, lat, ns, lon, ew, spd, trk, alt = struct.unpack_from("<QHcdcdcddd", raw, int(i))
        if not (t_lo < sec < t_hi) or ms >= 1000:
            continue
        if not (abs(lat) <= 90 and abs(lon) <= 180 and np.isfinite([spd, trk, alt]).all()):
            continue
        lat = -lat if ns == b"S" else lat
        lon = -lon if ew == b"W" else lon
        out.append((sec + ms / 1000.0, lat, lon, alt, spd, trk, 1 if fix == b"A" else 0))
    out = sorted(set(out))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--files", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tail_mb", type=int, default=300)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in a.files:
        name = os.path.splitext(os.path.basename(f))[0]
        if not os.path.exists(f):
            print(f"[{name}] 파일 없음: {f}")
            continue
        g = scan(f, a.tail_mb)
        if not g:
            print(f"[{name}] GPS 없음 (끝 {a.tail_mb} MB에서 GPS 모양을 못 찾음)")
            continue
        G = np.array(g)
        ok = (G[:, 6] == 1) & (np.abs(G[:, 1]) > 1e-6) & (np.abs(G[:, 2]) > 1e-6)
        t = G[:, 0]
        k0 = datetime.fromtimestamp(t[0], KST)
        k1 = datetime.fromtimestamp(t[-1], KST)
        dt = np.diff(t)
        print(f"[{name}] GPS {len(G)}개, 수신 정상 {ok.sum()}개 ({ok.mean() * 100:.0f}%)")
        print(f"   시각(한국) {k0:%H:%M:%S} ~ {k1:%H:%M:%S} ({t[-1] - t[0]:.0f}초), 간격 중앙값 {np.median(dt):.2f}초")
        if ok.any():
            lat0, lon0 = G[ok, 1].mean(), G[ok, 2].mean()
            E = (G[:, 2] - lon0) * 111320 * np.cos(np.radians(lat0))
            N = (G[:, 1] - lat0) * 110540
            seg = np.hypot(np.diff(E[ok]), np.diff(N[ok]))
            print(f"   위치 중심 {lat0:.6f}, {lon0:.6f} (구글 지도에 붙여 넣으면 위치 확인 가능)")
            print(f"   범위 동서 {np.ptp(E[ok]):.0f} m × 남북 {np.ptp(N[ok]):.0f} m, GPS로 잰 이동 거리 {seg.sum():.0f} m, "
                  f"고도 {G[ok, 3].min():.0f}~{G[ok, 3].max():.0f} m")
            try:
                import cv2
                S = 900 / max(np.ptp(E[ok]) + 20, np.ptp(N[ok]) + 20)
                W, H = int((np.ptp(E[ok]) + 20) * S), int((np.ptp(N[ok]) + 20) * S) + 40
                img = np.full((H, W, 3), 255, np.uint8)
                x = ((E[ok] - E[ok].min() + 10) * S).astype(np.int32)
                y = (H - (N[ok] - N[ok].min() + 10) * S).astype(np.int32)
                cv2.polylines(img, [np.ascontiguousarray(np.stack([x, y], 1))], False, (200, 80, 20), 2, cv2.LINE_AA)
                cv2.circle(img, (int(x[0]), int(y[0])), 7, (0, 170, 0), -1)
                cv2.circle(img, (int(x[-1]), int(y[-1])), 7, (0, 0, 200), 2)
                cv2.line(img, (10, 25), (10 + int(10 * S), 25), (0, 0, 0), 3)
                cv2.putText(img, "10 m   up = north   green = start", (16 + int(10 * S), 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.imwrite(os.path.join(a.out, f"{name}_gps.png"), img)
            except Exception as e:
                print("   그림 실패:", e)
        with open(os.path.join(a.out, f"{name}_gps.csv"), "w") as fp:
            fp.write("unix_t,kst,lat,lon,alt,speed,track,fix\n")
            for r in g:
                fp.write(f"{r[0]:.3f},{datetime.fromtimestamp(r[0], KST):%H:%M:%S.%f},{r[1]:.8f},{r[2]:.8f},"
                         f"{r[3]:.2f},{r[4]:.3f},{r[5]:.2f},{r[6]}\n")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
