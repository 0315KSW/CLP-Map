"""큰 점구름(ply)을 웹에서 돌려 볼 수 있게 줄임 → 위치 uint16 x3 + 색 uint8 x3 (점당 9바이트) + meta.json
python ply_small.py in.ply out_dir --n 1500000
"""
import argparse, json, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("ply"); ap.add_argument("out"); ap.add_argument("--n", type=int, default=1500000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
T = {"float": "f4", "float32": "f4", "double": "f8", "float64": "f8", "uchar": "u1", "uint8": "u1", "char": "i1",
     "int": "i4", "int32": "i4", "uint": "u4", "short": "i2", "ushort": "u2"}
with open(a.ply, "rb") as f:
    props, n, fmt = [], 0, ""
    while True:
        ln = f.readline().decode("ascii", "ignore").strip()
        if ln.startswith("format"): fmt = ln.split()[1]
        elif ln.startswith("element vertex"): n = int(ln.split()[2])
        elif ln.startswith("property") and "list" not in ln: props.append((ln.split()[2], T[ln.split()[1]]))
        elif ln == "end_header": break
    assert fmt == "binary_little_endian", fmt
    dt = np.dtype([(p, "<" + t) for p, t in props])
    V = np.fromfile(f, dtype=dt, count=n)
print("점", n, "속성", [p for p, _ in props])
rng = np.random.default_rng(0)
idx = np.sort(rng.choice(n, size=min(a.n, n), replace=False))
V = V[idx]
P = np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float64)
cn = [("red", "green", "blue"), ("r", "g", "b")]
cn = next(c for c in cn if c[0] in V.dtype.names)
Cc = np.stack([V[c] for c in cn], 1).astype(np.uint8)
lo, hi = P.min(0), P.max(0)
Q = np.round((P - lo) / (hi - lo) * 65535).astype("<u2")
buf = np.concatenate([Q.view(np.uint8).reshape(-1, 6), Cc], 1)
buf.tofile(f"{a.out}/points.bin")
zh, ze = np.histogram(P[:, 2], bins=200)
json.dump(dict(n=int(len(P)), lo=lo.tolist(), hi=hi.tolist(), zhist=zh.tolist(), zedges=ze.tolist()), open(f"{a.out}/meta.json", "w"))
print("저장", len(P), "점", os.path.getsize(f"{a.out}/points.bin") / 1e6, "MB", "범위", lo.round(1), hi.round(1))
