"""점구름에서 '바닥' 라벨 점의 높이 봉우리 = 층 바닥 높이 → floors.json"""
import json, sys
import numpy as np
ply, labels_json, meta = sys.argv[1], sys.argv[2], sys.argv[3]
T = {"float": "f4", "double": "f8", "uchar": "u1", "int": "i4", "uint": "u4", "short": "i2", "ushort": "u2", "char": "i1"}
with open(ply, "rb") as f:
    props, n = [], 0
    while True:
        ln = f.readline().decode("ascii", "ignore").strip()
        if ln.startswith("element vertex"): n = int(ln.split()[2])
        elif ln.startswith("property"): props.append((ln.split()[2], T[ln.split()[1]]))
        elif ln == "end_header": break
    V = np.fromfile(f, dtype=np.dtype([(p, "<" + t) for p, t in props]), count=n)
L = json.load(open(labels_json))
nm = lambda d: str(d.get("name", d) if isinstance(d, dict) else d).lower()
fid = [int(k) for k, d in L.items() if nm(d).startswith("floor")]
z = V["z"][np.isin(V["label"], fid)]
print("바닥 라벨", fid, "점", len(z))
h, e = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.1, 0.1))
pk = [(e[i] + e[i + 1]) / 2 for i in range(1, len(h) - 1) if h[i] >= h[i - 1] and h[i] >= h[i + 1] and h[i] > h.max() * 0.05]
fl = []
for zz in sorted(pk, key=lambda q: -h[np.searchsorted(e, q) - 1]):
    if all(abs(zz - q) > 2.0 for q in fl): fl.append(zz)
fl = sorted(fl)
print("층 바닥 높이", np.round(fl, 2))
json.dump({"floors": [float(x) for x in fl]}, open(meta, "w"))
