"""PLY 점구름 읽기/쓰기 (색 + 선택적으로 의미 라벨)

read_ply(path, mmap=False) → 구조체 배열: x, y, z, r, g, b (+ label 이 있으면 label)
write_ply(path, xyz, rgb, label=None)
"""
import numpy as np

_T = {"float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8", "uchar": "u1", "uint8": "u1",
      "char": "i1", "int8": "i1", "ushort": "<u2", "uint16": "<u2", "short": "<i2", "int16": "<i2",
      "uint": "<u4", "uint32": "<u4", "int": "<i4", "int32": "<i4"}
_RENAME = {"red": "r", "green": "g", "blue": "b"}


def read_ply(path, mmap=False):
    fields, n = [], 0
    with open(path, "rb") as f:
        while True:
            line = f.readline().decode(errors="ignore").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[-1])
            elif line.startswith("element") and n:
                break                                       # vertex 다음 다른 요소는 무시
            elif line.startswith("property") and not line.startswith("property list"):
                _, t, name = line.split()
                fields.append((_RENAME.get(name, name), _T[t]))
            if line == "end_header":
                break
        off = f.tell()
        dt = np.dtype(fields)
        if mmap:
            return np.memmap(path, dtype=dt, mode="r", offset=off, shape=(n,))
        return np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)


def write_ply(path, xyz, rgb, label=None):
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    if label is not None:
        fields.append(("label", "u1"))
    v = np.empty(len(xyz), dtype=fields)
    v["x"], v["y"], v["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    v["red"], v["green"], v["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n")
    if label is not None:
        v["label"] = label
        head += "property uchar label\n"
    with open(path, "wb") as f:
        f.write((head + "end_header\n").encode())
        f.write(v.tobytes())
