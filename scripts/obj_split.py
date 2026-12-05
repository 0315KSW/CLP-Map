"""라벨 붙은 지도 점구름을 객체 단위로 나누기 (점은 지우지 않고 객체 번호만 붙임)

사용:
  python obj_split.py --ply ~/Desktop/CLP/03_merged_x3/merged_enu.ply \
      --labels ~/Desktop/CLP/00_docs/seg_labels.json \
      --buildings ~/Desktop/CLP/00_docs/osm_buildings_enu.json \
      --roads ~/Desktop/CLP/00_docs/osm_roads_enu.json \
      --out ~/Desktop/CLP/03_merged_x3/objects

나누는 방법:
  - 차·사람·가로등·표지판·벤치 같은 것: 같은 라벨끼리 붙어 있는 점을 한 덩어리로 묶음 (복셀 연결)
    덩어리가 그 종류치고 너무 길면 (예: 차가 6 m 넘으면 붙어 있는 차 여러 대) 더 잘게 다시 나눔
  - 건물: OSM 건물 모양 안(+ 여유 2.5 m)에 있는 건물 점을 그 건물로 (이름 있으면 이름 붙음, 예: 2호관)
          OSM에 없는 건물 점은 덩어리로 묶어서 "지도에 없는 건물"
  - 도로·식생·하늘 같은 바탕: 객체로 나누지 않고 종류별 층으로 둠 (뷰어에서 종류별로 켜고 끔)
  - 점 수가 너무 적은 조각은 객체로 안 만들고 그 종류 층에 그대로 둠

출력 (OUT/):
  obj_id.npy           점마다 객체 번호 (int32, merged_enu.ply 점 순서와 같음, 0 = 객체 아님)
  objects.json         객체 목록 (번호, 이름, 종류, 점 수, 중심, 크기, 방향) + 종류 목록
  objects.csv          같은 목록 (엑셀에서 열기)
  objects_summary.txt  종류별 개수
  objects_topview.png  위에서 본 그림 (객체마다 상자와 번호)
  ply/<번호>_<종류>.ply 객체마다 따로 저장한 점구름 (--no_ply 이면 생략)
  visibility.json      뷰어에서 숨긴 종류·객체 (뷰어가 씀. 없으면 빈 것으로 만듦, 있으면 그대로 둠)
"""
import argparse
import csv
import json
import os
import time

import cv2
import numpy as np

from ply_io import read_ply, write_ply

p = argparse.ArgumentParser()
p.add_argument("--ply", required=True)
p.add_argument("--labels", required=True)
p.add_argument("--buildings", default=None, help="OSM 건물 json (없으면 건물도 덩어리로만 나눔)")
p.add_argument("--roads", default=None, help="OSM 도로 json (그림 배경용)")
p.add_argument("--out", required=True)
p.add_argument("--min_pts", type=int, default=120, help="이보다 점이 적은 덩어리는 객체로 안 만듦")
p.add_argument("--bld_buffer", type=float, default=2.5, help="OSM 건물 모양 바깥 여유 (m)")
p.add_argument("--bld_min_pts", type=int, default=3000)
p.add_argument("--no_ply", action="store_true", help="객체별 PLY 파일 안 만듦")
a = p.parse_args()
OUT = os.path.expanduser(a.out)
os.makedirs(OUT, exist_ok=True)
t0 = time.time()

# ---------- 종류 이름 (한글) / 나누는 방법 ----------
KR = {
    "car": "차", "bus": "버스", "truck": "트럭", "caravan": "캠핑카", "trailer": "트레일러",
    "other vehicle": "기타 차량", "motorcycle": "오토바이", "bicycle": "자전거", "wheeled slow": "느린 탈것",
    "boat": "배", "person": "사람", "bicyclist": "자전거 탄 사람", "motorcyclist": "오토바이 탄 사람",
    "other rider": "기타 탄 사람", "bird": "새", "ground animal": "동물", "bench": "벤치",
    "bike rack": "자전거 거치대", "billboard": "간판", "catch basin": "빗물받이", "cctv camera": "CCTV",
    "fire hydrant": "소화전", "junction box": "분전함", "mailbox": "우체통", "manhole": "맨홀",
    "phone booth": "공중전화", "pothole": "포트홀", "street light": "가로등", "pole": "기둥",
    "traffic sign frame": "표지판 틀", "utility pole": "전봇대", "traffic light": "신호등",
    "traffic sign (back)": "표지판(뒷면)", "traffic sign (front)": "표지판(앞면)", "trash can": "쓰레기통",
    "banner": "현수막", "building": "건물",
    "road": "도로", "vegetation": "식생(나무·풀)", "fence": "울타리", "curb": "연석",
    "lane marking - general": "차선", "sidewalk": "인도", "lane marking - crosswalk": "횡단보도",
    "wall": "담장", "terrain": "흙·잔디", "sky": "하늘", "parking": "주차장 바닥", "barrier": "차단물",
    "ego vehicle": "우리 차(남은 점)", "mountain": "산", "guard rail": "가드레일",
    "pedestrian area": "보행 구역", "water": "물", "curb cut": "연석 경사로", "rail track": "철로",
    "bike lane": "자전거 도로", "sand": "모래", "snow": "눈", "tunnel": "터널", "car mount": "차량 거치대",
    "bridge": "다리", "service lane": "이면도로", "crosswalk - plain": "횡단보도(무늬 없음)",
}
# 객체로 나눌 종류: 이름 → (연결 복셀 크기 m, 한 개의 최대 길이 m)
THING = {
    "car": (0.25, 6.0), "bus": (0.3, 14), "truck": (0.3, 12), "caravan": (0.3, 9), "trailer": (0.3, 10),
    "other vehicle": (0.3, 9), "motorcycle": (0.2, 2.8), "bicycle": (0.15, 2.3), "wheeled slow": (0.2, 3),
    "boat": (0.3, 10), "person": (0.2, 1.5), "bicyclist": (0.2, 2.5), "motorcyclist": (0.2, 2.8),
    "other rider": (0.2, 2.8), "bird": (0.15, 1.0), "ground animal": (0.2, 2.0), "bench": (0.2, 3.5),
    "bike rack": (0.2, 4.0), "billboard": (0.3, 12), "catch basin": (0.15, 1.5), "cctv camera": (0.15, 1.0),
    "fire hydrant": (0.15, 1.0), "junction box": (0.2, 2.5), "mailbox": (0.15, 1.5), "manhole": (0.15, 1.5),
    "phone booth": (0.2, 2.5), "pothole": (0.2, 3.0), "street light": (0.2, 4.0), "pole": (0.2, 1.2),
    "traffic sign frame": (0.2, 3.0), "utility pole": (0.25, 2.0), "traffic light": (0.2, 2.5),
    "traffic sign (back)": (0.2, 2.5), "traffic sign (front)": (0.2, 2.5), "trash can": (0.15, 1.5),
    "banner": (0.2, 6.0),
}

lab_json = json.load(open(os.path.expanduser(a.labels)))
LNAME = {int(i): d["name"] for i, d in lab_json.items()}
LCOL = {int(i): tuple(int(c) for c in d["color"]) for i, d in lab_json.items()}
LNAME[255] = "unlabeled"
KR["unlabeled"] = "라벨 없음"
LCOL.setdefault(255, (128, 128, 128))


def kr(l):
    n = LNAME.get(l, str(l))
    return KR.get(n.lower(), n)


# ---------- 점구름 읽기 ----------
src = os.path.expanduser(a.ply)
V = read_ply(src, mmap=True)
N = len(V)
if "label" not in V.dtype.names:
    raise SystemExit("!!! 이 PLY에는 라벨이 없음 (clp_seg.sh로 라벨을 먼저 붙여야 함)")
P = np.empty((N, 3), np.float32)
for k, c in enumerate("xyz"):
    P[:, k] = V[c]
L = np.asarray(V["label"])
print(f"점 {N:,}개 읽음 ({time.time() - t0:.0f}초)")
cnt = np.bincount(L, minlength=256)
obj = np.zeros(N, np.int32)
objects = []

# ---------- 복셀 연결로 덩어리 찾기 (scipy 없이) ----------
OFF13 = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                  if (i, j, k) > (0, 0, 0)], np.int64)


def cc_graph(n, ei, ej):
    parent = np.arange(n)
    while True:
        pi, pj = parent[ei], parent[ej]
        d = pi != pj
        if not d.any():
            break
        lo, hi = np.minimum(pi[d], pj[d]), np.maximum(pi[d], pj[d])
        np.minimum.at(parent, hi, lo)
        while True:
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp
    return parent


def cc_points(Q, vox):
    """점 Q (n,3) → 덩어리 번호 (n,), 26방향으로 붙은 복셀끼리 같은 덩어리"""
    K = np.floor(Q / vox).astype(np.int64)
    K -= K.min(0) - 1
    S = K.max(0) + 2
    code = (K[:, 0] * S[1] + K[:, 1]) * S[2] + K[:, 2]
    u, inv = np.unique(code, return_inverse=True)
    n = len(u)
    ei, ej = [], []
    for d in OFF13:
        q = u + (d[0] * S[1] + d[1]) * S[2] + d[2]
        pos = np.minimum(np.searchsorted(u, q), n - 1)
        hit = u[pos] == q
        ei.append(np.flatnonzero(hit))
        ej.append(pos[hit])
    root = cc_graph(n, np.concatenate(ei), np.concatenate(ej)) if n > 1 else np.zeros(n, np.int64)
    return root[inv.ravel()]


def groups(comp, min_pts):
    """덩어리 번호 → 점이 min_pts 이상인 덩어리마다 점 인덱스 배열"""
    order = np.argsort(comp, kind="stable")
    _, st, ct = np.unique(comp[order], return_index=True, return_counts=True)
    return [order[s:s + c] for s, c in zip(st, ct) if c >= min_pts]


def shape(Q):
    """방향 있는 상자: 중심, (길이, 폭, 높이), 방향(도), 축 정렬 범위 (튀는 점 1% 제외)"""
    xy = Q[:, :2].astype(np.float64)
    m = xy.mean(0)
    if len(Q) >= 3:
        w, v = np.linalg.eigh(np.cov((xy - m).T))
        ax = v[:, 1]
    else:
        ax = np.array([1.0, 0.0])
    if ax[0] < 0:
        ax = -ax
    pe = np.array([-ax[1], ax[0]])
    u, s = (xy - m) @ ax, (xy - m) @ pe
    u0, u1 = np.percentile(u, [1, 99])
    s0, s1 = np.percentile(s, [1, 99])
    z0, z1 = np.percentile(Q[:, 2], [1, 99])
    c = m + ax * (u0 + u1) / 2 + pe * (s0 + s1) / 2
    lo = np.percentile(Q, 1, axis=0)
    hi = np.percentile(Q, 99, axis=0)
    return ([float(c[0]), float(c[1]), float((z0 + z1) / 2)],
            [float(u1 - u0), float(s1 - s0), float(z1 - z0)],
            float(np.degrees(np.arctan2(ax[1], ax[0]))), lo, hi)


def split(Q, vox, maxlen, min_pts, depth=0):
    out = []
    for g in groups(cc_points(Q, vox), min_pts):
        size = shape(Q[g])[1]
        if size[0] > maxlen and depth < 2 and vox * 0.6 >= 0.06:
            sub = split(Q[g], vox * 0.6, maxlen, min_pts, depth + 1)
            if len(sub) >= 2 and sum(len(s) for s in sub) >= 0.7 * len(g):
                out += [g[s] for s in sub]
                continue
        out.append(g)
    return out


def add_object(idx, l, kind, name=None, src_kind="cc", maxlen=None):
    oid = len(objects) + 1
    c, size, yaw, lo, hi = shape(P[idx])
    obj[idx] = oid
    o = {"id": oid, "label": int(l), "cls": LNAME.get(l, str(l)), "kr": kr(l), "kind": kind,
         "name": name, "n": int(len(idx)), "c": [round(x, 3) for x in c], "size": [round(x, 3) for x in size],
         "yaw": round(yaw, 1), "lo": [round(float(x), 3) for x in lo], "hi": [round(float(x), 3) for x in hi],
         "src": src_kind}
    if maxlen is not None and size[0] > maxlen * 1.3:
        o["big"] = True                                       # 여러 개가 붙어 있을 수 있음
    objects.append(o)
    return o


# ---------- 1) 차·사람·기둥·표지판 같은 것 ----------
name_to_l = {v.lower(): k for k, v in LNAME.items()}
for nm, (vox, maxlen) in THING.items():
    l = name_to_l.get(nm)
    if l is None or cnt[l] < a.min_pts:
        continue
    idx = np.flatnonzero(L == l)
    parts = split(P[idx], vox, maxlen, a.min_pts)
    parts.sort(key=lambda g: (round(float(P[idx[g], 0].mean()), 1), float(P[idx[g], 1].mean())))
    k0 = len(objects)
    for j, g in enumerate(parts, 1):
        add_object(idx[g], l, "thing", f"{kr(l)} #{j}", maxlen=maxlen)
    n_in = int((obj[idx] > 0).sum())
    nbig = sum(1 for o in objects[k0:] if o.get("big"))
    print(f"  {kr(l)}: {len(parts)}개 (점 {n_in:,}/{len(idx):,} 객체에 들어감"
          + (f", 너무 긴 것 {nbig}개" if nbig else "") + ")")

# ---------- 2) 건물: OSM 모양으로 ----------
lb = name_to_l.get("building")
if lb is not None and cnt[lb] > 0:
    idx = np.flatnonzero(L == lb)
    rest = idx
    if a.buildings and os.path.exists(os.path.expanduser(a.buildings)):
        B = [b for b in json.load(open(os.path.expanduser(a.buildings))) if b.get("t") != "pitch"]
        ppm = 4.0
        Q = P[idx, :2]
        allp = np.concatenate([np.array(b["p"], np.float64) for b in B] + [Q[::max(1, len(Q) // 200000)]])
        lo = allp.min(0) - a.bld_buffer - 5
        hi = allp.max(0) + a.bld_buffer + 5
        Wd, Hd = int((hi[0] - lo[0]) * ppm) + 1, int((hi[1] - lo[1]) * ppm) + 1
        grid = np.zeros((Hd, Wd), np.int32)
        order = sorted(range(len(B)), key=lambda i: -cv2.contourArea(np.array(B[i]["p"], np.float32)))
        for i in order:                                       # 작은 건물을 나중에 (겹치면 작은 쪽 우선)
            pp = np.array(B[i]["p"], np.float64)
            q = np.stack([(pp[:, 0] - lo[0]) * ppm, (pp[:, 1] - lo[1]) * ppm], 1).astype(np.int32)
            cv2.fillPoly(grid, [q], i + 1)
        if not (grid > 0).any():
            raise SystemExit("!!! OSM 건물이 점구름 범위 밖에 있음")
        srcm = (grid == 0).astype(np.uint8)
        dist, lab = cv2.distanceTransformWithLabels(srcm, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(lab.max() + 1, np.int32)
        lut[lab[grid > 0]] = grid[grid > 0]
        near = lut[lab]
        near[dist > a.bld_buffer * ppm] = 0
        gx = np.clip(((Q[:, 0] - lo[0]) * ppm).astype(np.int64), 0, Wd - 1)
        gy = np.clip(((Q[:, 1] - lo[1]) * ppm).astype(np.int64), 0, Hd - 1)
        bid = near[gy, gx]
        k_un = 0
        for i in range(len(B)):
            g = idx[bid == i + 1]
            if len(g) < a.bld_min_pts:
                continue
            nm = B[i].get("n") or ""
            if not nm:
                k_un += 1
                nm = f"건물(이름 없음) #{k_un}"
            o = add_object(g, lb, "building", nm, src_kind="osm")
            o["osm_index"] = i
            print(f"  건물 {nm}: 점 {len(g):,}")
        rest = idx[bid == 0]
    if len(rest) >= a.bld_min_pts:
        parts = split(P[rest], 0.5, 1e9, a.bld_min_pts)
        parts.sort(key=lambda g: -len(g))
        for j, g in enumerate(parts, 1):
            add_object(rest[g], lb, "building", f"지도에 없는 건물 #{j}")
        print(f"  지도(OSM)에 없는 건물 덩어리: {len(parts)}개")

# ---------- 저장 ----------
np.save(os.path.join(OUT, "obj_id.npy"), obj)
classes = {}
for l in np.flatnonzero(cnt):
    nm = LNAME.get(int(l), str(l))
    kind = "building" if nm.lower() == "building" else ("thing" if nm.lower() in THING else "stuff")
    classes[str(int(l))] = {"name": nm, "kr": kr(int(l)), "kind": kind, "n": int(cnt[l]),
                            "color": list(LCOL.get(int(l), (128, 128, 128))),
                            "n_obj": sum(1 for o in objects if o["label"] == l)}
meta = {"source_ply": os.path.abspath(src), "n_points": int(N), "ply_bytes": os.path.getsize(src),
        "made": time.strftime("%Y-%m-%d %H:%M"), "classes": classes, "objects": objects}
json.dump(meta, open(os.path.join(OUT, "objects.json"), "w"), ensure_ascii=False, indent=1)
vis = os.path.join(OUT, "visibility.json")
if not os.path.exists(vis):
    json.dump({"hidden_classes": [], "hidden_objects": []}, open(vis, "w"), ensure_ascii=False, indent=1)

with open(os.path.join(OUT, "objects.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["번호", "이름", "종류", "라벨", "점 수", "중심 x(동)", "중심 y(북)", "중심 z(위)",
                "길이 m", "폭 m", "높이 m", "방향 도", "붙어 있을 수 있음"])
    for o in objects:
        w.writerow([o["id"], o["name"], o["kr"], o["cls"], o["n"], *o["c"], *o["size"], o["yaw"],
                    "예" if o.get("big") else ""])

lines = [f"객체 분리 결과 ({meta['made']})", f"원본: {src} (점 {N:,}개)", ""]
n_obj_pts = int((obj > 0).sum())
lines.append(f"객체 {len(objects):,}개, 객체에 들어간 점 {n_obj_pts:,}개 ({100 * n_obj_pts / N:.1f}%)")
lines.append("")
lines.append("[객체로 나눈 종류]")
for l, c in sorted(classes.items(), key=lambda kv: -kv[1]["n_obj"]):
    if c["n_obj"]:
        nb = sum(1 for o in objects if o["label"] == int(l) and o.get("big"))
        lines.append(f"  {c['kr']}: {c['n_obj']}개" + (f" (그중 {nb}개는 여러 개가 붙어 있을 수 있음)" if nb else ""))
lines.append("")
lines.append("[건물]")
for o in objects:
    if o["kind"] == "building":
        lines.append(f"  #{o['id']} {o['name']}: 점 {o['n']:,}, 크기 {o['size'][0]:.0f}×{o['size'][1]:.0f}×{o['size'][2]:.0f} m")
lines.append("")
lines.append("[바탕 층 (객체로 안 나눔, 뷰어에서 종류별로 켜고 끔)]")
for l, c in sorted(classes.items(), key=lambda kv: -kv[1]["n"]):
    if c["kind"] == "stuff":
        lines.append(f"  {c['kr']}: 점 {c['n']:,}")
open(os.path.join(OUT, "objects_summary.txt"), "w").write("\n".join(lines) + "\n")

# ---------- 객체별 PLY ----------
if not a.no_ply:
    os.makedirs(os.path.join(OUT, "ply"), exist_ok=True)
    C = np.empty((N, 3), np.uint8)
    for k, c in enumerate("rgb"):
        C[:, k] = V[c]
    order = np.argsort(obj, kind="stable")
    _, st, ct = np.unique(obj[order], return_index=True, return_counts=True)
    ids = obj[order][st]
    for i, s, c in zip(ids, st, ct):
        if i == 0:
            continue
        g = np.sort(order[s:s + c])
        o = objects[i - 1]
        slug = o["cls"].lower().replace(" ", "_").replace("(", "").replace(")", "")
        write_ply(os.path.join(OUT, "ply", f"{i:05d}_{slug}.ply"), P[g], C[g], L[g])
    del C

# ---------- 위에서 본 그림 ----------
okp = obj > 0
lo = np.percentile(P[:, :2], 0.2, axis=0) - 15
hi = np.percentile(P[:, :2], 99.8, axis=0) + 15
k = 2400 / float((hi - lo).max())
Wd, Hd = int((hi[0] - lo[0]) * k) + 1, int((hi[1] - lo[1]) * k) + 1


def px(Q):
    return np.stack([(Q[:, 0] - lo[0]) * k, Hd - 1 - (Q[:, 1] - lo[1]) * k], 1).astype(np.int32)


img = np.full((Hd, Wd, 3), 255, np.uint8)
if a.roads and os.path.exists(os.path.expanduser(a.roads)):
    for g in json.load(open(os.path.expanduser(a.roads))):
        cv2.polylines(img, [px(np.array(g))], False, (225, 225, 225), max(2, int(6 * k)), cv2.LINE_AA)
st = max(1, N // 6_000_000)
bg = np.flatnonzero(~okp[::st]) * st
q = px(P[bg])
m = (q[:, 0] >= 0) & (q[:, 0] < Wd) & (q[:, 1] >= 0) & (q[:, 1] < Hd)
img[q[m, 1], q[m, 0]] = (200, 200, 200)
fg = np.flatnonzero(okp)
fg = fg[::max(1, len(fg) // 4_000_000)]
q = px(P[fg])
m = (q[:, 0] >= 0) & (q[:, 0] < Wd) & (q[:, 1] >= 0) & (q[:, 1] < Hd)
pal = np.full((256, 3), 128, np.uint8)
for l, c in LCOL.items():
    pal[l] = c[::-1]                                          # BGR
img[q[m, 1], q[m, 0]] = pal[L[fg[m]]]
for o in objects:
    cx, cy, _ = o["c"]
    ln, wd, _ = o["size"]
    box = cv2.boxPoints(((cx, cy), (max(ln, 0.3), max(wd, 0.3)), o["yaw"]))
    col = (0, 0, 200) if o.get("big") else (40, 40, 40)
    cv2.polylines(img, [px(box)], True, col, 1 if o["kind"] == "thing" else 2, cv2.LINE_AA)
    if o["kind"] == "building" or o["cls"].lower() in ("car", "bus", "truck"):
        t = px(np.array([[cx, cy]]))[0]
        cv2.putText(img, str(o["id"]), (int(t[0]) + 3, int(t[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45 if o["kind"] == "thing" else 0.8, (0, 0, 0), 1, cv2.LINE_AA)
leg = sorted([(c["n_obj"], c["name"], c["color"]) for c in classes.values() if c["n_obj"]], reverse=True)[:16]
for j, (n, nm, col) in enumerate(leg):
    cv2.rectangle(img, (20, 20 + 24 * j), (38, 38 + 24 * j), tuple(int(x) for x in col[::-1]), -1)
    cv2.putText(img, f"{nm}: {n}", (46, 35 + 24 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
bar = int(20 * k)
cv2.line(img, (30, Hd - 30), (30 + bar, Hd - 30), (0, 0, 0), 4)
cv2.putText(img, "20 m", (30, Hd - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
cv2.imwrite(os.path.join(OUT, "objects_topview.png"), img)

print("\n".join(lines))
print(f"\n끝 ({time.time() - t0:.0f}초). 결과: {OUT}")
