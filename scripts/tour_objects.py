"""360 투어 사진 위 객체 라벨: 사진에서 찾은 객체를 3D 지도로 옮겨 위치·높이를 붙이고, 여러 시점의 같은 객체를 하나로

1) 찾기: 사람 지운 360 사진마다 Mask2Former(파놉틱: 객체 하나하나를 따로 나눔)로 가로등·기둥·표지판·차 등
2) 위치: 사진 속 픽셀 → 방향(360 사진 방위 보정값 사용) → 3D 지도로 광선을 쏴서 처음 닿는 점
         땅에 선 것(기둥·가로등·차·벤치 등)은 밑동 픽셀에서 쏴서 땅에 닿는 곳 = 그 객체가 선 자리
         공중에 있는 것(표지판·신호등·현수막)은 객체 픽셀 여러 개에서 쏴서 가까운 쪽 중앙값
3) 높이: 기둥·가로등·전신주·신호등은 꼭대기 픽셀 각도와 수평 거리로 (꼭대기 높이 - 밑동 높이)
4) 합치기: 같은 종류가 2 m 안이면 같은 객체 → 객체 목록(종류별 개수), 객체마다 가장 가까이서 본 시점
출력: tour.json에 scenes[].obj, objects 추가 → 뷰어에서 라벨·지도 표시, objects.csv, objects_report.txt

사용: python tour_objects.py --tour 04_tour/campus_v3 --cloud merged_geo.ply
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_io import read_ply  # noqa: E402

MODEL = "facebook/mask2former-swin-large-mapillary-vistas-panoptic"
# 영어 라벨 → (한국어, 땅에 서 있나, 높이 잴까, 최소 픽셀)
CLS = {
    "Street Light": ("가로등", True, True, 120), "Pole": ("기둥", True, True, 120),
    "Utility Pole": ("전신주", True, True, 150), "Traffic Light": ("신호등", False, True, 60),
    "Traffic Sign (Front)": ("표지판", False, False, 60), "Traffic Sign (Back)": ("표지판", False, False, 60),
    "Car": ("차", True, False, 400), "Truck": ("트럭", True, False, 400), "Bus": ("버스", True, False, 600),
    "Motorcycle": ("오토바이", True, False, 150), "Bicycle": ("자전거", True, False, 150),
    "Bench": ("벤치", True, False, 150), "Trash Can": ("쓰레기통", True, False, 80),
    "Fire Hydrant": ("소화전", True, False, 50), "Bike Rack": ("자전거 거치대", True, False, 150),
    "Mailbox": ("우체통", True, False, 60), "Banner": ("현수막", False, False, 150),
    "Billboard": ("광고판", False, False, 300), "CCTV Camera": ("CCTV", False, False, 30),
    "Junction Box": ("분전함", True, False, 80), "Phone Booth": ("공중전화", True, False, 150),
}


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tour", required=True)
    p.add_argument("--cloud", required=True)
    p.add_argument("--seg_w", type=int, default=2048)
    p.add_argument("--vox", type=float, default=0.1, help="광선이 닿았는지 볼 칸 크기 (m)")
    p.add_argument("--min_pts", type=int, default=2, help="칸에 점이 이만큼 있어야 '닿음'")
    p.add_argument("--max_range", type=float, default=35.0)
    p.add_argument("--merge_r", type=float, default=2.0)
    p.add_argument("--min_score", type=float, default=0.6)
    a = p.parse_args()
    T = a.tour
    D = json.load(open(os.path.join(T, "tour.json")))
    pdir = os.path.join(T, D.get("pano_dir", "pano"))
    t0 = time.time()

    # ---------- 3D 지도: 0.2 m 칸 점유 (광선 쏘기용)
    v = read_ply(a.cloud)
    xyz = np.stack([v["x"], v["y"], v["z"]], -1).astype(np.float32)
    del v
    q = np.floor(xyz / a.vox).astype(np.int64) + (1 << 20)
    key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
    del q, xyz
    uk, cnt = np.unique(key, return_counts=True)
    occ = uk[cnt >= a.min_pts]
    del key, uk, cnt
    print(f"3D 지도 점유 칸 {len(occ):,}개 ({a.vox} m, 점 {a.min_pts}개 이상) ({time.time() - t0:.0f}초)", flush=True)

    steps = np.arange(1.5, a.max_range, a.vox * 0.5)

    def cast(origin, dirs):
        """dirs (k,3) 단위벡터 → 처음 닿는 거리 (못 닿으면 nan)"""
        P = origin[None, None, :] + dirs[:, None, :] * steps[None, :, None]
        qq = np.floor(P / a.vox).astype(np.int64) + (1 << 20)
        kk = (qq[..., 0] << 42) | (qq[..., 1] << 21) | qq[..., 2]
        pos = np.searchsorted(occ, kk)
        pos = np.clip(pos, 0, len(occ) - 1)
        hit = occ[pos] == kk
        first = np.where(hit.any(1), hit.argmax(1), -1)
        # 비스듬히 닿으면 같은 겉면 칸을 여러 개 지나감 → 처음 닿은 구간의 가운데를 씀 (안 그러면 땅이 앞당겨짐)
        out = np.full(len(dirs), np.nan)
        for r_ in np.where(first >= 0)[0]:
            f = first[r_]
            e = f
            while e + 1 < hit.shape[1] and hit[r_, e + 1] and e - f < 60:
                e += 1
            out[r_] = steps[(f + e) // 2]
        return out

    # ---------- 분할 모델
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL).to("cuda").eval()
    id2 = model.config.id2label
    want = {int(k): v for k, v in id2.items() if v in CLS}
    print(f"찾을 종류 {len(want)}개: {sorted(set(CLS[v][0] for v in want.values()))}", flush=True)

    W = a.seg_w
    H = W // 2
    dets = []
    for si, s in enumerate(D["scenes"]):
        img = cv2.imread(os.path.join(pdir, s["file"]))
        if img is None:
            continue
        small = np.ascontiguousarray(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        inp = {k: v.to("cuda") for k, v in proc(images=[small], return_tensors="pt").items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = model(**inp)
        r = proc.post_process_panoptic_segmentation(out, target_sizes=[(H, W)], threshold=a.min_score,
                                                    label_ids_to_fuse=set())[0]
        seg = r["segmentation"].cpu().numpy()
        cam = np.array([s["x"], s["y"], s["z"]], np.float64)
        for inf in r["segments_info"]:
            lab = id2[inf["label_id"]]
            if lab not in CLS:
                continue
            ko, ground, tall, minpx = CLS[lab]
            vv, uu = np.nonzero(seg == inf["id"])
            if len(vv) < minpx or vv.max() > H * 0.92:          # 너무 작거나 발밑(장비)에 붙은 것은 뺌
                continue
            yaw = (uu / W - 0.5) * 360.0
            pit = (0.5 - vv / H) * 180.0
            b = np.radians(yaw - s["nq"])                        # 방위 (북쪽 0, 시계 방향)
            pr = np.radians(pit)
            if ground:                                           # 밑동 픽셀들(아래 5%)에서 쏨
                sel = vv >= np.percentile(vv, 95)
            else:
                sel = np.random.default_rng(0).choice(len(vv), min(40, len(vv)), replace=False)
                sel = np.isin(np.arange(len(vv)), sel)
            dirs = np.stack([np.sin(b[sel]) * np.cos(pr[sel]), np.cos(b[sel]) * np.cos(pr[sel]), np.sin(pr[sel])], 1)
            d = cast(cam, dirs)
            if np.isfinite(d).sum() < max(2, 0.3 * len(d)):
                continue
            dd = np.nanmedian(d) if ground else np.nanpercentile(d, 30)
            k = np.nanargmin(np.abs(d - dd))
            P = cam + dirs[k] * dd
            hdist = float(np.hypot(*(P[:2] - cam[:2])))
            hgt = None
            if tall:
                top = np.radians(pit.max())
                hgt = float(cam[2] + hdist * np.tan(top) - P[2])
                if not (0.5 < hgt < 25):
                    hgt = None
            u_c = float(np.median(uu))
            dets.append(dict(scene=si, cls=ko, E=float(P[0]), N=float(P[1]), U=float(P[2]), dist=hdist, h=hgt,
                             yaw=float(wrap((u_c / W - 0.5) * 360.0)), pitch=float(np.clip(np.median(pit), -60, 60)),
                             score=float(inf.get("score", 1.0))))
        if si % 50 == 0:
            print(f"  {si}/{len(D['scenes'])}  찾은 객체 {len(dets)}  ({time.time() - t0:.0f}초)", flush=True)

    # ---------- 같은 객체 합치기 (같은 종류, 2 m 안, 가까이서 본 것 먼저)
    objs = []
    for dt in sorted(dets, key=lambda x: x["dist"]):
        best = None
        for o in objs:
            if o["cls"] == dt["cls"] and np.hypot(o["E"] - dt["E"], o["N"] - dt["N"]) < a.merge_r:
                best = o
                break
        if best is None:
            best = dict(id=len(objs), cls=dt["cls"], E=dt["E"], N=dt["N"], U=dt["U"], hs=[], seen=[], best=dt["scene"],
                        bdist=dt["dist"])
            objs.append(best)
        best["seen"].append(dt["scene"])
        if dt["h"] is not None:
            best["hs"].append(dt["h"])
        dt["obj"] = best["id"]
    for o in objs:
        o["h"] = round(float(np.median(o["hs"])), 1) if o["hs"] else None
        o["n"] = len(set(o["seen"]))
        for k in ("E", "N", "U"):
            o[k] = round(o[k], 2)
        o["seen"] = sorted(set(o["seen"]))[:30]
        del o["hs"]
    keep = {o["id"] for o in objs if o["n"] >= 2 or o["bdist"] < 8}   # 한 번만, 멀리서 본 것은 오검출일 수 있어 뺌
    objs = [o for o in objs if o["id"] in keep]

    for s in D["scenes"]:
        s["obj"] = []
    for dt in dets:
        if dt["obj"] in keep and dt["dist"] < 25:
            D["scenes"][dt["scene"]]["obj"].append(dict(o=dt["obj"], yaw=round(dt["yaw"], 1), pitch=round(dt["pitch"], 1),
                                                        d=round(dt["dist"], 1)))
    D["objects"] = [{k: o[k] for k in ("id", "cls", "E", "N", "U", "h", "n", "best")} for o in objs]
    json.dump(D, open(os.path.join(T, "tour.json"), "w"))

    from collections import Counter
    c = Counter(o["cls"] for o in objs)
    lines = [f"사진에서 찾은 객체 {len(dets):,}개 → 같은 객체 합친 뒤 {len(objs):,}개 (2번 이상 보였거나 8 m 안에서 본 것)"]
    lines.append("종류별: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    hs = [o["h"] for o in objs if o["h"]]
    for k in ("가로등", "기둥", "전신주"):
        hk = [o["h"] for o in objs if o["cls"] == k and o["h"]]
        if hk:
            lines.append(f"{k} 높이 중앙값 {np.median(hk):.1f} m ({len(hk)}개)")
    msg = "\n".join(lines)
    print(msg)
    open(os.path.join(T, "objects_report.txt"), "w").write(msg + "\n")
    with open(os.path.join(T, "objects.csv"), "w") as f:
        f.write("id,종류,동_m,북_m,높이좌표_m,높이_m,본_시점수,가장_가까운_시점\n")
        for o in objs:
            f.write(f"{o['id']},{o['cls']},{o['E']},{o['N']},{o['U']},{o['h'] or ''},{o['n']},{o['best']}\n")
    print(f"저장: {T}/tour.json (objects), objects.csv ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
