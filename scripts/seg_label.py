"""사진마다 의미 라벨(도로, 인도, 건물, 나무, 차, 사람 …) 붙이기 — Mask2Former (Mapillary Vistas, 거리 사진 학습)

- LingBot이 쓴 사진(pred.npz의 frame_paths)만 처리해서 RUN/seg/<사진번호>.png 로 저장 (LingBot 깊이와 같은 518x294, 값 = 라벨 번호)
- 이미 만든 사진은 건너뜀 (중간에 끊겨도 다시 실행하면 이어서)
- 라벨 이름과 색: OUT_LABELS (json), 확인용 겹침 사진: RUN/seg/preview_*.jpg

사용: python seg_label.py --runs 02_runs/femto_104014_win 02_runs/x3_d1_front ... --labels_out 00_docs/seg_labels.json
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

MODEL = "facebook/mask2former-swin-large-mapillary-vistas-panoptic"

# 보기 좋은 색 (이름에 이 낱말이 들어가면), 나머지는 이름으로 정한 색
COLOR_RULES = [("sky", (70, 130, 180)), ("road", (128, 64, 128)), ("lane marking", (255, 255, 255)),
               ("crosswalk", (200, 200, 200)), ("sidewalk", (244, 35, 232)), ("curb", (196, 196, 196)),
               ("parking", (250, 170, 160)), ("building", (230, 140, 40)), ("wall", (190, 153, 153)),
               ("fence", (180, 165, 180)), ("vegetation", (60, 160, 40)), ("terrain", (152, 251, 152)),
               ("person", (220, 20, 60)), ("cyclist", (255, 0, 100)), ("rider", (255, 0, 100)),
               ("car mount", (40, 40, 40)), ("ego vehicle", (40, 40, 40)),
               ("car", (0, 0, 230)), ("truck", (0, 0, 120)), ("bus", (0, 60, 100)), ("bicycle", (119, 11, 32)),
               ("motorcycle", (0, 0, 180)), ("vehicle", (0, 80, 200)), ("pole", (153, 153, 153)),
               ("traffic sign", (220, 220, 0)), ("traffic light", (250, 170, 30)), ("street light", (210, 210, 100))]


def label_color(name, i):
    n = name.lower()
    for k, c in COLOR_RULES:
        if k in n:
            return list(c)
    rng = np.random.default_rng(i * 7919 + 13)
    return [int(v) for v in rng.integers(40, 230, 3)]


def frame_list(run):
    pz = os.path.join(run, "lingbot", "pred.npz")
    if os.path.exists(pz):
        return [str(x) for x in np.load(pz)["frame_paths"]]
    import glob
    return sorted(glob.glob(os.path.join(run, "color", "*.jpg")))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels_out", required=True)
    p.add_argument("--model", default=MODEL, help="Hugging Face 모델 이름 (시험용: dummy)")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--in_size", default="1024x576", help="모델에 넣는 사진 크기 (32의 배수)")
    p.add_argument("--out_size", default="518x294", help="저장 크기 = LingBot 깊이 크기")
    a = p.parse_args()
    iw, ih = [int(v) for v in a.in_size.split("x")]
    ow, oh = [int(v) for v in a.out_size.split("x")]
    t0 = time.time()

    if a.model == "dummy":                                   # 시험용: 사진 줄 위치로 가짜 라벨
        id2label = {0: "Sky", 1: "Building", 2: "Road", 3: "Car"}

        def predict(imgs):
            out = []
            for _ in imgs:
                s = np.zeros((oh, ow), np.uint8)
                s[oh // 3:], s[2 * oh // 3:] = 1, 2
                s[2 * oh // 3:, ow // 3: ow // 2] = 3
                out.append(s)
            return out
    else:
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        proc = AutoImageProcessor.from_pretrained(a.model)
        model = Mask2FormerForUniversalSegmentation.from_pretrained(a.model).to(dev).eval()
        id2label = {int(k): v for k, v in model.config.id2label.items()}
        print(f"모델: {a.model} ({len(id2label)}개 라벨, {dev}) ({time.time() - t0:.0f}초)", flush=True)

        @torch.no_grad()
        def predict(imgs):
            inp = proc(images=imgs, return_tensors="pt", do_resize=False)
            inp = {k: v.to(dev) for k, v in inp.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(dev == "cuda")):
                out = model(**inp)
            segs = proc.post_process_semantic_segmentation(out, target_sizes=[(oh, ow)] * len(imgs))
            return [s.to("cpu").numpy().astype(np.uint8) for s in segs]

    labels = {i: dict(name=n, color=label_color(n, i)) for i, n in sorted(id2label.items())}
    os.makedirs(os.path.dirname(os.path.abspath(os.path.expanduser(a.labels_out))), exist_ok=True)
    json.dump(labels, open(os.path.expanduser(a.labels_out), "w"), ensure_ascii=False, indent=1)
    pal = np.zeros((256, 3), np.uint8)
    for i, d in labels.items():
        pal[i] = d["color"][::-1]                            # BGR

    for run in a.runs:
        run = os.path.expanduser(run).rstrip("/")
        out_dir = os.path.join(run, "seg")
        os.makedirs(out_dir, exist_ok=True)
        json.dump(labels, open(os.path.join(out_dir, "labels.json"), "w"), ensure_ascii=False, indent=1)
        paths = frame_list(run)
        todo = [q for q in paths if not os.path.exists(os.path.join(out_dir, os.path.splitext(os.path.basename(q))[0] + ".png"))]
        print(f"[{os.path.basename(run)}] 사진 {len(paths)}장 중 새로 할 것 {len(todo)}장", flush=True)
        cnt = np.zeros(256, np.int64)
        for b0 in range(0, len(todo), a.batch):
            batch = todo[b0:b0 + a.batch]
            imgs = [cv2.resize(cv2.imread(q), (iw, ih), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy() for q in batch]
            segs = predict(imgs)
            for q, s, im in zip(batch, segs, imgs):
                stem = os.path.splitext(os.path.basename(q))[0]
                cv2.imwrite(os.path.join(out_dir, stem + ".png"), s)
                cnt += np.bincount(s.ravel(), minlength=256)
                if int(stem) % 300 == 0:                    # 확인용 겹침 사진
                    base = cv2.resize(im[:, :, ::-1], (ow, oh))
                    cv2.imwrite(os.path.join(out_dir, f"preview_{stem}.jpg"),
                                np.hstack([base, cv2.addWeighted(base, 0.45, pal[s], 0.55, 0)]))
            if (b0 // a.batch) % 50 == 0:
                print(f"  {min(b0 + a.batch, len(todo))}/{len(todo)}장 ({time.time() - t0:.0f}초)", flush=True)
        if cnt.sum():
            top = np.argsort(cnt)[::-1][:8]
            print("  많은 라벨: " + ", ".join(f"{labels[int(i)]['name']} {100 * cnt[i] / cnt.sum():.0f}%"
                                         for i in top if cnt[i] > 0 and int(i) in labels), flush=True)
    print(f"끝 ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()
