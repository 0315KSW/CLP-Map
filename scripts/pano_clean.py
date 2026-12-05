"""360 투어 사진에서 사람 지우기

1) 사람 찾기: Mask2Former (Mapillary Vistas, 거리 사진으로 학습) → Person, Bicyclist, Motorcyclist, Other Rider
2) 사람 적은 순간 고르기 (도보 촬영만): 시점마다 앞뒤 1초(0.5초 간격 5장) 중 사람이 가장 적은 장면
   (걸으면 1초에 약 1.2 m 이동 = GPS 오차 안쪽이라 위치는 그대로 둠. 차는 1초에 수 m라 고르지 않음)
3) 남은 사람 지우기: LaMa(사진 지우기용 공개 모델)로 주변 배경을 채움. 설치·불러오기에 실패하면 OpenCV 지우기로 대신함
   카메라 바로 아래(발밑, 들고 다닌 장비·차 지붕)도 같이 채움
→ pano_clean/ 에 저장하고 tour.json에 pano_dir 기록 (원본 pano/ 는 그대로)

사용: python pano_clean.py --tour 04_tour/campus_v2 --video 이름=영상.mp4 ... [--pick_shoots 1125_walk]
"""
import argparse
import json
import os
import subprocess
import time

import cv2
import numpy as np

MODEL = "facebook/mask2former-swin-large-mapillary-vistas-panoptic"
REMOVE = ("person", "bicyclist", "motorcyclist", "other rider")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tour", required=True)
    p.add_argument("--video", action="append", default=[], help="촬영이름=360영상 (사람 적은 순간 고를 때 사용)")
    p.add_argument("--pick_shoots", default="1125_walk", help="앞뒤 1초에서 사람 적은 순간을 고를 촬영 (쉼표)")
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--seg_w", type=int, default=2048)
    p.add_argument("--nadir", type=float, default=0.10, help="사진 아래 몇 %를 발밑으로 보고 채울지")
    p.add_argument("--dilate", type=int, default=9)
    a = p.parse_args()
    T = a.tour
    D = json.load(open(os.path.join(T, "tour.json")))
    vids = dict(v.split("=", 1) for v in a.video)
    pick = set(a.pick_shoots.split(",")) if a.pick_shoots else set()
    os.makedirs(os.path.join(T, "pano_clean"), exist_ok=True)
    os.makedirs(os.path.join(T, "_tmp"), exist_ok=True)
    t0 = time.time()

    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
    dev = "cuda"
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL).to(dev).eval()
    rm_ids = [int(k) for k, v in model.config.id2label.items() if v.lower() in REMOVE]
    print(f"Mask2Former 준비 ({time.time() - t0:.0f}초), 지울 라벨: "
          f"{[model.config.id2label[i] for i in rm_ids]}", flush=True)

    lama = None
    try:
        from simple_lama_inpainting import SimpleLama
        lama = SimpleLama()
        print("LaMa 준비", flush=True)
    except Exception as e:
        print(f"LaMa 못 씀 ({type(e).__name__}: {e}) → OpenCV 지우기로 대신함", flush=True)

    def person_mask(bgr):
        h = a.seg_w // 2
        small = cv2.resize(bgr, (a.seg_w, h), interpolation=cv2.INTER_AREA)
        inp = proc(images=[np.ascontiguousarray(small[:, :, ::-1])], return_tensors="pt")
        inp = {k: v.to(dev) for k, v in inp.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = model(**inp)
        seg = proc.post_process_semantic_segmentation(out, target_sizes=[(h, a.seg_w)])[0].cpu().numpy()
        return np.isin(seg, rm_ids)

    def grab(video, t, path):
        subprocess.run([a.ffmpeg, "-v", "error", "-y", "-ss", f"{max(t, 0):.2f}", "-i", video, "-frames:v", "1",
                        "-vf", "scale=4096:2048", "-q:v", "3", path], check=True)
        return cv2.imread(path)

    before, after, changed, big = [], [], 0, 0
    for k, s in enumerate(D["scenes"]):
        dst = os.path.join(T, "pano_clean", s["file"])
        if os.path.exists(dst):
            continue
        img = cv2.imread(os.path.join(T, "pano", s["file"]))
        m = person_mask(img)
        r0 = m.mean()
        best = (r0, img, m, 0.0)
        if s["shoot"] in pick and s["shoot"] in vids and r0 > 0.001:
            for dt in (-1.0, -0.5, 0.5, 1.0):
                alt = grab(vids[s["shoot"]], s["t"] + dt, os.path.join(T, "_tmp", "alt.jpg"))
                if alt is None:
                    continue
                ma = person_mask(alt)
                if ma.mean() < best[0]:
                    best = (ma.mean(), alt, ma, dt)
        r1, img, m, dt = best
        if dt != 0.0:
            changed += 1
            s["t_used"] = round(s["t"] + dt, 2)
        before.append(r0)
        after.append(r1)
        big += r1 > 0.03
        # 지울 영역: 사람 + 발밑 띠, 조금 넓혀서
        hh, ww = m.shape
        mk = m.astype(np.uint8) * 255
        mk[int(hh * (1 - a.nadir)):] = 255
        mk = cv2.dilate(mk, np.ones((a.dilate, a.dilate), np.uint8))
        small = cv2.resize(img, (ww, hh), interpolation=cv2.INTER_AREA)
        if lama is not None:
            from PIL import Image
            res = lama(Image.fromarray(np.ascontiguousarray(small[:, :, ::-1])), Image.fromarray(mk))
            fill = np.array(res)[:hh, :ww, ::-1]
        else:
            fill = cv2.inpaint(small, mk, 7, cv2.INPAINT_TELEA)
        # 원본 해상도에 지운 부분만 덮기 (나머지는 원본 선명도 유지)
        H, W = img.shape[:2]
        mk_big = cv2.GaussianBlur(cv2.resize(mk, (W, H), interpolation=cv2.INTER_LINEAR), (21, 21), 0)[..., None] / 255.0
        fill_big = cv2.resize(fill, (W, H), interpolation=cv2.INTER_CUBIC)
        outp = (img * (1 - mk_big) + fill_big * mk_big).astype(np.uint8)
        cv2.imwrite(dst, outp, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if k % 25 == 0:
            print(f"  {k}/{len(D['scenes'])}  ({time.time() - t0:.0f}초)", flush=True)

    D["pano_dir"] = "pano_clean"
    json.dump(D, open(os.path.join(T, "tour.json"), "w"))
    if before:
        b, af = np.array(before), np.array(after)
        msg = (f"사람이 찍힌 시점 {np.mean(b > 0.001) * 100:.0f}% → 사람 적은 순간 고른 뒤 {np.mean(af > 0.001) * 100:.0f}% "
               f"(순간을 바꾼 시점 {changed}개), 사진에서 사람 면적 평균 {b.mean() * 100:.2f}% → {af.mean() * 100:.2f}%\n"
               f"사람이 사진의 3% 넘게 차지해 지운 자리가 티 날 수 있는 시점 {big}개 (대부분 옆에서 같이 걸은 팀원)\n"
               f"지우기: {'LaMa' if lama is not None else 'OpenCV'}")
        print(msg)
        open(os.path.join(T, "clean_report.txt"), "w").write(msg + "\n")
    print("저장:", os.path.join(T, "pano_clean"))


if __name__ == "__main__":
    main()
