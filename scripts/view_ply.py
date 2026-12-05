"""미터 단위 점구름 PLY를 브라우저에서 3D로 보기 (viser)

사용: python view_ply.py --run ~/Desktop/CLP/02_runs/drive01 --port 8081
브라우저: http://localhost:8081  (마우스 왼쪽 드래그 회전, 오른쪽 드래그 이동, 휠 확대)
"""
import argparse
import os
import time

import json

import numpy as np

from ply_io import read_ply as _read

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--ply", default="cloud/map_scaled.ply")
p.add_argument("--port", type=int, default=8081)
p.add_argument("--max_points", type=int, default=3_000_000)
p.add_argument("--traj", default="cloud/trajectory.ply", help="경로 PLY (없으면 'none')")
p.add_argument("--zup", action="store_true", help="이미 z가 위인 좌표(지도 좌표 ENU)일 때")
p.add_argument("--labels", default="~/Desktop/CLP/00_docs/seg_labels.json", help="라벨 이름·색 (라벨 색으로 보기)")
a = p.parse_args()
RUN = os.path.expanduser(a.run)


def read_ply(path):
    v = _read(path)
    xyz = np.stack([v["x"], v["y"], v["z"]], -1)
    rgb = np.stack([v["r"], v["g"], v["b"]], -1)
    lab = np.array(v["label"]) if "label" in v.dtype.names else None
    return xyz, rgb, lab


def to_zup(x):
    if a.zup:
        return x
    # 내부 좌표: y가 아래 방향 (첫 카메라 기준) → 뷰어는 z가 위
    return np.stack([x[:, 0], x[:, 2], -x[:, 1]], -1)


xyz, rgb, lab = read_ply(os.path.join(RUN, a.ply))
print(f"점 {len(xyz):,}개 읽음" + (" (라벨 있음)" if lab is not None else ""))
if len(xyz) > a.max_points:
    idx = np.random.default_rng(0).choice(len(xyz), a.max_points, replace=False)
    xyz, rgb = xyz[idx], rgb[idx]
    lab = lab[idx] if lab is not None else None
    print(f"화면용으로 {a.max_points:,}개만 표시")
traj = read_ply(os.path.join(RUN, a.traj))[0] if a.traj != "none" else xyz[:1]
center = to_zup(xyz).mean(0) if a.traj == "none" else to_zup(traj).mean(0)
P = to_zup(xyz) - center
T = to_zup(traj) - center

import viser  # noqa: E402

server = viser.ViserServer(host="0.0.0.0", port=a.port)
server.gui.configure_theme(control_layout="collapsible")
pc = server.scene.add_point_cloud("/map", points=P.astype(np.float32), colors=rgb, point_size=0.05,
                                  point_shape="circle")
tr = server.scene.add_point_cloud("/trajectory", points=T.astype(np.float32),
                                  colors=np.tile(np.array([[255, 0, 0]], np.uint8), (len(T), 1)),
                                  point_size=0.25)
size = server.gui.add_slider("점 크기 (m)", min=0.01, max=0.3, step=0.01, initial_value=0.05)
show_tr = server.gui.add_checkbox("카메라 경로 보기", initial_value=True)
lab_rgb, names = None, {}
if lab is not None and os.path.exists(os.path.expanduser(a.labels)):
    pal = np.full((256, 3), 128, np.uint8)
    for i, d in json.load(open(os.path.expanduser(a.labels))).items():
        pal[int(i)], names[int(i)] = d["color"], d["name"]
    lab_rgb = pal[lab]
    show_lab = server.gui.add_checkbox("라벨 색으로 보기", initial_value=False)
    cnt = np.bincount(lab, minlength=256)
    top = [i for i in np.argsort(cnt)[::-1][:12] if cnt[i] > 0]
    server.gui.add_markdown("**라벨 (많은 순)**  \n" + "  \n".join(
        f"{names.get(int(i), '라벨 없음' if i == 255 else i)}: {100 * cnt[i] / len(lab):.1f}%" for i in top))

    @show_lab.on_update
    def _(_):
        pc.colors = lab_rgb if show_lab.value else rgb
server.gui.add_markdown(f"점 {len(P):,}개 · 경로 {len(T)}프레임 · 단위 m")


@size.on_update
def _(_):
    pc.point_size = size.value


@show_tr.on_update
def _(_):
    tr.visible = show_tr.value


print(f"브라우저에서 http://localhost:{a.port} 를 여세요. 끝내려면 Ctrl+C")
while True:
    time.sleep(1)
