"""객체 켜기/끄기 3D 뷰어 (viser, 브라우저)

사용: python view_objects.py --dir ~/Desktop/CLP/03_merged_x3 --port 8081
  DIR/merged_enu.ply 와 DIR/objects/ (obj_split.py 결과) 를 읽음
브라우저: http://localhost:8081  (왼쪽 드래그 회전, 오른쪽 드래그 이동, 휠 확대)

할 수 있는 것
  - 종류별 켜기/끄기: 차 전체, 사람 전체, 하늘 같은 것을 한 번에
  - 객체별 켜기/끄기: 종류 → 객체를 고르거나, "화면에서 클릭해서 고르기"로 고른 뒤 버튼
  - 끈 상태는 DIR/objects/visibility.json 에 바로 저장 (다음에 열어도 그대로)
  - 점은 하나도 지우지 않음 (원본 PLY 그대로)
"""
import argparse
import colorsys
import inspect
import json
import os
import time

import numpy as np

from ply_io import read_ply

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--ply", default="merged_enu.ply")
p.add_argument("--objects", default="objects")
p.add_argument("--port", type=int, default=8081)
p.add_argument("--max_points", type=int, default=3_000_000, help="화면에 올리는 점 수 (전체)")
p.add_argument("--max_obj_points", type=int, default=1_000_000, help="그중 객체(차·사람·기둥 등) 점 몫")
a = p.parse_args()
D = os.path.expanduser(a.dir)
O = os.path.join(D, a.objects)
t0 = time.time()

meta = json.load(open(os.path.join(O, "objects.json")))
OBJ = {o["id"]: o for o in meta["objects"]}
CLS = {int(k): v for k, v in meta["classes"].items()}
VIS = os.path.join(O, "visibility.json")
vis = json.load(open(VIS)) if os.path.exists(VIS) else {}
V = read_ply(os.path.join(D, a.ply), mmap=True)
N = len(V)
if N != meta["n_points"]:
    raise SystemExit(f"!!! 점 수가 다름 (PLY {N:,} / objects.json {meta['n_points']:,}). "
                     "지도를 다시 만들었으면 clp_objects.sh 를 다시 돌리세요.")
oid_all = np.load(os.path.join(O, "obj_id.npy"), mmap_mode="r")
max_id = max(OBJ) if OBJ else 0
kind = np.zeros(max_id + 1, np.uint8)                     # 0 바탕, 1 작은 객체, 2 건물
for o in OBJ.values():
    kind[o["id"]] = 1 if o["kind"] == "thing" else 2

# ---------- 화면에 올릴 점 고르기 (작은 객체는 많이 남기고 바탕은 듬성듬성) ----------
rng = np.random.default_rng(0)
k_all = kind[np.asarray(oid_all)]
small = np.flatnonzero(k_all == 1)
if len(small) > a.max_obj_points:
    small = np.sort(rng.choice(small, a.max_obj_points, replace=False))
n_rest = N - int((k_all == 1).sum())
rate = max(0.0, (a.max_points - len(small)) / max(1, n_rest))
keep = (k_all != 1) & (rng.random(N, dtype=np.float32) < rate)
del k_all
sel = np.sort(np.concatenate([small, np.flatnonzero(keep)]))
del keep
xyz = np.stack([np.asarray(V[c])[sel] for c in "xyz"], 1).astype(np.float64)
rgb = np.stack([np.asarray(V[c])[sel] for c in "rgb"], 1).astype(np.uint8)
lab = np.asarray(V["label"])[sel]
oid = np.asarray(oid_all)[sel].astype(np.int64)
center = xyz.mean(0)
P = (xyz - center).astype(np.float32)
del xyz
print(f"점 {N:,}개 중 화면용 {len(sel):,}개 (객체 점 {len(small):,}) ({time.time() - t0:.0f}초)")

# 색 3가지: 원래 색 / 라벨 색 / 객체마다 다른 색
pal = np.full((256, 3), 128, np.uint8)
for l, c in CLS.items():
    pal[l] = c["color"]
col_label = pal[lab]
hue = np.zeros((max_id + 1, 3), np.uint8)
for i in range(1, max_id + 1):
    hue[i] = [int(255 * x) for x in colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.75, 0.95)]
col_obj = np.where((oid > 0)[:, None], hue[oid], (0.35 * col_label + 0.65 * 200).astype(np.uint8))
COLORS = {"원래 색": rgb, "라벨 색": col_label, "객체마다 다른 색": col_obj}

# 라벨별, 객체별 화면 점 인덱스
by_lab = {}
order = np.argsort(lab, kind="stable")
u, st, ct = np.unique(lab[order], return_index=True, return_counts=True)
for l, s, c in zip(u, st, ct):
    by_lab[int(l)] = order[s:s + c]
order = np.argsort(oid, kind="stable")
u, st, ct = np.unique(oid[order], return_index=True, return_counts=True)
by_obj = {int(i): order[s:s + c] for i, s, c in zip(u, st, ct) if i > 0}
del order

hidden_obj = np.zeros(max_id + 1, bool)
for i in vis.get("hidden_objects", []):
    if 0 < int(i) <= max_id:
        hidden_obj[int(i)] = True
name2l = {c["name"]: l for l, c in CLS.items()}
hidden_cls = {name2l[n] for n in vis.get("hidden_classes", []) if n in name2l}

import viser  # noqa: E402

server = viser.ViserServer(host="0.0.0.0", port=a.port)
server.gui.configure_theme(control_layout="collapsible")
PC_KW = {"point_shape": "circle"}
_sig = inspect.signature(server.scene.add_point_cloud).parameters
if "precision" in _sig:
    PC_KW["precision"] = "float32"                       # 지도 좌표가 커서 float16이면 위치가 뭉개짐
state = {"size": 0.05, "color": "원래 색", "sel": None}


def save_vis():
    json.dump({"hidden_classes": sorted(CLS[l]["name"] for l in hidden_cls),
               "hidden_objects": [int(i) for i in np.flatnonzero(hidden_obj)]},
              open(VIS, "w"), ensure_ascii=False, indent=1)
    update_hidden_md()


def draw_class(l):
    name = f"/종류/{l}"
    ii = by_lab.get(l)
    if ii is None:
        return
    jj = ii[~hidden_obj[oid[ii]]] if l not in hidden_cls else ii[:0]
    if len(jj) == 0:
        server.scene.add_point_cloud(name, points=P[:1], colors=COLORS[state["color"]][:1],
                                     point_size=state["size"], visible=False, **PC_KW)
        return
    server.scene.add_point_cloud(name, points=P[jj], colors=COLORS[state["color"]][jj],
                                 point_size=state["size"], **PC_KW)


def draw_selected():
    i = state["sel"]
    if i is None or i not in by_obj:
        server.scene.add_point_cloud("/선택", points=P[:1], colors=(255, 230, 0), point_size=0.01,
                                     visible=False, **PC_KW)
        return
    jj = by_obj[i]
    server.scene.add_point_cloud("/선택", points=P[jj], colors=(255, 230, 0),
                                 point_size=max(state["size"] * 1.6, 0.06), **PC_KW)


for l in sorted(by_lab):
    draw_class(l)
draw_selected()

# ---------- 화면 왼쪽 메뉴 ----------
size = server.gui.add_slider("점 크기 (m)", min=0.01, max=0.3, step=0.01, initial_value=0.05)
color_dd = server.gui.add_dropdown("색", list(COLORS), initial_value="원래 색")
n_thing = sum(1 for o in OBJ.values() if o["kind"] == "thing")
n_bld = sum(1 for o in OBJ.values() if o["kind"] == "building")
server.gui.add_markdown(f"원본 점 {N:,}개 · 화면 {len(P):,}개  \n객체 {len(OBJ):,}개 (건물 {n_bld}, 그 밖 {n_thing})")


@size.on_update
def _(_):
    state["size"] = size.value
    for l in by_lab:
        draw_class(l)
    draw_selected()


@color_dd.on_update
def _(_):
    state["color"] = color_dd.value
    for l in by_lab:
        draw_class(l)


# 객체 고르기
obj_cls = sorted({o["label"] for o in OBJ.values()}, key=lambda l: -CLS[l]["n_obj"])
cls_opt = {f"{CLS[l]['kr']} ({CLS[l]['n_obj']}개)": l for l in obj_cls}


def obj_label(o):
    s = o["size"]
    if o["kind"] == "building":
        return f"#{o['id']} {o['name']}"
    return f"#{o['id']} {o['name']} · {s[0]:.1f}×{s[1]:.1f}×{s[2]:.1f} m" + (" (붙어 있음?)" if o.get("big") else "")


obj_opts = {l: {obj_label(o): o["id"] for o in OBJ.values() if o["label"] == l} for l in obj_cls}
opt2id = {k: v for d in obj_opts.values() for k, v in d.items()}

with server.gui.add_folder("객체 하나씩 켜기/끄기"):
    if obj_cls:
        dd_cls = server.gui.add_dropdown("종류", list(cls_opt), initial_value=list(cls_opt)[0])
        first = obj_opts[obj_cls[0]]
        dd_obj = server.gui.add_dropdown("객체", list(first), initial_value=list(first)[0])
        info = server.gui.add_markdown("")
        b_toggle = server.gui.add_button("선택한 객체 끄기 / 켜기")
        b_goto = server.gui.add_button("선택한 객체로 이동")
        b_pick = server.gui.add_button("화면에서 클릭해서 고르기")
        pick_md = server.gui.add_markdown("")
    else:
        server.gui.add_markdown("객체가 없음 (clp_objects.sh 결과 확인)")

with server.gui.add_folder("꺼 둔 객체"):
    hidden_md = server.gui.add_markdown("")
    b_show_all = server.gui.add_button("꺼 둔 객체 모두 다시 켜기")


def update_hidden_md():
    ids = np.flatnonzero(hidden_obj)
    if len(ids) == 0:
        hidden_md.content = "없음"
        return
    txt = [f"{len(ids)}개"] + [f"#{i} {OBJ[int(i)]['name']}" for i in ids[:30]]
    if len(ids) > 30:
        txt.append(f"… 외 {len(ids) - 30}개")
    hidden_md.content = "  \n".join(txt)


def show_info():
    i = state["sel"]
    if i is None:
        info.content = ""
        return
    o = OBJ[i]
    s = o["size"]
    on = "꺼짐" if hidden_obj[i] else ("종류가 꺼져 있음" if o["label"] in hidden_cls else "보임")
    info.content = (f"**{o['name']}** ({o['kr']})  \n지금: **{on}**  \n"
                    f"크기 {s[0]:.1f} × {s[1]:.1f} × {s[2]:.1f} m · 점 {o['n']:,}개  \n"
                    f"위치 동 {o['c'][0]:.1f}, 북 {o['c'][1]:.1f} m")


def select(i):
    state["sel"] = i
    if i is not None and obj_cls:
        o = OBJ[i]
        l = o["label"]
        opts = list(obj_opts[l])
        want = obj_label(o)
        if list(dd_obj.options) != opts:
            dd_obj.options = opts
        if dd_obj.value != want:
            dd_obj.value = want
        ck = next(k for k, v in cls_opt.items() if v == l)
        if dd_cls.value != ck:
            dd_cls.value = ck
    draw_selected()
    show_info()


if obj_cls:
    @dd_cls.on_update
    def _(_):
        l = cls_opt[dd_cls.value]
        opts = list(obj_opts[l])
        if dd_obj.value in opts:                           # 클릭으로 고른 경우 그대로 둠
            return
        dd_obj.options = opts
        dd_obj.value = opts[0]
        select(opt2id[opts[0]])

    @dd_obj.on_update
    def _(_):
        i = opt2id.get(dd_obj.value)
        if i is not None and i != state["sel"]:
            select(i)

    @b_toggle.on_click
    def _(_):
        i = state["sel"]
        if i is None:
            return
        hidden_obj[i] = not hidden_obj[i]
        draw_class(OBJ[i]["label"])
        save_vis()
        show_info()

    @b_goto.on_click
    def _(ev):
        i = state["sel"]
        if i is None:
            return
        o = OBJ[i]
        c = np.array(o["c"]) - center
        r = max(o["size"][:2] + [o["size"][2]]) * 1.5 + 5
        clients = [ev.client] if getattr(ev, "client", None) is not None else list(server.get_clients().values())
        for cl in clients:
            cl.camera.look_at = c
            cl.camera.position = c + np.array([0.7 * r, -0.7 * r, 0.6 * r])

    # 화면 클릭 → 광선과 만나는 객체 중 가장 가까운 것
    LO = np.array([OBJ[i]["lo"] for i in sorted(OBJ)]) - center - 0.3
    HI = np.array([OBJ[i]["hi"] for i in sorted(OBJ)]) - center + 0.3
    IDS = np.array(sorted(OBJ))

    def pick(o, d):
        d = d / np.linalg.norm(d)
        inv = 1.0 / np.where(np.abs(d) < 1e-9, 1e-9, d)
        t1, t2 = (LO - o) * inv, (HI - o) * inv
        tmin = np.maximum(np.minimum(t1, t2).max(1), 0)
        tmax = np.maximum(t1, t2).min(1)
        shown = np.array([OBJ[i]["label"] not in hidden_cls and not hidden_obj[i] for i in IDS])
        cand = np.flatnonzero((tmax >= tmin) & shown)
        best, best_t = None, np.inf
        for j in cand[np.argsort(tmin[cand])][:15]:
            i = int(IDS[j])
            jj = by_obj.get(i)
            if jj is None:
                continue
            v = P[jj] - o
            t = v @ d
            perp = np.linalg.norm(v - t[:, None] * d, axis=1)
            ok = (t > 0) & (perp < np.maximum(0.3, 0.01 * t))
            if ok.any() and t[ok].min() < best_t:
                best, best_t = i, float(t[ok].min())
        return best

    @b_pick.on_click
    def _(_):
        reg = getattr(server.scene, "on_pointer_event", None)
        if reg is None:
            pick_md.content = "이 viser 버전은 클릭 고르기가 안 됨 → 위 목록에서 고르세요"
            return
        pick_md.content = "**지도에서 객체를 한 번 클릭하세요**"

        @server.scene.on_pointer_event(event_type="click")
        def _(ev):
            i = pick(np.array(ev.ray_origin, np.float64), np.array(ev.ray_direction, np.float64))
            try:
                server.scene.remove_pointer_callback()
            except Exception:
                pass
            if i is None:
                pick_md.content = "객체를 못 찾음 (조금 더 가까이서 다시)"
                return
            pick_md.content = ""
            select(i)

    select(opt2id[list(first)[0]])


@b_show_all.on_click
def _(_):
    ls = {OBJ[int(i)]["label"] for i in np.flatnonzero(hidden_obj)}
    hidden_obj[:] = False
    for l in ls:
        draw_class(l)
    save_vis()
    if obj_cls:
        show_info()


# 종류별 켜기/끄기
with server.gui.add_folder("종류별 켜기/끄기"):
    b_all = server.gui.add_button("모든 종류 켜기")
    boxes = {}
    used = set()
    for l in sorted(by_lab, key=lambda l: -CLS.get(l, {"n": 0})["n"]):
        c = CLS.get(l, {"kr": str(l), "n_obj": 0, "n": 0})
        txt = c["kr"] + (f" ({c['n_obj']}개)" if c["n_obj"] else "")
        while txt in used:
            txt += " "
        used.add(txt)
        cb = server.gui.add_checkbox(txt, initial_value=l not in hidden_cls)
        boxes[l] = cb

        def make(l, cb):
            @cb.on_update
            def _(_):
                if cb.value:
                    hidden_cls.discard(l)
                else:
                    hidden_cls.add(l)
                draw_class(l)
                save_vis()
                if obj_cls:
                    show_info()
        make(l, cb)


@b_all.on_click
def _(_):
    for l, cb in boxes.items():
        if not cb.value:
            cb.value = True
            hidden_cls.discard(l)
            draw_class(l)
    save_vis()


update_hidden_md()
print(f"브라우저에서 http://localhost:{a.port} 를 여세요. 끝내려면 Ctrl+C")
while True:
    time.sleep(1)
