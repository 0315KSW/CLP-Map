"""층 평면(빈 공간 격자) → 뼈대 그래프 → 갈림길·코너·막다른 끝 (in_views.py에서 씀)

1차 버전 문제(12/3 실제 2호관): 복도 가장자리가 울퉁불퉁해서 뼈대에 잔가지가 많이 생김
→ 곧은 복도 중간에 가짜 '막다른 끝'·'갈림길'이 수십 개, 진짜 꺾이는 곳은 '코너 0'
고친 방법
  - 뼈대를 그래프(마디·가지)로 바꾼 뒤, 끝이 막힌 짧은 가지(prune m 미만)를 반복해서 지움
  - 갈림길은 merge m 안을 하나로 묶음
  - 코너는 가지를 따라가며 앞뒤 win m 방향 차이가 turn 도 이상인 곳 (가장 크게 꺾인 한 점)
"""
import numpy as np
from scipy import ndimage as ndi

N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def thin(img):   # Zhang-Suen 세선화
    I = img.copy().astype(np.uint8)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p = np.pad(I, 1)
            P2, P3, P4, P5 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:]
            P6, P7, P8, P9 = p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]
            nb = [P2, P3, P4, P5, P6, P7, P8, P9]
            Bn = sum(x.astype(int) for x in nb)
            An = sum(((nb[i] == 0) & (nb[(i + 1) % 8] == 1)).astype(int) for i in range(8))
            if step == 0:
                c1 = (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0)
            else:
                c1 = (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0)
            m = (I == 1) & (Bn >= 2) & (Bn <= 6) & (An == 1) & c1
            if m.any():
                I[m] = 0; changed = True
    return I.astype(bool)


def nbcount(S):
    return ndi.convolve(S.astype(int), np.ones((3, 3), int), mode="constant") - S.astype(int)


def classify(sk):
    """픽셀마다 이웃 수(nb)와 교차 수(cn: 둘레 8칸을 돌며 빈칸→뼈대로 바뀌는 횟수)
    이웃 수만 쓰면 계단 모양 대각선에서 가짜 갈림길이 생김 → 갈림길은 cn≥3, 끝은 nb==1"""
    p = np.pad(sk.astype(int), 1)
    ring = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
    cn = sum(((ring[i] == 0) & (ring[(i + 1) % 8] == 1)).astype(int) for i in range(8)) * sk
    nb = nbcount(sk) * sk
    kind = np.zeros(sk.shape, int)             # 0 보통, 1 끝, 3 갈림길
    kind[sk & (nb <= 1)] = 1
    kind[sk & (cn >= 3)] = 3
    return kind


def edges(sk):
    """뼈대 → 가지 목록 (픽셀 경로, 양 끝은 마디: 끝 또는 갈림길). nc 대신 kind(0/1/3)를 돌려줌"""
    H, W = sk.shape
    nc = classify(sk)
    node = sk & (nc != 0)
    used = set()
    out = []

    def nbrs(p):
        y, x = p
        return [(y + dy, x + dx) for dy, dx in N8 if 0 <= y + dy < H and 0 <= x + dx < W and sk[y + dy, x + dx]]

    for n in map(tuple, np.argwhere(node)):
        for m in nbrs(n):
            if (n, m) in used:
                continue
            path = [n, m]; used.add((n, m)); prev = n; cur = m
            seen = set(path)
            while not node[cur]:
                nx = [q for q in nbrs(cur) if q not in seen]
                nx.sort(key=lambda q: (node[q] == 0, abs(q[0] - cur[0]) + abs(q[1] - cur[1])))   # 마디·곧은 이웃 먼저
                if not nx:
                    break
                for q in nx[1:]:
                    if not node[q]:
                        seen.add(q)                       # 계단 모양 옆 픽셀은 건너뜀
                prev, cur = cur, nx[0]; path.append(cur); seen.add(cur)
            used.add((path[-1], path[-2]))
            out.append(path)
    return out, nc


def plength(path):
    d = np.diff(np.array(path), axis=0)
    return float(np.sqrt((d ** 2).sum(1)).sum())


def prune(sk, prune_px, rounds=10):
    sk = sk.copy()
    for _ in range(rounds):
        es, nc = edges(sk)
        rm = 0
        for p in es:
            a, b = p[0], p[-1]
            ea, eb = nc[a] == 1, nc[b] == 1
            if (ea ^ eb) and plength(p) < prune_px:          # 한쪽만 끝 = 잔가지
                for q in (p[:-1] if ea else p[1:]):
                    sk[q] = False
                rm += 1
            elif ea and eb and plength(p) < prune_px:        # 따로 떨어진 짧은 조각
                for q in p:
                    sk[q] = False
                rm += 1
        sk = thin(sk)
        if rm == 0:
            break
    return sk


def find_nodes(free, res=0.1, prune_m=3.0, merge_m=3.0, win_m=1.5, turn_deg=45.0):
    """free: 빈 공간 bool 격자 → (뼈대, [(종류, x픽셀, y픽셀)])"""
    sk = thin(free)
    sk = prune(sk, prune_m / res)
    es, nc = edges(sk)
    pts = []
    # 갈림길: 이웃 3개 이상 픽셀을 merge_m 안에서 묶음
    J = sk & (nc == 3)
    if J.any():
        r = int(merge_m / res / 2)
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        lab, nl = ndi.label(ndi.binary_dilation(J, structure=(xx ** 2 + yy ** 2 <= r * r)))
        for k in range(1, nl + 1):
            jy, jx = np.nonzero(J & (lab == k))
            pts.append(("갈림길", float(jx.mean()), float(jy.mean())))
    for (y, x) in np.argwhere(sk & (nc == 1)):
        pts.append(("막다른 끝", float(x), float(y)))
    # 코너
    w = int(round(win_m / res))
    for p in es:
        if len(p) < 2 * w + 3:
            continue
        P = np.array(p, float)
        ang = np.zeros(len(P))
        for k in range(w, len(P) - w):
            v1 = P[k] - P[k - w]; v2 = P[k + w] - P[k]
            c = v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
            ang[k] = np.degrees(np.arccos(np.clip(c, -1, 1)))
        on = ang > turn_deg
        lab, nl = ndi.label(on)
        for k in range(1, nl + 1):
            idx = np.nonzero(lab == k)[0]
            j = idx[np.argmax(ang[idx])]
            pts.append(("코너", float(P[j, 1]), float(P[j, 0])))
    # 갈림길 가까이(merge_m)의 코너·끝은 갈림길의 일부
    jx = [(x, y) for k, x, y in pts if k == "갈림길"]
    pts = [q for q in pts if q[0] == "갈림길" or all(np.hypot(q[1] - x, q[2] - y) * res > merge_m * 0.7 for x, y in jx)]
    return sk, pts
