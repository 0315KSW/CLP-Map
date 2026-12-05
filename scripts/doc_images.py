# 문서용 그림을 서버 원본에서 다시 만들기
import os, glob, random
import numpy as np
from PIL import Image
R = os.path.expanduser('~/Desktop/CLP')
OUTS = [f'{R}/00_docs/kas/images', f'{R}/00_docs/github/images']
for o in OUTS: os.makedirs(o, exist_ok=True)

def save(im, name, w=1600):
    im = im.convert('RGB')
    if im.width > w: im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    for o in OUTS: im.save(f'{o}/{name}', quality=88)
    print('만듦', name, im.size)

save(Image.open(f'{R}/03_merged_geo/topview.png'), 'merged_geo_topview.jpg')
save(Image.open(f'{R}/02_runs/walk_geo/compare.png'), 'geo_compare.jpg')
save(Image.open(f'{R}/04_tour/campus_v3/map.jpg'), 'tour_map.jpg')

# 사람 지우기 전후: 차이가 가장 큰 장면
T = f'{R}/04_tour/campus_v3'
names = [os.path.basename(p) for p in glob.glob(f'{T}/pano_clean/*.jpg') if os.path.exists(f'{T}/pano/' + os.path.basename(p))]
random.seed(0); cand = random.sample(names, min(80, len(names)))
def small(p): return np.asarray(Image.open(p).convert('L').resize((256, 128)), dtype=np.float32)
best = max(cand, key=lambda n: np.abs(small(f'{T}/pano/{n}') - small(f'{T}/pano_clean/{n}')).mean())
a, b = Image.open(f'{T}/pano/{best}').convert('RGB'), Image.open(f'{T}/pano_clean/{best}').convert('RGB').resize(Image.open(f'{T}/pano/{best}').size)
c = Image.new('RGB', (a.width, a.height * 2 + 20), 'white'); c.paste(a, (0, 0)); c.paste(b, (0, a.height + 20))
save(c, 'pano_clean_compare.jpg')
print('사람 지우기 비교 장면:', best)

# 3주차: 2호관 실내
for src, name in [(f'{R}/03_merged_in/topview.png', 'in_topview.jpg'),
                  (f'{R}/05_views/floor_2.png', 'views_floor2.jpg'),
                  (f'{R}/05_views/stairs.png', 'views_stairs.jpg')]:
    if os.path.exists(src):
        save(Image.open(src), name)
