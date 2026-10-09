import json, os, cv2, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/ycbv_masks"
OUT.mkdir(parents=True, exist_ok=True)

D = ROOT / "data/renders/ycbv_bop/ycbv/train_pbr/000000"
gt = json.load(open(f"{D}/scene_gt.json"))
info = json.load(open(f"{D}/scene_gt_info.json"))
names = {2: "box", 5: "mustard", 10: "banana", 14: "mug", 21: "cube"}
colors = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255)]

for im_id, annos in gt.items():
    i = int(im_id)
    img = cv2.imread(f"{D}/rgb/{i:06d}.png")
    overlay = img.copy()
    print(f"Obraz {i:06d}:")
    for k, a in enumerate(annos):
        m = cv2.imread(f"{D}/mask_visib/{i:06d}_{k:06d}.png", cv2.IMREAD_GRAYSCALE)
        overlay[m > 0] = colors[k % len(colors)]
        vf = info[im_id][k]["visib_fract"]
        print(f"   {names.get(a['obj_id'], a['obj_id']):10s} widoczne w {vf * 100:5.1f}%")
    cv2.imwrite(str(OUT / f"masks_{i:06d}.png"), cv2.addWeighted(img, 0.5, overlay, 0.5, 0))
