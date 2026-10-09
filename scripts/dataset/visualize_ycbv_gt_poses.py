import json, os, cv2, numpy as np, trimesh
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/ycbv_gt_poses"
OUT.mkdir(parents=True, exist_ok=True)

D = ROOT / "data/renders/ycbv_bop/ycbv/train_pbr/000000"
M = os.path.expanduser("~/bop/ycbv/models")
gt = json.load(open(f"{D}/scene_gt.json"))
cam = json.load(open(f"{D}/scene_camera.json"))
colors = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
cache = {}

for im_id, annos in gt.items():
    img = cv2.imread(f"{D}/rgb/{int(im_id):06d}.png")
    K = np.array(cam[im_id]["cam_K"]).reshape(3, 3)
    for k, a in enumerate(annos):
        oid = a["obj_id"]
        if oid not in cache:
            v = np.asarray(trimesh.load(f"{M}/obj_{oid:06d}.ply", process=False).vertices)
            cache[oid] = v[np.random.choice(len(v), min(3000, len(v)), replace=False)]
        R = np.array(a["cam_R_m2c"]).reshape(3, 3)
        t = np.array(a["cam_t_m2c"], dtype=float)
        rvec, _ = cv2.Rodrigues(R)
        pts, _ = cv2.projectPoints(cache[oid], rvec, t, K, None)
        for x, y in np.round(pts.reshape(-1, 2)).astype(int):
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                img[y, x] = colors[k % len(colors)]
    out = OUT / f"gt_poses_{int(im_id):06d}.png"
    cv2.imwrite(str(out), img)
    print("Zapisano", out)
