import json, os, cv2, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/probe_keypoints"
OUT.mkdir(parents=True, exist_ok=True)

D = ROOT / "data/renders/probe_bop/probe/train_pbr/000000"
KP = np.array([[0, 0, -200], [0, 0, -160], [0, 0, -50], [0, 0, 0]], float)
COL = [(0, 0, 255), (0, 255, 255), (0, 255, 0), (255, 0, 0)]

gt = json.load(open(f"{D}/scene_gt.json"))
cam = json.load(open(f"{D}/scene_camera.json"))
for im_id, annos in gt.items():
    img = cv2.imread(f"{D}/rgb/{int(im_id):06d}.png")
    K = np.array(cam[im_id]["cam_K"]).reshape(3, 3)
    for a in annos:
        R = np.array(a["cam_R_m2c"]).reshape(3, 3)
        t = np.array(a["cam_t_m2c"], float)
        pts, _ = cv2.projectPoints(KP, cv2.Rodrigues(R)[0], t, K, None)
        pts = np.round(pts.reshape(-1, 2)).astype(int)
        cv2.line(img, tuple(pts[0]), tuple(pts[3]), (255, 255, 255), 1)
        for n, (p, c) in enumerate(zip(pts, COL), 1):
            cv2.circle(img, tuple(p), 6, c, 2)
            cv2.putText(img, str(n), (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)
    out = OUT / f"keypoints_{int(im_id):06d}.png"
    cv2.imwrite(str(out), img)
    print("Zapisano", out)
