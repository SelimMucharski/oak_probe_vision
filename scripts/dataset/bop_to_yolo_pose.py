import json, os, glob, shutil, cv2, numpy as np

SRC = "/mnt/dane/synth_data/kolek_test/kolek/train_pbr"
DST = "/mnt/dane/synth_data/yolo_kolek_test"
KP = np.array([[0, 0, -200], [0, 0, -160], [0, 0, -50], [0, 0, 0]], float)
W, H = 1280, 800
VIEWS = 10
MIN_VISIB = 0.10
VAL_EVERY = 10

for s in ("train", "val"):
    os.makedirs(f"{DST}/images/{s}", exist_ok=True)
    os.makedirs(f"{DST}/labels/{s}", exist_ok=True)

count = {"train": 0, "val": 0}
for ch in sorted(glob.glob(f"{SRC}/*/")):
    cname = os.path.basename(ch.rstrip("/"))
    gt = json.load(open(f"{ch}/scene_gt.json"))
    info = json.load(open(f"{ch}/scene_gt_info.json"))
    cam = json.load(open(f"{ch}/scene_camera.json"))

    for im_id in gt:
        i = int(im_id)
        split = "val" if (i // VIEWS) % VAL_EVERY == 0 else "train"
        K = np.array(cam[im_id]["cam_K"]).reshape(3, 3)
        lines = []
        for k, (a, inf) in enumerate(zip(gt[im_id], info[im_id])):
            if a["obj_id"] != 1 or inf["visib_fract"] < MIN_VISIB:
                continue
            R = np.array(a["cam_R_m2c"]).reshape(3, 3)
            t = np.array(a["cam_t_m2c"], float)
            pts, _ = cv2.projectPoints(KP, cv2.Rodrigues(R)[0], t, K, None)
            mask = cv2.imread(f"{ch}/mask_visib/{i:06d}_{k:06d}.png", cv2.IMREAD_GRAYSCALE)
            mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))

            parts = []
            for u, v in pts.reshape(-1, 2):
                if 0 <= u < W and 0 <= v < H:
                    vis = 2 if mask[int(v), int(u)] > 0 else 1
                    parts.append(f"{u / W:.6f} {v / H:.6f} {vis}")
                else:
                    parts.append("0 0 0")

            x, y, w, h = inf["bbox_visib"]
            lines.append(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} "
                         f"{w / W:.6f} {h / H:.6f} " + " ".join(parts))

        name = f"{cname}_{i:06d}"
        shutil.copy(f"{ch}/rgb/{i:06d}.jpg", f"{DST}/images/{split}/{name}.jpg")
        with open(f"{DST}/labels/{split}/{name}.txt", "w") as f:
            f.write("\n".join(lines))
        count[split] += 1

with open(f"{DST}/kolek.yaml", "w") as f:
    f.write(f"path: {DST}\ntrain: images/train\nval: images/val\n"
            "kpt_shape: [4, 3]\nflip_idx: [0, 1, 2, 3]\nnames:\n  0: kolek\n")

print("Obrazy:", count)
