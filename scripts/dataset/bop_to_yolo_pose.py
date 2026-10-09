import argparse, json, os, glob, shutil, sys, zlib, cv2, numpy as np
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synthetic"))
import isp_simulation

KP = np.array([[0, 0, -200], [0, 0, -160], [0, 0, -50], [0, 0, 0]], float)
W, H = 1280, 800

ap = argparse.ArgumentParser(description="BOP -> YOLO pose (4 punkty)")
ap.add_argument("--src", default="/mnt/dane/synth_data/kolek_test/kolek/train_pbr")
ap.add_argument("--dst", default="/mnt/dane/synth_data/yolo_kolek_test")
ap.add_argument("--name", default="kolek", help="Nazwa klasy i pliku .yaml")
ap.add_argument("--views", type=int, default=10, help="Ujec na scene (jak w generatorze)")
ap.add_argument("--min-visib", type=float, default=0.10, help="Pomijaj obiekty widoczne w mniej niz tylu")
ap.add_argument("--val-every", type=int, default=10, help="Co ktora scena idzie do walidacji")
ap.add_argument("--ground-z", type=float, default=0.0,
                help="Wysokosc ziemi w ukladzie swiata [mm]; punkty ponizej -> v = 0")
ap.add_argument("--isp", action="store_true", help="Przepusc obrazy przez isp_simulation")
ap.add_argument("--workers", type=int, default=os.cpu_count())
args = ap.parse_args()
DST = args.dst


def convert_image(job):
    ch, cname, im_id, gt, info, cam = job
    i = int(im_id)
    split = "val" if (i // args.views) % args.val_every == 0 else "train"
    K = np.array(cam["cam_K"]).reshape(3, 3)
    R_w2c = np.array(cam["cam_R_w2c"]).reshape(3, 3) if "cam_R_w2c" in cam else None
    t_w2c = np.array(cam["cam_t_w2c"], float) if "cam_t_w2c" in cam else None
    lines = []
    for k, (a, inf) in enumerate(zip(gt, info)):
        if a["obj_id"] != 1 or inf["visib_fract"] < args.min_visib:
            continue
        R = np.array(a["cam_R_m2c"]).reshape(3, 3)
        t = np.array(a["cam_t_m2c"], float)
        pts, _ = cv2.projectPoints(KP, cv2.Rodrigues(R)[0], t, K, None)
        under = np.zeros(len(KP), bool)
        if R_w2c is not None:
            p_world = (KP @ R.T + t - t_w2c) @ R_w2c
            under = p_world[:, 2] < args.ground_z - 1.0
        mask = cv2.imread(f"{ch}/mask_visib/{i:06d}_{k:06d}.png", cv2.IMREAD_GRAYSCALE)
        mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))

        parts = []
        for (u, v), below in zip(pts.reshape(-1, 2), under):
            if 0 <= u < W and 0 <= v < H and not below:
                vis = 2 if mask[int(v), int(u)] > 0 else 1
                parts.append(f"{u / W:.6f} {v / H:.6f} {vis}")
            else:
                parts.append("0 0 0")

        x, y, w, h = inf["bbox_visib"]
        lines.append(f"0 {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} "
                     f"{w / W:.6f} {h / H:.6f} " + " ".join(parts))

    name = f"{cname}_{i:06d}"
    src_img = next(p for p in (f"{ch}/rgb/{i:06d}.jpg", f"{ch}/rgb/{i:06d}.png") if os.path.exists(p))
    dst_img = f"{DST}/images/{split}/{name}.jpg"
    if args.isp:
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        cv2.imwrite(dst_img, isp_simulation.apply(cv2.imread(src_img), rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
    elif src_img.endswith(".jpg"):
        shutil.copy(src_img, dst_img)
    else:
        cv2.imwrite(dst_img, cv2.imread(src_img), [cv2.IMWRITE_JPEG_QUALITY, 95])
    with open(f"{DST}/labels/{split}/{name}.txt", "w") as f:
        f.write("\n".join(lines))
    return split


if __name__ == "__main__":
    for s in ("train", "val"):
        os.makedirs(f"{DST}/images/{s}", exist_ok=True)
        os.makedirs(f"{DST}/labels/{s}", exist_ok=True)

    jobs = []
    for ch in sorted(glob.glob(f"{args.src}/*/")):
        cname = os.path.basename(ch.rstrip("/"))
        gt = json.load(open(f"{ch}/scene_gt.json"))
        info = json.load(open(f"{ch}/scene_gt_info.json"))
        cam = json.load(open(f"{ch}/scene_camera.json"))
        jobs += [(ch, cname, im_id, gt[im_id], info[im_id], cam[im_id]) for im_id in gt]

    with Pool(args.workers) as pool:
        splits = pool.map(convert_image, jobs, chunksize=8)
    count = {"train": splits.count("train"), "val": splits.count("val")}

    with open(f"{DST}/{args.name}.yaml", "w") as f:
        f.write(f"path: {DST}\ntrain: images/train\nval: images/val\n"
                f"kpt_shape: [4, 3]\nflip_idx: [0, 1, 2, 3]\nnames:\n  0: {args.name}\n")

    print("Obrazy:", count)
