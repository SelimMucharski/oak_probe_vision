import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import isp_simulation

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/color_comparison"
OUT.mkdir(parents=True, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--real", default="/mnt/dane/synth_data/real_test",
                help="Katalog z left_*.png + masks/left_*.png (annotate_real_probe_masks.py)")
ap.add_argument("--syn", nargs="+",
                default=["/mnt/dane/synth_data/kolek_test/kolek/train_pbr/000000"],
                help="Jeden lub wiecej katalogow train_pbr/<chunk> (scene_gt.json, rgb/, mask_visib/)")
ap.add_argument("--isp", action="store_true", help="Przepusc syntetyczne obrazy przez isp_simulation")
ap.add_argument("--min-pix", type=int, default=2000,
                help="Pomijaj obiekty widoczne w mniej niz tylu pikselach (za male/za daleko/zaslonietych)")
args = ap.parse_args()

rng = np.random.default_rng(0)


def stats(img, mask):
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    if (mask > 0).sum() < args.min_pix:
        return None
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    L, a, b = [lab[..., i][mask > 0] for i in range(3)]
    hp = lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), 3)
    return {"lightness L": np.median(L),
            "saturation": np.median(np.hypot(a, b)),
            "hue [deg]": np.degrees(np.arctan2(b.mean(), a.mean())),
            "texture": hp[mask > 0].std()}


real = []
real_masks = sorted(glob.glob(f"{args.real}/masks/left_*.png"))
for mpath in real_masks:
    s = stats(cv2.imread(f"{args.real}/{os.path.basename(mpath)}"),
              cv2.imread(mpath, cv2.IMREAD_GRAYSCALE))
    if s:
        real.append(s)
if not real_masks:
    sys.exit(f"Brak masek w {args.real}/masks/ - uruchom najpierw annotate_real_probe_masks.py "
             f"--dir {args.real}")

syn = []
isp_saved = 0
for syn_dir in args.syn:
    gt_path = Path(syn_dir) / "scene_gt.json"
    if not gt_path.exists():
        print(f"UWAGA: pomijam {syn_dir} (brak scene_gt.json)")
        continue
    gt = json.loads(gt_path.read_text())
    for im_id, annos in gt.items():
        i = int(im_id)
        img = cv2.imread(f"{syn_dir}/rgb/{i:06d}.jpg")
        if img is None:
            continue
        if args.isp:
            img = isp_simulation.apply(img, rng)
            if isp_saved < 3:
                cv2.imwrite(str(OUT / f"isp_example_{isp_saved}.jpg"), img)
                isp_saved += 1
        for k, a in enumerate(annos):
            if a["obj_id"] == 1:
                s = stats(img, cv2.imread(f"{syn_dir}/mask_visib/{i:06d}_{k:06d}.png",
                                          cv2.IMREAD_GRAYSCALE))
                if s:
                    syn.append(s)

if not real or not syn:
    sys.exit(f"Za malo danych do porownania (real={len(real)}, synth={len(syn)})")

print(f"Sond: prawdziwych {len(real)}, syntetycznych {len(syn)}\n")
print(f"{'cecha':12s} | {'prawdziwe 10%/50%/90%':>24s} | {'syntetyczne 10%/50%/90%':>24s} | pokrycie")
for key in real[0]:
    r = np.array([s[key] for s in real])
    y = np.array([s[key] for s in syn])
    lo, hi = np.percentile(y, [5, 95])
    cover = np.mean((r >= lo) & (r <= hi)) * 100
    pr = "/".join(f"{v:6.1f}" for v in np.percentile(r, [10, 50, 90]))
    py = "/".join(f"{v:6.1f}" for v in np.percentile(y, [10, 50, 90]))
    print(f"{key:12s} | {pr:>24s} | {py:>24s} | {cover:5.0f}%")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for data, name, c in [(syn, "synthetic", "tab:orange"), (real, "real", "tab:blue")]:
    ax[0].scatter([s["saturation"] for s in data], [s["lightness L"] for s in data],
                  s=18, alpha=0.6, c=c, label=name)
    ax[1].scatter([s["hue [deg]"] for s in data], [s["texture"] for s in data],
                  s=18, alpha=0.6, c=c, label=name)
ax[0].set_xlabel("saturation"); ax[0].set_ylabel("lightness L"); ax[0].legend()
ax[1].set_xlabel("hue [deg]"); ax[1].set_ylabel("texture"); ax[1].legend()
plt.tight_layout()
plt.savefig(OUT / "real_vs_synthetic_colors.png", dpi=110)
print("\nZapisano wykres", OUT / "real_vs_synthetic_colors.png")
