import cv2, glob, json, os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys, isp_simulation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/color_comparison"
OUT.mkdir(parents=True, exist_ok=True)
USE_ISP = "--isp" in sys.argv
rng = np.random.default_rng(0)

REAL = "/mnt/dane/synth_data/real_test"
SYN = "/mnt/dane/synth_data/kolek_test/kolek/train_pbr/000000"
MIN_PIX = 2000

def stats(img, mask):
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    if (mask > 0).sum() < MIN_PIX:
        return None
    lab = cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    L, a, b = [lab[..., i][mask > 0] for i in range(3)]
    hp = lab[..., 0] - cv2.GaussianBlur(lab[..., 0], (0, 0), 3)
    return {"lightness L": np.median(L),
            "saturation": np.median(np.hypot(a, b)),
            "hue [deg]": np.degrees(np.arctan2(b.mean(), a.mean())),
            "texture": hp[mask > 0].std()}

real = []
for mpath in sorted(glob.glob(f"{REAL}/masks/left_*.png")):
    s = stats(cv2.imread(f"{REAL}/{os.path.basename(mpath)}"),
              cv2.imread(mpath, cv2.IMREAD_GRAYSCALE))
    if s: real.append(s)

syn = []
gt = json.load(open(f"{SYN}/scene_gt.json"))
for im_id, annos in gt.items():
    i = int(im_id)
    img = cv2.imread(f"{SYN}/rgb/{i:06d}.jpg")

    if USE_ISP:
        img = isp_simulation.apply(img, rng)
        if i < 3:
            cv2.imwrite(str(OUT / f"isp_example_{i}.jpg"), img)

    for k, a in enumerate(annos):
        if a["obj_id"] == 1:
            s = stats(img, cv2.imread(f"{SYN}/mask_visib/{i:06d}_{k:06d}.png",
                                      cv2.IMREAD_GRAYSCALE))
            if s: syn.append(s)

print(f"Kolkow: prawdziwych {len(real)}, syntetycznych {len(syn)}\n")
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
