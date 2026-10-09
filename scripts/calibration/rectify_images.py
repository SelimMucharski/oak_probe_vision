import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

p = argparse.ArgumentParser(description="Rektyfikacja zdjec left_*/right_*")
p.add_argument("src", help="Katalog ze zdjeciami albo pojedynczy plik")
p.add_argument("-o", "--out", help="Katalog wynikowy (domyslnie: <src>_rectified)")
p.add_argument("--maps", default=str(ROOT / "data/calibration/rectification_maps.npz"))
p.add_argument("--overwrite", action="store_true", help="Nadpisuj istniejace pliki")
args = p.parse_args()

src = Path(args.src)
files = [src] if src.is_file() else sorted(f for f in src.iterdir()
                                           if f.suffix.lower() in (".png", ".jpg", ".jpeg"))
out = Path(args.out) if args.out else (src.parent if src.is_file() else src.with_name(src.name + "_rectified"))
out.mkdir(parents=True, exist_ok=True)

m = np.load(args.maps)
maps = {"left": (m["l1"], m["l2"]), "right": (m["r1"], m["r2"])}

done = skipped = 0
for f in files:
    cam = "left" if f.name.startswith("left_") else "right" if f.name.startswith("right_") else None
    if cam is None:
        print("Pomijam (brak left_/right_ w nazwie):", f.name)
        skipped += 1
        continue
    dst = out / f.name
    if dst.exists() and not args.overwrite:
        skipped += 1
        continue
    img = cv2.imread(str(f))
    if img.shape[:2] != maps[cam][0].shape:
        raise SystemExit(f"{f.name}: rozmiar {img.shape[1]}x{img.shape[0]} nie pasuje do map")
    cv2.imwrite(str(dst), cv2.remap(img, *maps[cam], cv2.INTER_LINEAR))
    done += 1

print(f"Zrektyfikowano {done}, pominieto {skipped} -> {out}")
