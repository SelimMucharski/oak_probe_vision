import argparse
import cv2
import glob
import os

import numpy as np
from ultralytics import SAM

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="/mnt/dane/synth_data/real_test",
                help="Katalog z left_*.png; maski zapisywane do <dir>/masks/")
ap.add_argument("--sam", default="/mnt/dane/synth_data/sam2.1_b.pt")
args = ap.parse_args()

D = args.dir
os.makedirs(f"{D}/masks", exist_ok=True)
sam = SAM(args.sam)

for path in sorted(glob.glob(f"{D}/left_*.png")):
    name = os.path.basename(path)
    out = f"{D}/masks/{name}"
    if os.path.exists(out) or os.path.exists(out + ".none"):
        continue
    img = cv2.imread(path)

    while True:
        x, y, w, h = cv2.selectROI("Zaznacz sonde: ENTER = ok, c = brak sondy",
                                   img, showCrosshair=False)
        if w == 0 or h == 0:
            open(out + ".none", "w").close()
            print(name, "- brak sondy")
            break

        r = sam(img, bboxes=[[x, y, x + w, y + h]], verbose=False)[0]
        m = (r.masks.data[0].cpu().numpy() > 0).astype(np.uint8) * 255
        m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        view = img.copy()
        view[m > 0] = (0.5 * view[m > 0] + [0, 127, 0]).astype(np.uint8)
        cv2.imshow("Wynik: y = ok, n = zaznacz ponownie", view)
        k = cv2.waitKey(0) & 0xFF
        cv2.destroyWindow("Wynik: y = ok, n = zaznacz ponownie")
        if k == ord('y'):
            cv2.imwrite(out, m)
            print(name, "- zapisano")
            break

cv2.destroyAllWindows()
print("Gotowe")
