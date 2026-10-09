import cv2, numpy as np, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "data/calibration/images"
OUT = ROOT / "results/calibration/checkerboard_corner_comparison.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

REAL = sys.argv[1] if len(sys.argv) > 1 else str(IMG / "rectified_left.png")
BLEND = sys.argv[2] if len(sys.argv) > 2 else str(IMG / "blender_matched.png")
PATTERN = (6, 9)
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)

def corners(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    ok, c = cv2.findChessboardCorners(g, PATTERN)
    if not ok:
        raise SystemExit(f"Nie znaleziono szachownicy w {path}")
    return cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit).reshape(-1, 2)

real, blend = corners(REAL), corners(BLEND)
if np.linalg.norm(real[0] - blend[0]) > 50:
    blend = blend[::-1]

d = real - blend
dist = np.linalg.norm(d, axis=1)
print(f"{REAL} vs {BLEND}")
print(f"Srednie przesuniecie: dx = {d[:, 0].mean():+.3f} px, dy = {d[:, 1].mean():+.3f} px")
print(f"Sredni blad: {dist.mean():.3f} px, maksymalny: {dist.max():.3f} px")

img = cv2.addWeighted(cv2.imread(REAL), 0.5, cv2.imread(BLEND), 0.5, 0)
for (xr, yr), (xb, yb) in zip(real, blend):
    cv2.circle(img, (int(round(xr)), int(round(yr))), 4, (0, 255, 0), 1)
    cv2.circle(img, (int(round(xb)), int(round(yb))), 4, (0, 0, 255), 1)
cv2.imwrite(str(OUT), img)
print("Zapisano", OUT)
