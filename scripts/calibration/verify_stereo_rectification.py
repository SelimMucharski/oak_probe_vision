import cv2, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "data/calibration/images"

SQ = 0.170 / 7
PATTERN = (6, 9)
fx, cx, cy, B = 904.936, 625.816, 398.922, 0.01991
K = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]])

obj = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float32)
obj[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2) * SQ
center = np.array([2.5 * SQ, 4 * SQ, 0])

def corners(path):
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    ok, c = cv2.findChessboardCorners(g, PATTERN)
    if not ok:
        raise SystemExit(f"Nie znaleziono szachownicy w {path}")
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    return cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit)

cL, cR = corners(IMG / "rectified_left.png"), corners(IMG / "rectified_right.png")
if abs(cL[0, 0, 1] - cR[0, 0, 1]) > 50:
    cR = cR[::-1]

res = {}
for name, c in [("LEFT", cL), ("RIGHT", cR)]:
    _, rvec, tvec = cv2.solvePnP(obj, c, K, None)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
    err = np.sqrt(np.mean(np.sum((proj - c) ** 2, axis=2)))
    R, _ = cv2.Rodrigues(rvec)
    tilt = np.degrees(np.arccos(abs(R[2, 2])))
    pos = R @ center + tvec.ravel()
    res[name] = pos
    print(f"{name}: blad reprojekcji = {err:.3f} px, "
          f"srodek szachownicy = {pos.round(4)} m, pochylenie = {tilt:.2f} st.")

dy = np.mean(np.abs(cL[:, 0, 1] - cR[:, 0, 1]))
disp = np.mean(cL[:, 0, 0] - cR[:, 0, 0])
Z = res["LEFT"][2]
print(f"Roznica wierszy L/P (powinna byc < 0.5 px): {dy:.3f} px")
print(f"Dysparycja zmierzona: {disp:.2f} px, oczekiwana ok.: {fx * B / Z:.2f} px")
print(f"Baza z pomiaru: {(res['LEFT'][0] - res['RIGHT'][0]) * 1000:.2f} mm (kalibracja: 19.91 mm)")
