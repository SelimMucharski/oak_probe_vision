import cv2, numpy as np, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POSE = ROOT / "data/calibration/checkerboard_pose.json"

SQX, SQY = 0.170 / 7, 0.218 / 9
PATTERN = (6, 9)
fx, cx, cy, B = 904.936, 625.816, 398.922, 0.01991
K = np.array([[fx, 0, cx], [0, fx, cy], [0, 0, 1]])

g = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2)
obj = np.zeros((len(g), 3), np.float32)
obj[:, 0], obj[:, 1] = g[:, 0] * SQX, g[:, 1] * SQY

img = cv2.imread(str(ROOT / "data/calibration/images/rectified_left.png"), cv2.IMREAD_GRAYSCALE)
ok, c = cv2.findChessboardCorners(img, PATTERN)
if not ok:
    raise SystemExit("Nie znaleziono szachownicy")
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
c = cv2.cornerSubPix(img, c, (11, 11), (-1, -1), crit)

_, rvec, tvec = cv2.solvePnP(obj, c, K, None)
proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
err = np.sqrt(np.mean(np.sum((proj - c) ** 2, axis=2)))
R, _ = cv2.Rodrigues(rvec)
t = tvec.ravel()

u = R[:, 0] * np.sign(R[0, 0])
v = -R[:, 1] * np.sign(R[1, 1])
center = R @ np.array([2.5 * SQX, 4 * SQY, 0]) + t

M = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
x_ax, z_ax = M @ u, M @ v
rot = np.column_stack([x_ax, np.cross(z_ax, x_ax), z_ax])
loc = M @ center + np.array([-B / 2, 0, 0])

json.dump({"location": loc.tolist(), "rotation": rot.tolist(),
           "scale_z": SQY / (0.170 / 7),
           "R_cv": R.tolist(), "t_cv": t.tolist()},
          open(POSE, "w"), indent=2)

print(f"Blad reprojekcji: {err:.3f} px")
print(f"Polozenie w Blenderze [m]: {loc.round(4)}")
print("Zapisano", POSE)
