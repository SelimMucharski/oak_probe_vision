import depthai as dai, numpy as np, cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAPS = ROOT / "data/calibration/rectification_maps.npz"

W, H = 1280, 800
PIX_MM = 0.003

with dai.Device() as dev:
    c = dev.readCalibration()
    L, R = dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C
    K1 = np.array(c.getCameraIntrinsics(L, W, H))
    K2 = np.array(c.getCameraIntrinsics(R, W, H))
    d1 = np.array(c.getDistortionCoefficients(L))
    d2 = np.array(c.getDistortionCoefficients(R))
    E = np.array(c.getCameraExtrinsics(L, R))

Rot, T = E[:3, :3], E[:3, 3] / 100.0

R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    K1, d1, K2, d2, (W, H), Rot, T, alpha=0)

fx, cx, cy = P1[0, 0], P1[0, 2], P1[1, 2]
baseline = -P2[0, 3] / P2[0, 0]

print(f"fx = {fx:.3f}, cx = {cx:.3f}, cy = {cy:.3f}")
print(f"Blender lens    = {fx * PIX_MM:.5f} mm")
print(f"Blender shift_x = {-(cx - W/2) / W:.6f}")
print(f"Blender shift_y = {(cy - H/2) / W:.6f}")
print(f"baseline        = {baseline:.5f} m")

m1 = cv2.initUndistortRectifyMap(K1, d1, R1, P1, (W, H), cv2.CV_32FC1)
m2 = cv2.initUndistortRectifyMap(K2, d2, R2, P2, (W, H), cv2.CV_32FC1)
np.savez(MAPS, l1=m1[0], l2=m1[1], r1=m2[0], r2=m2[1])
