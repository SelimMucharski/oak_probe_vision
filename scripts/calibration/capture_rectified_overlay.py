import depthai as dai, cv2, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "data/calibration/images"
IMG.mkdir(parents=True, exist_ok=True)

m = np.load(ROOT / "data/calibration/rectification_maps.npz")
ref = cv2.imread(str(IMG / "blender_left.png"))
if ref is None:
    print("Brak blender_left.png - podglad bez nakladki")

with dai.Pipeline() as p:
    camL = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    camR = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    qL = camL.requestOutput((1280, 800), enableUndistortion=False) \
             .createOutputQueue(maxSize=4, blocking=False)
    qR = camR.requestOutput((1280, 800), enableUndistortion=False) \
             .createOutputQueue(maxSize=4, blocking=False)
    p.start()

    overlay = True
    while p.isRunning():
        rawL = qL.get().getCvFrame()
        rawR = qR.get().getCvFrame()
        rectL = cv2.remap(rawL, m["l1"], m["l2"], cv2.INTER_LINEAR)

        view = rectL
        if overlay and ref is not None:
            view = cv2.addWeighted(rectL, 0.5, ref, 0.5, 0)
        cv2.imshow("o = nakladka, s = zapisz, q = wyjdz", view)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        if k == ord('o'):
            overlay = not overlay
        if k == ord('s'):
            rectR = cv2.remap(rawR, m["r1"], m["r2"], cv2.INTER_LINEAR)
            cv2.imwrite(str(IMG / "raw_left.png"), rawL)
            cv2.imwrite(str(IMG / "raw_right.png"), rawR)
            cv2.imwrite(str(IMG / "rectified_left.png"), rectL)
            cv2.imwrite(str(IMG / "rectified_right.png"), rectR)
            print("Zapisano 4 obrazy")
