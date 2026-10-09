import depthai as dai, cv2, os
from datetime import datetime

OUT = os.path.expanduser("~/zdjecia_oak")
os.makedirs(OUT, exist_ok=True)

with dai.Pipeline() as p:
    camL = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    camR = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    qL = camL.requestOutput((1280, 800)).createOutputQueue(maxSize=4, blocking=False)
    qR = camR.requestOutput((1280, 800)).createOutputQueue(maxSize=4, blocking=False)
    p.start()

    while p.isRunning():
        left = qL.get().getCvFrame()
        right = qR.get().getCvFrame()
        cv2.imshow("OAK-D SR (s = zdjecie, q = wyjdz)", left)

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        if k == ord('s'):
            t = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            cv2.imwrite(f"{OUT}/{t}_left.png", left)
            cv2.imwrite(f"{OUT}/{t}_right.png", right)
            print("Zapisano", t)

cv2.destroyAllWindows()
