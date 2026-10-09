import depthai as dai, cv2

with dai.Pipeline() as p:
    cam = p.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    q = cam.requestOutput((1280, 800), enableUndistortion=False) \
           .createOutputQueue(maxSize=4, blocking=False)
    p.start()

    txt = ""
    while p.isRunning():
        f = q.get()
        exp_us = f.getExposureTime().total_seconds() * 1e6
        iso = f.getSensitivity()
        wb = f.getColorTemperature()
        txt = f"ekspozycja {exp_us:.0f} us   ISO {iso}   balans bieli {wb} K"

        img = f.getCvFrame()
        cv2.putText(img, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("Automatyka kamery (q = wyjdz)", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    print("Ostatnie wartosci:", txt)
