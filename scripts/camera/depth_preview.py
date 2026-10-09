#!/usr/bin/env python3
import time
import cv2
import numpy as np
import depthai as dai

MAX_DEPTH_MM = 1500


def colorize(depth_mm: np.ndarray) -> np.ndarray:
    clipped = np.clip(depth_mm, 0, MAX_DEPTH_MM).astype(np.float32)
    norm = (clipped / MAX_DEPTH_MM * 255).astype(np.uint8)
    colored = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    colored[depth_mm == 0] = 0
    return colored


def main():
    with dai.Pipeline() as pipeline:
        device = pipeline.getDefaultDevice()
        sockets = device.getConnectedCameras()
        print(f"Urządzenie: {device.getDeviceName()}")
        print(f"Wykryte kamery ({len(sockets)}): {sockets}")
        if dai.CameraBoardSocket.CAM_A in sockets:
            print("Uwaga: wykryto CAM_A - to raczej nie jest OAK-D SR.")

        cam_left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
        cam_right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

        stereo = pipeline.create(dai.node.StereoDepth)
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.FAST_DENSITY)
        stereo.setRectification(True)
        stereo.setLeftRightCheck(True)
        stereo.setExtendedDisparity(True)
        stereo.setDepthAlign(dai.CameraBoardSocket.CAM_C)

        cam_left.requestFullResolutionOutput().link(stereo.left)
        cam_right.requestFullResolutionOutput().link(stereo.right)

        q_depth = stereo.depth.createOutputQueue(maxSize=4, blocking=False)

        pipeline.start()

        while pipeline.isRunning():
            depth = q_depth.get().getFrame()
            h, w = depth.shape

            roi = depth[h // 2 - 5:h // 2 + 5, w // 2 - 5:w // 2 + 5]
            valid = roi[roi > 0]
            center_mm = int(np.median(valid)) if valid.size else 0

            vis = colorize(depth)
            cv2.drawMarker(vis, (w // 2, h // 2), (255, 255, 255),
                           cv2.MARKER_CROSS, 20, 2)
            txt = f"{center_mm} mm" if center_mm else "brak pomiaru"
            cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255, 255, 255), 2)
            cv2.imshow("OAK-D SR - glebia", vis)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                name = f"depth_{int(time.time())}.png"
                cv2.imwrite(name, depth)
                print(f"Zapisano {name}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
