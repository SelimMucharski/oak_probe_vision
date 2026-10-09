import glob, os, cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/yolo_labels"
OUT.mkdir(parents=True, exist_ok=True)

DST = "/mnt/dane/synth_data/yolo_kolek_test"
COL = {2: (0, 255, 0), 1: (0, 165, 255)}

for lab in sorted(glob.glob(f"{DST}/labels/*/*.txt"))[:6]:
    img_path = lab.replace("/labels/", "/images/").replace(".txt", ".jpg")
    img = cv2.imread(img_path)
    H, W = img.shape[:2]
    for line in open(lab).read().splitlines():
        p = list(map(float, line.split()))
        cx, cy, w, h = p[1] * W, p[2] * H, p[3] * W, p[4] * H
        cv2.rectangle(img, (int(cx - w / 2), int(cy - h / 2)),
                      (int(cx + w / 2), int(cy + h / 2)), (255, 255, 0), 2)
        for n in range(4):
            x, y, v = p[5 + 3 * n] * W, p[6 + 3 * n] * H, int(p[7 + 3 * n])
            if v > 0:
                cv2.circle(img, (int(x), int(y)), 6, COL[v], 2)
                cv2.putText(img, str(n + 1), (int(x) + 8, int(y) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL[v], 2)
    out = str(OUT / os.path.basename(img_path))
    cv2.imwrite(out, img)
    print("Zapisano", out)
