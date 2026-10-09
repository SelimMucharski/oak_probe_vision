import h5py, cv2, numpy as np, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

src = sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/renders/checkerboard/0.hdf5"
dst = sys.argv[2] if len(sys.argv) > 2 else ROOT / "results/calibration/checkerboard_render_left.png"
Path(dst).parent.mkdir(parents=True, exist_ok=True)
with h5py.File(src, "r") as f:
    img = np.array(f["colors"])
cv2.imwrite(str(dst), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
print("Zapisano", dst)
