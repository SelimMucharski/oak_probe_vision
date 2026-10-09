import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import differential_evolution, minimize

ROOT = Path(__file__).resolve().parents[2]
K = np.array([[904.936, 0, 625.816], [0, 904.936, 398.922], [0, 0, 1]])
BASELINE = 0.01991
W, H = 1280, 800


def load_finger(path):
    t = Path(path).read_text()
    v = np.array(re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", t), float).reshape(-1, 3, 3)
    return v


def finger_frame(tris, mirror=False):
    p = tris.reshape(-1, 3)
    z_base = p[:, 2].min()
    if mirror:
        f = np.stack([p[:, 1] - p[:, 1].max(), p[:, 0], p[:, 2] - z_base], 1)
    else:
        f = np.stack([-(p[:, 1] - p[:, 1].min()), p[:, 0], p[:, 2] - z_base], 1)
    return f.reshape(-1, 3, 3)


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def fingers_in_G(F, s, phi):
    p = F.reshape(-1, 3)
    left = (rot_y(phi) @ np.c_[p[:, 0], p[:, 1], p[:, 2]].T).T + [-s, 0, 0]
    right = (rot_y(-phi) @ np.c_[-p[:, 0], -p[:, 1], p[:, 2]].T).T + [s, 0, 0]
    return left.reshape(-1, 3, 3), right.reshape(-1, 3, 3)


def T_cam_G(params):
    R, _ = cv2.Rodrigues(np.asarray(params[:3], float))
    return R, np.asarray(params[3:6], float)


def render_mask(tris_cam, scale, cam_x=0.0):
    w, h = int(W * scale), int(H * scale)
    m = np.zeros((h, w), np.uint8)
    p = tris_cam.reshape(-1, 3) - [cam_x, 0, 0]
    z = p[:, 2]
    ok = (z.reshape(-1, 3) > 0.005).all(1)
    uv = (p[:, :2] / np.maximum(z, 1e-6)[:, None]) * K[0, 0] + K[:2, 2]
    uv = (uv * scale * 16).round().astype(np.int32).reshape(-1, 3, 2)[ok]
    cv2.fillPoly(m, list(uv), 1, lineType=cv2.LINE_8, shift=4)
    return m


def fill_holes(m):
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cs, -1, 1, cv2.FILLED)
    return out


def load_annotations(path, scale):
    a = json.loads(Path(path).read_text())
    w, h = int(W * scale), int(H * scale)
    data = []
    for name, cams in a["pairs"].items():
        masks = {}
        for cam in ("left", "right"):
            for finger in ("left_finger", "right_finger"):
                m = np.zeros((h, w), np.uint8)
                poly = (np.array(cams[cam][finger], float) * scale * 16).round().astype(np.int32)
                cv2.fillPoly(m, [poly], 1, shift=4)
                masks[cam, finger] = m
        data.append((name, masks))
    return a, data


def iou(a, b):
    inter = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return inter / union if union else 0.0


def unpack(x, n):
    return x[:6], x[6:6 + n], x[6 + n:6 + 2 * n]


def finger_masks(x_pose, s, phi, F, scale):
    R, t = T_cam_G(x_pose)
    out = {}
    for finger, tris in zip(("left_finger", "right_finger"), fingers_in_G(F, s, phi)):
        tc = (tris.reshape(-1, 3) @ R.T + t).reshape(-1, 3, 3)
        for cam, cx in (("left", 0.0), ("right", BASELINE)):
            out[cam, finger] = fill_holes(render_mask(tc, scale, cx))
    return out


def cost(x, F, data, scale):
    pose, ss, phis = unpack(x, len(data))
    scores = []
    for (_, target), s, phi in zip(data, ss, phis):
        rendered = finger_masks(pose, s, phi, F, scale)
        scores += [iou(rendered[k], target[k]) for k in target]
    return -float(np.mean(scores))


def main():
    ap = argparse.ArgumentParser(description="Dopasowanie pozycji palcow chwytaka do zdjec")
    ap.add_argument("--annotations", default=str(ROOT / "data/calibration/gripper_annotations.json"))
    ap.add_argument("--finger", default=str(ROOT / "assets/gripper_claw.stl"))
    ap.add_argument("--out", default=str(ROOT / "data/calibration/gripper_pose.json"))
    ap.add_argument("--iters", type=int, default=150, help="Pokolenia ewolucji roznicowej")
    ap.add_argument("--workers", type=int, default=-1, help="Procesy rownolegle (-1 = wszystkie rdzenie)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mirror", choices=["0", "1", "auto"], default="0",
                    help="Ktora krawedz palca jest wewnatrz chwytaka: 0 = plaska (prawdziwy chwytak), "
                         "1 = krzywa, auto = sprawdz obie")
    ap.add_argument("--restarts", type=int, default=3, help="Ile razy powtorzyc ewolucje (rozne ziarna)")
    ap.add_argument("--init", help="Wynik poprzedniego dopasowania (JSON): pomija ewolucje "
                                   "roznicowa i tylko doprecyzowuje od tego punktu")
    args = ap.parse_args()

    ann, data_lo = load_annotations(args.annotations, 0.25)
    _, data_hi = load_annotations(args.annotations, 0.5)
    photos = ROOT / ann["photos"]
    pairs = [name for name, _ in data_lo]
    n = len(pairs)
    tris = load_finger(args.finger)
    bounds = [(-np.pi, np.pi)] * 3 + [(-0.06, 0.06), (-0.03, 0.15), (-0.06, 0.20)] \
        + [(0.0, 0.08)] * n + [(-0.35, 0.35)] * n

    best = None
    if args.init:
        prev = json.loads(Path(args.init).read_text())
        if prev["opening"]["pairs"] != pairs:
            raise SystemExit("--init: inne pary zdjec niz w adnotacjach")
        mirror = bool(prev.get("finger_mirror", False))
        F = finger_frame(tris, mirror)
        rvec, _ = cv2.Rodrigues(np.array(prev["R_cam_G"]))
        x0 = np.r_[rvec.ravel(), prev["t_cam_G"], prev["opening"]["s_m"], prev["opening"]["phi_rad"]]
        res2 = minimize(cost, x0, args=(F, data_hi, 0.5), method="Powell", bounds=bounds,
                        options={"maxiter": 6000, "xtol": 1e-5, "ftol": 1e-6})
        print(f"mirror={int(mirror)}: IoU start {-cost(x0, F, data_hi, 0.5):.3f} -> Powell {-res2.fun:.3f}")
        best = (res2, mirror, F)
    mirrors = {"0": (False,), "1": (True,), "auto": (False, True)}[args.mirror]
    for mirror in (mirrors if not args.init else ()):
        F = finger_frame(tris, mirror)
        for r in range(args.restarts):
            res = differential_evolution(cost, bounds, args=(F, data_lo, 0.25), maxiter=args.iters,
                                         popsize=20, tol=1e-8, seed=args.seed + r, polish=False,
                                         updating="deferred", workers=args.workers)
            res2 = minimize(cost, res.x, args=(F, data_hi, 0.5), method="Powell", bounds=bounds,
                            options={"maxiter": 4000, "xtol": 1e-5, "ftol": 1e-6})
            print(f"mirror={int(mirror)} seed={args.seed + r}: IoU DE {-res.fun:.3f} -> Powell {-res2.fun:.3f}",
                  flush=True)
            if best is None or res2.fun < best[0].fun:
                best = (res2, mirror, F)
    res2, mirror, F = best
    x = res2.x

    pose, ss, phis = unpack(x, n)
    R, t = T_cam_G(pose)
    out = {
        "description": "Uklad chwytaka G wzgledem zrektyfikowanej LEWEJ kamery (OpenCV: x w prawo, "
                       "y w dol, z do przodu). Palce w plaszczyznie x_G-z_G, opis w fit_gripper_pose.py.",
        "finger_model": "assets/gripper_claw.stl",
        "finger_mirror": bool(mirror),
        "R_cam_G": R.tolist(), "t_cam_G": t.tolist(), "baseline_m": BASELINE,
        "opening": {"s_m": ss.tolist(), "phi_rad": phis.tolist(), "pairs": pairs},
        "opening_range": {"s_m": [float(ss.min()), float(ss.max())],
                          "phi_rad": [float(phis.min()), float(phis.max())]},
        "mean_iou": float(-res2.fun),
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("Zapisano", args.out)
    print("t_cam_G [m]:", np.round(t, 4), " s [mm]:", np.round(ss * 1000, 1),
          " phi [st]:", np.round(np.degrees(phis), 1))

    vis_dir = ROOT / "results/calibration/gripper_fit"
    vis_dir.mkdir(parents=True, exist_ok=True)
    for name, s, phi in zip(pairs, ss, phis):
        L, Rf = fingers_in_G(F, s, phi)
        tris = (np.concatenate([L, Rf]).reshape(-1, 3) @ R.T + t).reshape(-1, 3, 3)
        row = []
        for cam, cx in (("left", 0.0), ("right", BASELINE)):
            img = cv2.imread(str(next(photos.glob(f"{cam}_*{name}.png"))))
            m = render_mask(tris, 1.0, cx)
            edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            img[m > 0] = (0.6 * img[m > 0] + [0, 0, 100]).astype(np.uint8)
            img[edge > 0] = (0, 255, 255)
            row.append(cv2.resize(img, (640, 400)))
        cv2.imwrite(str(vis_dir / f"fit_{name}.jpg"), np.hstack(row))
    print("Podglad:", vis_dir)


if __name__ == "__main__":
    main()
