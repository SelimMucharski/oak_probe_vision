#!/usr/bin/env python3
import argparse
import csv
import json
import logging
import math
import platform
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("box_tracker")

ROOT = Path(__file__).resolve().parents[2]


def setup_logging(log_path, verbose):
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    ch.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(ch)
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, "w", encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
        log.addHandler(fh)


def log_environment():
    log.info("=== SRODOWISKO ===")
    log.info("polecenie: %s", " ".join(sys.argv))
    log.info("katalog roboczy: %s", Path.cwd())
    log.info("python %s | %s", sys.version.split()[0], platform.platform())
    log.info("numpy %s | opencv %s | ArucoDetector: %s", np.__version__, cv2.__version__,
             hasattr(cv2.aruco, "ArucoDetector"))
    try:
        import depthai
        log.info("depthai %s", depthai.__version__)
    except Exception:
        log.info("depthai: niezainstalowane (potrzebne tylko do 'calib')")


def fmt_mat(M, prec=4):
    return np.array2string(np.asarray(M), precision=prec, suppress_small=True,
                           max_line_width=200).replace("\n", "")


def fail(msg):
    log.error(msg)
    sys.exit(1)

def rpy_to_R(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def R_to_rpy(R):
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    roll = math.atan2(R[2, 1], R[2, 2])
    yaw = math.atan2(R[1, 0], R[0, 0])
    return roll, pitch, yaw


def R_to_quat(R):
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        qw, qx = 0.25 * s, (R[2, 1] - R[1, 2]) / s
        qy, qz = (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        qw, qx = (R[2, 1] - R[1, 2]) / s, 0.25 * s
        qy, qz = (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        qw, qx = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s
        qy, qz = 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        qw, qx = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s
        qy, qz = (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return qx, qy, qz, qw


def rt_to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3))[0]
    T[:3, 3] = np.asarray(tvec, np.float64).reshape(3)
    return T


def T_to_rt(T):
    return cv2.Rodrigues(T[:3, :3])[0], T[:3, 3].reshape(3, 1).copy()


def inv_T(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def transform(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def rot_angle(R1, R2):
    c = (np.trace(R1.T @ R2) - 1) / 2
    return math.acos(max(-1.0, min(1.0, c)))


def tag_corners_local(size):
    s = size / 2.0
    return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)


def box_corners(size):
    hx, hy, hz = np.asarray(size) / 2.0
    return np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)])


BOX_EDGES = [(i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1]


XACRO_NS = "http://www.ros.org/wiki/xacro"
_EXPR = re.compile(r"\$\{([^}]*)\}")
_SAFE = {k: getattr(math, k) for k in ("pi", "sin", "cos", "tan", "sqrt", "radians", "degrees")}
_SAFE["abs"] = abs


def _xeval(text, props):
    def repl(m):
        return repr(float(eval(m.group(1), {"__builtins__": {}}, {**_SAFE, **props})))
    return _EXPR.sub(repl, text)


def parse_xacro(path):
    root = ET.parse(path).getroot()
    props, tags = {}, {}
    for el in root.iter():
        if el.tag == f"{{{XACRO_NS}}}property":
            val = _xeval(el.get("value", ""), props)
            try:
                val = float(val)
            except ValueError:
                pass
            props[el.get("name")] = val
        elif el.tag.startswith(f"{{{XACRO_NS}}}") and {"tag_id", "xyz", "rpy"} <= set(el.attrib):
            tid = int(float(_xeval(el.get("tag_id"), props)))
            xyz = [float(v) for v in _xeval(el.get("xyz"), props).split()]
            rpy = [float(v) for v in _xeval(el.get("rpy"), props).split()]
            T = np.eye(4)
            T[:3, :3] = rpy_to_R(*rpy)
            T[:3, 3] = xyz
            tags[tid] = {"frame": _xeval(el.get("frame_name", f"tag_{tid}"), props), "T": T}
    if not tags:
        raise ValueError(f"Nie znaleziono definicji tagów (tag_id/xyz/rpy) w {path}")
    size = [props.get(k) for k in ("box_size_x", "box_size_y", "box_size_z")]
    if any(not isinstance(v, float) for v in size):
        pos = np.array([t["T"][:3, 3] for t in tags.values()])
        size = list(2 * np.abs(pos).max(axis=0))
    return tags, np.array(size, np.float64)


def cmd_calib(args):
    import depthai as dai
    sockets = {"left": dai.CameraBoardSocket.CAM_B, "right": dai.CameraBoardSocket.CAM_C}
    with dai.Device() as dev:
        calib = dev.readCalibration()
        out = {"width": args.width, "height": args.height}
        try:
            out["device"] = dev.getDeviceName()
        except Exception:
            pass
        for name, sock in sockets.items():
            K = np.array(calib.getCameraIntrinsics(sock, args.width, args.height))
            D = np.array(calib.getDistortionCoefficients(sock))
            out[name] = {"K": K.tolist(), "D": D.tolist()}
            log.info("%s: fx=%.3f fy=%.3f cx=%.3f cy=%.3f", name, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
            log.info("%s: D(%d)=%s", name, len(D), fmt_mat(D, 5))
            try:
                log.info("%s: model dystorsji %s", name, calib.getDistortionModel(sock))
            except Exception:
                pass
        raw = Path(args.output).with_suffix(".eeprom.json")
        calib.eepromToJsonFile(str(raw))
    Path(args.output).write_text(json.dumps(out, indent=2))
    log.info("Zapisano %s (pełna kalibracja: %s)", args.output, raw)


def load_calib(path, camera):
    data = json.loads(Path(path).read_text())
    c = data[camera]
    return (np.array(c["K"], np.float64), np.array(c["D"], np.float64).ravel(),
            (int(data["width"]), int(data["height"])))


def load_rect_maps(path, camera):
    d = np.load(path)
    p = "l" if camera == "left" else "r"
    return d[p + "1"].astype(np.float32), d[p + "2"].astype(np.float32)


def rectified_model(mx, my, K_raw, D_raw):
    h, w = mx.shape
    vv, uu = np.mgrid[0:h:8, 0:w:8]
    raw = np.stack([mx[vv, uu].ravel(), my[vv, uu].ravel()], 1).astype(np.float64)
    rect = np.stack([uu.ravel(), vv.ravel()], 1).astype(np.float64)
    ok = (raw[:, 0] >= 0) & (raw[:, 0] <= w - 1) & (raw[:, 1] >= 0) & (raw[:, 1] <= h - 1)
    norm = cv2.undistortPoints(raw[ok].reshape(-1, 1, 2), K_raw, D_raw).reshape(-1, 2)
    H, _ = cv2.findHomography(norm, rect[ok], 0)
    _, Kr, Rr, *_ = cv2.RQDecomp3x3(H)
    S = np.diag(np.sign(np.diag(Kr)))
    Kr, Rr = Kr @ S, S @ Rr
    Kr = Kr / Kr[2, 2]
    if np.linalg.det(Rr) < 0:
        Rr = -Rr
    proj = (np.c_[norm, np.ones(len(norm))] @ (Kr @ Rr).T)
    proj = proj[:, :2] / proj[:, 2:]
    err = np.linalg.norm(proj - rect[ok], axis=1)
    return Kr, Rr, float(err.mean()), float(err.max())


FAMILIES = {
    "tag36h11": cv2.aruco.DICT_APRILTAG_36h11,
    "tag36h10": cv2.aruco.DICT_APRILTAG_36h10,
    "tag25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "tag16h5": cv2.aruco.DICT_APRILTAG_16h5,
}


def make_detector(family):
    dictionary = cv2.aruco.getPredefinedDictionary(FAMILIES[family])
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(dictionary, params)
    return lambda gray: det.detectMarkers(gray)


class BoxPoseEstimator:
    def __init__(self, tags, tag_size, K, D):
        self.K, self.D = K, D
        self.local = tag_corners_local(tag_size)
        self.obj_box = {tid: transform(t["T"], self.local) for tid, t in tags.items()}
        self.T_tag_box = {tid: inv_T(t["T"]) for tid, t in tags.items()}

    def _err(self, T, obj, img):
        if (transform(T, obj)[:, 2] <= 0).any():
            return math.inf
        rv, tv = T_to_rt(T)
        proj, _ = cv2.projectPoints(obj, rv, tv, self.K, self.D)
        return float(np.linalg.norm(proj.reshape(-1, 2) - img, axis=1).mean())

    def estimate(self, corners, ids, prev=None):
        info = {"ids": [], "unknown": [], "T": None, "err": math.nan, "used": [],
                "per_tag": {}, "pick": "", "ambig": None, "n_cands": 0, "reason": ""}
        if ids is None or len(ids) == 0:
            info["reason"] = "brak detekcji"
            return info
        sel = []
        for c, i in zip(corners, np.asarray(ids).ravel()):
            i = int(i)
            info["ids"].append(i)
            if i in self.obj_box:
                sel.append((i, np.asarray(c, np.float64).reshape(4, 2)))
            else:
                info["unknown"].append(i)
        if not sel:
            info["reason"] = "tylko ID spoza xacro"
            return info
        obj = np.concatenate([self.obj_box[i] for i, _ in sel])
        img = np.concatenate([c for _, c in sel])

        cands = []
        for tid, c in sel:
            try:
                _, rvs, tvs, _ = cv2.solvePnPGeneric(self.local, c, self.K, self.D,
                                                     flags=cv2.SOLVEPNP_IPPE_SQUARE)
            except cv2.error as e:
                log.debug("  IPPE tag %d: błąd OpenCV: %s", tid, e)
                continue
            cands += [(f"tag{tid}/ippe{k}", rt_to_T(rv, tv) @ self.T_tag_box[tid])
                      for k, (rv, tv) in enumerate(zip(rvs, tvs))]
        if prev is not None:
            cands.append(("prev", prev))
        info["n_cands"] = len(cands)
        scored = sorted(((self._err(T, obj, img), lab, T) for lab, T in cands), key=lambda s: s[0])
        scored = [s for s in scored if math.isfinite(s[0])]
        if not scored:
            info["reason"] = "wszystkie rozwiązania za kamerą"
            return info
        best_err, lab, best = scored[0]
        if len(sel) == 1:
            ippe = [s for s in scored if s[1] != "prev"]
            if len(ippe) >= 2:
                info["ambig"] = ippe[1][0] / max(ippe[0][0], 1e-9)
            if prev is not None:
                close = [s for s in scored if s[0] <= 2 * best_err + 0.5]
                best_err, lab, best = min(close, key=lambda s: rot_angle(s[2][:3, :3], prev[:3, :3]))

        rv, tv = T_to_rt(best)
        rv, tv = cv2.solvePnPRefineLM(obj, img, self.K, self.D, rv, tv)
        T = rt_to_T(rv, tv)
        err = self._err(T, obj, img)
        if err <= best_err:
            lab += "+LM"
        else:
            T, err = best, best_err
        info.update(T=T, err=err, used=[i for i, _ in sel], pick=lab,
                    per_tag={i: self._err(T, self.obj_box[i], c) for i, c in sel})
        return info


def ranges(idxs):
    out, start, last = [], None, None
    for i in idxs:
        if start is None:
            start = last = i
        elif i == last + 1:
            last = i
        else:
            out.append(f"{start}-{last}" if last > start else str(start))
            start = last = i
    if start is not None:
        out.append(f"{start}-{last}" if last > start else str(start))
    return ", ".join(out)


def cmd_track(args):
    log.info("=== KONFIGURACJA ===")
    for k, v in sorted(vars(args).items()):
        if k != "func":
            log.info("  %s = %s", k, v)

    tags, box_size = parse_xacro(args.xacro)
    log.info("=== XACRO: %s ===", Path(args.xacro).resolve())
    log.info("kostka [m]: %s", fmt_mat(box_size))
    for i, t in sorted(tags.items()):
        T = t["T"]
        log.info("  tag %d %-7s pos=%s  x_tagu=%s y_tagu=%s z_tagu=%s", i, t["frame"],
                 fmt_mat(T[:3, 3]), fmt_mat(T[:3, 0], 3), fmt_mat(T[:3, 1], 3), fmt_mat(T[:3, 2], 3))
    log.info("rozmiar tagu: %.4f m, rodzina %s", args.tag_size, args.family)

    K, D, (cw, ch) = load_calib(args.calib, args.camera)
    log.info("=== KALIBRACJA: %s (kamera %s, %dx%d) ===", args.calib, args.camera, cw, ch)
    log.info("K = %s", fmt_mat(K, 3))
    log.info("D(%d) = %s", len(D), fmt_mat(D, 5))
    if args.zero_dist:
        D = np.zeros(5)
        log.info("--zero-dist: dystorsja wyzerowana")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        fail(f"Nie można otworzyć {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((cc >> 8 * k) & 0xFF) for k in range(4))
    log.info("=== FILM: %s ===", Path(args.video).resolve())
    log.info("%dx%d, %.3f FPS, %d klatek (wg nagłówka), kodek '%s'", w, h, fps, n_frames, fourcc)

    if (w, h) != (cw, ch):
        if abs(w / h - cw / ch) > 0.01:
            fail(f"Rozdzielczość filmu {w}x{h} nie pasuje do kalibracji {cw}x{ch}")
        K = K.copy()
        K[0] *= w / cw
        K[1] *= h / ch
        log.warning("Przeskalowano K do %dx%d: %s", w, h, fmt_mat(K, 3))

    R_rect = np.eye(3)
    maps = None
    if args.rect_maps:
        mx, my = load_rect_maps(args.rect_maps, args.camera)
        log.info("=== MAPY REKTYFIKACJI: %s ===", Path(args.rect_maps).resolve())
        if mx.shape != (h, w):
            fail(f"Mapy {mx.shape[::-1]} nie pasują do filmu {w}x{h}")
        K_img, R_rect, e_mean, e_max = rectified_model(mx, my, K, D)
        log.info("K_rect = %s", fmt_mat(K_img, 3))
        log.info("obrót rektyfikacji %.3f°, rpy=%s°", math.degrees(rot_angle(np.eye(3), R_rect)),
                 fmt_mat(np.degrees(R_to_rpy(R_rect)), 3))
        log.info("zgodność map z kalibracją: średnio %.4f px, max %.4f px", e_mean, e_max)
        if e_mean > 0.5:
            log.warning("Mapy słabo pasują do kalibracji (inna kamera / inna kalibracja / --camera?)")
        D_img = np.zeros(5)
        maps = (mx, my)
    else:
        K_img, D_img = K, D

    detect = make_detector(args.family)
    est = BoxPoseEstimator(tags, args.tag_size, K_img, D_img)
    T_rect = np.eye(4)
    T_rect[:3, :3] = R_rect.T

    log.info("=== KLATKI (szczegóły na poziomie DEBUG) ===")
    log.debug("legenda: det=wykryte ID, used=użyte, pick=wybrany kandydat, ambig=stosunek błędów "
              "2 rozwiązań IPPE (blisko 1 = niejednoznaczne), tagerr=błąd każdego tagu przy wspólnej pozie")

    T_cam_box, T_box_cam, errs, ntags, det_rows, tag_lists = [], [], [], [], [], []
    reasons, tag_det, tag_used, tag_err, unknown = {}, {}, {}, {}, {}
    ambigs, jumps, frame_ms = [], [], []
    prev, prev_idx, lost = None, None, 0
    idx = 0
    t_start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        if idx == 0 and frame.shape[:2] != (h, w):
            log.warning("Pierwsza klatka ma rozmiar %s, nagłówek mówi %dx%d", frame.shape[:2][::-1], w, h)
        if maps is not None:
            frame = cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = detect(gray)
        if ids is not None:
            for c, i in zip(corners, ids.ravel()):
                det_rows.append([idx, int(i), *np.asarray(c).reshape(-1)])

        info = est.estimate(corners, ids, prev)
        for i in info["ids"]:
            tag_det[i] = tag_det.get(i, 0) + 1
        for i in info["unknown"]:
            unknown[i] = unknown.get(i, 0) + 1
        if info["T"] is not None and info["err"] > args.max_err:
            info["reason"] = f"błąd {info['err']:.2f} px > --max-err {args.max_err}"

        line = (f"f={idx:05d} t={idx / fps:7.2f}s det={sorted(info['ids'])} "
                f"odrzucone_kandydaty={len(rejected)}")
        if not info["reason"]:
            T, err, used = info["T"], info["err"], info["used"]
            Tbc = inv_T(T_rect @ T)
            T_cam_box.append(T)
            T_box_cam.append(Tbc)
            errs.append(err)
            ntags.append(len(used))
            tag_lists.append(used)
            for i, e in info["per_tag"].items():
                tag_used[i] = tag_used.get(i, 0) + 1
                tag_err.setdefault(i, []).append(e)
            if info["ambig"] is not None:
                ambigs.append(info["ambig"])
            line += (f" used={used} pick={info['pick']} kand={info['n_cands']} err={err:.2f}px "
                     f"tagerr={{{', '.join(f'{i}:{e:.2f}' for i, e in info['per_tag'].items())}}} "
                     f"pos_mm={fmt_mat(Tbc[:3, 3] * 1000, 1)}")
            if info["ambig"] is not None:
                line += f" ambig={info['ambig']:.2f}"
            if prev_idx == idx - 1:
                dp = np.linalg.norm(Tbc[:3, 3] - T_box_cam[-2][:3, 3]) * 1000
                dr = math.degrees(rot_angle(Tbc[:3, :3], T_box_cam[-2][:3, :3]))
                line += f" dpos={dp:.1f}mm drot={dr:.2f}°"
                if dp > 50 or dr > 10:
                    jumps.append((idx, dp, dr))
                    line += "  <-- SKOK"
            prev, prev_idx, lost = T, idx, 0
        else:
            key = "błąd > max_err" if info["reason"].startswith("błąd") else info["reason"]
            reasons[key] = reasons.get(key, 0) + 1
            T_cam_box.append(np.full((4, 4), np.nan))
            T_box_cam.append(np.full((4, 4), np.nan))
            errs.append(np.nan)
            ntags.append(0)
            tag_lists.append([])
            line += f" ODRZUCONO: {info['reason']}"
            if info["unknown"]:
                line += f" (nieznane ID: {info['unknown']})"
            lost += 1
            if lost > 10 and prev is not None:
                log.debug("  >10 klatek bez pozycji - reset ciągłości")
                prev = None
        log.debug(line)
        frame_ms.append((time.perf_counter() - t0) * 1000)
        idx += 1
        if idx % 50 == 0:
            print(f"\r  klatka {idx}/{n_frames}", end="", flush=True)
    cap.release()
    print(f"\r  przetworzono {idx} klatek          ")
    if idx == 0:
        fail("Nie odczytano żadnej klatki z filmu")

    T_cam_box, T_box_cam = np.array(T_cam_box), np.array(T_box_cam)
    errs, ntags = np.array(errs), np.array(ntags)
    valid = ~np.isnan(errs)

    out = Path(args.out_prefix)
    csv_path, npz_path = out.with_suffix(".csv"), out.with_suffix(".npz")
    with open(csv_path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "valid", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw",
                     "roll_deg", "pitch_deg", "yaw_deg", "n_tags", "tag_ids", "reproj_err_px"])
        for i in range(idx):
            if valid[i]:
                T = T_box_cam[i]
                q = R_to_quat(T[:3, :3])
                rpy = np.degrees(R_to_rpy(T[:3, :3]))
                wr.writerow([i, f"{i / fps:.4f}", 1, *[f"{v:.5f}" for v in T[:3, 3]],
                             *[f"{v:.6f}" for v in q], *[f"{v:.2f}" for v in rpy],
                             ntags[i], " ".join(map(str, tag_lists[i])), f"{errs[i]:.3f}"])
            else:
                wr.writerow([i, f"{i / fps:.4f}", 0] + [""] * 10 + [0, "", ""])

    tag_ids = sorted(tags)
    np.savez_compressed(
        npz_path,
        video=str(Path(args.video).resolve()), fps=fps, img_size=np.array([w, h]),
        K_img=K_img, D_img=D_img, R_rect=R_rect,
        rect_maps=str(Path(args.rect_maps).resolve()) if args.rect_maps else "",
        camera=args.camera, T_cam_box=T_cam_box, T_box_cam=T_box_cam,
        errs=errs, ntags=ntags,
        det=np.array(det_rows, np.float64).reshape(-1, 10),
        tag_ids=np.array(tag_ids), tag_T=np.array([tags[i]["T"] for i in tag_ids]),
        tag_frames=np.array([tags[i]["frame"] for i in tag_ids]),
        box_size=box_size, tag_size=args.tag_size,
    )

    L = log.info
    L("=" * 70)
    L("=== PODSUMOWANIE (wklej tę sekcję) ===")
    L("film %s | %dx%d %.2f FPS '%s' | kamera %s | rect_maps=%s | zero_dist=%s",
      Path(args.video).name, w, h, fps, fourcc, args.camera, bool(args.rect_maps), args.zero_dist)
    L("K_img = %s", fmt_mat(K_img, 2))
    L("tag_size=%.4f m | rodzina %s | max_err=%.1f px", args.tag_size, args.family, args.max_err)
    L("klatki: %d (nagłówek %d) | z pozycją: %d (%.1f%%) | czas %.1f s, %.1f ms/klatkę",
      idx, n_frames, valid.sum(), 100 * valid.mean(), time.time() - t_start, np.mean(frame_ms))
    L("rozkład liczby użytych tagów: %s",
      {k: int(v) for k, v in enumerate(np.bincount(ntags[valid], minlength=1)) if v})
    if reasons:
        L("przyczyny odrzuceń: %s", reasons)
        L("klatki bez pozycji: %s", ranges(np.where(~valid)[0]))
    if unknown:
        L("UWAGA: wykryto ID spoza xacro: %s (inna rodzina? inne naklejki w kadrze?)", unknown)
    L("--- tagi (wykrycia / użyte / błąd przy wspólnej pozie: mediana, p90, max) ---")
    meds = {}
    for i in sorted(set(tag_det) | set(tags)):
        e = np.array(tag_err.get(i, []))
        name = tags[i]["frame"] if i in tags else "?"
        if len(e):
            meds[i] = float(np.median(e))
            L("  tag %d %-7s: %5d / %5d | %.2f / %.2f / %.2f px", i, name, tag_det.get(i, 0),
              tag_used.get(i, 0), np.median(e), np.percentile(e, 90), e.max())
        else:
            L("  tag %d %-7s: %5d / %5d | -", i, name, tag_det.get(i, 0), tag_used.get(i, 0))
    if len(meds) >= 2:
        ref = np.median(list(meds.values()))
        for i, m in meds.items():
            if m > max(3 * ref, 1.0):
                log.warning("Tag %d ma błąd %.2f px vs typowo %.2f px - sprawdź jego orientację "
                            "(rpy) w xacro albo czy nie jest odklejony/zgięty", i, m, ref)
    if valid.any():
        e = errs[valid]
        L("błąd reprojekcji [px]: mediana %.2f | p90 %.2f | p99 %.2f | max %.2f",
          np.median(e), np.percentile(e, 90), np.percentile(e, 99), e.max())
        P = T_box_cam[valid][:, :3, 3]
        dist = np.linalg.norm(P, axis=1)
        L("pozycja kamery [m]: min %s | max %s", fmt_mat(P.min(0), 3), fmt_mat(P.max(0), 3))
        L("odległość od środka kostki [m]: %.3f - %.3f", dist.min(), dist.max())
        worst = np.argsort(np.where(valid, errs, -1))[::-1][:5]
        L("najgorsze klatki (nr: błąd px): %s",
          ", ".join(f"{k}: {errs[k]:.2f}" for k in worst if valid[k]))
    if ambigs:
        a = np.array(ambigs)
        L("klatki z 1 tagiem: %d | niejednoznaczne (ambig < 1.5): %d", len(a), int((a < 1.5).sum()))
    if jumps:
        L("SKOKI pozycji między klatkami (>5 cm lub >10°): %d", len(jumps))
        for k, dp, dr in sorted(jumps, key=lambda j: -j[1])[:10]:
            L("  klatka %d: %.1f mm, %.2f°", k, dp, dr)
    else:
        L("skoki pozycji: brak")
    L("pliki: %s, %s", csv_path, npz_path)
    L("=" * 70)

    if not args.no_play:
        play(npz_path, None, args.save_video, args.height)


class Scene3D:
    def __init__(self, size, data):
        self.w = self.h = size
        self.d = data
        P = data["T_box_cam"][:, :3, 3]
        P = P[~np.isnan(P).any(1)]
        self.extent = max(float(np.linalg.norm(data["box_size"])),
                          float(np.linalg.norm(P, axis=1).max()) if len(P) else 0.3)
        self.reset()

    def reset(self):
        self.az, self.el = math.radians(-135), math.radians(25)
        self.dist = 1.9 * self.extent

    def _view(self):
        ce, se = math.cos(self.el), math.sin(self.el)
        eye = self.dist * np.array([ce * math.cos(self.az), ce * math.sin(self.az), se])
        f = -eye / np.linalg.norm(eye)
        x = np.cross(f, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        return np.stack([x, np.cross(f, x), f]), eye

    def project(self, P):
        R, eye = self._view()
        Pc = (np.atleast_2d(P) - eye) @ R.T
        z = Pc[:, 2]
        ok = z > 1e-3
        uv = np.zeros((len(Pc), 2))
        fpx = 0.9 * self.w
        uv[ok] = Pc[ok, :2] / z[ok, None] * fpx + [self.w / 2, self.h / 2]
        return np.clip(uv, -1e5, 1e5).astype(np.int32), ok

    def line(self, img, a, b, color, th=1):
        uv, ok = self.project(np.array([a, b]))
        if ok.all():
            cv2.line(img, tuple(uv[0]), tuple(uv[1]), color, th, cv2.LINE_AA)

    def axes(self, img, T, length, th=2):
        o = T[:3, 3]
        for k, col in enumerate([(0, 0, 255), (0, 200, 0), (255, 80, 0)]):
            self.line(img, o, o + T[:3, k] * length, col, th)

    def render(self, i):
        d = self.d
        img = np.full((self.h, self.w, 3), 32, np.uint8)
        bs = d["box_size"]

        step = 0.05
        n = int(math.ceil(self.extent / step))
        z0 = -bs[2] / 2
        for k in range(-n, n + 1):
            c = (70, 70, 70) if k else (95, 95, 95)
            self.line(img, (k * step, -n * step, z0), (k * step, n * step, z0), c)
            self.line(img, (-n * step, k * step, z0), (n * step, k * step, z0), c)

        bc = box_corners(bs)
        for a, b in BOX_EDGES:
            self.line(img, bc[a], bc[b], (210, 210, 210), 1)
        loc = tag_corners_local(float(d["tag_size"]))
        for tid, T in zip(d["tag_ids"], d["tag_T"]):
            pc = transform(T, loc)
            for k in range(4):
                self.line(img, pc[k], pc[(k + 1) % 4], (60, 170, 240), 1)
            uv, ok = self.project(T[:3, 3])
            if ok[0]:
                cv2.putText(img, str(tid), tuple(uv[0] - [4, -4]), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (60, 170, 240), 1, cv2.LINE_AA)
        self.axes(img, np.eye(4), 0.75 * bs.max(), 2)

        P = d["T_box_cam"][:, :3, 3]
        valid = ~np.isnan(P).any(1)
        uv, ok = self.project(np.nan_to_num(P))
        good = valid & ok
        for upto, color, th in ((len(P), (90, 90, 90), 1), (i + 1, (0, 165, 255), 2)):
            run = []
            for k in range(upto):
                if good[k]:
                    run.append(uv[k])
                elif run:
                    if len(run) > 1:
                        cv2.polylines(img, [np.array(run)], False, color, th, cv2.LINE_AA)
                    run = []
            if len(run) > 1:
                cv2.polylines(img, [np.array(run)], False, color, th, cv2.LINE_AA)

        if valid[i]:
            T = inv_T(d["T_cam_box"][i])
            K, (w, h) = d["K_img"], d["img_size"]
            s = 0.12 * self.extent
            px = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
            rays = np.c_[(px[:, 0] - K[0, 2]) / K[0, 0], (px[:, 1] - K[1, 2]) / K[1, 1], np.ones(4)] * s
            fr = transform(T, rays)
            o = T[:3, 3]
            for k in range(4):
                self.line(img, o, fr[k], (255, 255, 255), 1)
                self.line(img, fr[k], fr[(k + 1) % 4], (255, 255, 255), 1)
            self.axes(img, T, 0.6 * s, 2)
        else:
            cv2.putText(img, "brak pozycji", (10, self.h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "Widok 3D (ramka box_link)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (220, 220, 220), 1, cv2.LINE_AA)
        return img


def put_text(img, text, org, color=(255, 255, 255), scale=0.85):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_overlay(frame, i, d, dets):
    vis = frame.copy()
    K, D = d["K_img"], d["D_img"]
    for tid, c in dets.get(i, []):
        cv2.polylines(vis, [c.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
        put_text(vis, str(tid), tuple(c.mean(0).astype(int) - [6, -6]), (0, 255, 0))

    T = d["T_cam_box"][i]
    lines = [f"klatka {i}  t={i / d['fps']:.2f}s"]
    if not np.isnan(T).any():
        rv, tv = T_to_rt(T)
        bc, _ = cv2.projectPoints(box_corners(d["box_size"]), rv, tv, K, D)
        bc = bc.reshape(-1, 2).astype(np.int32)
        for a, b in BOX_EDGES:
            cv2.line(vis, tuple(bc[a]), tuple(bc[b]), (255, 255, 0), 1, cv2.LINE_AA)
        cv2.drawFrameAxes(vis, K, D, rv, tv, 0.75 * float(d["box_size"].max()), 3)
        cam = inv_T(T)[:3, 3]
        for Tt in d["tag_T"]:
            if Tt[:3, 2] @ (cam - Tt[:3, 3]) <= 0:
                continue
            r2, t2 = T_to_rt(T @ Tt)
            cv2.drawFrameAxes(vis, K, D, r2, t2, 0.6 * float(d["tag_size"]), 2)
        p = d["T_box_cam"][i][:3, 3] * 100
        lines += [f"kamera [cm]: x={p[0]:.1f} y={p[1]:.1f} z={p[2]:.1f}",
                  f"tagi: {int(d['ntags'][i])}  blad: {d['errs'][i]:.2f} px"]
        color = (255, 255, 255)
    else:
        lines.append("brak pozycji")
        color = (0, 0, 255)
    for k, t in enumerate(lines):
        put_text(vis, t, (14, 34 + 34 * k), color if k == len(lines) - 1 else (255, 255, 255))
    return vis


def play(npz_path, video=None, save_video=None, disp_h=600):
    z = np.load(npz_path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["fps"] = float(d["fps"])
    d["tag_size"] = float(d["tag_size"])
    video = video or str(d["video"])
    log.info("=== ODTWARZANIE: %s ===", npz_path)
    log.info("film: %s | klatek w wynikach: %d | z pozycją: %d", video, len(d["errs"]),
             int((~np.isnan(d["errs"])).sum()))

    dets = {}
    for row in d["det"]:
        dets.setdefault(int(row[0]), []).append((int(row[1]), row[2:].reshape(4, 2)))

    maps = None
    if str(d["rect_maps"]):
        log.info("mapy rektyfikacji: %s", d["rect_maps"])
        maps = load_rect_maps(str(d["rect_maps"]), str(d["camera"]))

    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        fail(f"Nie można otworzyć {video} (przeniesiony? użyj --video)")
    n = len(d["errs"])
    w, h = d["img_size"]
    vw = int(round(w * disp_h / h))
    scene = Scene3D(disp_h, d)
    state = {"pos": 0, "drag": None}

    def read(i):
        if state["pos"] != i:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        state["pos"] = i + 1
        if not ok:
            log.debug("odczyt klatki %d nieudany (koniec filmu?)", i)
            return None
        return cv2.remap(f, maps[0], maps[1], cv2.INTER_LINEAR) if maps else f

    def compose(frame, i):
        left = cv2.resize(draw_overlay(frame, i, d, dets), (vw, disp_h), interpolation=cv2.INTER_AREA)
        return cv2.hconcat([left, scene.render(i)])

    if save_video:
        wr = cv2.VideoWriter(save_video, cv2.VideoWriter_fourcc(*"mp4v"), d["fps"], (vw + disp_h, disp_h))
        for i in range(n):
            f = read(i)
            if f is None:
                break
            wr.write(compose(f, i))
            if i % 50 == 0:
                print(f"\r  zapis {i}/{n}", end="", flush=True)
        wr.release()
        print()
        log.info("Zapisano %s (%d klatek)", save_video, i + 1)
        return

    win = "Box tracker"
    try:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    except cv2.error as e:
        fail(f"Nie można otworzyć okna ({e}). Brak ekranu? Użyj --save-video wynik.mp4")
    cv2.resizeWindow(win, vw + disp_h, disp_h)

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN and x >= vw:
            state["drag"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP:
            state["drag"] = None
        elif ev == cv2.EVENT_MOUSEMOVE and state["drag"]:
            px, py = state["drag"]
            scene.az -= (x - px) * 0.01
            scene.el = float(np.clip(scene.el + (y - py) * 0.01, -1.5, 1.5))
            state["drag"] = (x, y)
        elif ev == cv2.EVENT_MOUSEWHEEL:
            scene.dist *= 0.9 if cv2.getMouseWheelDelta(flags) > 0 else 1.1

    cv2.setMouseCallback(win, on_mouse)
    LEFT, RIGHT = {65361, 2424832, ord("a")}, {65363, 2555904, ord("d")}
    i, paused, frame = 0, False, read(0)
    delay = max(1, int(1000 / d["fps"]))
    while frame is not None:
        cv2.imshow(win, compose(frame, i))
        key = cv2.waitKeyEx(30 if paused else delay)
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        step = 0
        if key == ord(" "):
            paused = not paused
        elif key in LEFT:
            step, paused = -1, True
        elif key in RIGHT:
            step, paused = 1, True
        elif key in (ord("+"), ord("=")):
            scene.dist *= 0.9
        elif key == ord("-"):
            scene.dist *= 1.1
        elif key == ord("r"):
            scene.reset()
        if not paused:
            step = 1
        if step:
            ni = min(max(i + step, 0), n - 1)
            if ni != i:
                nf = read(ni)
                if nf is not None:
                    i, frame = ni, nf
            if i == n - 1:
                paused = True
    cap.release()
    cv2.destroyAllWindows()


def cmd_play(args):
    play(args.npz, args.video, args.save_video, args.height)


def main():
    p = argparse.ArgumentParser(description="Pozycja kamery względem kostki z AprilTagami")
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--log", help="Ścieżka pliku logu (domyślnie obok wyników)")
    common.add_argument("-v", "--verbose", action="store_true",
                        help="Pokazuj logi DEBUG (każda klatka) także w konsoli")

    c = sub.add_parser("calib", parents=[common], help="Zapisz kalibrację z podłączonej OAK-D SR")
    c.add_argument("-o", "--output", default=str(ROOT / "data/calibration/oak_calibration.json"))
    c.add_argument("--width", type=int, default=1280)
    c.add_argument("--height", type=int, default=800)
    c.set_defaults(func=cmd_calib)

    t = sub.add_parser("track", parents=[common], help="Wyznacz trajektorię kamery z filmu")
    t.add_argument("video")
    t.add_argument("--calib", required=True, help="Plik z 'calib' (K i D kamer)")
    t.add_argument("--tag-size", type=float, required=True,
                   help="Bok czarnego kwadratu tagu [m], np. 0.040")
    t.add_argument("--xacro", default=str(ROOT / "assets/box_with_tags.xacro"))
    t.add_argument("--family", choices=FAMILIES, default="tag36h11")
    t.add_argument("--camera", choices=["left", "right"], default="left")
    t.add_argument("--rect-maps", help="Opcjonalnie: mapy rektyfikacji (l1,l2,r1,r2)")
    t.add_argument("--zero-dist", action="store_true",
                   help="Film już bez dystorsji (np. undistortion na kamerze)")
    t.add_argument("--max-err", type=float, default=4.0, help="Maks. błąd reprojekcji [px]")
    t.add_argument("-o", "--output", help="Prefiks plików wynikowych")
    t.add_argument("--no-play", action="store_true", help="Nie odtwarzaj po obliczeniach")
    t.add_argument("--save-video", help="Zamiast okna zapisz wizualizację do pliku MP4")
    t.add_argument("--height", type=int, default=600, help="Wysokość okna odtwarzania")
    t.set_defaults(func=cmd_track)

    pl = sub.add_parser("play", parents=[common], help="Odtwórz zapisane wyniki")
    pl.add_argument("npz")
    pl.add_argument("--video", help="Inna ścieżka do filmu niż zapisana w wynikach")
    pl.add_argument("--save-video", help="Zapisz wizualizację do MP4 zamiast okna")
    pl.add_argument("--height", type=int, default=600)
    pl.set_defaults(func=cmd_play)

    args = p.parse_args()

    if args.cmd == "track":
        args.out_prefix = args.output or str(Path(args.video).with_name(Path(args.video).stem + "_pose"))
        default_log = args.out_prefix + "_debug.log"
    elif args.cmd == "play":
        default_log = str(Path(args.npz).with_suffix("")) + "_play_debug.log"
    else:
        default_log = str(Path(args.output).with_suffix("")) + "_debug.log"
    log_path = args.log or default_log
    setup_logging(log_path, args.verbose)
    log.info("log zapisywany do: %s", Path(log_path).resolve())
    log_environment()
    try:
        args.func(args)
    except SystemExit:
        raise
    except KeyboardInterrupt:
        log.warning("Przerwano (Ctrl+C)")
    except Exception:
        log.exception("NIEOCZEKIWANY BŁĄD - wklej cały ten log")
        sys.exit(1)
    finally:
        log.info("log: %s", Path(log_path).resolve())

if __name__ == "__main__":
    main()
