#!/usr/bin/env python3
"""
blade_angle.py - read the rotation (and camera tilt) of the 20x20 mm 5-hole
target plate from a FLIR / Teledyne camera (Spinnaker / SpinView) or a webcam.

Works with 3, 4 or all 5 holes in view. Prints:
  * the in-plane ANGLE of the plate = direction its +X axis (handle -> tip)
    points on screen, counter-clockwise positive, 0 = pointing right
  * the TILT between camera and plate, from the hole shape and from the
    hole layout (both should agree; 0 = camera square to the plate)

Usage
    python3 blade_angle.py              live view; SPACE = measure & print, q = quit
    python3 blade_angle.py --once       measure once, print, exit (no window)
    python3 blade_angle.py --image x.png   test on a saved picture
    python3 blade_angle.py --source cv --cam 0   use a normal webcam instead

!! Close SpinView before running - only one program can use the camera. !!

Needs:  pip install numpy opencv-python
        + PySpin (the "spinnaker_python" wheel from the Teledyne FLIR Spinnaker
          SDK download page - it must match your Spinnaker and Python versions)
"""

import argparse
import itertools
import math
import sys

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# SETTINGS - change these to suit your setup
# ----------------------------------------------------------------------------
CAMERA_SOURCE = "spin"      # "spin" = FLIR camera via PySpin, "cv" = OpenCV webcam
CAMERA_INDEX = 0            # which camera if several are connected
FRAMES_TO_AVERAGE = 20      # frames averaged when you press SPACE / use --once

# Rotate every camera frame before it is used (and shown):
#   None, "ccw90" (90 deg counter-clockwise), "cw90", "180"
FRAME_ROTATION = "ccw90"

# Does the camera see the plate mirrored compared with the CAD drawing?
#   None  = work it out from the holes every time (default)
#   False = normal view, True = mirrored (looking at the back face, or
#           ReverseX/ReverseY switched on in the camera)
# The program prints which one it found ("View: normal/mirrored"). Once you
# know, you can fix it here. Note: a SpinView screenshot can be flipped by the
# SpinView display even when the camera stream itself is not.
MIRRORED = None

# Is the plate darker than what is seen through the holes?
PLATE_IS_DARK = True

# Fixed threshold (0-255) or None for automatic (Otsu)
THRESHOLD = None

# Convert camera angle -> angle for the robot program:
#   robot_angle = ANGLE_SIGN * camera_angle + ANGLE_OFFSET
# Calibrate once: put the plate at a known robot angle, read camera angle,
# then set ANGLE_OFFSET so the output matches. Because the view is mirrored,
# you will probably need ANGLE_SIGN = -1 (check: turn the robot +5 deg and see
# which way the reading moves).
ANGLE_SIGN = 1.0
ANGLE_OFFSET = 0.0

# Reject a match whose holes are further than this from the CAD pattern.
MAX_FIT_ERROR_MM = 0.30          # 4 or 5 holes
MAX_FIT_ERROR_MM_3HOLES = 0.05   # 3 holes (stricter - fewer points to check)
# The best match must beat the next-best way of labelling the holes by at least
# this much, otherwise the frame is rejected as ambiguous.
MIN_MATCH_MARGIN_MM = 0.04

# Hole geometry for the tilt-from-hole calculation.
HOLE_DIAMETER_MM = 2.0
# !! Set this to the real plate thickness !!
# Looking through a tilted hole, its wall hides part of the opening, so the hole
# looks MORE oval than the tilt alone would make it.
PLATE_THICKNESS_MM = 0.0

TILT_WARN_DEG = 3.0         # print a warning when tilt is bigger than this

# ----------------------------------------------------------------------------
# Hole pattern from the drawing (mm). Origin = plate centre = centre hole.
# x to the right (away from handle), y UP - as on the drawing.
# ----------------------------------------------------------------------------
HOLES_MM = np.array([
    [0.0, 0.0],    # C  centre hole
    [-6.0, 6.0],   # TL top-left
    [4.0, 4.0],    # TR top-right
    [-5.0, -3.0],  # BL bottom-left
    [3.0, -5.0],   # BR bottom-right
])
HOLE_NAMES = ["C", "TL", "TR", "BL", "BR"]

# All geometry is done with image y flipped to point UP, so angles are
# counter-clockwise on screen.


# ============================================================================
# Cameras
# ============================================================================
_ROTATIONS = {"ccw90": cv2.ROTATE_90_COUNTERCLOCKWISE,
              "cw90": cv2.ROTATE_90_CLOCKWISE,
              "180": cv2.ROTATE_180}


def rotate_frame(img):
    if img is None or FRAME_ROTATION is None:
        return img
    return cv2.rotate(img, _ROTATIONS[FRAME_ROTATION])


class SpinCamera:
    """FLIR / Teledyne camera through PySpin (the SpinView SDK)."""

    def __init__(self, index=0):
        try:
            import PySpin
        except ImportError:
            sys.exit("PySpin not installed. Install the spinnaker_python wheel that\n"
                     "matches your Spinnaker SDK + Python version (from the Teledyne\n"
                     "FLIR website), or run with --source cv for a normal webcam.")
        self.PySpin = PySpin
        self.system = PySpin.System.GetInstance()
        self.cam_list = self.system.GetCameras()
        if self.cam_list.GetSize() <= index:
            self.close()
            sys.exit("No FLIR camera found (is SpinView still open? close it).")
        self.cam = self.cam_list.GetByIndex(index)
        self.cam.Init()
        nm = self.cam.GetNodeMap()
        self._set_enum(nm, "AcquisitionMode", "Continuous")
        # always hand us the newest frame, not an old buffered one
        self._set_enum(self.cam.GetTLStreamNodeMap(), "StreamBufferHandlingMode",
                       "NewestOnly")
        try:
            self.processor = PySpin.ImageProcessor()
            self.processor.SetColorProcessing(
                PySpin.SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR)
        except AttributeError:          # older Spinnaker
            self.processor = None
        self.cam.BeginAcquisition()
        model = self.cam.TLDevice.DeviceModelName.GetValue() \
            if hasattr(self.cam, "TLDevice") else "FLIR camera"
        print(f"Camera: {model}")

    def _set_enum(self, nodemap, name, entry):
        PySpin = self.PySpin
        try:
            node = PySpin.CEnumerationPtr(nodemap.GetNode(name))
            if PySpin.IsAvailable(node) and PySpin.IsWritable(node):
                node.SetIntValue(node.GetEntryByName(entry).GetValue())
        except Exception as e:                       # not fatal
            print(f"  (could not set {name}={entry}: {e})")

    def read(self):
        PySpin = self.PySpin
        try:
            img = self.cam.GetNextImage(2000)
        except PySpin.SpinnakerException as e:
            print("Camera error:", e)
            return None
        try:
            if img.IsIncomplete():
                return None
            if img.GetPixelFormat() == PySpin.PixelFormat_Mono8:
                arr = img.GetNDArray().copy()
            elif self.processor is not None:
                arr = self.processor.Convert(img, PySpin.PixelFormat_Mono8).GetNDArray().copy()
            else:
                arr = img.Convert(PySpin.PixelFormat_Mono8,
                                  PySpin.HQ_LINEAR).GetNDArray().copy()
            return rotate_frame(arr)
        finally:
            img.Release()

    def close(self):
        try:
            if hasattr(self, "cam"):
                if self.cam.IsStreaming():
                    self.cam.EndAcquisition()
                self.cam.DeInit()
                del self.cam
            self.cam_list.Clear()
            self.system.ReleaseInstance()
        except Exception:
            pass


class CvCamera:
    def __init__(self, index=0):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            sys.exit(f"Cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        for _ in range(10):
            self.cap.read()

    def read(self):
        ok, f = self.cap.read()
        return rotate_frame(f) if ok else None

    def close(self):
        self.cap.release()


# ============================================================================
# Geometry
# ============================================================================
def fit_similarity(model, image):
    """Rotation + scale + translation, model -> image. Returns scale, rms (mm)."""
    pm, qm = model.mean(0), image.mean(0)
    p, q = model - pm, image - qm
    a = np.sum(p[:, 0] * q[:, 0] + p[:, 1] * q[:, 1])
    b = np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])
    ang = math.atan2(b, a)
    scale = math.hypot(a, b) / np.sum(p ** 2)
    c, s = math.cos(ang), math.sin(ang)
    pred = (scale * (np.array([[c, -s], [s, c]]) @ p.T)).T + qm
    rms = math.sqrt(np.mean(np.sum((pred - image) ** 2, axis=1)))
    return scale, rms / scale


def fit_affine(model, image):
    """Least-squares affine model(mm) -> image(px). Returns A (2x2), t."""
    X = np.hstack([model, np.ones((len(model), 1))])
    M, *_ = np.linalg.lstsq(X, image, rcond=None)
    return M[:2].T, M[2]


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def wrap90(a):
    a = (a + 90.0) % 180.0 - 90.0
    return 90.0 if a == -90.0 else a


def _trap(y, x):
    return np.trapezoid(y, x) if hasattr(np, "trapezoid") else np.trapz(y, x)


def hole_ratio_model(tilt_deg, thickness_mm, diameter_mm=HOLE_DIAMETER_MM):
    """Expected sqrt(minor/major second moment) of a through-hole seen at a tilt:
    overlap of top and bottom openings (offset T*tan(tilt)), squashed by cos(tilt)."""
    b = math.radians(tilt_deg)
    rho, s = diameter_mm / 2.0, thickness_mm * math.tan(b)
    v = np.linspace(-rho, rho, 2001)
    a = np.maximum(np.sqrt(np.maximum(rho ** 2 - v ** 2, 0)) - s / 2.0, 0.0)
    area = _trap(2 * a, v)
    if area <= 0:
        return 0.0
    iuu = _trap(2 * a ** 3 / 3, v) / area * math.cos(b) ** 2
    ivv = _trap(2 * a * v ** 2, v) / area
    return math.sqrt(min(iuu, ivv) / max(iuu, ivv))


_TILT_TABLE = {}


def tilt_from_ratio(r, thickness_mm=0.0):
    if thickness_mm not in _TILT_TABLE:
        tilts = np.arange(0.0, 70.0, 0.02)
        ratios = np.array([hole_ratio_model(t, thickness_mm) for t in tilts])
        stop = int(np.argmin(ratios)) + 1
        _TILT_TABLE[thickness_mm] = (ratios[:stop][::-1], tilts[:stop][::-1])
    ratios, tilts = _TILT_TABLE[thickness_mm]
    return float(np.interp(r, ratios, tilts))


# ============================================================================
# Detection
# ============================================================================
def hole_moments(gray, cnt):
    """Sub-pixel centre and covariance (y up) of one hole, grey-level weighted."""
    x, y, w, h = cv2.boundingRect(cnt)
    r = max(w, h) / 2.0
    cx0, cy0 = x + w / 2.0, y + h / 2.0
    R = r + max(3.0, 0.5 * r)
    x0, x1 = int(max(0, cx0 - R)), int(min(gray.shape[1], cx0 + R + 1))
    y0, y1 = int(max(0, cy0 - R)), int(min(gray.shape[0], cy0 + R + 1))
    roi = gray[y0:y1, x0:x1].astype(np.float64)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    d = np.hypot(xx - cx0 + 0.5, yy - cy0 + 0.5)
    ring = (d > r + 1.0) & (d <= R)
    inner = d <= 0.5 * r
    if ring.sum() < 8 or inner.sum() < 1:
        return None
    plate_lvl = np.median(roi[ring])
    hole_lvl = np.median(roi[inner])
    if abs(hole_lvl - plate_lvl) < 10:
        return None
    wgt = np.clip((roi - plate_lvl) / (hole_lvl - plate_lvl), -1.0, 2.0)
    wgt[d > R] = 0.0
    m00 = wgt.sum()
    if m00 <= 0:
        return None
    mx, my = (wgt * xx).sum() / m00, (wgt * yy).sum() / m00
    dx, dy = xx - mx, yy - my
    sxx = (wgt * dx * dx).sum() / m00
    syy = (wgt * dy * dy).sum() / m00
    sxy = (wgt * dx * dy).sum() / m00
    return mx, my, m00, np.array([[sxx, -sxy], [-sxy, syy]])


def find_hole_candidates(gray):
    """Groups of holes inside dark regions. Hole = (cx, cy, area, cov_up)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    mode = cv2.THRESH_BINARY_INV if PLATE_IS_DARK else cv2.THRESH_BINARY
    if THRESHOLD is None:
        _, bw = cv2.threshold(blur, 0, 255, mode | cv2.THRESH_OTSU)
    else:
        _, bw = cv2.threshold(blur, THRESHOLD, 255, mode)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    H, W = bw.shape

    contours, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    groups = []
    if hier is None:
        return groups, bw
    hier = hier[0]
    for i, h in enumerate(hier):
        if h[3] != -1:
            continue
        plate_area = cv2.contourArea(contours[i])
        holes = []
        child = h[2]
        while child != -1:
            cnt = contours[child]
            area = cv2.contourArea(cnt)
            per = cv2.arcLength(cnt, True)
            x, y, w, hh = cv2.boundingRect(cnt)
            on_edge = x <= 2 or y <= 2 or x + w >= W - 2 or y + hh >= H - 2
            if area > 8 and per > 0 and not on_edge:
                circ = 4 * math.pi * area / per ** 2
                if circ > 0.5 and area < 0.1 * plate_area:
                    hm = hole_moments(gray, cnt)
                    if hm is not None:
                        holes.append(hm)
            child = hier[child][0]
        if len(holes) >= 3:
            groups.append(holes)
    return groups, bw


def model_points(mirrored):
    return HOLES_MM * [1, -1] if mirrored else HOLES_MM


def match(holes):
    """Find which CAD holes these image holes are. Tries the most holes first.
    Returns (err_mm, holes, cad_ids, mirrored) or None."""
    mirror_opts = (False, True) if MIRRORED is None else (MIRRORED,)
    holes = sorted(holes, key=lambda h: h[2], reverse=True)[:7]
    for m in range(min(len(holes), 5), 2, -1):
        limit = MAX_FIT_ERROR_MM if m >= 4 else MAX_FIT_ERROR_MM_3HOLES
        cands = []
        for combo in itertools.combinations(holes, m):
            areas = [h[2] for h in combo]
            if max(areas) > 1.6 * min(areas):
                continue
            # px/mm from the hole size itself - used to reject wrong matches
            hole_scale = math.sqrt(4 * np.mean(areas) / math.pi) / HOLE_DIAMETER_MM
            pts_up = np.array([[h[0], -h[1]] for h in combo])
            for mir in mirror_opts:
                model = model_points(mir)
                for ids in itertools.permutations(range(5), m):
                    scale, err = fit_similarity(model[list(ids)], pts_up)
                    if abs(scale / hole_scale - 1) > 0.2:
                        continue
                    cands.append((err, combo, ids, mir))
        if not cands:
            continue
        cands.sort(key=lambda c: c[0])
        best = cands[0]
        second = cands[1][0] if len(cands) > 1 else 1e9
        if best[0] <= limit and second - best[0] >= MIN_MATCH_MARGIN_MM:
            return best
    return None


def analyse(A, cov, mirrored):
    """Angle / scale / tilt from the pattern affine A and mean hole covariance."""
    U, S, Vt = np.linalg.svd(A)
    if np.linalg.det(U @ Vt) < 0:          # should not happen with correct mirror
        U[:, 1] *= -1
        S[1] *= -1
    R = U @ Vt
    angle = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    scale = abs(S[0])
    pat_ratio = abs(S[1]) / abs(S[0])
    pat_tilt = math.degrees(math.acos(min(1.0, pat_ratio)))
    pat_axis = wrap90(math.degrees(math.atan2(Vt[0, 1], Vt[0, 0])))

    ev, evec = np.linalg.eigh(cov)
    lam_min, lam_max = max(ev[0], 1e-12), ev[1]
    hole_ratio = math.sqrt(lam_min / lam_max)
    hole_axis = wrap90(math.degrees(math.atan2(evec[1, 1], evec[0, 1])) - angle)
    if mirrored:                            # report axes in the drawing's frame
        pat_axis, hole_axis = wrap90(-pat_axis), wrap90(-hole_axis)
    return dict(
        angle=angle, scale=scale,
        pat_tilt=pat_tilt, pat_axis=pat_axis,
        hole_ratio=hole_ratio, hole_axis=hole_axis,
        hole_tilt=tilt_from_ratio(hole_ratio, PLATE_THICKNESS_MM),
        hole_major_mm=4.0 * math.sqrt(lam_max) / scale,
        hole_minor_mm=4.0 * math.sqrt(lam_min) / scale,
    )


def detect(frame):
    """Find the plate in one frame. Returns (result dict or None, threshold img)."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    groups, bw = find_hole_candidates(gray)
    found = None
    for holes in groups:
        mres = match(holes)
        if mres and (found is None or len(mres[2]) > len(found[2])
                     or (len(mres[2]) == len(found[2]) and mres[0] < found[0])):
            found = mres
    if found is None:
        return None, bw
    err, combo, ids, mir = found
    model = model_points(mir)[list(ids)]
    pts = np.array([[h[0], h[1]] for h in combo])
    A, t = fit_affine(model, pts * [1, -1])
    res = dict(A=A, err_mm=err, pts=pts, ids=ids, mirrored=mir,
               cov=np.mean([h[3] for h in combo], axis=0))
    res.update(analyse(A, res["cov"], mir))
    # where the plate centre (C hole) is, even if C itself is out of view
    res["centre"] = (t[0], -t[1])
    return res, bw


def measure(get_frame, n):
    """Average n good detections (the 2x2 matrices, so noise can't fake tilt)."""
    results = []
    tries = 0
    while len(results) < n and tries < n * 3:
        tries += 1
        frame = get_frame()
        if frame is None:
            continue
        res, _ = detect(frame)
        if res:
            results.append(res)
    if not results:
        return None
    # only average frames that agree with the latest on mirror + holes used
    ref = results[-1]
    results = [r for r in results if r["mirrored"] == ref["mirrored"] and r["ids"] == ref["ids"]]
    A = np.mean([r["A"] for r in results], axis=0)
    cov = np.mean([r["cov"] for r in results], axis=0)
    out = analyse(A, cov, ref["mirrored"])
    out["mirrored"] = ref["mirrored"]
    out["centre"] = tuple(np.mean([r["centre"] for r in results], axis=0))
    out["err_mm"] = float(np.mean([r["err_mm"] for r in results]))
    out["ids"] = results[-1]["ids"]
    std = float(np.std([wrap180(r["angle"] - out["angle"]) for r in results]))
    return out, std, len(results)


# ============================================================================
# Output
# ============================================================================
def print_result(m):
    if m is None:
        print("!! Plate NOT found (or hole match ambiguous). Check: at least 3 holes\n"
              "   fully in view, focus, lighting (press t in live view), MIRRORED setting.")
        return
    res, std, n = m
    robot_angle = wrap180(ANGLE_SIGN * res["angle"] + ANGLE_OFFSET)
    cx, cy = res["centre"]
    used = ", ".join(HOLE_NAMES[i] for i in res["ids"])
    print("-" * 66)
    print(f"  Camera angle  : {res['angle']:8.3f} deg   (+/- {std:.3f}, {n} frames)")
    print(f"  ROBOT ANGLE   : {robot_angle:8.3f} deg")
    view = "MIRRORED" if res["mirrored"] else "normal"
    print(f"  Holes used    : {len(res['ids'])}  ({used})   fit error {res['err_mm']:.3f} mm"
          f"   View: {view}")
    print(f"  Plate centre  : ({cx:.1f}, {cy:.1f}) px   scale {res['scale']:.2f} px/mm")
    print()
    print(f"  Hole size     : {res['hole_major_mm']:.3f} x {res['hole_minor_mm']:.3f} mm"
          f"   (drawing Ø{HOLE_DIAMETER_MM:.2f}, ratio {res['hole_ratio']:.4f})")

    def axis(tilt, ax):
        return f"about plate axis at {ax:6.1f} deg" if tilt >= 1.0 else "(too small for a direction)"
    print(f"  TILT (holes)  : {res['hole_tilt']:6.2f} deg   {axis(res['hole_tilt'], res['hole_axis'])}"
          f"   [thickness {PLATE_THICKNESS_MM} mm]")
    if PLATE_THICKNESS_MM == 0:
        print("                  (PLATE_THICKNESS_MM is 0 - set it, or this over-reads)")
    note = "  (3 holes: no cross-check)" if len(res["ids"]) == 3 else ""
    print(f"  TILT (pattern): {res['pat_tilt']:6.2f} deg   {axis(res['pat_tilt'], res['pat_axis'])}{note}")
    if max(res["hole_tilt"], res["pat_tilt"]) > TILT_WARN_DEG:
        print(f"  !! Camera/plate tilted more than {TILT_WARN_DEG} deg - consider squaring it up")
    print("  (axis 0 deg = along handle->tip, 90 deg = across; tilt sign can't be seen)")
    print("-" * 66, flush=True)


def draw(frame, res):
    out = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) if frame.ndim == 2 else frame.copy()
    if res is None:
        cv2.putText(out, "plate not found", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 255), 2)
        return out
    for (x, y), i in zip(res["pts"], res["ids"]):
        cv2.circle(out, (int(x), int(y)), 8, (0, 255, 0), 2)
        cv2.putText(out, HOLE_NAMES[i], (int(x) + 10, int(y) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cx, cy = res["centre"]
    a = math.radians(res["angle"])
    L = 6 * res["scale"]
    ya = a + (-math.pi / 2 if res["mirrored"] else math.pi / 2)
    # plate +X (handle -> tip) red, plate +Y green
    cv2.arrowedLine(out, (int(cx), int(cy)),
                    (int(cx + L * math.cos(a)), int(cy - L * math.sin(a))), (0, 0, 255), 3)
    cv2.arrowedLine(out, (int(cx), int(cy)),
                    (int(cx + L * math.cos(ya)), int(cy - L * math.sin(ya))), (0, 255, 0), 3)
    robot = wrap180(ANGLE_SIGN * res["angle"] + ANGLE_OFFSET)
    cv2.putText(out, f"cam {res['angle']:.2f} deg   robot {robot:.2f} deg", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    cv2.putText(out, f"tilt holes {res['hole_tilt']:.1f}  pattern {res['pat_tilt']:.1f} deg"
                     f"   hole {res['hole_major_mm']:.2f}x{res['hole_minor_mm']:.2f} mm",
                (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return out


# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["spin", "cv"], default=CAMERA_SOURCE)
    ap.add_argument("--cam", type=int, default=CAMERA_INDEX)
    ap.add_argument("--once", action="store_true", help="measure once and exit")
    ap.add_argument("--image", help="use an image file instead of the camera")
    ap.add_argument("--frames", type=int, default=FRAMES_TO_AVERAGE)
    ap.add_argument("--save", help="with --image: save the overlay picture here")
    args = ap.parse_args()

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            sys.exit(f"Cannot read {args.image}")
        img = rotate_frame(img)
        print_result(measure(lambda: img, 1))
        if args.save:
            cv2.imwrite(args.save, draw(img, detect(img)[0]))
        return

    cam = SpinCamera(args.cam) if args.source == "spin" else CvCamera(args.cam)
    try:
        if args.once:
            print_result(measure(cam.read, args.frames))
            return
        print("SPACE = measure   t = threshold view   q = quit")
        show_bw = False
        while True:
            frame = cam.read()
            if frame is None:
                continue
            res, bw = detect(frame)
            view = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR) if show_bw else draw(frame, res)
            h, w = view.shape[:2]
            if w > 1280:
                view = cv2.resize(view, (1280, int(h * 1280 / w)))
            cv2.imshow("blade angle", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("t"):
                show_bw = not show_bw
            if key == ord(" "):
                print_result(measure(cam.read, args.frames))
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()