# """
# blade_scan.py — whole-blade pre-grind scan for the MKA serrated-blade grinder
# =============================================================================
#
# WHY
# ---
# The per-frame detector only sees ~15 mm of blade around the grinder, so every
# tooth is positioned from a slightly different local fit. That frame-to-frame
# noise is what leaves wavy valley lines. Here the robot carries the blade past
# the (fixed) camera BEFORE grinding, every frame is placed in blade coordinates
# using the robot position, the whole edge is merged into one profile, and the
# lattice + a single straight tip line are fitted over the ENTIRE blade. Every
# valley is then ground relative to that one line, so the valley floors come out
# straight.
#
# COORDINATES
# -----------
# Image   : (x, y) px of the rotated camera frame the backend already uses.
# Camera  : (A, B) mm, image projected onto the robot axes with the calibration:
#             A = along-blade  (robot grind_coord +X)
#             B = lateral      (robot grind_coord +Y, i.e. toward the grinder)
# Blade   : (U, V) mm, fixed to the blade:  U = A - X_robot,  V = B - Y_robot
#           (robot +X moves every blade feature +A, robot +Y moves it +B).
#
# CALIBRATION CONVENTION (what your separate program must produce)
# ----------------------------------------------------------------
# Jog the robot +X (grind_coord, the axis REG 134 moves) by D mm and track one
# feature from (x0, y0) to (x1, y1) px in the ROTATED backend frame:
#     px_per_mm = hypot(x1 - x0, y1 - y0) / D
#     angle_deg = degrees(atan2(x1 - x0, y1 - y0))      # 0 = moves straight down
# Then jog +Y (toward the grinder). With angle 0 the feature should move +x
# (right). If it moves the other way, set flip_lateral = true.
# `solve_calibration()` below implements exactly this.
#
# The module is pure (numpy / OpenCV / scipy only): no Flask, no PySpin, no
# Modbus, so it can be unit-tested and re-run offline on saved scans.
# """
#
# import json
# import math
# import os
# import time
# from dataclasses import dataclass, asdict
#
# import cv2
# import numpy as np
# from scipy.ndimage import median_filter
# from scipy.stats import theilslopes
#
#
# # ══════════════════════════════════════════════════════════════════════════════
# # TUNABLES
# # ══════════════════════════════════════════════════════════════════════════════
# # Which image rows are used during the scan. Only rows ABOVE the grinder are
# # used: the strip runs from SCAN_STRIP_TOP_FRAC of the frame height down to
# # SCAN_GRINDER_MARGIN_MM above the grinder tip. The grinder never pollutes it.
# SCAN_STRIP_TOP_FRAC     = 0.05
# SCAN_STRIP_BOTTOM_FRAC  = 0.95
# # During the scan the blade is retracted from the grinder and the edge finder
# # ignores every dark run that reaches the grinder, so rows level with / below
# # the grinder are usable too (verified on real frames: 1080/1080 rows). Set
# # False to go back to "only rows above the grinder".
# SCAN_USE_FULL_HEIGHT    = True
# SCAN_GRINDER_MARGIN_MM  = 1.5     # (only when SCAN_USE_FULL_HEIGHT is False)
# SCAN_GRINDER_GAP_MM     = 0.3     # a blade run must end this far left of the grinder tip
# SCAN_MIN_STRIP_MM       = 4.0     # refuse to scan if the usable strip is shorter
# SCAN_STEP_OVERLAP       = 0.5     # auto step = (1 - overlap) * strip height
# SCAN_FRAMES_PER_STEP    = 3       # frames averaged (per-row median) at each stop
# SCAN_MIN_RUN_PX         = 10      # min dark run length that counts as the blade body
#
# # Frame-to-frame image comparison. It is MEASURED on every frame (diagnostic:
# # a consistent shift per step means px/mm is off) but NOT applied by default:
# # the robot is the better ruler over the length of the blade. Chaining image
# # corrections frame-to-frame turns a 0.4 % px/mm error into ~0.1 mm of
# # along-blade error by the far end (verified in simulation); trusting the
# # robot pose keeps it to a constant ~0.03 mm.
# SCAN_REFINE_APPLY       = False
# SCAN_REFINE_MAX_MM      = 0.20    # search range for the along-blade comparison
# SCAN_REFINE_MAX_LAT_MM  = 0.05    # max lateral correction per frame
# SCAN_REFINE_STEP_MM     = 0.002
# SCAN_MIN_OVERLAP_MM     = 1.0
#
# # Whole-blade fit.
# PLAN_PITCH_SEARCH       = (0.85, 1.15)   # x nominal pitch (excludes the 3/2 harmonic)
# PLAN_PITCH_TOLERANCE    = 0.10           # measured vs configured pitch
# PLAN_SNAP_TOL_FRAC      = 0.20           # tip search window, +/- fraction of pitch
# PLAN_MIN_PROM_FRAC      = 0.35           # tooth must stand this x median prominence
# PLAN_MIN_TEETH          = 5
# PLAN_FULL_HEIGHT_FRAC   = 0.85           # teeth that define the tip line
# PLAN_TIP_LINE_DEGREE    = 1              # 1 = straight edge (what you want)
# PLAN_BENT_FRAC          = 0.25           # |tip residual| > this x depth -> BENT
# PLAN_WORN_FRAC          = 0.50           # height < this x median -> WORN/BROKEN
# # Where along the blade each valley is ground:
# #   'lattice'  : pitch lattice + ONE valley offset measured over the whole blade
# #                (robust median of floor - midpoint). Handles asymmetric teeth
# #                (real frames: floor sits 0.14-0.17 mm off the tip midpoint).
# #   'ideal'    : exact midpoint between tips (only right for symmetric teeth)
# #   'measured' : each valley's own measured floor (noisier)
# PLAN_VALLEY_U           = 'lattice'
# PLAN_MAX_REMOVAL_MM     = 0.50           # flag valleys needing more than this
# # Per-valley spacing correction. A valley whose floor is measurably off the
# # regular pitch lattice is ground at its measured position instead, but ONLY if
# # >= 2 scan stops that saw it at different places in the image agree — that
# # rejects shifts caused by the scan itself (lens distortion, calibration).
# PLAN_VALLEY_OFFSETS     = True
# PLAN_OFFSET_MIN_MM      = 0.03    # ignore shifts smaller than this (or 3 x measured noise)
# PLAN_OFFSET_VIEW_TOL_MM = 0.04    # stops must agree within this
# PLAN_OFFSET_MIN_VIEWS   = 2
# PLAN_OFFSET_MAX_FRAC    = 0.25    # a shift above this x pitch = not a valley we trust: not ground
# # Auto depth target ("deepest valley + minimum cut"): a valley deeper than the
# # rest by more than this (or 4 robust sigma) is treated as damage, left out of
# # "deepest" and reported, so one chipped valley cannot drag the whole blade deeper.
# PLAN_AUTO_OUTLIER_MM    = 0.15
# PLAN_OVERDEEP_TOL_MM    = 0.02
#
# # Execution (turning the plan into robot moves).
# PLAN_MIN_ADVANCE_FRAC   = 0.25    # next valley must be >= this x pitch ahead
# PLAN_MAX_STEP_FRAC      = 2.6     # refuse a move longer than this x pitch...
# PLAN_MAX_FIRST_MOVE_MM  = 15.0    # ...except the first one after the scan
# PLAN_MAX_LATERAL_MM     = 6.0     # refuse a lateral move outside (0, this)
#
#
# # ══════════════════════════════════════════════════════════════════════════════
# # CALIBRATION
# # ══════════════════════════════════════════════════════════════════════════════
# @dataclass
# class CameraCalib:
#     px_per_mm: float = 76.812
#     angle_deg: float = 0.0
#     flip_lateral: bool = False
#
#     def _axes(self):
#         t = math.radians(self.angle_deg)
#         s = -1.0 if self.flip_lateral else 1.0
#         ex = (math.sin(t), math.cos(t))            # robot +X as an image direction
#         ey = (s * math.cos(t), -s * math.sin(t))   # robot +Y as an image direction
#         return ex, ey
#
#     def img_to_cam(self, x, y):
#         """Image px -> camera mm (A along robot X, B along robot Y)."""
#         ex, ey = self._axes()
#         x = np.asarray(x, dtype=float)
#         y = np.asarray(y, dtype=float)
#         a = (x * ex[0] + y * ex[1]) / self.px_per_mm
#         b = (x * ey[0] + y * ey[1]) / self.px_per_mm
#         return a, b
#
#     def cam_to_img(self, a, b):
#         """Inverse of img_to_cam (the axes are orthonormal)."""
#         ex, ey = self._axes()
#         ap = np.asarray(a, dtype=float) * self.px_per_mm
#         bp = np.asarray(b, dtype=float) * self.px_per_mm
#         return ap * ex[0] + bp * ey[0], ap * ex[1] + bp * ey[1]
#
#
# def solve_calibration(jog_x_mm, p0, p1, jog_y_mm=None, q0=None, q1=None):
#     """
#     Same convention the scan uses — call this from your calibration program.
#       jog_x_mm, p0, p1 : robot +X jog and the tracked feature before/after (px)
#       jog_y_mm, q0, q1 : optional robot +Y jog, used only to decide flip_lateral
#     """
#     dx, dy = p1[0] - p0[0], p1[1] - p0[1]
#     ppm = math.hypot(dx, dy) / float(jog_x_mm)
#     ang = math.degrees(math.atan2(dx, dy))
#     flip = False
#     if jog_y_mm and q0 is not None and q1 is not None:
#         c = CameraCalib(ppm, ang, False)
#         _, ey = c._axes()
#         mx, my = q1[0] - q0[0], q1[1] - q0[1]
#         flip = (mx * ey[0] + my * ey[1]) * (1 if jog_y_mm > 0 else -1) < 0
#     return CameraCalib(px_per_mm=ppm, angle_deg=ang, flip_lateral=flip)
#
#
# class CalibrationStore:
#     """
#     Per-grinder calibration in a JSON file, e.g.
#         {"1": {"px_per_mm": 76.812, "angle_deg": 0.35, "flip_lateral": false}, "2": {...}}
#     The file is re-read whenever its modification time changes, so your separate
#     calibration program can simply overwrite it.
#     """
#
#     def __init__(self, path, default_ppm=76.812):
#         self.path = path
#         self.default_ppm = float(default_ppm)
#         self._mtime = None
#         self._data = {}
#         self._reload(force=True)
#
#     def _reload(self, force=False):
#         try:
#             m = os.path.getmtime(self.path)
#         except OSError:
#             if force:
#                 self._data = {}
#             return
#         if not force and m == self._mtime:
#             return
#         try:
#             with open(self.path, 'r') as f:
#                 raw = json.load(f)
#             self._data = {int(k): CameraCalib(float(v.get('px_per_mm', self.default_ppm)),
#                                               float(v.get('angle_deg', 0.0)),
#                                               bool(v.get('flip_lateral', False)))
#                           for k, v in raw.items()}
#             self._mtime = m
#             print(f"✓ Camera calibration loaded: { {k: asdict(v) for k, v in self._data.items()} }")
#         except Exception as e:
#             print(f"⚠ Could not read {self.path}: {e}")
#
#     def get(self, grinder_id):
#         self._reload()
#         c = self._data.get(int(grinder_id))
#         return c if c is not None else CameraCalib(self.default_ppm, 0.0, False)
#
#     def is_set(self, grinder_id):
#         self._reload()
#         return int(grinder_id) in self._data
#
#     def set(self, grinder_id, px_per_mm=None, angle_deg=None, flip_lateral=None):
#         c = self.get(grinder_id)
#         if px_per_mm is not None:
#             c.px_per_mm = float(px_per_mm)
#         if angle_deg is not None:
#             c.angle_deg = float(angle_deg)
#         if flip_lateral is not None:
#             c.flip_lateral = bool(flip_lateral)
#         if c.px_per_mm <= 0:
#             raise ValueError('px_per_mm must be > 0')
#         self._data[int(grinder_id)] = c
#         with open(self.path, 'w') as f:
#             json.dump({str(k): asdict(v) for k, v in self._data.items()}, f, indent=4)
#         self._mtime = os.path.getmtime(self.path)
#         return c
#
#     def as_dict(self):
#         self._reload()
#         return {str(k): asdict(v) for k, v in self._data.items()}
#
#
# # ══════════════════════════════════════════════════════════════════════════════
# # SCAN GEOMETRY
# # ══════════════════════════════════════════════════════════════════════════════
# def scan_geometry(frame_h, grinder_px, calib, pitch_mm):
#     """
#     Rows used per frame and the robot moves that give 50 % overlap.
#     Returns dict(row_lo, row_hi, strip_mm, step_mm, pre_mm) or raises ValueError.
#     """
#     gy = float(grinder_px[1])
#     ppm = calib.px_per_mm
#     row_lo = int(round(SCAN_STRIP_TOP_FRAC * frame_h))
#     if SCAN_USE_FULL_HEIGHT:
#         row_hi = int(round(SCAN_STRIP_BOTTOM_FRAC * frame_h))
#     else:
#         row_hi = int(round(gy - SCAN_GRINDER_MARGIN_MM * ppm))
#     strip_mm = (row_hi - row_lo) / ppm
#     if strip_mm < SCAN_MIN_STRIP_MM:
#         raise ValueError(f'usable strip above the grinder is only {strip_mm:.1f} mm '
#                          f'(need {SCAN_MIN_STRIP_MM} mm) — grinder tip too high in frame?')
#     step = math.floor((1.0 - SCAN_STEP_OVERLAP) * strip_mm / 0.5) * 0.5
#     step = float(min(10.0, max(1.0, step)))
#     # Back off first so the teeth between the strip and the grinder are mapped too.
#     if SCAN_USE_FULL_HEIGHT:
#         below = (row_hi - gy) / ppm               # strip already reaches past the grinder
#         pre = max(1.0, float(pitch_mm) + 0.5 - max(0.0, below))
#     else:
#         pre = SCAN_GRINDER_MARGIN_MM + float(pitch_mm) + 0.5
#     return {'row_lo': row_lo, 'row_hi': row_hi, 'strip_mm': round(strip_mm, 2),
#             'step_mm': step, 'pre_mm': round(pre, 2)}
#
#
# # ══════════════════════════════════════════════════════════════════════════════
# # EDGE EXTRACTION (scan-specific)
# # ══════════════════════════════════════════════════════════════════════════════
# _K3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
#
#
# def extract_scan_edge(img, row_lo, row_hi, grinder_x, min_run=SCAN_MIN_RUN_PX, gap_ppm=None):
#     """
#     Blade edge per row for the scan, sub-pixel.
#
#     Unlike the live detector ("rightmost dark pixel in the left 70 %"), this
#     takes the last dark run that ENDS at least SCAN_GRINDER_GAP_MM left of the
#     grinder tip — runs that reach the grinder (the grinder itself) are ignored,
#     so rows level with the grinder still give the blade edge.
#     So the grinder can never be mistaken for the blade, and a dark holder to the
#     left of the blade is skipped because the blade run is to its right.
#
#     Returns (x_subpx[], y_row[], otsu_level).
#     """
#     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
#     blur = cv2.GaussianBlur(gray, (5, 5), 0)
#     level, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
#     binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _K3, iterations=1)
#     h, w = gray.shape
#     gx = int(np.clip(round(grinder_x), 2, w - 1))
#     gap = max(3, int(round(SCAN_GRINDER_GAP_MM * gap_ppm))) if gap_ppm else 20
#     lo, hi = max(0, int(row_lo)), min(h, int(row_hi))
#     xs, ys = [], []
#     for r in range(lo, hi):
#         d = (binary[r, :] > 0).astype(np.int8)
#         dd = np.diff(np.concatenate(([0], d, [0])))
#         starts = np.flatnonzero(dd == 1)
#         ends = np.flatnonzero(dd == -1)              # exclusive
#         keep = ((ends - starts) >= min_run) & (ends - 1 < gx - gap)
#         if not keep.any():
#             continue
#         j = np.flatnonzero(keep)[-1]
#         x_last = int(ends[j] - 1)
#         if x_last >= w - 1:
#             continue                                 # merged with the grinder -> unusable row
#         v0 = float(blur[r, x_last]); v1 = float(blur[r, x_last + 1])
#         xe = float(x_last)
#         if v1 != v0:
#             t = (level - v0) / (v1 - v0)
#             if 0.0 <= t <= 1.0:
#                 xe = x_last + t
#         xs.append(xe); ys.append(r)
#     return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), float(level)
#
#
# def median_edges(edges, min_frac=0.5):
#     """Per-row median over several frames taken at the same stop."""
#     if not edges:
#         return np.array([]), np.array([])
#     rows = {}
#     for xs, ys in edges:
#         for x, y in zip(xs, ys):
#             rows.setdefault(int(y), []).append(x)
#     need = max(1, int(math.ceil(min_frac * len(edges))))
#     keep = sorted(r for r, v in rows.items() if len(v) >= need)
#     return (np.array([float(np.median(rows[r])) for r in keep]),
#             np.array(keep, dtype=float))
#
#
# # ══════════════════════════════════════════════════════════════════════════════
# # SCAN SESSION (accumulate frames -> merged profile)
# # ══════════════════════════════════════════════════════════════════════════════
# class ScanSession:
#     def __init__(self, calib, grinder_px, frame_shape, pitch_mm, grinder_id=1):
#         self.calib = CameraCalib(calib.px_per_mm, calib.angle_deg, calib.flip_lateral)
#         self.grinder_px = (float(grinder_px[0]), float(grinder_px[1]))
#         self.frame_shape = tuple(frame_shape[:2])
#         self.pitch_mm = float(pitch_mm)
#         self.grinder_id = int(grinder_id)
#         self.geom = scan_geometry(self.frame_shape[0], self.grinder_px, self.calib, self.pitch_mm)
#         self.frames = []            # dicts: seq, pos, x_px, y_px, u, v, du, dv, note
#         self.started = time.time()
#         self.log = []
#
#     def _note(self, msg):
#         line = f"[{time.strftime('%H:%M:%S')}] {msg}"
#         self.log.append(line)
#         print(f"[scan] {msg}")
#
#     def add_step(self, seq, pos_xyz, edges):
#         """edges: list of (x_px[], y_px[]) from the frames grabbed at this stop."""
#         xs, ys = median_edges(edges)
#         X, Y = float(pos_xyz[0]), float(pos_xyz[1])
#         Z = float(pos_xyz[2]) if len(pos_xyz) > 2 else 0.0
#         fr = {'seq': int(seq), 'pos': (X, Y, Z), 'x_px': xs, 'y_px': ys,
#               'du': 0.0, 'dv': 0.0, 'note': ''}
#         if xs.size < 20:
#             fr['note'] = 'no-edge'
#             fr['u'] = np.array([]); fr['v'] = np.array([])
#             fr['u_raw'] = fr['u']; fr['v_raw'] = fr['v']
#             self.frames.append(fr)
#             self._note(f"step {len(self.frames)} seq={seq} X={X:.2f}: only {xs.size} edge rows — skipped")
#             return fr
#         a, b = self.calib.img_to_cam(xs, ys)
#         u, v = a - X, b - Y
#         o = np.argsort(u)
#         fr['u'], fr['v'] = u[o], v[o]
#         prev = next((f for f in reversed(self.frames) if f['u'].size), None)
#         if prev is not None:
#             du, dv, note = _refine_shift(prev['u_raw'], prev['v_raw'], fr['u'], fr['v'],
#                                          min(SCAN_REFINE_MAX_MM, 0.25 * self.pitch_mm),
#                                          SCAN_REFINE_MAX_LAT_MM)
#             fr['du'], fr['dv'], fr['note'] = du, dv, note
#         fr['u_raw'], fr['v_raw'] = fr['u'].copy(), fr['v'].copy()
#         if SCAN_REFINE_APPLY and fr['note'] == 'ok':
#             fr['u'] = fr['u'] + fr['du']
#             fr['v'] = fr['v'] - fr['dv']
#         self.frames.append(fr)
#         self._note(f"step {len(self.frames)} seq={seq} X={X:.2f} Y={Y:.2f} rows={xs.size} "
#                    f"U[{fr['u'][0]:.2f},{fr['u'][-1]:.2f}] du={fr['du']*1000:+.1f}um "
#                    f"dv={fr['dv']*1000:+.1f}um {fr['note']}")
#         return fr
#
#     def refine_stats(self):
#         d = [f['du'] for f in self.frames[1:] if f['note'] == 'ok']
#         if not d:
#             return {'n': 0}
#         steps = np.diff([f['pos'][0] for f in self.frames if f['u'].size])
#         step = float(np.median(steps)) if steps.size else 0.0
#         out = {'n': len(d), 'du_mean_um': round(1000 * float(np.mean(d)), 1),
#                'du_max_um': round(1000 * float(np.max(np.abs(d))), 1)}
#         if step > 0:
#             # The same feature lands du further along in the next frame when the
#             # configured px/mm is too HIGH by du/step. (Positive = lower px/mm.)
#             out['implied_ppm_error_pct'] = round(100.0 * float(np.median(d)) / step, 3)
#         return out
#
#     def frame_edges(self):
#         """Each stop's edge in blade mm (sorted), for the per-valley spacing check."""
#         return [(f['u_raw'], f['v_raw']) for f in self.frames if f['u'].size]
#
#     def merged_profile(self):
#         """Median-merge every frame onto a uniform U grid (bin = 1 px)."""
#         us = [f['u'] for f in self.frames if f['u'].size]
#         vs = [f['v'] for f in self.frames if f['u'].size]
#         if not us:
#             return None
#         u = np.concatenate(us); v = np.concatenate(vs)
#         b = 1.0 / self.calib.px_per_mm
#         u0 = float(u.min())
#         idx = np.floor((u - u0) / b).astype(int)
#         n = int(idx.max()) + 1
#         o = np.argsort(idx, kind='stable')
#         idx_s, v_s = idx[o], v[o]
#         uniq, start = np.unique(idx_s, return_index=True)
#         segs = np.split(v_s, start[1:])
#         V = np.full(n, np.nan)
#         C = np.zeros(n, dtype=int)
#         for k, seg in zip(uniq, segs):
#             V[k] = float(np.median(seg))
#             C[k] = seg.size
#         U = u0 + (np.arange(n) + 0.5) * b
#         V = _fill_small_gaps(V, max_gap=6)
#         return {'U': U, 'V': V, 'count': C, 'bin_mm': b}
#
#     # ── persistence (lets you re-stitch offline with a corrected calibration) ──
#     def save(self, path):
#         def _obj(arrs):
#             out = np.empty(len(arrs), dtype=object)
#             for i, a in enumerate(arrs):
#                 out[i] = np.asarray(a, dtype=float)
#             return out
#         np.savez_compressed(
#             path,
#             meta=json.dumps({'calib': asdict(self.calib), 'grinder_px': self.grinder_px,
#                              'frame_shape': self.frame_shape, 'pitch_mm': self.pitch_mm,
#                              'grinder_id': self.grinder_id, 'geom': self.geom,
#                              'started': self.started}),
#             seq=np.array([f['seq'] for f in self.frames]),
#             pos=np.array([f['pos'] for f in self.frames], dtype=float),
#             x_px=_obj([f['x_px'] for f in self.frames]),
#             y_px=_obj([f['y_px'] for f in self.frames]))
#
#     @staticmethod
#     def load(path, calib=None):
#         z = np.load(path, allow_pickle=True)
#         meta = json.loads(str(z['meta']))
#         c = calib or CameraCalib(**meta['calib'])
#         s = ScanSession(c, meta['grinder_px'], meta['frame_shape'], meta['pitch_mm'],
#                         meta.get('grinder_id', 1))
#         for seq, pos, xs, ys in zip(z['seq'], z['pos'], z['x_px'], z['y_px']):
#             s.add_step(int(seq), tuple(pos), [(np.asarray(xs, float), np.asarray(ys, float))])
#         return s
#
#
# def _fill_small_gaps(V, max_gap=6):
#     V = V.copy()
#     ok = np.isfinite(V)
#     if ok.sum() < 2:
#         return V
#     idx = np.arange(V.size)
#     bad = np.flatnonzero(~ok)
#     if bad.size == 0:
#         return V
#     # contiguous runs of NaN
#     splits = np.flatnonzero(np.diff(bad) > 1) + 1
#     for run in np.split(bad, splits):
#         if run.size <= max_gap and run[0] > 0 and run[-1] < V.size - 1 \
#                 and ok[run[0] - 1] and ok[run[-1] + 1]:
#             V[run] = np.interp(run, idx[ok], V[ok])
#     return V
#
#
# def _refine_shift(pu, pv, cu, cv, max_du, max_dv):
#     """
#     Small along-blade (and lateral) correction of the current frame against the
#     previous one, searched only within +/- max_du (< pitch/4, so the periodic
#     teeth cannot alias onto the neighbouring tooth). Returns (du, dv, note).
#     """
#     lo = max(pu[0], cu[0]); hi = min(pu[-1], cu[-1])
#     if hi - lo < SCAN_MIN_OVERLAP_MM:
#         return 0.0, 0.0, 'no-overlap'
#     m = (cu >= lo + max_du) & (cu <= hi - max_du)
#     if m.sum() < 50:
#         return 0.0, 0.0, 'thin-overlap'
#     uc, vc = cu[m], cv[m]
#     shifts = np.arange(-max_du, max_du + 1e-12, SCAN_REFINE_STEP_MM)
#     costs = np.empty(shifts.size)
#     for i, s in enumerate(shifts):
#         r = vc - np.interp(uc + s, pu, pv)
#         costs[i] = np.mean((r - np.median(r)) ** 2)
#     j = int(np.argmin(costs))
#     if j == 0 or j == shifts.size - 1:
#         return 0.0, 0.0, 'clamped'      # best match at the search limit -> don't trust it
#     cmed = float(np.median(costs))
#     if cmed <= 0 or (cmed - costs[j]) / cmed < 0.5:
#         return 0.0, 0.0, 'flat'         # no teeth in the overlap -> shift unobservable
#     den = costs[j - 1] - 2 * costs[j] + costs[j + 1]
#     off = 0.5 * (costs[j - 1] - costs[j + 1]) / den if den > 0 else 0.0
#     du = float(shifts[j] + np.clip(off, -1, 1) * SCAN_REFINE_STEP_MM)
#     r = vc - np.interp(uc + du, pu, pv)
#     dv = float(np.clip(np.median(r), -max_dv, max_dv))
#     return du, dv, 'ok'
#
#
# # ══════════════════════════════════════════════════════════════════════════════
# # WHOLE-BLADE FIT  ->  PLAN
# # ══════════════════════════════════════════════════════════════════════════════
# def _robust_poly(u, v, deg, iters=4, k=3.0):
#     m = np.ones(u.size, dtype=bool)
#     c = np.polyfit(u, v, deg)
#     for _ in range(iters):
#         r = v - np.polyval(c, u)
#         s = 1.4826 * np.median(np.abs(r[m] - np.median(r[m]))) + 1e-12
#         m_new = np.abs(r - np.median(r[m])) < k * s
#         if m_new.sum() < deg + 10 or np.array_equal(m_new, m):
#             break
#         m = m_new
#         c = np.polyfit(u[m], v[m], deg)
#     return c
#
#
# _HARMONICS = (3 / 2, 4 / 3, 2 / 3, 3 / 4)
#
#
# def _measure_pitch(u, dev, nominal, coarse=300, fine=80):
#     w = np.clip(dev, 0.0, None)
#     tot = float(w.sum())
#     if tot <= 0:
#         return nominal, 0.0
#     lo, hi = PLAN_PITCH_SEARCH[0] * nominal, PLAN_PITCH_SEARCH[1] * nominal
#
#     def coh(Ps):
#         C = np.array([abs(np.sum(w * np.exp(2j * np.pi * u / P))) / tot for P in Ps])
#         for hr in _HARMONICS:
#             C[np.abs(Ps - hr * nominal) < 0.05 * nominal] = 0.0
#         return C
#
#     Ps = np.linspace(lo, hi, coarse)
#     C = coh(Ps)
#     k = int(np.argmax(C))
#     st = Ps[1] - Ps[0]
#     Pf = np.linspace(max(lo, Ps[k] - 2 * st), min(hi, Ps[k] + 2 * st), fine)
#     Cf = coh(Pf)
#     j = int(np.argmax(Cf))
#     P = float(Pf[j])
#     if 0 < j < fine - 1:
#         den = Cf[j - 1] - 2 * Cf[j] + Cf[j + 1]
#         if den < 0:
#             P += float(np.clip(0.5 * (Cf[j - 1] - Cf[j + 1]) / den, -1, 1)) * (Pf[1] - Pf[0])
#     return P, float(Cf[j])
#
#
# def _measure_phase(u, dev, P):
#     w = np.clip(dev, 0.0, None)
#     tot = float(w.sum())
#     if tot <= 0:
#         return 0.0, 0.0
#     z = np.sum(w * np.exp(2j * np.pi * u / P))
#     return float((np.angle(z) / (2 * np.pi) * P) % P), float(abs(z) / tot)
#
#
# class _Grid:
#     """Index helpers on the uniform merged profile."""
#
#     def __init__(self, U, V, D):
#         self.U, self.V, self.D = U, V, D
#         self.b = float(U[1] - U[0])
#         self.n = U.size
#
#     def sl(self, lo, hi):
#         i0 = max(0, int(math.floor((lo - self.U[0]) / self.b)))
#         i1 = min(self.n, int(math.ceil((hi - self.U[0]) / self.b)) + 1)
#         return slice(i0, max(i0, i1))
#
#     def coverage(self, s, lo=None, hi=None):
#         """Fraction of the window [lo, hi] that has data. The slice is clipped to
#         the scanned range, so the expected count comes from the window width."""
#         seg = self.D[s]
#         n = int(np.isfinite(seg).sum())
#         if lo is not None and hi is not None:
#             return min(1.0, n / max(1.0, (hi - lo) / self.b))
#         return float(n / seg.size) if seg.size else 0.0
#
#
# def _snap_tooth(g, uk, P):
#     lo_, hi_ = uk - PLAN_SNAP_TOL_FRAC * P, uk + PLAN_SNAP_TOL_FRAC * P
#     s = g.sl(lo_, hi_)
#     seg = g.D[s]
#     t = {'u_pred': uk, 'observed': False, 'u': uk, 'v': np.nan, 'amp': np.nan,
#          'coverage': g.coverage(s, lo_, hi_)}
#     if seg.size == 0 or not np.isfinite(seg).any() or t['coverage'] < 0.5:
#         return t
#     j = s.start + int(np.nanargmax(seg))
#     # A real tip is a peak with data on both sides; a maximum sitting on the
#     # first/last sample of the scan is just the edge cut off by the frame.
#     if j <= 0 or j >= g.n - 1 or not (np.isfinite(g.D[j - 1]) and np.isfinite(g.D[j + 1])):
#         return t
#     fin = np.flatnonzero(np.isfinite(seg))
#     if j - s.start in (fin[0], fin[-1]) and (s.start == 0 or s.stop >= g.n):
#         return t
#     u_t, v_t, d_t = g.U[j], g.V[j], g.D[j]
#     if 0 < j < g.n - 1 and np.isfinite(g.D[j - 1]) and np.isfinite(g.D[j + 1]):
#         y0, y1, y2 = g.D[j - 1], g.D[j], g.D[j + 1]
#         den = y0 - 2 * y1 + y2
#         if den < 0:
#             off = float(np.clip(0.5 * (y0 - y2) / den, -1, 1))
#             u_t = g.U[j] + off * g.b
#             d_t = y1 - 0.25 * (y0 - y2) * off
#             if np.isfinite(g.V[j - 1]) and np.isfinite(g.V[j + 1]):
#                 v_t = g.V[j] - 0.25 * (g.V[j - 1] - g.V[j + 1]) * off
#     sl_l = g.D[g.sl(uk - 0.7 * P, uk - 0.2 * P)]
#     sl_r = g.D[g.sl(uk + 0.2 * P, uk + 0.7 * P)]
#     t['amp_l'] = float(d_t - np.nanmin(sl_l)) if sl_l.size and np.isfinite(sl_l).any() else np.nan
#     t['amp_r'] = float(d_t - np.nanmin(sl_r)) if sl_r.size and np.isfinite(sl_r).any() else np.nan
#     if np.isfinite(t['amp_l']) and np.isfinite(t['amp_r']):
#         t['amp'] = min(t['amp_l'], t['amp_r'])
#     elif np.isfinite(t['amp_l']) or np.isfinite(t['amp_r']):
#         # one side is past the end of the scanned data: judge from the side we have
#         t['amp'] = t['amp_l'] if np.isfinite(t['amp_l']) else t['amp_r']
#     t.update({'u': float(u_t), 'v': float(v_t), 'd': float(d_t)})
#     return t
#
#
# def _snap_lattice(g, u0, P, k0, k1):
#     teeth = [dict(_snap_tooth(g, u0 + k * P, P), k=k) for k in range(k0, k1 + 1)]
#     amps = np.array([t['amp'] for t in teeth if np.isfinite(t['amp']) and t['amp'] > 0])
#     med = float(np.median(amps)) if amps.size else 0.0
#     for t in teeth:
#         t['observed'] = bool(med > 0 and np.isfinite(t['amp'])
#                              and t['amp'] >= PLAN_MIN_PROM_FRAC * med)
#     return teeth, med
#
#
# def _valley_vertex(u, v, ua, ub, P, need_full=True):
#     """
#     Along-blade position of a valley = intersection of straight-line fits to its
#     two flanks (the middle part of each flank, away from the rounded floor and
#     tips). Unlike the lowest point, this is not pulled sideways when the two
#     flanks have different slopes (worn / asymmetric teeth). None if unusable.
#     """
#     lo, hi = ua + 0.1 * P, ub - 0.1 * P
#     ok = np.isfinite(v)
#     u, v = u[ok], v[ok]
#     if u.size < 20 or (need_full and (u[0] > lo or u[-1] < hi)):
#         return None
#     m = (u >= lo) & (u <= hi)
#     su, sv = u[m], v[m]
#     if su.size < 20:
#         return None
#     j = int(np.argmin(sv))
#     vf = float(sv[j]); uf = float(su[j])
#     left, right = su < uf, su > uf
#     if left.sum() < 5 or right.sum() < 5:
#         return None
#     vt = min(float(sv[left].max()), float(sv[right].max()))
#     if vt - vf <= 0:
#         return None
#     band = (sv > vf + 0.25 * (vt - vf)) & (sv < vf + 0.85 * (vt - vf))
#     L, R = band & left, band & right
#     if L.sum() < 5 or R.sum() < 5:
#         return None
#     aL, bL = np.polyfit(su[L], sv[L], 1)
#     aR, bR = np.polyfit(su[R], sv[R], 1)
#     if not (aL < 0 < aR):
#         return None
#     x = (bR - bL) / (aL - aR)
#     return float(x) if lo < x < hi else None
#
#
# def _frame_floor(fu, fv, lo, hi, P):
#     """Valley floor along-position in ONE scan stop (sorted u, v samples), or None
#     when this stop did not see the whole window [lo, hi]."""
#     if fu.size < 20 or fu[0] > lo or fu[-1] < hi:
#         return None
#     i0, i1 = np.searchsorted(fu, [lo, hi])
#     if i1 - i0 < 10:
#         return None
#     du = float(np.median(np.diff(fu[i0:i1]))) if i1 - i0 > 2 else 0.0
#     if du <= 0 or (i1 - i0) < 0.8 * (hi - lo) / du:
#         return None                                   # gaps in this stop's edge
#     su, sv = fu[i0:i1], fv[i0:i1]
#     j = int(np.argmin(sv))
#     if j < 2 or j > su.size - 3:
#         return None                                   # minimum at the window edge
#     w = np.abs(su - su[j]) <= 0.08 * P
#     if w.sum() >= 5:
#         c = np.polyfit(su[w] - su[j], sv[w], 2)
#         if c[0] > 0:
#             x = -c[1] / (2 * c[0])
#             if abs(x) <= 0.08 * P:
#                 return float(su[j] + x)
#     return float(su[j])
#
#
# def _valley_floor(g, ua, ub, P):
#     """Bottom of the groove between two tips: argmin, then a local quadratic."""
#     s = g.sl(ua + 0.25 * P, ub - 0.25 * P)
#     seg = g.V[s]
#     if seg.size < 5 or np.isfinite(seg).mean() < 0.6:
#         return None
#     j = s.start + int(np.nanargmin(seg))
#     w = g.sl(g.U[j] - 0.08 * P, g.U[j] + 0.08 * P)
#     uu, vv = g.U[w], g.V[w]
#     ok = np.isfinite(vv)
#     u_f, v_f = float(g.U[j]), float(g.V[j])
#     if ok.sum() >= 5:
#         c = np.polyfit(uu[ok] - g.U[j], vv[ok], 2)
#         if c[0] > 0:
#             x = -c[1] / (2 * c[0])
#             if abs(x) <= 0.08 * P:
#                 u_f = float(g.U[j] + x)
#                 v_f = float(np.polyval(c, x))
#     return u_f, v_f
#
#
# # ── periodicity spectrum (diagnostics + pitch auto-detect) ───────────────────
# SPECTRUM_RANGE_MM = (0.8, 12.0)   # tooth pitches searched when the pitch is not set
#
#
# def periodicity_spectrum(U, V, lo_mm=None, hi_mm=None, n=360, win_mm=None):
#     """
#     How periodic the edge is at each candidate pitch (0..1, 1 = perfectly
#     periodic). Same weighting as the fit: edge above a rolling median, clipped
#     at 0, so flat tool parts carry no weight. Returns None without data.
#     """
#     lo_mm = lo_mm or SPECTRUM_RANGE_MM[0]; hi_mm = hi_mm or SPECTRUM_RANGE_MM[1]
#     ok = np.isfinite(V)
#     if ok.sum() < 50 or U.size < 2:
#         return None
#     u, v = U[ok], V[ok]
#     b = float(U[1] - U[0])
#     vf = np.interp(U, u, v)
#     win_mm = win_mm or max(3.0, 0.6 * hi_mm)
#     win = max(5, int(round(win_mm / b)) | 1)
#     w = np.clip((vf - median_filter(vf, size=win, mode='nearest'))[ok], 0.0, None)
#     tot = float(w.sum())
#     if tot <= 0:
#         return None
#     Ps = np.geomspace(lo_mm, hi_mm, n)
#     C = np.empty(n)
#     for i0 in range(0, n, 40):
#         blk = Ps[i0:i0 + 40]
#         C[i0:i0 + 40] = np.abs(np.exp(2j * np.pi * np.outer(1.0 / blk, u)) @ w) / tot
#     # peaks shorter than half the scanned length only
#     span = float(u[-1] - u[0])
#     C[Ps > 0.5 * span] = 0.0
#     k = int(np.argmax(C))
#     return {'period_mm': Ps, 'coherence': C, 'peak_mm': float(Ps[k]), 'peak_c': float(C[k])}
#
#
# def detect_pitch(U, V):
#     """Dominant tooth pitch of the edge (fundamental, not a harmonic)."""
#     sp = periodicity_spectrum(U, V)
#     if sp is None:
#         return None, 0.0, None
#     Ps, C = sp['period_mm'], sp['coherence']
#     best, cb = sp['peak_mm'], sp['peak_c']
#     # A sawtooth also shows up at P/2, P/3: prefer the longest period that is
#     # still nearly as strong as the best peak.
#     for m in (3, 2):
#         cand = best * m
#         if cand <= Ps[-1]:
#             j = int(np.argmin(np.abs(Ps - cand)))
#             lo, hi = max(0, j - 3), min(Ps.size, j + 4)
#             jj = lo + int(np.argmax(C[lo:hi]))
#             if C[jj] >= 0.7 * cb:
#                 return float(Ps[jj]), float(C[jj]), sp
#     return best, cb, sp
#
#
# def fit_plan(U, V, pitch_mm, target_depth_mm, frames=None, valley_offsets=None,
#              offset_min_mm=None):
#     """
#     Whole-blade fit on the merged profile. Returns a JSON-serialisable plan.
#     plan['ok'] is False with plan['message'] when the scan can't be trusted.
#     pitch_mm None / 0 = not configured: the pitch is detected from the edge.
#     """
#     warnings = []
#     target = float(target_depth_mm) if target_depth_mm is not None else None
#
#     ok = np.isfinite(V)
#     if ok.sum() < 200:
#         return {'ok': False, 'message': f'too little edge data ({int(ok.sum())} samples)'}
#     u, v = U[ok], V[ok]
#
#     configured = bool(pitch_mm and pitch_mm > 0)
#     if configured:
#         nominal = float(pitch_mm)
#     else:
#         det, det_c, _sp = detect_pitch(U, V)
#         if det is None or det_c < 0.15:
#             return {'ok': False, 'message': 'pitch not set and no clear tooth period in the edge '
#                                              f'(best {det or 0:.2f} mm, coherence {det_c:.2f})'}
#         nominal = det
#         warnings.append(f'pitch not set on the dashboard — detected {det:.3f} mm from the scan')
#
#     # 1. detrend (only used to weight the periodicity search)
#     base = np.poly1d(_robust_poly(u, v, 2))
#     D = np.full(U.size, np.nan)
#     D[ok] = V[ok] - base(U[ok])
#     # The periodicity search uses the edge relative to a ROLLING MEDIAN one
#     # pitch wide, not to the global trend: a tooth keeps its shape, but a flat
#     # dark section (end-effector / gripper / holder at the blade ends) becomes
#     # ~0 and carries no weight, however far it sticks out. With the global
#     # trend a block 2.5 mm proud of the tips swamped the teeth (coherence 0.14).
#     b = float(U[1] - U[0])
#     vf = np.interp(U, u, v)
#     win = max(5, int(round(nominal / b)) | 1)
#     hp = vf - median_filter(vf, size=win, mode='nearest')
#     dev = hp[ok]
#
#     # 2. pitch + phase over the whole blade
#     P, quality = _measure_pitch(u, dev, nominal)
#     u0, strength = _measure_phase(u, dev, P)
#     if quality < 0.15:
#         msg = f'edge is not periodic at the {"configured" if configured else "detected"} pitch ' \
#               f'{nominal:.2f} mm (coherence {quality:.2f})'
#         det, det_c, _sp = detect_pitch(U, V)
#         if det is not None and det_c >= 0.15 and abs(det / nominal - 1) > 0.1:
#             msg += f' — the edge repeats every {det:.2f} mm (coherence {det_c:.2f}): ' \
#                    f'check the pitch setting / px per mm'
#         return {'ok': False, 'message': msg, 'pitch_nominal_mm': nominal}
#
#     g = _Grid(U, V, D)
#     k0 = int(math.floor((U[0] - u0) / P)) - 1
#     k1 = int(math.ceil((U[-1] - u0) / P)) + 1
#
#     # 3. snap, then refine pitch/phase by regression on the observed tips, snap again
#     teeth, _ = _snap_lattice(g, u0, P, k0, k1)
#     for _ in range(2):
#         obs = [t for t in teeth if t['observed']]
#         if len(obs) < PLAN_MIN_TEETH:
#             break
#         ks = np.array([t['k'] for t in obs], float)
#         us = np.array([t['u'] for t in obs], float)
#         m = np.ones(ks.size, dtype=bool)
#         for _i in range(3):
#             c = np.polyfit(ks[m], us[m], 1)
#             r = us - np.polyval(c, ks)
#             s = max(1.4826 * np.median(np.abs(r[m] - np.median(r[m]))), 0.01 * P)
#             m = np.abs(r) < 3 * s
#             if m.sum() < PLAN_MIN_TEETH:
#                 m[:] = True
#                 break
#         P, u0 = float(c[0]), float(c[1])
#         teeth, _ = _snap_lattice(g, u0, P, k0, k1)
#
#     obs = [t for t in teeth if t['observed']]
#     if len(obs) < PLAN_MIN_TEETH:
#         return {'ok': False, 'message': f'only {len(obs)} teeth found'}
#     ratio = P / nominal
#     if abs(ratio - 1.0) > PLAN_PITCH_TOLERANCE:
#         return {'ok': False, 'pitch_nominal_mm': nominal,
#                 'message': f'pitch mismatch: measured {P:.3f} mm vs configured '
#                                          f'{nominal:.3f} mm — wrong blade/config or bad px/mm'}
#
#     k_first = min(t['k'] for t in obs)
#     k_last = max(t['k'] for t in obs)
#     teeth = [t for t in teeth if k_first <= t['k'] <= k_last]
#     for t in teeth:
#         t['n'] = int(t['k'] - k_first + 1)        # 1 = tooth furthest from the grinder
#     # The end teeth have no groove on their outer side (spine / shoulder), so
#     # judge their height from the inner groove only.
#     for t, side in ((teeth[0], 'amp_r'), (teeth[-1], 'amp_l')):
#         if np.isfinite(t.get(side, np.nan)):
#             t['amp'] = t[side]
#
#     # 4. straight tip line through the full-height tips (robust)
#     amps = np.array([t['amp'] for t in obs])
#     med_amp = float(np.median(amps))
#     full = [t for t in obs if t['amp'] >= PLAN_FULL_HEIGHT_FRAC * med_amp]
#     if len(full) < 3:
#         full = obs
#     fu = np.array([t['u'] for t in full]); fv = np.array([t['v'] for t in full])
#     if PLAN_TIP_LINE_DEGREE <= 1:
#         sl, ic, _lo, _hi = theilslopes(fv, fu)
#         tip_coeffs = [float(sl), float(ic)]
#     else:
#         tip_coeffs = [float(x) for x in _robust_poly(fu, fv, int(PLAN_TIP_LINE_DEGREE))]
#     tip = np.poly1d(tip_coeffs)
#
#     # 5. valleys between consecutive teeth in the serrated range
#     by_k = {t['k']: t for t in teeth}
#     floors, windows = {}, {}
#     for k in range(k_first, k_last):
#         ta, tb = by_k[k], by_k[k + 1]
#         ua = ta['u'] if ta['observed'] else u0 + k * P
#         ub = tb['u'] if tb['observed'] else u0 + (k + 1) * P
#         floors[k] = _valley_floor(g, ua, ub, P)
#         windows[k] = (ua + 0.25 * P, ub - 0.25 * P)
#     offs = np.array([floors[k][0] - (u0 + (k + 0.5) * P) for k in floors if floors[k] is not None])
#     valley_offset = 0.0
#     if offs.size:
#         med = float(np.median(offs))
#         mad = float(np.median(np.abs(offs - med))) * 1.4826 + 1e-6
#         keep = offs[np.abs(offs - med) <= max(3 * mad, 0.01 * P)]
#         valley_offset = float(np.median(keep)) if keep.size else med
#     # Per-valley spacing correction. Each valley is located by its flank
#     # intersection, relative to the TYPICAL valley (median), so only valleys that
#     # sit differently from their neighbours are moved.
#     use_offsets = (PLAN_VALLEY_OFFSETS if valley_offsets is None else bool(valley_offsets)) \
#         and PLAN_VALLEY_U == 'lattice'
#     off_min = PLAN_OFFSET_MIN_MM if offset_min_mm is None else float(offset_min_mm)
#     fr_list = [(np.asarray(fu, float), np.asarray(fv, float)) for fu, fv in (frames or [])
#                if len(fu) >= 20]
#     vert = {}
#     if use_offsets:
#         for k in floors:
#             if floors[k] is None:
#                 continue
#             ua_, ub_ = windows[k][0] - 0.25 * P, windows[k][1] + 0.25 * P
#             sl_ = g.sl(ua_, ub_)
#             x = _valley_vertex(g.U[sl_], g.V[sl_], ua_, ub_, P, need_full=False)
#             if x is not None:
#                 vert[k] = x - (u0 + (k + 0.5) * P)          # vertex relative to the lattice
#     dv_all = np.array(list(vert.values()))
#     base = float(np.median(dv_all)) if dv_all.size else 0.0
#     resid = dv_all - base
#     noise = 1.4826 * float(np.median(np.abs(resid - np.median(resid)))) if resid.size else 0.0
#     off_thr = max(off_min, 3.0 * noise)
#     off_stats = {'applied': 0, 'unverified': 0, 'disagree': 0, 'too_large': 0,
#                  'max_mm': 0.0, 'threshold_mm': round(off_thr, 4), 'noise_mm': round(noise, 4),
#                  'enabled': bool(use_offsets)}
#
#     valleys = []
#     for k in range(k_first, k_last):
#         ta, tb = by_k[k], by_k[k + 1]
#         fl = floors[k]
#         u_ideal = u0 + (k + 0.5) * P
#         if PLAN_VALLEY_U == 'lattice':
#             u_ideal += valley_offset
#         u_lattice = u_ideal
#         off_info = None
#         if use_offsets and k in vert and abs(vert[k] - base) > off_thr:
#             ua_, ub_ = windows[k][0] - 0.25 * P, windows[k][1] + 0.25 * P
#             lat0 = u0 + (k + 0.5) * P + base             # where a typical valley's vertex sits
#             views = [x for x in (_valley_vertex(fu, fv, ua_, ub_, P) for fu, fv in fr_list)
#                      if x is not None]
#             views = [x - lat0 for x in views]
#             off_info = {'views': len(views),
#                         'spread_mm': round(max(views) - min(views), 4) if len(views) > 1 else None,
#                         'merged_shift_mm': round(vert[k] - base, 4)}
#             if len(views) < PLAN_OFFSET_MIN_VIEWS:
#                 off_info['result'] = 'unverified'
#                 off_stats['unverified'] += 1
#             elif off_info['spread_mm'] > PLAN_OFFSET_VIEW_TOL_MM:
#                 off_info['result'] = 'stops-disagree'
#                 off_stats['disagree'] += 1
#             else:
#                 shift = float(np.median(views))
#                 off_info['shift_mm'] = round(shift, 4)
#                 if abs(shift) <= off_thr:
#                     off_info = None                       # stops say it is on the lattice
#                 elif abs(shift) > PLAN_OFFSET_MAX_FRAC * P:
#                     off_info['result'] = 'too-large'
#                     off_stats['too_large'] += 1
#                 else:
#                     off_info['result'] = 'applied'
#                     u_ideal = u_lattice + shift
#                     off_stats['applied'] += 1
#                     off_stats['max_mm'] = max(off_stats['max_mm'], round(abs(shift), 4))
#         val = {'k': int(k), 'u_ideal': u_ideal, 'u_lattice': u_lattice, 'flags': []}
#         if off_info is not None:
#             val['offset'] = off_info
#             val['offset_mm'] = off_info.get('shift_mm', 0.0) if off_info['result'] == 'applied' else 0.0
#             val['flags'].append({'applied': 'offset', 'unverified': 'offset-unverified',
#                                  'stops-disagree': 'offset-disagree',
#                                  'too-large': 'irregular'}[off_info['result']])
#         if fl is None:
#             val.update({'u': u_ideal, 'u_floor': None, 'v_floor': None,
#                         'current_depth': None, 'removal': None, 'grind': False})
#             val['flags'].append('no-data')
#             valleys.append(val)
#             continue
#         u_f, v_f = fl
#         u_t = u_f if PLAN_VALLEY_U == 'measured' else u_ideal
#         cur = float(tip(u_f) - v_f)
#         val.update({'u': float(u_t), 'u_floor': float(u_f), 'v_floor': float(v_f),
#                     'v_tip': float(tip(u_t)), 'current_depth': cur,
#                     'grind': not (off_info and off_info['result'] == 'too-large')})
#         if not ta['observed'] or not tb['observed']:
#             val['flags'].append('beside-missing-tooth')
#         if target is not None:
#             rem = target - cur
#             val['removal'] = float(rem)
#             if rem > PLAN_MAX_REMOVAL_MM:
#                 val['flags'].append('heavy')
#             if rem < -PLAN_OVERDEEP_TOL_MM:
#                 val['flags'].append('over-deep')
#         else:
#             val['removal'] = None
#         valleys.append(val)
#
#     good = [vl for vl in valleys if vl['current_depth'] is not None]
#     if not good:
#         return {'ok': False, 'message': 'no valley floors could be measured'}
#     depth_med = float(np.median([vl['current_depth'] for vl in good]))
#
#     # 6. tooth classification against the robust geometry
#     res = np.array([t['v'] - tip(t['u']) for t in obs])
#     mad = float(np.median(np.abs(res - np.median(res)))) if res.size else 0.0
#     bent_lim = max(PLAN_BENT_FRAC * depth_med, 3 * 1.4826 * mad)
#     counts = {'ok': 0, 'bent': 0, 'worn': 0, 'missing': 0}
#     for t in teeth:
#         t['resid'] = float(t['v'] - tip(t['u'])) if t['observed'] else None
#         if not t['observed']:
#             t['status'] = 'MISSING'
#         elif t['amp'] < PLAN_WORN_FRAC * med_amp:
#             t['status'] = 'WORN'
#         elif abs(t['resid']) > bent_lim:
#             t['status'] = 'BENT'
#         else:
#             t['status'] = 'OK'
#         counts[t['status'].lower()] += 1
#
#     # 7. straightness before / after
#     stats = {'teeth': len(teeth), 'valleys': len(valleys), 'valleys_grindable': len(good),
#              'damage': counts, 'depth_median_mm': round(depth_med, 4),
#              'depth_min_mm': round(min(vl['current_depth'] for vl in good), 4),
#              'depth_max_mm': round(max(vl['current_depth'] for vl in good), 4),
#              'tip_resid_rms_mm': round(float(np.sqrt(np.mean(res ** 2))), 4) if res.size else None,
#              'tip_slope_mm_per_100mm': round(100.0 * tip_coeffs[-2], 4) if len(tip_coeffs) >= 2 else 0.0}
#     uf = np.array([vl['u_floor'] for vl in good]); vf = np.array([vl['v_floor'] for vl in good])
#     if uf.size >= 3:
#         s2, i2, _a, _b = theilslopes(vf, uf)
#         rf = vf - (s2 * uf + i2)
#         stats['floor_before_rms_mm'] = round(float(np.sqrt(np.mean(rf ** 2))), 4)
#         stats['floor_before_pp_mm'] = round(float(rf.max() - rf.min()), 4)
#     if target is not None:
#         cur = np.array([vl['current_depth'] for vl in good])
#         after = np.minimum(0.0, target - cur)          # only over-deep valleys stay off-line
#         stats['floor_after_rms_mm'] = round(float(np.sqrt(np.mean(after ** 2))), 4)
#         stats['floor_after_pp_mm'] = round(float(after.max() - after.min()), 4)
#         stats['removal_max_mm'] = round(float(np.max(target - cur)), 4)
#         stats['removal_mean_mm'] = round(float(np.mean(target - cur)), 4)
#         stats['heavy'] = sum('heavy' in vl['flags'] for vl in valleys)
#         stats['over_deep'] = sum('over-deep' in vl['flags'] for vl in valleys)
#         if stats['heavy']:
#             warnings.append(f"{stats['heavy']} valley(s) need > {PLAN_MAX_REMOVAL_MM} mm removal")
#         if stats['over_deep']:
#             warnings.append(f"{stats['over_deep']} valley(s) are already deeper than target")
#     # Something dark at or above the tip line right next to the first/last tooth
#     # (gripper, end-effector, holder): teeth hidden under it are NOT planned.
#     tu_first = min(t['u'] for t in obs); tu_last = max(t['u'] for t in obs)
#     for name, lo_, hi_, tu in (('far', tu_first - 3 * P, tu_first - 0.75 * P, tu_first),
#                                ('grinder', tu_last + 0.75 * P, tu_last + 3 * P, tu_last)):
#         seg = V[g.sl(lo_, hi_)]
#         seg = seg[np.isfinite(seg)]
#         if seg.size >= 10 and float(np.median(seg)) > float(tip(tu)) - 0.1:
#             warnings.append(f'dark section at/above the tip line next to the {name}-end tooth '
#                             f'(tool part?) — any teeth under it are not ground')
#             stats[f'blocked_{name}_end'] = True
#     stats['valley_offsets'] = off_stats
#     if off_stats['applied']:
#         warnings.append(f"spacing correction: {off_stats['applied']} valley(s) off the regular pitch "
#                         f"are ground at their measured position (largest {off_stats['max_mm']:.3f} mm, "
#                         f"confirmed by >= {PLAN_OFFSET_MIN_VIEWS} scan stops)")
#     if off_stats['too_large']:
#         warnings.append(f"{off_stats['too_large']} valley(s) sit more than "
#                         f"{PLAN_OFFSET_MAX_FRAC:.0%} of a pitch off the regular spacing — NOT ground (damage?)")
#     if off_stats['disagree']:
#         warnings.append(f"{off_stats['disagree']} valley(s) look shifted, but the scan stops disagree "
#                         f"by > {PLAN_OFFSET_VIEW_TOL_MM*1000:.0f} µm — not corrected (lens distortion / "
#                         f"camera angle?)")
#     if off_stats['unverified']:
#         warnings.append(f"{off_stats['unverified']} valley(s) look shifted but were seen by fewer than "
#                         f"{PLAN_OFFSET_MIN_VIEWS} scan stops — not corrected (use a smaller scan step)")
#     if counts['bent'] or counts['worn'] or counts['missing']:
#         warnings.append(f"damaged teeth: bent {counts['bent']}, worn {counts['worn']}, "
#                         f"missing {counts['missing']}")
#     if abs(ratio - 1.0) > 0.03:
#         warnings.append(f"measured pitch {P:.3f} mm is {100 * (ratio - 1):+.1f}% off "
#                         f"configured — check px/mm")
#
#     for i, vl in enumerate(valleys):
#         vl['i'] = i
#         vl['between'] = f"{vl['k'] - k_first + 1}-{vl['k'] - k_first + 2}"
#     return {
#         'ok': True, 'message': f'{len(good)} valleys planned over {len(teeth)} teeth',
#         'pitch_mm': P, 'pitch_nominal_mm': nominal, 'pitch_quality': round(quality, 3),
#         'phase_strength': round(strength, 3), 'u0': u0,
#         'valley_offset_mm': round(valley_offset, 4),
#         'tip_line': {'coeffs': tip_coeffs, 'degree': len(tip_coeffs) - 1},
#         'target_depth_mm': target, 'teeth': [_clean(t) for t in teeth],
#         'valleys': [_clean(vl) for vl in valleys], 'stats': stats, 'warnings': warnings,
#         'u_range': [float(U[0]), float(U[-1])],
#     }
#
#
# def auto_target(valleys, min_cut_mm):
#     """
#     Target depth = deepest valley + min_cut, rounded UP to the 0.01 mm register
#     resolution. Valleys beside a missing tooth and valleys much deeper than the
#     rest (damage) are left out of "deepest". Returns (target, info) or (None, info).
#     """
#     cand = [v for v in valleys if v.get('grind') and v.get('current_depth') is not None]
#     use = [v for v in cand if 'beside-missing-tooth' not in v.get('flags', [])]
#     if len(use) < 3:
#         use = cand
#     if not use:
#         return None, {'message': 'no measurable valleys for an auto target'}
#     d = np.array([v['current_depth'] for v in use], dtype=float)
#     med = float(np.median(d))
#     mad = 1.4826 * float(np.median(np.abs(d - med)))
#     lim = med + max(4.0 * mad, PLAN_AUTO_OUTLIER_MM)
#     keep = d <= lim
#     excluded = [{'between': v.get('between'), 'depth_mm': round(float(x), 3)}
#                 for v, x in zip(use, d) if x > lim]
#     deepest_i = int(np.argmax(np.where(keep, d, -np.inf)))
#     deepest = float(d[deepest_i])
#     target = math.ceil((deepest + float(min_cut_mm)) * 100.0 - 1e-6) / 100.0
#     return target, {'deepest_mm': round(deepest, 4), 'deepest_valley': use[deepest_i].get('between'),
#                     'min_cut_mm': float(min_cut_mm), 'median_mm': round(med, 4),
#                     'outlier_limit_mm': round(lim, 4), 'excluded': excluded}
#
#
# def plan_blade(U, V, pitch_mm, fixed_depth_mm, depth_mode='fixed', min_cut_mm=0.05,
#                max_depth_mm=None, frames=None, valley_offsets=None, offset_min_mm=None):
#     """
#     fit_plan + the depth target.
#       depth_mode 'fixed' : target = fixed_depth_mm (REG 131 from the configuration)
#       depth_mode 'auto'  : target = deepest valley + min_cut_mm, so EVERY valley gets
#                            at least min_cut and all floors end on one straight line.
#                            Refused (ok False) if it would exceed max_depth_mm.
#     """
#     kw = {'frames': frames, 'valley_offsets': valley_offsets, 'offset_min_mm': offset_min_mm}
#     if depth_mode != 'auto':
#         plan = fit_plan(U, V, pitch_mm, fixed_depth_mm, **kw)
#         if plan.get('ok'):
#             plan['depth_mode'] = 'fixed'
#         return plan
#     base = fit_plan(U, V, pitch_mm, None, **kw)
#     if not base.get('ok'):
#         return base
#     target, info = auto_target(base['valleys'], min_cut_mm)
#     if target is None:
#         return {'ok': False, 'message': info['message']}
#     if max_depth_mm and target > float(max_depth_mm) + 1e-9:
#         return {'ok': False, 'pitch_nominal_mm': base.get('pitch_nominal_mm'),
#                 'message': f"auto target {target:.2f} mm (deepest valley {info['deepest_valley']} "
#                            f"{info['deepest_mm']:.3f} + min cut {min_cut_mm:.2f}) exceeds the max depth "
#                            f"{float(max_depth_mm):.2f} mm — blade not ground"}
#     plan = fit_plan(U, V, pitch_mm if pitch_mm else base['pitch_nominal_mm'], target, **kw)
#     if not plan.get('ok'):
#         return plan
#     info['max_depth_mm'] = float(max_depth_mm) if max_depth_mm else None
#     plan['depth_mode'] = 'auto'
#     plan['auto_target'] = info
#     plan['warnings'] = [w for w in plan['warnings'] if 'pitch not set' not in w] + \
#         [w for w in base['warnings'] if 'pitch not set' in w]
#     plan['warnings'].insert(0, f"auto target {target:.2f} mm = deepest valley {info['deepest_valley']} "
#                                f"({info['deepest_mm']:.3f} mm) + min cut {float(min_cut_mm):.2f} mm")
#     if info['excluded']:
#         ex = ', '.join(f"{e['between']} ({e['depth_mm']:.2f} mm)" for e in info['excluded'][:6])
#         plan['warnings'].insert(1, f"{len(info['excluded'])} valley(s) much deeper than the rest left out of "
#                                    f"the auto target and NOT ground (damage?): {ex}")
#     plan['warnings'] = [w for w in plan['warnings']
#                         if not (w.endswith('already deeper than target') and
#                                 plan['stats'].get('over_deep', 0) == len(info['excluded']))]
#     return plan
#
#
# def _clean(d):
#     out = {}
#     for k, v in d.items():
#         if isinstance(v, (np.floating, float)):
#             out[k] = None if not np.isfinite(v) else round(float(v), 5)
#         elif isinstance(v, (np.integer,)):
#             out[k] = int(v)
#         elif isinstance(v, (np.bool_,)):
#             out[k] = bool(v)
#         else:
#             out[k] = v
#     return out
#
#
# # ══════════════════════════════════════════════════════════════════════════════
# # EXECUTION — plan + current robot position -> the same registers as today
# # ══════════════════════════════════════════════════════════════════════════════
# def next_move(plan, calib, grinder_px, pos_xy, first=False):
#     """
#     Pick the next valley ahead of the grinder from the CURRENT robot position.
#     Stateless on purpose: if the robot rejected a move and did not advance, the
#     same valley is offered again; after a cut it moves on by itself.
#
#     Returns dict with x_mm (along, REG 134), y_mm (lateral to the tip line,
#     REG 135), depth_mm (current groove depth, REG 143) — same meaning as the
#     live detector — or {'done': True} / {'error': ...}.
#     """
#     if not plan or not plan.get('ok'):
#         return {'error': 'no valid plan'}
#     Xr, Yr = float(pos_xy[0]), float(pos_xy[1])
#     Ga, Gb = calib.img_to_cam(grinder_px[0], grinder_px[1])
#     Ga, Gb = float(Ga), float(Gb)
#     P = float(plan['pitch_mm'])
#     tip = np.poly1d(plan['tip_line']['coeffs'])
#     min_adv = PLAN_MIN_ADVANCE_FRAC * P
#     ahead = []
#     for vl in plan['valleys']:
#         if not vl.get('grind'):
#             continue
#         xt = Ga - vl['u']
#         if xt >= Xr + min_adv:
#             ahead.append((xt, vl))
#     total = sum(1 for vl in plan['valleys'] if vl.get('grind'))
#     if not ahead:
#         return {'done': True, 'total': total}
#     xt, vl = min(ahead, key=lambda a: a[0])
#     x_mm = xt - Xr
#     y_mm = Gb - float(tip(vl['u'])) - Yr
#     lim = PLAN_MAX_FIRST_MOVE_MM if first else PLAN_MAX_STEP_FRAC * P
#     if not (0.0 < x_mm <= lim):
#         return {'error': f'along-blade move {x_mm:.2f} mm outside (0, {lim:.2f}] — '
#                          f'robot position and plan disagree'}
#     if not (0.0 < y_mm < PLAN_MAX_LATERAL_MM):
#         return {'error': f'lateral move {y_mm:.2f} mm outside (0, {PLAN_MAX_LATERAL_MM}) — '
#                          f'check grinder tip / calibration'}
#     return {'x_mm': x_mm, 'y_mm': y_mm, 'depth_mm': vl['current_depth'],
#             'removal_mm': vl.get('removal'), 'valley': vl, 'index': vl['i'],
#             'done_count': total - len(ahead), 'total': total, 'remaining': len(ahead),
#             'grinder_cam': (Ga, Gb)}
#
#
# def project_to_image(calib, pos_xy, u, v):
#     """Blade (U, V) mm -> image px at the given robot position (for overlays)."""
#     a = np.asarray(u, float) + float(pos_xy[0])
#     b = np.asarray(v, float) + float(pos_xy[1])
#     return calib.cam_to_img(a, b)
#
#
# def profile_for_plot(U, V, max_pts=3000):
#     """Min/max decimation so every tooth survives the downsample."""
#     ok = np.isfinite(V)
#     u, v = U[ok], V[ok]
#     if u.size <= max_pts:
#         return [round(float(x), 4) for x in u], [round(float(y), 4) for y in v]
#     n = max_pts // 2
#     edges = np.linspace(0, u.size, n + 1).astype(int)
#     ou, ov = [], []
#     for a, b in zip(edges[:-1], edges[1:]):
#         if b <= a:
#             continue
#         seg = v[a:b]
#         i_min, i_max = a + int(np.argmin(seg)), a + int(np.argmax(seg))
#         for i in sorted((i_min, i_max)):
#             ou.append(round(float(u[i]), 4)); ov.append(round(float(v[i]), 4))
#     return ou, ov
"""
blade_scan.py — whole-blade pre-grind scan for the MKA serrated-blade grinder
=============================================================================

WHY
---
The per-frame detector only sees ~15 mm of blade around the grinder, so every
tooth is positioned from a slightly different local fit. That frame-to-frame
noise is what leaves wavy valley lines. Here the robot carries the blade past
the (fixed) camera BEFORE grinding, every frame is placed in blade coordinates
using the robot position, the whole edge is merged into one profile, and the
lattice + a single straight tip line are fitted over the ENTIRE blade. Every
valley is then ground relative to that one line, so the valley floors come out
straight.

COORDINATES
-----------
Image   : (x, y) px of the rotated camera frame the backend already uses.
Camera  : (A, B) mm, image projected onto the robot axes with the calibration:
            A = along-blade  (robot grind_coord +X)
            B = lateral      (robot grind_coord +Y, i.e. toward the grinder)
Blade   : (U, V) mm, fixed to the blade:  U = A - X_robot,  V = B - Y_robot
          (robot +X moves every blade feature +A, robot +Y moves it +B).

CALIBRATION CONVENTION (what your separate program must produce)
----------------------------------------------------------------
Jog the robot +X (grind_coord, the axis REG 134 moves) by D mm and track one
feature from (x0, y0) to (x1, y1) px in the ROTATED backend frame:
    px_per_mm = hypot(x1 - x0, y1 - y0) / D
    angle_deg = degrees(atan2(x1 - x0, y1 - y0))      # 0 = moves straight down
Then jog +Y (toward the grinder). With angle 0 the feature should move +x
(right). If it moves the other way, set flip_lateral = true.
`solve_calibration()` below implements exactly this.

The module is pure (numpy / OpenCV / scipy only): no Flask, no PySpin, no
Modbus, so it can be unit-tested and re-run offline on saved scans.
"""

import json
import math
import os
import time
from dataclasses import dataclass, asdict

import cv2
import numpy as np
from scipy.ndimage import median_filter
from scipy.stats import theilslopes


# ══════════════════════════════════════════════════════════════════════════════
# TUNABLES
# ══════════════════════════════════════════════════════════════════════════════
# Which image rows are used during the scan. Only rows ABOVE the grinder are
# used: the strip runs from SCAN_STRIP_TOP_FRAC of the frame height down to
# SCAN_GRINDER_MARGIN_MM above the grinder tip. The grinder never pollutes it.
SCAN_STRIP_TOP_FRAC     = 0.05
SCAN_STRIP_BOTTOM_FRAC  = 0.95
# During the scan the blade is retracted from the grinder and the edge finder
# ignores every dark run that reaches the grinder, so rows level with / below
# the grinder are usable too (verified on real frames: 1080/1080 rows). Set
# False to go back to "only rows above the grinder".
SCAN_USE_FULL_HEIGHT    = True
SCAN_GRINDER_MARGIN_MM  = 1.5     # (only when SCAN_USE_FULL_HEIGHT is False)
SCAN_GRINDER_GAP_MM     = 0.3     # a blade run must end this far left of the grinder tip
SCAN_MIN_STRIP_MM       = 4.0     # refuse to scan if the usable strip is shorter
SCAN_STEP_OVERLAP       = 0.5     # auto step = (1 - overlap) * strip height
SCAN_FRAMES_PER_STEP    = 3       # frames averaged (per-row median) at each stop
SCAN_MIN_RUN_PX         = 10      # min dark run length that counts as the blade body

# Frame-to-frame image comparison. It is MEASURED on every frame (diagnostic:
# a consistent shift per step means px/mm is off) but NOT applied by default:
# the robot is the better ruler over the length of the blade. Chaining image
# corrections frame-to-frame turns a 0.4 % px/mm error into ~0.1 mm of
# along-blade error by the far end (verified in simulation); trusting the
# robot pose keeps it to a constant ~0.03 mm.
SCAN_REFINE_APPLY       = False
SCAN_REFINE_MAX_MM      = 0.20    # search range for the along-blade comparison
SCAN_REFINE_MAX_LAT_MM  = 0.05    # max lateral correction per frame
SCAN_REFINE_STEP_MM     = 0.002
SCAN_MIN_OVERLAP_MM     = 1.0

# Whole-blade fit.
PLAN_PITCH_SEARCH       = (0.85, 1.15)   # x nominal pitch (excludes the 3/2 harmonic)
PLAN_PITCH_TOLERANCE    = 0.10           # measured vs configured pitch
PLAN_SNAP_TOL_FRAC      = 0.20           # tip search window, +/- fraction of pitch
PLAN_MIN_PROM_FRAC      = 0.35           # tooth must stand this x median prominence
PLAN_MIN_TEETH          = 5
PLAN_FULL_HEIGHT_FRAC   = 0.85           # teeth that define the tip line
PLAN_TIP_LINE_DEGREE    = 1              # 1 = straight edge (what you want)
PLAN_BENT_FRAC          = 0.25           # |tip residual| > this x depth -> BENT
PLAN_WORN_FRAC          = 0.50           # height < this x median -> WORN/BROKEN
# Where along the blade each valley is ground:
#   'lattice'  : pitch lattice + ONE valley offset measured over the whole blade
#                (robust median of floor - midpoint). Handles asymmetric teeth
#                (real frames: floor sits 0.14-0.17 mm off the tip midpoint).
#   'ideal'    : exact midpoint between tips (only right for symmetric teeth)
#   'measured' : each valley's own measured floor (noisier)
PLAN_VALLEY_U           = 'lattice'
PLAN_MAX_REMOVAL_MM     = 0.50           # flag valleys needing more than this
# Per-valley spacing correction. A valley whose floor is measurably off the
# regular pitch lattice is ground at its measured position instead, but ONLY if
# >= 2 scan stops that saw it at different places in the image agree — that
# rejects shifts caused by the scan itself (lens distortion, calibration).
PLAN_VALLEY_OFFSETS     = True
PLAN_OFFSET_MIN_MM      = 0.03    # ignore shifts smaller than this (or 3 x measured noise)
PLAN_OFFSET_VIEW_TOL_MM = 0.04    # stops must agree within this
PLAN_OFFSET_MIN_VIEWS   = 2
PLAN_OFFSET_MAX_FRAC    = 0.25    # a shift above this x pitch = not a valley we trust: not ground
# Auto depth target ("deepest valley + minimum cut"): a valley deeper than the
# rest by more than this (or 4 robust sigma) is treated as damage, left out of
# "deepest" and reported, so one chipped valley cannot drag the whole blade deeper.
PLAN_AUTO_OUTLIER_MM    = 0.15
PLAN_OVERDEEP_TOL_MM    = 0.02

# Execution (turning the plan into robot moves).
PLAN_MIN_ADVANCE_FRAC   = 0.25    # next valley must be >= this x pitch ahead
PLAN_MAX_STEP_FRAC      = 2.6     # refuse a move longer than this x pitch...
PLAN_MAX_FIRST_MOVE_MM  = 15.0    # ...except the first one after the scan
PLAN_MAX_LATERAL_MM     = 15.0     # refuse a lateral move outside (0, this)


# ══════════════════════════════════════════════════════════════════════════════
# CALIBRATION
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class CameraCalib:
    px_per_mm: float = 76.812
    angle_deg: float = 0.0
    flip_lateral: bool = False

    def _axes(self):
        t = math.radians(self.angle_deg)
        s = -1.0 if self.flip_lateral else 1.0
        ex = (math.sin(t), math.cos(t))            # robot +X as an image direction
        ey = (s * math.cos(t), -s * math.sin(t))   # robot +Y as an image direction
        return ex, ey

    def img_to_cam(self, x, y):
        """Image px -> camera mm (A along robot X, B along robot Y)."""
        ex, ey = self._axes()
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        a = (x * ex[0] + y * ex[1]) / self.px_per_mm
        b = (x * ey[0] + y * ey[1]) / self.px_per_mm
        return a, b

    def cam_to_img(self, a, b):
        """Inverse of img_to_cam (the axes are orthonormal)."""
        ex, ey = self._axes()
        ap = np.asarray(a, dtype=float) * self.px_per_mm
        bp = np.asarray(b, dtype=float) * self.px_per_mm
        return ap * ex[0] + bp * ey[0], ap * ex[1] + bp * ey[1]


def solve_calibration(jog_x_mm, p0, p1, jog_y_mm=None, q0=None, q1=None):
    """
    Same convention the scan uses — call this from your calibration program.
      jog_x_mm, p0, p1 : robot +X jog and the tracked feature before/after (px)
      jog_y_mm, q0, q1 : optional robot +Y jog, used only to decide flip_lateral
    """
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ppm = math.hypot(dx, dy) / float(jog_x_mm)
    ang = math.degrees(math.atan2(dx, dy))
    flip = False
    if jog_y_mm and q0 is not None and q1 is not None:
        c = CameraCalib(ppm, ang, False)
        _, ey = c._axes()
        mx, my = q1[0] - q0[0], q1[1] - q0[1]
        flip = (mx * ey[0] + my * ey[1]) * (1 if jog_y_mm > 0 else -1) < 0
    return CameraCalib(px_per_mm=ppm, angle_deg=ang, flip_lateral=flip)


class CalibrationStore:
    """
    Per-grinder calibration in a JSON file, e.g.
        {"1": {"px_per_mm": 76.812, "angle_deg": 0.35, "flip_lateral": false}, "2": {...}}
    The file is re-read whenever its modification time changes, so your separate
    calibration program can simply overwrite it.
    """

    def __init__(self, path, default_ppm=76.812):
        self.path = path
        self.default_ppm = float(default_ppm)
        self._mtime = None
        self._data = {}
        self._reload(force=True)

    def _reload(self, force=False):
        try:
            m = os.path.getmtime(self.path)
        except OSError:
            if force:
                self._data = {}
            return
        if not force and m == self._mtime:
            return
        try:
            with open(self.path, 'r') as f:
                raw = json.load(f)
            self._data = {int(k): CameraCalib(float(v.get('px_per_mm', self.default_ppm)),
                                              float(v.get('angle_deg', 0.0)),
                                              bool(v.get('flip_lateral', False)))
                          for k, v in raw.items()}
            self._mtime = m
            print(f"✓ Camera calibration loaded: { {k: asdict(v) for k, v in self._data.items()} }")
        except Exception as e:
            print(f"⚠ Could not read {self.path}: {e}")

    def get(self, grinder_id):
        self._reload()
        c = self._data.get(int(grinder_id))
        return c if c is not None else CameraCalib(self.default_ppm, 0.0, False)

    def is_set(self, grinder_id):
        self._reload()
        return int(grinder_id) in self._data

    def set(self, grinder_id, px_per_mm=None, angle_deg=None, flip_lateral=None):
        c = self.get(grinder_id)
        if px_per_mm is not None:
            c.px_per_mm = float(px_per_mm)
        if angle_deg is not None:
            c.angle_deg = float(angle_deg)
        if flip_lateral is not None:
            c.flip_lateral = bool(flip_lateral)
        if c.px_per_mm <= 0:
            raise ValueError('px_per_mm must be > 0')
        self._data[int(grinder_id)] = c
        with open(self.path, 'w') as f:
            json.dump({str(k): asdict(v) for k, v in self._data.items()}, f, indent=4)
        self._mtime = os.path.getmtime(self.path)
        return c

    def as_dict(self):
        self._reload()
        return {str(k): asdict(v) for k, v in self._data.items()}


# ══════════════════════════════════════════════════════════════════════════════
# SCAN GEOMETRY
# ══════════════════════════════════════════════════════════════════════════════
def scan_geometry(frame_h, grinder_px, calib, pitch_mm):
    """
    Rows used per frame and the robot moves that give 50 % overlap.
    Returns dict(row_lo, row_hi, strip_mm, step_mm, pre_mm) or raises ValueError.
    """
    gy = float(grinder_px[1])
    ppm = calib.px_per_mm
    row_lo = int(round(SCAN_STRIP_TOP_FRAC * frame_h))
    if SCAN_USE_FULL_HEIGHT:
        row_hi = int(round(SCAN_STRIP_BOTTOM_FRAC * frame_h))
    else:
        row_hi = int(round(gy - SCAN_GRINDER_MARGIN_MM * ppm))
    strip_mm = (row_hi - row_lo) / ppm
    if strip_mm < SCAN_MIN_STRIP_MM:
        raise ValueError(f'usable strip above the grinder is only {strip_mm:.1f} mm '
                         f'(need {SCAN_MIN_STRIP_MM} mm) — grinder tip too high in frame?')
    step = math.floor((1.0 - SCAN_STEP_OVERLAP) * strip_mm / 0.5) * 0.5
    step = float(min(10.0, max(1.0, step)))
    # Back off first so the teeth between the strip and the grinder are mapped too.
    if SCAN_USE_FULL_HEIGHT:
        below = (row_hi - gy) / ppm               # strip already reaches past the grinder
        pre = max(1.0, float(pitch_mm) + 0.5 - max(0.0, below))
    else:
        pre = SCAN_GRINDER_MARGIN_MM + float(pitch_mm) + 0.5
    return {'row_lo': row_lo, 'row_hi': row_hi, 'strip_mm': round(strip_mm, 2),
            'step_mm': step, 'pre_mm': round(pre, 2)}


# ══════════════════════════════════════════════════════════════════════════════
# EDGE EXTRACTION (scan-specific)
# ══════════════════════════════════════════════════════════════════════════════
_K3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


def extract_scan_edge(img, row_lo, row_hi, grinder_x, min_run=SCAN_MIN_RUN_PX, gap_ppm=None):
    """
    Blade edge per row for the scan, sub-pixel.

    Unlike the live detector ("rightmost dark pixel in the left 70 %"), this
    takes the last dark run that ENDS at least SCAN_GRINDER_GAP_MM left of the
    grinder tip — runs that reach the grinder (the grinder itself) are ignored,
    so rows level with the grinder still give the blade edge.
    So the grinder can never be mistaken for the blade, and a dark holder to the
    left of the blade is skipped because the blade run is to its right.

    Returns (x_subpx[], y_row[], otsu_level).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    level, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _K3, iterations=1)
    h, w = gray.shape
    gx = int(np.clip(round(grinder_x), 2, w - 1))
    gap = max(3, int(round(SCAN_GRINDER_GAP_MM * gap_ppm))) if gap_ppm else 20
    lo, hi = max(0, int(row_lo)), min(h, int(row_hi))
    xs, ys = [], []
    for r in range(lo, hi):
        d = (binary[r, :] > 0).astype(np.int8)
        dd = np.diff(np.concatenate(([0], d, [0])))
        starts = np.flatnonzero(dd == 1)
        ends = np.flatnonzero(dd == -1)              # exclusive
        keep = ((ends - starts) >= min_run) & (ends - 1 < gx - gap)
        if not keep.any():
            continue
        j = np.flatnonzero(keep)[-1]
        x_last = int(ends[j] - 1)
        if x_last >= w - 1:
            continue                                 # merged with the grinder -> unusable row
        v0 = float(blur[r, x_last]); v1 = float(blur[r, x_last + 1])
        xe = float(x_last)
        if v1 != v0:
            t = (level - v0) / (v1 - v0)
            if 0.0 <= t <= 1.0:
                xe = x_last + t
        xs.append(xe); ys.append(r)
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), float(level)


def median_edges(edges, min_frac=0.5):
    """Per-row median over several frames taken at the same stop."""
    if not edges:
        return np.array([]), np.array([])
    rows = {}
    for xs, ys in edges:
        for x, y in zip(xs, ys):
            rows.setdefault(int(y), []).append(x)
    need = max(1, int(math.ceil(min_frac * len(edges))))
    keep = sorted(r for r, v in rows.items() if len(v) >= need)
    return (np.array([float(np.median(rows[r])) for r in keep]),
            np.array(keep, dtype=float))


# ══════════════════════════════════════════════════════════════════════════════
# SCAN SESSION (accumulate frames -> merged profile)
# ══════════════════════════════════════════════════════════════════════════════
class ScanSession:
    def __init__(self, calib, grinder_px, frame_shape, pitch_mm, grinder_id=1):
        self.calib = CameraCalib(calib.px_per_mm, calib.angle_deg, calib.flip_lateral)
        self.grinder_px = (float(grinder_px[0]), float(grinder_px[1]))
        self.frame_shape = tuple(frame_shape[:2])
        self.pitch_mm = float(pitch_mm)
        self.grinder_id = int(grinder_id)
        self.geom = scan_geometry(self.frame_shape[0], self.grinder_px, self.calib, self.pitch_mm)
        self.frames = []            # dicts: seq, pos, x_px, y_px, u, v, du, dv, note
        self.started = time.time()
        self.log = []

    def _note(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self.log.append(line)
        print(f"[scan] {msg}")

    def add_step(self, seq, pos_xyz, edges):
        """edges: list of (x_px[], y_px[]) from the frames grabbed at this stop."""
        xs, ys = median_edges(edges)
        X, Y = float(pos_xyz[0]), float(pos_xyz[1])
        Z = float(pos_xyz[2]) if len(pos_xyz) > 2 else 0.0
        fr = {'seq': int(seq), 'pos': (X, Y, Z), 'x_px': xs, 'y_px': ys,
              'du': 0.0, 'dv': 0.0, 'note': ''}
        if xs.size < 20:
            fr['note'] = 'no-edge'
            fr['u'] = np.array([]); fr['v'] = np.array([])
            fr['u_raw'] = fr['u']; fr['v_raw'] = fr['v']
            self.frames.append(fr)
            self._note(f"step {len(self.frames)} seq={seq} X={X:.2f}: only {xs.size} edge rows — skipped")
            return fr
        a, b = self.calib.img_to_cam(xs, ys)
        u, v = a - X, b - Y
        o = np.argsort(u)
        fr['u'], fr['v'] = u[o], v[o]
        prev = next((f for f in reversed(self.frames) if f['u'].size), None)
        if prev is not None:
            du, dv, note = _refine_shift(prev['u_raw'], prev['v_raw'], fr['u'], fr['v'],
                                         min(SCAN_REFINE_MAX_MM, 0.25 * self.pitch_mm),
                                         SCAN_REFINE_MAX_LAT_MM)
            fr['du'], fr['dv'], fr['note'] = du, dv, note
        fr['u_raw'], fr['v_raw'] = fr['u'].copy(), fr['v'].copy()
        if SCAN_REFINE_APPLY and fr['note'] == 'ok':
            fr['u'] = fr['u'] + fr['du']
            fr['v'] = fr['v'] - fr['dv']
        self.frames.append(fr)
        self._note(f"step {len(self.frames)} seq={seq} X={X:.2f} Y={Y:.2f} rows={xs.size} "
                   f"U[{fr['u'][0]:.2f},{fr['u'][-1]:.2f}] du={fr['du']*1000:+.1f}um "
                   f"dv={fr['dv']*1000:+.1f}um {fr['note']}")
        return fr

    def refine_stats(self):
        d = [f['du'] for f in self.frames[1:] if f['note'] == 'ok']
        if not d:
            return {'n': 0}
        steps = np.diff([f['pos'][0] for f in self.frames if f['u'].size])
        step = float(np.median(steps)) if steps.size else 0.0
        out = {'n': len(d), 'du_mean_um': round(1000 * float(np.mean(d)), 1),
               'du_max_um': round(1000 * float(np.max(np.abs(d))), 1)}
        if step > 0:
            # The same feature lands du further along in the next frame when the
            # configured px/mm is too HIGH by du/step. (Positive = lower px/mm.)
            out['implied_ppm_error_pct'] = round(100.0 * float(np.median(d)) / step, 3)
        return out

    def frame_edges(self):
        """Each stop's edge in blade mm (sorted), for the per-valley spacing check."""
        return [(f['u_raw'], f['v_raw']) for f in self.frames if f['u'].size]

    def merged_profile(self):
        """Median-merge every frame onto a uniform U grid (bin = 1 px)."""
        us = [f['u'] for f in self.frames if f['u'].size]
        vs = [f['v'] for f in self.frames if f['u'].size]
        if not us:
            return None
        u = np.concatenate(us); v = np.concatenate(vs)
        b = 1.0 / self.calib.px_per_mm
        u0 = float(u.min())
        idx = np.floor((u - u0) / b).astype(int)
        n = int(idx.max()) + 1
        o = np.argsort(idx, kind='stable')
        idx_s, v_s = idx[o], v[o]
        uniq, start = np.unique(idx_s, return_index=True)
        segs = np.split(v_s, start[1:])
        V = np.full(n, np.nan)
        C = np.zeros(n, dtype=int)
        for k, seg in zip(uniq, segs):
            V[k] = float(np.median(seg))
            C[k] = seg.size
        U = u0 + (np.arange(n) + 0.5) * b
        V = _fill_small_gaps(V, max_gap=6)
        return {'U': U, 'V': V, 'count': C, 'bin_mm': b}

    # ── persistence (lets you re-stitch offline with a corrected calibration) ──
    def save(self, path):
        def _obj(arrs):
            out = np.empty(len(arrs), dtype=object)
            for i, a in enumerate(arrs):
                out[i] = np.asarray(a, dtype=float)
            return out
        np.savez_compressed(
            path,
            meta=json.dumps({'calib': asdict(self.calib), 'grinder_px': self.grinder_px,
                             'frame_shape': self.frame_shape, 'pitch_mm': self.pitch_mm,
                             'grinder_id': self.grinder_id, 'geom': self.geom,
                             'started': self.started}),
            seq=np.array([f['seq'] for f in self.frames]),
            pos=np.array([f['pos'] for f in self.frames], dtype=float),
            x_px=_obj([f['x_px'] for f in self.frames]),
            y_px=_obj([f['y_px'] for f in self.frames]))

    @staticmethod
    def load(path, calib=None):
        z = np.load(path, allow_pickle=True)
        meta = json.loads(str(z['meta']))
        c = calib or CameraCalib(**meta['calib'])
        s = ScanSession(c, meta['grinder_px'], meta['frame_shape'], meta['pitch_mm'],
                        meta.get('grinder_id', 1))
        for seq, pos, xs, ys in zip(z['seq'], z['pos'], z['x_px'], z['y_px']):
            s.add_step(int(seq), tuple(pos), [(np.asarray(xs, float), np.asarray(ys, float))])
        return s


def _fill_small_gaps(V, max_gap=6):
    V = V.copy()
    ok = np.isfinite(V)
    if ok.sum() < 2:
        return V
    idx = np.arange(V.size)
    bad = np.flatnonzero(~ok)
    if bad.size == 0:
        return V
    # contiguous runs of NaN
    splits = np.flatnonzero(np.diff(bad) > 1) + 1
    for run in np.split(bad, splits):
        if run.size <= max_gap and run[0] > 0 and run[-1] < V.size - 1 \
                and ok[run[0] - 1] and ok[run[-1] + 1]:
            V[run] = np.interp(run, idx[ok], V[ok])
    return V


def _refine_shift(pu, pv, cu, cv, max_du, max_dv):
    """
    Small along-blade (and lateral) correction of the current frame against the
    previous one, searched only within +/- max_du (< pitch/4, so the periodic
    teeth cannot alias onto the neighbouring tooth). Returns (du, dv, note).
    """
    lo = max(pu[0], cu[0]); hi = min(pu[-1], cu[-1])
    if hi - lo < SCAN_MIN_OVERLAP_MM:
        return 0.0, 0.0, 'no-overlap'
    m = (cu >= lo + max_du) & (cu <= hi - max_du)
    if m.sum() < 50:
        return 0.0, 0.0, 'thin-overlap'
    uc, vc = cu[m], cv[m]
    shifts = np.arange(-max_du, max_du + 1e-12, SCAN_REFINE_STEP_MM)
    costs = np.empty(shifts.size)
    for i, s in enumerate(shifts):
        r = vc - np.interp(uc + s, pu, pv)
        costs[i] = np.mean((r - np.median(r)) ** 2)
    j = int(np.argmin(costs))
    if j == 0 or j == shifts.size - 1:
        return 0.0, 0.0, 'clamped'      # best match at the search limit -> don't trust it
    cmed = float(np.median(costs))
    if cmed <= 0 or (cmed - costs[j]) / cmed < 0.5:
        return 0.0, 0.0, 'flat'         # no teeth in the overlap -> shift unobservable
    den = costs[j - 1] - 2 * costs[j] + costs[j + 1]
    off = 0.5 * (costs[j - 1] - costs[j + 1]) / den if den > 0 else 0.0
    du = float(shifts[j] + np.clip(off, -1, 1) * SCAN_REFINE_STEP_MM)
    r = vc - np.interp(uc + du, pu, pv)
    dv = float(np.clip(np.median(r), -max_dv, max_dv))
    return du, dv, 'ok'


# ══════════════════════════════════════════════════════════════════════════════
# WHOLE-BLADE FIT  ->  PLAN
# ══════════════════════════════════════════════════════════════════════════════
def _robust_poly(u, v, deg, iters=4, k=3.0):
    m = np.ones(u.size, dtype=bool)
    c = np.polyfit(u, v, deg)
    for _ in range(iters):
        r = v - np.polyval(c, u)
        s = 1.4826 * np.median(np.abs(r[m] - np.median(r[m]))) + 1e-12
        m_new = np.abs(r - np.median(r[m])) < k * s
        if m_new.sum() < deg + 10 or np.array_equal(m_new, m):
            break
        m = m_new
        c = np.polyfit(u[m], v[m], deg)
    return c


_HARMONICS = (3 / 2, 4 / 3, 2 / 3, 3 / 4)


def _measure_pitch(u, dev, nominal, coarse=300, fine=80):
    w = np.clip(dev, 0.0, None)
    tot = float(w.sum())
    if tot <= 0:
        return nominal, 0.0
    lo, hi = PLAN_PITCH_SEARCH[0] * nominal, PLAN_PITCH_SEARCH[1] * nominal

    def coh(Ps):
        C = np.array([abs(np.sum(w * np.exp(2j * np.pi * u / P))) / tot for P in Ps])
        for hr in _HARMONICS:
            C[np.abs(Ps - hr * nominal) < 0.05 * nominal] = 0.0
        return C

    Ps = np.linspace(lo, hi, coarse)
    C = coh(Ps)
    k = int(np.argmax(C))
    st = Ps[1] - Ps[0]
    Pf = np.linspace(max(lo, Ps[k] - 2 * st), min(hi, Ps[k] + 2 * st), fine)
    Cf = coh(Pf)
    j = int(np.argmax(Cf))
    P = float(Pf[j])
    if 0 < j < fine - 1:
        den = Cf[j - 1] - 2 * Cf[j] + Cf[j + 1]
        if den < 0:
            P += float(np.clip(0.5 * (Cf[j - 1] - Cf[j + 1]) / den, -1, 1)) * (Pf[1] - Pf[0])
    return P, float(Cf[j])


def _measure_phase(u, dev, P):
    w = np.clip(dev, 0.0, None)
    tot = float(w.sum())
    if tot <= 0:
        return 0.0, 0.0
    z = np.sum(w * np.exp(2j * np.pi * u / P))
    return float((np.angle(z) / (2 * np.pi) * P) % P), float(abs(z) / tot)


class _Grid:
    """Index helpers on the uniform merged profile."""

    def __init__(self, U, V, D):
        self.U, self.V, self.D = U, V, D
        self.b = float(U[1] - U[0])
        self.n = U.size

    def sl(self, lo, hi):
        i0 = max(0, int(math.floor((lo - self.U[0]) / self.b)))
        i1 = min(self.n, int(math.ceil((hi - self.U[0]) / self.b)) + 1)
        return slice(i0, max(i0, i1))

    def coverage(self, s, lo=None, hi=None):
        """Fraction of the window [lo, hi] that has data. The slice is clipped to
        the scanned range, so the expected count comes from the window width."""
        seg = self.D[s]
        n = int(np.isfinite(seg).sum())
        if lo is not None and hi is not None:
            return min(1.0, n / max(1.0, (hi - lo) / self.b))
        return float(n / seg.size) if seg.size else 0.0


def _snap_tooth(g, uk, P):
    lo_, hi_ = uk - PLAN_SNAP_TOL_FRAC * P, uk + PLAN_SNAP_TOL_FRAC * P
    s = g.sl(lo_, hi_)
    seg = g.D[s]
    t = {'u_pred': uk, 'observed': False, 'u': uk, 'v': np.nan, 'amp': np.nan,
         'coverage': g.coverage(s, lo_, hi_)}
    if seg.size == 0 or not np.isfinite(seg).any() or t['coverage'] < 0.5:
        return t
    j = s.start + int(np.nanargmax(seg))
    # A real tip is a peak with data on both sides; a maximum sitting on the
    # first/last sample of the scan is just the edge cut off by the frame.
    if j <= 0 or j >= g.n - 1 or not (np.isfinite(g.D[j - 1]) and np.isfinite(g.D[j + 1])):
        return t
    fin = np.flatnonzero(np.isfinite(seg))
    if j - s.start in (fin[0], fin[-1]) and (s.start == 0 or s.stop >= g.n):
        return t
    u_t, v_t, d_t = g.U[j], g.V[j], g.D[j]
    if 0 < j < g.n - 1 and np.isfinite(g.D[j - 1]) and np.isfinite(g.D[j + 1]):
        y0, y1, y2 = g.D[j - 1], g.D[j], g.D[j + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            off = float(np.clip(0.5 * (y0 - y2) / den, -1, 1))
            u_t = g.U[j] + off * g.b
            d_t = y1 - 0.25 * (y0 - y2) * off
            if np.isfinite(g.V[j - 1]) and np.isfinite(g.V[j + 1]):
                v_t = g.V[j] - 0.25 * (g.V[j - 1] - g.V[j + 1]) * off
    sl_l = g.D[g.sl(uk - 0.7 * P, uk - 0.2 * P)]
    sl_r = g.D[g.sl(uk + 0.2 * P, uk + 0.7 * P)]
    t['amp_l'] = float(d_t - np.nanmin(sl_l)) if sl_l.size and np.isfinite(sl_l).any() else np.nan
    t['amp_r'] = float(d_t - np.nanmin(sl_r)) if sl_r.size and np.isfinite(sl_r).any() else np.nan
    if np.isfinite(t['amp_l']) and np.isfinite(t['amp_r']):
        t['amp'] = min(t['amp_l'], t['amp_r'])
    elif np.isfinite(t['amp_l']) or np.isfinite(t['amp_r']):
        # one side is past the end of the scanned data: judge from the side we have
        t['amp'] = t['amp_l'] if np.isfinite(t['amp_l']) else t['amp_r']
    t.update({'u': float(u_t), 'v': float(v_t), 'd': float(d_t)})
    return t


def _snap_lattice(g, u0, P, k0, k1):
    teeth = [dict(_snap_tooth(g, u0 + k * P, P), k=k) for k in range(k0, k1 + 1)]
    amps = np.array([t['amp'] for t in teeth if np.isfinite(t['amp']) and t['amp'] > 0])
    med = float(np.median(amps)) if amps.size else 0.0
    for t in teeth:
        t['observed'] = bool(med > 0 and np.isfinite(t['amp'])
                             and t['amp'] >= PLAN_MIN_PROM_FRAC * med)
    return teeth, med


def _valley_vertex(u, v, ua, ub, P, need_full=True):
    """
    Along-blade position of a valley = intersection of straight-line fits to its
    two flanks (the middle part of each flank, away from the rounded floor and
    tips). Unlike the lowest point, this is not pulled sideways when the two
    flanks have different slopes (worn / asymmetric teeth). None if unusable.
    """
    lo, hi = ua + 0.1 * P, ub - 0.1 * P
    ok = np.isfinite(v)
    u, v = u[ok], v[ok]
    if u.size < 20 or (need_full and (u[0] > lo or u[-1] < hi)):
        return None
    m = (u >= lo) & (u <= hi)
    su, sv = u[m], v[m]
    if su.size < 20:
        return None
    j = int(np.argmin(sv))
    vf = float(sv[j]); uf = float(su[j])
    left, right = su < uf, su > uf
    if left.sum() < 5 or right.sum() < 5:
        return None
    vt = min(float(sv[left].max()), float(sv[right].max()))
    if vt - vf <= 0:
        return None
    band = (sv > vf + 0.25 * (vt - vf)) & (sv < vf + 0.85 * (vt - vf))
    L, R = band & left, band & right
    if L.sum() < 5 or R.sum() < 5:
        return None
    aL, bL = np.polyfit(su[L], sv[L], 1)
    aR, bR = np.polyfit(su[R], sv[R], 1)
    if not (aL < 0 < aR):
        return None
    x = (bR - bL) / (aL - aR)
    return float(x) if lo < x < hi else None


def _frame_floor(fu, fv, lo, hi, P):
    """Valley floor along-position in ONE scan stop (sorted u, v samples), or None
    when this stop did not see the whole window [lo, hi]."""
    if fu.size < 20 or fu[0] > lo or fu[-1] < hi:
        return None
    i0, i1 = np.searchsorted(fu, [lo, hi])
    if i1 - i0 < 10:
        return None
    du = float(np.median(np.diff(fu[i0:i1]))) if i1 - i0 > 2 else 0.0
    if du <= 0 or (i1 - i0) < 0.8 * (hi - lo) / du:
        return None                                   # gaps in this stop's edge
    su, sv = fu[i0:i1], fv[i0:i1]
    j = int(np.argmin(sv))
    if j < 2 or j > su.size - 3:
        return None                                   # minimum at the window edge
    w = np.abs(su - su[j]) <= 0.08 * P
    if w.sum() >= 5:
        c = np.polyfit(su[w] - su[j], sv[w], 2)
        if c[0] > 0:
            x = -c[1] / (2 * c[0])
            if abs(x) <= 0.08 * P:
                return float(su[j] + x)
    return float(su[j])


def _valley_floor(g, ua, ub, P):
    """Bottom of the groove between two tips: argmin, then a local quadratic."""
    s = g.sl(ua + 0.25 * P, ub - 0.25 * P)
    seg = g.V[s]
    if seg.size < 5 or np.isfinite(seg).mean() < 0.6:
        return None
    j = s.start + int(np.nanargmin(seg))
    w = g.sl(g.U[j] - 0.08 * P, g.U[j] + 0.08 * P)
    uu, vv = g.U[w], g.V[w]
    ok = np.isfinite(vv)
    u_f, v_f = float(g.U[j]), float(g.V[j])
    if ok.sum() >= 5:
        c = np.polyfit(uu[ok] - g.U[j], vv[ok], 2)
        if c[0] > 0:
            x = -c[1] / (2 * c[0])
            if abs(x) <= 0.08 * P:
                u_f = float(g.U[j] + x)
                v_f = float(np.polyval(c, x))
    return u_f, v_f


# ── periodicity spectrum (diagnostics + pitch auto-detect) ───────────────────
SPECTRUM_RANGE_MM = (0.8, 12.0)   # tooth pitches searched when the pitch is not set


def periodicity_spectrum(U, V, lo_mm=None, hi_mm=None, n=360, win_mm=None):
    """
    How periodic the edge is at each candidate pitch (0..1, 1 = perfectly
    periodic). Same weighting as the fit: edge above a rolling median, clipped
    at 0, so flat tool parts carry no weight. Returns None without data.
    """
    lo_mm = lo_mm or SPECTRUM_RANGE_MM[0]; hi_mm = hi_mm or SPECTRUM_RANGE_MM[1]
    ok = np.isfinite(V)
    if ok.sum() < 50 or U.size < 2:
        return None
    u, v = U[ok], V[ok]
    b = float(U[1] - U[0])
    vf = np.interp(U, u, v)
    win_mm = win_mm or max(3.0, 0.6 * hi_mm)
    win = max(5, int(round(win_mm / b)) | 1)
    w = np.clip((vf - median_filter(vf, size=win, mode='nearest'))[ok], 0.0, None)
    tot = float(w.sum())
    if tot <= 0:
        return None
    Ps = np.geomspace(lo_mm, hi_mm, n)
    C = np.empty(n)
    for i0 in range(0, n, 40):
        blk = Ps[i0:i0 + 40]
        C[i0:i0 + 40] = np.abs(np.exp(2j * np.pi * np.outer(1.0 / blk, u)) @ w) / tot
    # peaks shorter than half the scanned length only
    span = float(u[-1] - u[0])
    C[Ps > 0.5 * span] = 0.0
    k = int(np.argmax(C))
    return {'period_mm': Ps, 'coherence': C, 'peak_mm': float(Ps[k]), 'peak_c': float(C[k])}


def detect_pitch(U, V):
    """Dominant tooth pitch of the edge (fundamental, not a harmonic)."""
    sp = periodicity_spectrum(U, V)
    if sp is None:
        return None, 0.0, None
    Ps, C = sp['period_mm'], sp['coherence']
    best, cb = sp['peak_mm'], sp['peak_c']
    # A sawtooth also shows up at P/2, P/3: prefer the longest period that is
    # still nearly as strong as the best peak.
    for m in (3, 2):
        cand = best * m
        if cand <= Ps[-1]:
            j = int(np.argmin(np.abs(Ps - cand)))
            lo, hi = max(0, j - 3), min(Ps.size, j + 4)
            jj = lo + int(np.argmax(C[lo:hi]))
            if C[jj] >= 0.7 * cb:
                return float(Ps[jj]), float(C[jj]), sp
    return best, cb, sp


def fit_plan(U, V, pitch_mm, target_depth_mm, frames=None, valley_offsets=None,
             offset_min_mm=None):
    """
    Whole-blade fit on the merged profile. Returns a JSON-serialisable plan.
    plan['ok'] is False with plan['message'] when the scan can't be trusted.
    pitch_mm None / 0 = not configured: the pitch is detected from the edge.
    """
    warnings = []
    target = float(target_depth_mm) if target_depth_mm is not None else None

    ok = np.isfinite(V)
    if ok.sum() < 200:
        return {'ok': False, 'message': f'too little edge data ({int(ok.sum())} samples)'}
    u, v = U[ok], V[ok]

    configured = bool(pitch_mm and pitch_mm > 0)
    if configured:
        nominal = float(pitch_mm)
    else:
        det, det_c, _sp = detect_pitch(U, V)
        if det is None or det_c < 0.15:
            return {'ok': False, 'message': 'pitch not set and no clear tooth period in the edge '
                                             f'(best {det or 0:.2f} mm, coherence {det_c:.2f})'}
        nominal = det
        warnings.append(f'pitch not set on the dashboard — detected {det:.3f} mm from the scan')

    # 1. detrend (only used to weight the periodicity search)
    base = np.poly1d(_robust_poly(u, v, 2))
    D = np.full(U.size, np.nan)
    D[ok] = V[ok] - base(U[ok])
    # The periodicity search uses the edge relative to a ROLLING MEDIAN one
    # pitch wide, not to the global trend: a tooth keeps its shape, but a flat
    # dark section (end-effector / gripper / holder at the blade ends) becomes
    # ~0 and carries no weight, however far it sticks out. With the global
    # trend a block 2.5 mm proud of the tips swamped the teeth (coherence 0.14).
    b = float(U[1] - U[0])
    vf = np.interp(U, u, v)
    win = max(5, int(round(nominal / b)) | 1)
    hp = vf - median_filter(vf, size=win, mode='nearest')
    dev = hp[ok]

    # 2. pitch + phase over the whole blade
    P, quality = _measure_pitch(u, dev, nominal)
    u0, strength = _measure_phase(u, dev, P)
    if quality < 0.15:
        msg = f'edge is not periodic at the {"configured" if configured else "detected"} pitch ' \
              f'{nominal:.2f} mm (coherence {quality:.2f})'
        det, det_c, _sp = detect_pitch(U, V)
        if det is not None and det_c >= 0.15 and abs(det / nominal - 1) > 0.1:
            msg += f' — the edge repeats every {det:.2f} mm (coherence {det_c:.2f}): ' \
                   f'check the pitch setting / px per mm'
        return {'ok': False, 'message': msg, 'pitch_nominal_mm': nominal}

    g = _Grid(U, V, D)
    k0 = int(math.floor((U[0] - u0) / P)) - 1
    k1 = int(math.ceil((U[-1] - u0) / P)) + 1

    # 3. snap, then refine pitch/phase by regression on the observed tips, snap again
    teeth, _ = _snap_lattice(g, u0, P, k0, k1)
    for _ in range(2):
        obs = [t for t in teeth if t['observed']]
        if len(obs) < PLAN_MIN_TEETH:
            break
        ks = np.array([t['k'] for t in obs], float)
        us = np.array([t['u'] for t in obs], float)
        m = np.ones(ks.size, dtype=bool)
        for _i in range(3):
            c = np.polyfit(ks[m], us[m], 1)
            r = us - np.polyval(c, ks)
            s = max(1.4826 * np.median(np.abs(r[m] - np.median(r[m]))), 0.01 * P)
            m = np.abs(r) < 3 * s
            if m.sum() < PLAN_MIN_TEETH:
                m[:] = True
                break
        P, u0 = float(c[0]), float(c[1])
        teeth, _ = _snap_lattice(g, u0, P, k0, k1)

    obs = [t for t in teeth if t['observed']]
    if len(obs) < PLAN_MIN_TEETH:
        return {'ok': False, 'message': f'only {len(obs)} teeth found'}
    ratio = P / nominal
    if abs(ratio - 1.0) > PLAN_PITCH_TOLERANCE:
        return {'ok': False, 'pitch_nominal_mm': nominal,
                'message': f'pitch mismatch: measured {P:.3f} mm vs configured '
                                         f'{nominal:.3f} mm — wrong blade/config or bad px/mm'}

    k_first = min(t['k'] for t in obs)
    k_last = max(t['k'] for t in obs)
    teeth = [t for t in teeth if k_first <= t['k'] <= k_last]
    for t in teeth:
        t['n'] = int(t['k'] - k_first + 1)        # 1 = tooth furthest from the grinder
    # The end teeth have no groove on their outer side (spine / shoulder), so
    # judge their height from the inner groove only.
    for t, side in ((teeth[0], 'amp_r'), (teeth[-1], 'amp_l')):
        if np.isfinite(t.get(side, np.nan)):
            t['amp'] = t[side]

    # 4. straight tip line through the full-height tips (robust)
    amps = np.array([t['amp'] for t in obs])
    med_amp = float(np.median(amps))
    full = [t for t in obs if t['amp'] >= PLAN_FULL_HEIGHT_FRAC * med_amp]
    if len(full) < 3:
        full = obs
    fu = np.array([t['u'] for t in full]); fv = np.array([t['v'] for t in full])
    if PLAN_TIP_LINE_DEGREE <= 1:
        sl, ic, _lo, _hi = theilslopes(fv, fu)
        tip_coeffs = [float(sl), float(ic)]
    else:
        tip_coeffs = [float(x) for x in _robust_poly(fu, fv, int(PLAN_TIP_LINE_DEGREE))]
    tip = np.poly1d(tip_coeffs)

    # 5. valleys between consecutive teeth in the serrated range
    by_k = {t['k']: t for t in teeth}
    floors, windows = {}, {}
    for k in range(k_first, k_last):
        ta, tb = by_k[k], by_k[k + 1]
        ua = ta['u'] if ta['observed'] else u0 + k * P
        ub = tb['u'] if tb['observed'] else u0 + (k + 1) * P
        floors[k] = _valley_floor(g, ua, ub, P)
        windows[k] = (ua + 0.25 * P, ub - 0.25 * P)
    offs = np.array([floors[k][0] - (u0 + (k + 0.5) * P) for k in floors if floors[k] is not None])
    valley_offset = 0.0
    if offs.size:
        med = float(np.median(offs))
        mad = float(np.median(np.abs(offs - med))) * 1.4826 + 1e-6
        keep = offs[np.abs(offs - med) <= max(3 * mad, 0.01 * P)]
        valley_offset = float(np.median(keep)) if keep.size else med
    # Per-valley spacing correction. Each valley is located by its flank
    # intersection, relative to the TYPICAL valley (median), so only valleys that
    # sit differently from their neighbours are moved.
    use_offsets = (PLAN_VALLEY_OFFSETS if valley_offsets is None else bool(valley_offsets)) \
        and PLAN_VALLEY_U == 'lattice'
    off_min = PLAN_OFFSET_MIN_MM if offset_min_mm is None else float(offset_min_mm)
    fr_list = [(np.asarray(fu, float), np.asarray(fv, float)) for fu, fv in (frames or [])
               if len(fu) >= 20]
    vert = {}
    if use_offsets:
        for k in floors:
            if floors[k] is None:
                continue
            ua_, ub_ = windows[k][0] - 0.25 * P, windows[k][1] + 0.25 * P
            sl_ = g.sl(ua_, ub_)
            x = _valley_vertex(g.U[sl_], g.V[sl_], ua_, ub_, P, need_full=False)
            if x is not None:
                vert[k] = x - (u0 + (k + 0.5) * P)          # vertex relative to the lattice
    dv_all = np.array(list(vert.values()))
    base = float(np.median(dv_all)) if dv_all.size else 0.0
    resid = dv_all - base
    noise = 1.4826 * float(np.median(np.abs(resid - np.median(resid)))) if resid.size else 0.0
    off_thr = max(off_min, 3.0 * noise)
    off_stats = {'applied': 0, 'unverified': 0, 'disagree': 0, 'too_large': 0,
                 'max_mm': 0.0, 'threshold_mm': round(off_thr, 4), 'noise_mm': round(noise, 4),
                 'enabled': bool(use_offsets)}

    valleys = []
    for k in range(k_first, k_last):
        ta, tb = by_k[k], by_k[k + 1]
        fl = floors[k]
        u_ideal = u0 + (k + 0.5) * P
        if PLAN_VALLEY_U == 'lattice':
            u_ideal += valley_offset
        u_lattice = u_ideal
        off_info = None
        if use_offsets and k in vert and abs(vert[k] - base) > off_thr:
            ua_, ub_ = windows[k][0] - 0.25 * P, windows[k][1] + 0.25 * P
            lat0 = u0 + (k + 0.5) * P + base             # where a typical valley's vertex sits
            views = [x for x in (_valley_vertex(fu, fv, ua_, ub_, P) for fu, fv in fr_list)
                     if x is not None]
            views = [x - lat0 for x in views]
            off_info = {'views': len(views),
                        'spread_mm': round(max(views) - min(views), 4) if len(views) > 1 else None,
                        'merged_shift_mm': round(vert[k] - base, 4)}
            if len(views) < PLAN_OFFSET_MIN_VIEWS:
                off_info['result'] = 'unverified'
                off_stats['unverified'] += 1
            elif off_info['spread_mm'] > PLAN_OFFSET_VIEW_TOL_MM:
                off_info['result'] = 'stops-disagree'
                off_stats['disagree'] += 1
            else:
                shift = float(np.median(views))
                off_info['shift_mm'] = round(shift, 4)
                if abs(shift) <= off_thr:
                    off_info = None                       # stops say it is on the lattice
                elif abs(shift) > PLAN_OFFSET_MAX_FRAC * P:
                    off_info['result'] = 'too-large'
                    off_stats['too_large'] += 1
                else:
                    off_info['result'] = 'applied'
                    u_ideal = u_lattice + shift
                    off_stats['applied'] += 1
                    off_stats['max_mm'] = max(off_stats['max_mm'], round(abs(shift), 4))
        val = {'k': int(k), 'u_ideal': u_ideal, 'u_lattice': u_lattice, 'flags': []}
        if off_info is not None:
            val['offset'] = off_info
            val['offset_mm'] = off_info.get('shift_mm', 0.0) if off_info['result'] == 'applied' else 0.0
            val['flags'].append({'applied': 'offset', 'unverified': 'offset-unverified',
                                 'stops-disagree': 'offset-disagree',
                                 'too-large': 'irregular'}[off_info['result']])
        if fl is None:
            val.update({'u': u_ideal, 'u_floor': None, 'v_floor': None,
                        'current_depth': None, 'removal': None, 'grind': False})
            val['flags'].append('no-data')
            valleys.append(val)
            continue
        u_f, v_f = fl
        u_t = u_f if PLAN_VALLEY_U == 'measured' else u_ideal
        cur = float(tip(u_f) - v_f)
        val.update({'u': float(u_t), 'u_floor': float(u_f), 'v_floor': float(v_f),
                    'v_tip': float(tip(u_t)), 'current_depth': cur,
                    'grind': not (off_info and off_info['result'] == 'too-large')})
        if not ta['observed'] or not tb['observed']:
            val['flags'].append('beside-missing-tooth')
        if target is not None:
            rem = target - cur
            val['removal'] = float(rem)
            if rem > PLAN_MAX_REMOVAL_MM:
                val['flags'].append('heavy')
            if rem < -PLAN_OVERDEEP_TOL_MM:
                val['flags'].append('over-deep')
        else:
            val['removal'] = None
        valleys.append(val)

    good = [vl for vl in valleys if vl['current_depth'] is not None]
    if not good:
        return {'ok': False, 'message': 'no valley floors could be measured'}
    depth_med = float(np.median([vl['current_depth'] for vl in good]))

    # 6. tooth classification against the robust geometry
    res = np.array([t['v'] - tip(t['u']) for t in obs])
    mad = float(np.median(np.abs(res - np.median(res)))) if res.size else 0.0
    bent_lim = max(PLAN_BENT_FRAC * depth_med, 3 * 1.4826 * mad)
    counts = {'ok': 0, 'bent': 0, 'worn': 0, 'missing': 0}
    for t in teeth:
        t['resid'] = float(t['v'] - tip(t['u'])) if t['observed'] else None
        if not t['observed']:
            t['status'] = 'MISSING'
        elif t['amp'] < PLAN_WORN_FRAC * med_amp:
            t['status'] = 'WORN'
        elif abs(t['resid']) > bent_lim:
            t['status'] = 'BENT'
        else:
            t['status'] = 'OK'
        counts[t['status'].lower()] += 1

    # 7. straightness before / after
    stats = {'teeth': len(teeth), 'valleys': len(valleys), 'valleys_grindable': len(good),
             'damage': counts, 'depth_median_mm': round(depth_med, 4),
             'depth_min_mm': round(min(vl['current_depth'] for vl in good), 4),
             'depth_max_mm': round(max(vl['current_depth'] for vl in good), 4),
             'tip_resid_rms_mm': round(float(np.sqrt(np.mean(res ** 2))), 4) if res.size else None,
             'tip_slope_mm_per_100mm': round(100.0 * tip_coeffs[-2], 4) if len(tip_coeffs) >= 2 else 0.0}
    uf = np.array([vl['u_floor'] for vl in good]); vf = np.array([vl['v_floor'] for vl in good])
    if uf.size >= 3:
        s2, i2, _a, _b = theilslopes(vf, uf)
        rf = vf - (s2 * uf + i2)
        stats['floor_before_rms_mm'] = round(float(np.sqrt(np.mean(rf ** 2))), 4)
        stats['floor_before_pp_mm'] = round(float(rf.max() - rf.min()), 4)
    if target is not None:
        cur = np.array([vl['current_depth'] for vl in good])
        after = np.minimum(0.0, target - cur)          # only over-deep valleys stay off-line
        stats['floor_after_rms_mm'] = round(float(np.sqrt(np.mean(after ** 2))), 4)
        stats['floor_after_pp_mm'] = round(float(after.max() - after.min()), 4)
        stats['removal_max_mm'] = round(float(np.max(target - cur)), 4)
        stats['removal_mean_mm'] = round(float(np.mean(target - cur)), 4)
        stats['heavy'] = sum('heavy' in vl['flags'] for vl in valleys)
        stats['over_deep'] = sum('over-deep' in vl['flags'] for vl in valleys)
        if stats['heavy']:
            warnings.append(f"{stats['heavy']} valley(s) need > {PLAN_MAX_REMOVAL_MM} mm removal")
        if stats['over_deep']:
            warnings.append(f"{stats['over_deep']} valley(s) are already deeper than target")
    # Something dark at or above the tip line right next to the first/last tooth
    # (gripper, end-effector, holder): teeth hidden under it are NOT planned.
    tu_first = min(t['u'] for t in obs); tu_last = max(t['u'] for t in obs)
    for name, lo_, hi_, tu in (('far', tu_first - 3 * P, tu_first - 0.75 * P, tu_first),
                               ('grinder', tu_last + 0.75 * P, tu_last + 3 * P, tu_last)):
        seg = V[g.sl(lo_, hi_)]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 10 and float(np.median(seg)) > float(tip(tu)) - 0.1:
            warnings.append(f'dark section at/above the tip line next to the {name}-end tooth '
                            f'(tool part?) — any teeth under it are not ground')
            stats[f'blocked_{name}_end'] = True
    stats['valley_offsets'] = off_stats
    if off_stats['applied']:
        warnings.append(f"spacing correction: {off_stats['applied']} valley(s) off the regular pitch "
                        f"are ground at their measured position (largest {off_stats['max_mm']:.3f} mm, "
                        f"confirmed by >= {PLAN_OFFSET_MIN_VIEWS} scan stops)")
    if off_stats['too_large']:
        warnings.append(f"{off_stats['too_large']} valley(s) sit more than "
                        f"{PLAN_OFFSET_MAX_FRAC:.0%} of a pitch off the regular spacing — NOT ground (damage?)")
    if off_stats['disagree']:
        warnings.append(f"{off_stats['disagree']} valley(s) look shifted, but the scan stops disagree "
                        f"by > {PLAN_OFFSET_VIEW_TOL_MM*1000:.0f} µm — not corrected (lens distortion / "
                        f"camera angle?)")
    if off_stats['unverified']:
        warnings.append(f"{off_stats['unverified']} valley(s) look shifted but were seen by fewer than "
                        f"{PLAN_OFFSET_MIN_VIEWS} scan stops — not corrected (use a smaller scan step)")
    if counts['bent'] or counts['worn'] or counts['missing']:
        warnings.append(f"damaged teeth: bent {counts['bent']}, worn {counts['worn']}, "
                        f"missing {counts['missing']}")
    if abs(ratio - 1.0) > 0.03:
        warnings.append(f"measured pitch {P:.3f} mm is {100 * (ratio - 1):+.1f}% off "
                        f"configured — check px/mm")

    for i, vl in enumerate(valleys):
        vl['i'] = i
        vl['between'] = f"{vl['k'] - k_first + 1}-{vl['k'] - k_first + 2}"
    return {
        'ok': True, 'message': f'{len(good)} valleys planned over {len(teeth)} teeth',
        'pitch_mm': P, 'pitch_nominal_mm': nominal, 'pitch_quality': round(quality, 3),
        'phase_strength': round(strength, 3), 'u0': u0,
        'valley_offset_mm': round(valley_offset, 4),
        'tip_line': {'coeffs': tip_coeffs, 'degree': len(tip_coeffs) - 1},
        'target_depth_mm': target, 'teeth': [_clean(t) for t in teeth],
        'valleys': [_clean(vl) for vl in valleys], 'stats': stats, 'warnings': warnings,
        'u_range': [float(U[0]), float(U[-1])],
    }


def auto_target(valleys, min_cut_mm):
    """
    Target depth = deepest valley + min_cut, rounded UP to the 0.01 mm register
    resolution. Valleys beside a missing tooth and valleys much deeper than the
    rest (damage) are left out of "deepest". Returns (target, info) or (None, info).
    """
    cand = [v for v in valleys if v.get('grind') and v.get('current_depth') is not None]
    use = [v for v in cand if 'beside-missing-tooth' not in v.get('flags', [])]
    if len(use) < 3:
        use = cand
    if not use:
        return None, {'message': 'no measurable valleys for an auto target'}
    d = np.array([v['current_depth'] for v in use], dtype=float)
    med = float(np.median(d))
    mad = 1.4826 * float(np.median(np.abs(d - med)))
    lim = med + max(4.0 * mad, PLAN_AUTO_OUTLIER_MM)
    keep = d <= lim
    excluded = [{'between': v.get('between'), 'depth_mm': round(float(x), 3)}
                for v, x in zip(use, d) if x > lim]
    deepest_i = int(np.argmax(np.where(keep, d, -np.inf)))
    deepest = float(d[deepest_i])
    target = math.ceil((deepest + float(min_cut_mm)) * 100.0 - 1e-6) / 100.0
    return target, {'deepest_mm': round(deepest, 4), 'deepest_valley': use[deepest_i].get('between'),
                    'min_cut_mm': float(min_cut_mm), 'median_mm': round(med, 4),
                    'outlier_limit_mm': round(lim, 4), 'excluded': excluded}


def plan_blade(U, V, pitch_mm, fixed_depth_mm, depth_mode='fixed', min_cut_mm=0.05,
               max_depth_mm=None, frames=None, valley_offsets=None, offset_min_mm=None):
    """
    fit_plan + the depth target.
      depth_mode 'fixed' : target = fixed_depth_mm (REG 131 from the configuration)
      depth_mode 'auto'  : target = deepest valley + min_cut_mm, so EVERY valley gets
                           at least min_cut and all floors end on one straight line.
                           Refused (ok False) if it would exceed max_depth_mm.
    """
    kw = {'frames': frames, 'valley_offsets': valley_offsets, 'offset_min_mm': offset_min_mm}
    if depth_mode != 'auto':
        plan = fit_plan(U, V, pitch_mm, fixed_depth_mm, **kw)
        if plan.get('ok'):
            plan['depth_mode'] = 'fixed'
        return plan
    base = fit_plan(U, V, pitch_mm, None, **kw)
    if not base.get('ok'):
        return base
    target, info = auto_target(base['valleys'], min_cut_mm)
    if target is None:
        return {'ok': False, 'message': info['message']}
    if max_depth_mm and target > float(max_depth_mm) + 1e-9:
        return {'ok': False, 'pitch_nominal_mm': base.get('pitch_nominal_mm'),
                'message': f"auto target {target:.2f} mm (deepest valley {info['deepest_valley']} "
                           f"{info['deepest_mm']:.3f} + min cut {min_cut_mm:.2f}) exceeds the max depth "
                           f"{float(max_depth_mm):.2f} mm — blade not ground"}
    plan = fit_plan(U, V, pitch_mm if pitch_mm else base['pitch_nominal_mm'], target, **kw)
    if not plan.get('ok'):
        return plan
    info['max_depth_mm'] = float(max_depth_mm) if max_depth_mm else None
    plan['depth_mode'] = 'auto'
    plan['auto_target'] = info
    plan['warnings'] = [w for w in plan['warnings'] if 'pitch not set' not in w] + \
        [w for w in base['warnings'] if 'pitch not set' in w]
    plan['warnings'].insert(0, f"auto target {target:.2f} mm = deepest valley {info['deepest_valley']} "
                               f"({info['deepest_mm']:.3f} mm) + min cut {float(min_cut_mm):.2f} mm")
    if info['excluded']:
        ex = ', '.join(f"{e['between']} ({e['depth_mm']:.2f} mm)" for e in info['excluded'][:6])
        plan['warnings'].insert(1, f"{len(info['excluded'])} valley(s) much deeper than the rest left out of "
                                   f"the auto target and NOT ground (damage?): {ex}")
    plan['warnings'] = [w for w in plan['warnings']
                        if not (w.endswith('already deeper than target') and
                                plan['stats'].get('over_deep', 0) == len(info['excluded']))]
    return plan


def _clean(d):
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, float)):
            out[k] = None if not np.isfinite(v) else round(float(v), 5)
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.bool_,)):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


# ══════════════════════════════════════════════════════════════════════════════
# EXECUTION — plan + current robot position -> the same registers as today
# ══════════════════════════════════════════════════════════════════════════════
def next_move(plan, calib, grinder_px, pos_xy, first=False):
    """
    Pick the next valley ahead of the grinder from the CURRENT robot position.
    Stateless on purpose: if the robot rejected a move and did not advance, the
    same valley is offered again; after a cut it moves on by itself.

    Returns dict with x_mm (along, REG 134), y_mm (lateral to the tip line,
    REG 135), depth_mm (current groove depth, REG 143) — same meaning as the
    live detector — or {'done': True} / {'error': ...}.
    """
    if not plan or not plan.get('ok'):
        return {'error': 'no valid plan'}
    Xr, Yr = float(pos_xy[0]), float(pos_xy[1])
    Ga, Gb = calib.img_to_cam(grinder_px[0], grinder_px[1])
    Ga, Gb = float(Ga), float(Gb)
    P = float(plan['pitch_mm'])
    tip = np.poly1d(plan['tip_line']['coeffs'])
    min_adv = PLAN_MIN_ADVANCE_FRAC * P
    ahead = []
    for vl in plan['valleys']:
        if not vl.get('grind'):
            continue
        xt = Ga - vl['u']
        if xt >= Xr + min_adv:
            ahead.append((xt, vl))
    total = sum(1 for vl in plan['valleys'] if vl.get('grind'))
    if not ahead:
        return {'done': True, 'total': total}
    xt, vl = min(ahead, key=lambda a: a[0])
    x_mm = xt - Xr
    y_mm = Gb - float(tip(vl['u'])) - Yr
    lim = PLAN_MAX_FIRST_MOVE_MM if first else PLAN_MAX_STEP_FRAC * P
    if not (0.0 < x_mm <= lim):
        return {'error': f'along-blade move {x_mm:.2f} mm outside (0, {lim:.2f}] — '
                         f'robot position and plan disagree'}
    if not (0.0 < y_mm < PLAN_MAX_LATERAL_MM):
        return {'error': f'lateral move {y_mm:.2f} mm outside (0, {PLAN_MAX_LATERAL_MM}) — '
                         f'check grinder tip / calibration'}
    return {'x_mm': x_mm, 'y_mm': y_mm, 'depth_mm': vl['current_depth'],
            'removal_mm': vl.get('removal'), 'valley': vl, 'index': vl['i'],
            'done_count': total - len(ahead), 'total': total, 'remaining': len(ahead),
            'grinder_cam': (Ga, Gb)}


def project_to_image(calib, pos_xy, u, v):
    """Blade (U, V) mm -> image px at the given robot position (for overlays)."""
    a = np.asarray(u, float) + float(pos_xy[0])
    b = np.asarray(v, float) + float(pos_xy[1])
    return calib.cam_to_img(a, b)


def profile_for_plot(U, V, max_pts=3000):
    """Min/max decimation so every tooth survives the downsample."""
    ok = np.isfinite(V)
    u, v = U[ok], V[ok]
    if u.size <= max_pts:
        return [round(float(x), 4) for x in u], [round(float(y), 4) for y in v]
    n = max_pts // 2
    edges = np.linspace(0, u.size, n + 1).astype(int)
    ou, ov = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        seg = v[a:b]
        i_min, i_max = a + int(np.argmin(seg)), a + int(np.argmax(seg))
        for i in sorted((i_min, i_max)):
            ou.append(round(float(u[i]), 4)); ov.append(round(float(v[i]), 4))
    return ou, ov