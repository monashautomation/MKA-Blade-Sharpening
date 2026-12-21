# """
# Standalone Flask Backend for Robot Control Dashboard
# Blade grinder system – updated Modbus loop structure:

#   PC writes X/Y + status  →  START=1
#   Robot moves              →  sets GRINDER_READY=1
#   PC detects (camera on)   →  writes new X/Y, sends GRIND_START=1
#   Robot grinds, resets     →  GRIND_START=0  (ready for next cut)
#   Repeat per tooth

#   REG 141 = TEETH_INSPECT : Robot sets 1 to start calibration, 0 to stop.
#   REG 142 = ROBOT_ANGLE   : Robot continuously writes current blade angle (×10, signed).
#   While REG 141 = 1 the system records (angle, depth, pitch) only when
#   REG 142 changes by ≥ 0.1° — no duplicate samples at the same angle.
#   On falling edge (1→0) results are finalised; dashboard shows the
#   angle and pitch at the maximum-depth point.

# PERFORMANCE NOTES (Windows):
#   * The PySpin System + CameraList are now initialised ONCE and kept alive for
#     the whole process. Camera switches only DeInit/Init the camera itself —
#     no more 40 s Spinnaker re-discovery on every switch.
#   * debug_valid_mask.png write is disabled (DEBUG_SAVE_MASK flag).
#   * werkzeug per-request logging silenced, debug=False, threaded=True.
# """

# from flask import Flask, request, jsonify, Response
# from flask_cors import CORS
# from pymodbus.client import ModbusTcpClient
# import PySpin
# import cv2
# import numpy as np
# from scipy import ndimage
# from threading import Lock, Thread
# import time
# import atexit
# from dataclasses import dataclass
# from typing import List, Tuple

# from sine_fit_core import apply_sine_correction, draw_sine_overlay

# app = Flask(__name__)
# CORS(app)

# # ══════════════════════════════════════════════════════════════════════════════
# # ONE CONTROLLER, MANY VIEWERS
# # ------------------------------------------------------------------------------
# # Exactly one browser ("the controller") may perform actions that change the
# # machine (connect, config, start/stop, grind, camera, calibration, etc.).
# # Everyone else is a read-only VIEWER: they see the live camera + status but
# # their control actions are rejected with HTTP 423.
# #
# # EXCEPTION: EMERGENCY STOP (/api/estop) is allowed from ANY device, always.
# #
# # Enforcement is a single before_request hook keyed on the URL path, so no
# # individual route needs to change. The controller proves identity with an
# # opaque token (X-Control-Token header). A heartbeat keeps the lock alive;
# # if the controller's tab closes or freezes, the lock auto-frees after
# # CONTROL_TIMEOUT so the machine can't get stuck view-only forever.
# # ══════════════════════════════════════════════════════════════════════════════
# import uuid as _uuid
# import hmac as _hmac
# import os as _os
# control_lock  = Lock()
# control_state = {'token': None, 'name': None, 'last_heartbeat': 0.0}
# CONTROL_TIMEOUT = 15.0   # seconds without a heartbeat before control auto-releases

# # Control PIN — required to TAKE control (and to force a takeover). The current
# # holder refreshing its own lock does NOT need it. Set it by creating a file
# # named control_pin.txt next to this script; otherwise the default below is used.
# CONTROL_PIN = '2468'
# _pin_file = 'control_pin.txt'
# if _os.path.exists(_pin_file):
#     try:
#         _p = open(_pin_file).read().strip()
#         if _p:
#             CONTROL_PIN = _p
#             print(f"🔐 Control PIN loaded from {_pin_file}")
#     except Exception as _e:
#         print(f"⚠ Could not read {_pin_file}: {_e} — using default PIN")
# else:
#     print(f"🔐 Using DEFAULT control PIN. Create {_pin_file} with your own PIN to change it.")

# def _check_pin(pin):
#     # constant-time compare so the PIN can't be guessed by timing
#     return _hmac.compare_digest(str(pin), str(CONTROL_PIN))

# # POST paths that a viewer IS allowed to hit (everything else POST is gated)
# CONTROL_EXEMPT_PATHS = {
#     '/api/estop',              # EMERGENCY STOP — always allowed, any device
#     '/api/control/acquire',
#     '/api/control/release',
#     '/api/control/heartbeat',
#     '/api/control/status',
# }

# def _controller_active():
#     """True if someone currently holds control and their heartbeat is fresh."""
#     return (control_state['token'] is not None
#             and (time.time() - control_state['last_heartbeat']) < CONTROL_TIMEOUT)

# def _path_needs_control(path, method):
#     # Only mutating actions are gated. GET/HEAD/OPTIONS (status, camera frame,
#     # register reads, etc.) are always open so viewers can watch everything.
#     if method != 'POST':
#         return False
#     if not path.startswith('/api/'):
#         return False
#     if path in CONTROL_EXEMPT_PATHS:
#         return False
#     return True

# @app.before_request
# def _enforce_single_controller():
#     from flask import request
#     if not _path_needs_control(request.path, request.method):
#         return  # not a gated action → let it through
#     token = request.headers.get('X-Control-Token', '')
#     with control_lock:
#         if not _controller_active():
#             return jsonify({'success': False, 'control_error': True,
#                             'message': 'No device has taken control yet. '
#                                        'Click “Take Control” first.'}), 423
#         if token != control_state['token']:
#             return jsonify({'success': False, 'control_error': True,
#                             'message': f"View-only mode — {control_state['name']} "
#                                        f"currently has control."}), 423
#     # token matches active controller → allowed to proceed

# @app.route('/api/control/status', methods=['GET'])
# def control_status():
#     from flask import request
#     token = request.headers.get('X-Control-Token', '') or request.args.get('token', '')
#     with control_lock:
#         active = _controller_active()
#         return jsonify({
#             'success': True,
#             'has_controller': active,
#             'controller_name': control_state['name'] if active else None,
#             'you_are_controller': bool(active and token and token == control_state['token']),
#             'timeout_s': CONTROL_TIMEOUT,
#         })

# @app.route('/api/control/acquire', methods=['POST'])
# def control_acquire():
#     from flask import request
#     data  = request.json or {}
#     name  = (str(data.get('name') or 'Operator')).strip()[:40] or 'Operator'
#     force = bool(data.get('force', False))
#     pin   = data.get('pin', '')
#     hdr_token = request.headers.get('X-Control-Token', '')
#     with control_lock:
#         active = _controller_active()
#         # Current holder refreshing its own lock (heartbeat / rename) → no PIN.
#         if active and hdr_token and hdr_token == control_state['token']:
#             control_state['last_heartbeat'] = time.time()
#             if name:
#                 control_state['name'] = name
#             return jsonify({'success': True, 'token': hdr_token,
#                             'name': control_state['name'], 'reacquired': True})
#         # Any real take-over of control requires the PIN.
#         if not _check_pin(pin):
#             return jsonify({'success': False, 'pin_error': True,
#                             'message': 'Incorrect control PIN.'}), 403
#         if active and not force:
#             return jsonify({'success': False, 'control_error': True,
#                             'held_by': control_state['name'],
#                             'message': f"{control_state['name']} currently has control."}), 409
#         # PIN OK and (free, expired, or forced) → grant a fresh token.
#         new_token = _uuid.uuid4().hex
#         control_state['token'] = new_token
#         control_state['name']  = name
#         control_state['last_heartbeat'] = time.time()
#         print(f"🕹  Control acquired by '{name}'"
#               f"{' (FORCED takeover)' if (active and force) else ''}")
#         return jsonify({'success': True, 'token': new_token, 'name': name,
#                         'forced': bool(active and force)})

# @app.route('/api/control/heartbeat', methods=['POST'])
# def control_heartbeat():
#     from flask import request
#     token = request.headers.get('X-Control-Token', '') or (request.json or {}).get('token', '')
#     with control_lock:
#         if _controller_active() and token == control_state['token']:
#             control_state['last_heartbeat'] = time.time()
#             return jsonify({'success': True, 'you_are_controller': True})
#         active = _controller_active()
#         return jsonify({'success': True, 'you_are_controller': False,
#                         'has_controller': active,
#                         'controller_name': control_state['name'] if active else None})

# @app.route('/api/control/release', methods=['POST'])
# def control_release():
#     from flask import request
#     # Accept token via header, ?token= (for navigator.sendBeacon), or JSON body.
#     token = (request.headers.get('X-Control-Token', '')
#              or request.args.get('token', '')
#              or (request.get_json(silent=True) or {}).get('token', ''))
#     with control_lock:
#         if control_state['token'] is not None and token == control_state['token']:
#             print(f"🕹  Control released by '{control_state['name']}'")
#             control_state['token'] = None
#             control_state['name']  = None
#             control_state['last_heartbeat'] = 0.0
#             return jsonify({'success': True, 'released': True})
#         return jsonify({'success': True, 'released': False})

# # ── Debug flags ───────────────────────────────────────────────────────────────
# DEBUG_SAVE_MASK = False   # True → write debug_valid_mask.png on every analysis (SLOW on Windows)

# # ── Grinder detection tuning ──────────────────────────────────────────────────
# # Search area for the grinder's left edge. The scan starts to the RIGHT of the
# # blade's actual right edge (+ GRINDER_GAP_FRAC) and covers rows from
# # GRINDER_SCAN_TOP_FRAC*h down to GRINDER_SCAN_BOT_FRAC*h.
# GRINDER_SCAN_TOP_FRAC = 1.0 / 3.0   # top of scan band (fraction of image height)
# GRINDER_SCAN_BOT_FRAC = 1.0         # bottom of scan band
# GRINDER_GAP_FRAC      = 0.02        # gap right of the blade edge (fraction of width)
# GRINDER_MIN_DARK_PX   = 5           # min dark pixels in a row to count as grinder
# BLADE_LIMIT_FRAC      = 0.45        # blade lives in the left N of the frame

# # Threshold for "grinder dark". 'otsu' self-calibrates on the scan region and is
# # strongly recommended: the grinder is near-black (~18 grey) while the background
# # is ~150-190 WITH a top-to-bottom gradient, so any fixed fraction of a
# # background mean sampled at the top can fall below the background at the bottom
# # and make the scan return vignette contours instead of the grinder.
# # Set to a number (e.g. 100) to force an absolute grey level instead.
# GRINDER_THRESH_MODE = 'otsu'        # 'otsu' | <int absolute grey level>

# # A real V-grinder has a known included angle. If the fitted V is outside this
# # range the fit is not a grinder (glare, blade, empty frame) → report no tip
# # rather than silently handing the robot a bogus coordinate.
# GRINDER_ANGLE_MIN = 75.0
# GRINDER_ANGLE_MAX = 105.0
# # If the V-fit fails, fall back to the leftmost dark pixel (the ROUNDED NOSE,
# # ~12 px / 0.16 mm right of the true vertex)? False = safer: report no tip.
# GRINDER_ALLOW_NOSE_FALLBACK = False

# # ── Global state ──────────────────────────────────────────────────────────────
# modbus_client    = None
# client_connected = False

# pyspin_system   = None   # kept alive for the whole process (see _get_pyspin_system)
# pyspin_cam      = None
# pyspin_cam_list = None   # kept alive for the whole process
# camera_lock     = Lock()
# camera_active   = False
# camera_thread   = None
# last_frame      = None
# camera_config   = {'frame_rate': 30.0 }

# blade_analyzer        = None
# last_detection_result = None
# last_sine_overlay     = None   # {'apexes','valleys','info'} from last successful sine fit (for live overlay)
# last_overlay_pts      = None   # NoSine build: {'apexes','valleys'} deduped tops + candidate valleys for overlay
# sine_overlay_enabled  = False  # toggled by the dashboard overlay selector ('sine' mode); hides the live envelope otherwise
# live_sine_overlay     = None   # {'apexes','valleys','info','t'} fresh per-frame fit cached by /teeth_profiles for the live feed
# detection_enabled     = False
# pixels_per_mm           = 76.812
# pitch_mm                = 0.0    # 0.0 = disabled; set from dashboard
# grinder_positions_file  = 'grinder_positions.json'   # was grinder_position.json (singular)
# stored_grinder_tips     = {}                         # {grinder_id: (x, y)}

# # Camera-per-grinder mapping. Edit camera_serials.json after first run to assign
# # FLIR serial numbers to each grinder. Empty string = fall back to index (gid-1).
# camera_serials_file = 'camera_serials.json'
# CAMERA_SERIALS      = {1: '', 2: ''}
# current_grinder_id  = 1

# # ── Inspection state ──────────────────────────────────────────────────────────
# inspection_active       = False
# inspection_thread       = None
# last_inspection_summary = None
# last_teeth_inspect_reg  = False
# last_robot_angle        = 0.0

# # ── Post-cut depth validation ─────────────────────────────────────────────────
# last_grind_depth_mm     = None   # pre-cut groove depth (depth sent with last GRIND_START)
# last_commanded_depth_mm = None   # commanded depth from last config (REG 131)
# last_post_cut_result    = None   # last post-cut measurement (for dashboard + REG 150)




# # ── Grinder position persistence ──────────────────────────────────────────────
# def load_grinder_positions():
#     """Load per-grinder tip positions. Migrates old single-file format if found."""
#     global stored_grinder_tips
#     import os, json
#     if os.path.exists(grinder_positions_file):
#         try:
#             with open(grinder_positions_file, 'r') as f:
#                 data = json.load(f)
#                 stored_grinder_tips = {int(k): tuple(v) for k, v in data.items()}
#                 print(f"✓ Loaded grinder positions: {stored_grinder_tips}")
#         except Exception as e:
#             print(f"⚠ Could not load grinder positions: {e}")
#             stored_grinder_tips = {}
#     elif os.path.exists('grinder_position.json'):
#         # Migrate old single-position file → grinder 1
#         try:
#             with open('grinder_position.json', 'r') as f:
#                 data = json.load(f)
#                 stored_grinder_tips = {1: tuple(data['grinder_tip'])}
#                 print(f"✓ Migrated old grinder position → grinder 1: {stored_grinder_tips[1]}")
#                 save_grinder_positions()
#         except Exception as e:
#             print(f"⚠ Migration failed: {e}")
#             stored_grinder_tips = {}
#     else:
#         stored_grinder_tips = {}


# def save_grinder_positions():
#     import json
#     try:
#         data = {str(k): [int(v[0]), int(v[1])] for k, v in stored_grinder_tips.items()}
#         with open(grinder_positions_file, 'w') as f:
#             json.dump(data, f, indent=4)
#         print(f"✓ Saved grinder positions: {stored_grinder_tips}")
#     except Exception as e:
#         print(f"⚠ Could not save grinder positions: {e}")


# def get_current_grinder_tip():
#     return stored_grinder_tips.get(current_grinder_id)


# def set_current_grinder_tip(tip):
#     stored_grinder_tips[current_grinder_id] = (int(tip[0]), int(tip[1]))
#     save_grinder_positions()


# def load_camera_serials():
#     global CAMERA_SERIALS
#     import os, json
#     if os.path.exists(camera_serials_file):
#         try:
#             with open(camera_serials_file, 'r') as f:
#                 data = json.load(f)
#                 CAMERA_SERIALS = {int(k): str(v) for k, v in data.items()}
#                 print(f"✓ Loaded camera serials: {CAMERA_SERIALS}")
#         except Exception as e:
#             print(f"⚠ Could not load camera serials: {e}")
#     else:
#         save_camera_serials()  # write default file so user can edit it


# def save_camera_serials():
#     import json
#     try:
#         with open(camera_serials_file, 'w') as f:
#             json.dump({str(k): v for k, v in CAMERA_SERIALS.items()}, f, indent=4)
#     except Exception as e:
#         print(f"⚠ Could not save camera serials: {e}")


# load_grinder_positions()
# load_camera_serials()


# def _dedupe_clusters(profiles, y_threshold_mm=0.2, grinder_tip=None, select=None):
#     """
#     Collapse groups of teeth at nearly-identical Y positions into a single
#     representative tooth per cluster. This removes duplicate detections
#     without skipping any real teeth.

#     Clustering rule: consecutive teeth within `y_threshold_mm` of each other
#     are treated as the same physical tooth.

#     Representative selection:
#       - If grinder_tip provided → closest to grinder
#       - Otherwise → rightmost (max X)  [original behavior]

#     Args:
#         profiles: list of ToothProfile, ordered by Y
#         y_threshold_mm: cluster spacing threshold in millimeters
#         grinder_tip: optional (x, y) to bias selection toward grinder

#     Returns:
#         New list with one representative tooth per cluster.
#     """
#     global pixels_per_mm

#     if not profiles:
#         return []

#     threshold_px = y_threshold_mm * pixels_per_mm
#     gt = grinder_tip if grinder_tip else get_current_grinder_tip()

#     deduped = []
#     i = 0
#     while i < len(profiles):
#         # Build cluster starting at i
#         cluster = [profiles[i]]
#         j = i + 1
#         while j < len(profiles):
#             if abs(cluster[-1].grinding_point[1] - profiles[j].grinding_point[1]) < threshold_px:
#                 cluster.append(profiles[j])
#                 j += 1
#             else:
#                 break

#         # Pick representative
#         if len(cluster) == 1:
#             best = cluster[0]
#         elif select == 'tallest':
#             # Most-protruding tip = the real tooth; a duplicate is a smaller bump beside it
#             best = max(cluster, key=lambda t: t.height)
#         elif gt:
#             # Closest to grinder
#             best = min(cluster, key=lambda t: (
#                                                       (t.grinding_point[0] - gt[0]) ** 2 +
#                                                       (t.grinding_point[1] - gt[1]) ** 2
#                                               ) ** 0.5)
#         else:
#             # Rightmost (original behavior)
#             best = max(cluster, key=lambda t: t.grinding_point[0])

#         deduped.append(best)
#         i = j  # jump past the entire cluster

#     return deduped


# # ── Blade detection ───────────────────────────────────────────────────────────
# @dataclass
# class ToothProfile:
#     tooth_id:        int
#     apex_point:      Tuple[int, int]
#     top_valley:      Tuple[int, int]
#     bottom_valley:   Tuple[int, int]
#     angle:           float
#     grinding_point:  Tuple[int, int]
#     height:          float
#     move_to_grinder: Tuple[float, float]


# class SerratedBladeAnalyzer:
#     def __init__(self, image):
#         self.image  = image
#         self.gray   = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#         self.height, self.width = self.gray.shape
#         self.teeth_profiles     = []
#         self.grinder_tip        = None
#         self.blade_edge_points  = None
#         self.grinder_edge_points = None
#         self.grinder_upper_line = None
#         self.grinder_lower_line = None
#         self.grinder_edge_center = None
#         self.grinder_roi = None
#         self.grinder_thresh = None
#         self.grad = 0.0
#         self.m1 = 0
#         self.m2 = 0

#     def preprocess_image(self, blur_kernel=5):
#         """
#         Preprocess for grey-background images.

#         Uses Otsu thresholding (auto-selects the blade/background boundary)
#         instead of adaptive threshold which required near-white background.
#         Morphological close removes small burr noise before edge extraction.
#         """
#         self.blurred = cv2.GaussianBlur(self.gray, (blur_kernel, blur_kernel), 0)

#         # Otsu: automatically finds threshold between dark blade and grey background
#         self._otsu_thresh, self.binary = cv2.threshold(
#             self.blurred, 0, 255,
#             cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
#         )

#         # Morphological close: fills in burr gaps, smooths edge noise
#         kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
#         self.binary = cv2.morphologyEx(self.binary, cv2.MORPH_CLOSE, kernel, iterations=2)

#         return self.binary

#     def detect_blade_and_grinder(self, sampling_step=1):
#         """
#         Detect blade edge (left) and grinder tip (right) for grey-background images.

#         Blade edge
#         ----------
#         Scans every row for the rightmost dark (blade) pixel in the left
#         BLADE_LIMIT_FRAC of the image. Uses the Otsu binary from preprocess_image().

#         Grinder edge
#         ------------
#         The grinder is a separate, near-black object to the right of the blade.
#         For each row in the scan band we take the LEFTMOST dark pixel — that is
#         the grinder's left edge. Those points feed _fit_grinder_v, which fits a
#         line to each flank of the V and intersects them; the intersection (the
#         virtual sharp vertex) is the tip, NOT the leftmost pixel.

#         Thresholding (see GRINDER_THRESH_MODE)
#         --------------------------------------
#         Otsu is computed on the scan region itself. The previous approach —
#         0.82 x (mean of a background patch sampled at the TOP of the frame) —
#         is unsafe: measured on a real frame the background runs ~191 grey at the
#         top but ~157 at the bottom (vignetting), so the threshold (157) landed
#         BELOW the background it was applied to and every "grinder" point was
#         actually background. Otsu on the region self-calibrates and sits in the
#         wide gap between grinder (~18) and background (~150+).
#         """
#         h, w = self.gray.shape
#         blade_limit = int(w * BLADE_LIMIT_FRAC)

#         # ── Blade edge ────────────────────────────────────────────────────────────
#         blade_edge = []
#         for y in range(0, h, sampling_step):
#             row = self.binary[y, :blade_limit]
#             dark = np.where(row > 0)[0]
#             if len(dark) > 10:  # skip rows with barely any blade
#                 blade_edge.append((int(dark.max()), y))

#         self.blade_edge_points = np.array(blade_edge) if blade_edge else None

#         # ── Grinder scan area ─────────────────────────────────────────────────────
#         # Anchor the left boundary to where the blade REALLY ends in this frame
#         # (+ a gap), so the scan follows the grinder wherever it advances while
#         # keeping the blade teeth out of it.
#         if self.blade_edge_points is not None and len(self.blade_edge_points):
#             blade_right = int(self.blade_edge_points[:, 0].max())
#         else:
#             blade_right = blade_limit
#         gap_px  = max(8, int(w * GRINDER_GAP_FRAC))
#         scan_x0 = min(blade_right + gap_px, w - 1)
#         scan_y0 = max(0, int(h * GRINDER_SCAN_TOP_FRAC))
#         scan_y1 = min(h, int(h * GRINDER_SCAN_BOT_FRAC))
#         self.grinder_roi = (scan_x0, scan_y0, w - 1, scan_y1)   # for overlay/debug

#         # ── Grinder threshold ─────────────────────────────────────────────────────
#         region = self.gray[scan_y0:scan_y1, scan_x0:]
#         if GRINDER_THRESH_MODE == 'otsu' and region.size:
#             _t, _ = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
#             grinder_thresh = int(_t)
#         elif isinstance(GRINDER_THRESH_MODE, (int, float)):
#             grinder_thresh = int(GRINDER_THRESH_MODE)
#         else:
#             grinder_thresh = 100
#         self.grinder_thresh = grinder_thresh

#         # ── Grinder edge (leftmost dark pixel per row) ────────────────────────────
#         grinder_points = []
#         for y in range(scan_y0, scan_y1, sampling_step):
#             row = self.gray[y, scan_x0:]
#             dark = np.where(row < grinder_thresh)[0]
#             if len(dark) > GRINDER_MIN_DARK_PX:
#                 grinder_points.append((int(dark.min()) + scan_x0, y))

#         self.grinder_edge_points = np.array(grinder_points) if grinder_points else None

#         # ── V-fit: tip = intersection of the two fitted flank lines ───────────────
#         self.grinder_tip = None
#         self.grinder_edge_center = None
#         self.grinder_upper_line = None
#         self.grinder_lower_line = None

#         if self.grinder_edge_points is not None and len(self.grinder_edge_points) >= 6:
#             tip, upper, lower, self.grad, self.m1, self.m2 = \
#                 self._fit_grinder_v(self.grinder_edge_points)

#             # Reject an implausible V (glare / blade / empty frame). Otsu always
#             # returns *some* threshold, so this is what stops a bogus tip from
#             # reaching the robot.
#             if tip is not None and not (GRINDER_ANGLE_MIN <= self.grad <= GRINDER_ANGLE_MAX):
#                 print(f"⚠ Grinder V rejected: included angle {self.grad:.1f}° outside "
#                       f"{GRINDER_ANGLE_MIN}-{GRINDER_ANGLE_MAX}°")
#                 tip = None

#             if tip is not None:
#                 self.grinder_tip = tip                 # the virtual sharp vertex
#                 self.grinder_edge_center = tip
#                 self.grinder_upper_line = upper
#                 self.grinder_lower_line = lower
#             elif GRINDER_ALLOW_NOSE_FALLBACK:
#                 # Rounded nose — ~12 px (0.16 mm) right of the true vertex. Off by
#                 # default: a wrong tip is worse than no tip on a live machine.
#                 min_x_idx = np.argmin(self.grinder_edge_points[:, 0])
#                 self.grinder_tip = tuple(self.grinder_edge_points[min_x_idx])
#                 min_x = self.grinder_edge_points[min_x_idx, 0]
#                 tip_pts = self.grinder_edge_points[
#                     np.abs(self.grinder_edge_points[:, 0] - min_x) < 10]
#                 self.grinder_edge_center = (
#                     int(np.mean(tip_pts[:, 0])), int(np.mean(tip_pts[:, 1])))
#                 print("⚠ Grinder V-fit failed — using leftmost-pixel fallback (less accurate)")

#         return self.blade_edge_points, self.grinder_tip

#     def _generate_coordinates_sine(self, grinder_tip):
#         global pixels_per_mm, pitch_mm

#         gt_y = grinder_tip[1]
#         gt_x = grinder_tip[0]

#         corrected_apexes, corrected_valleys, info, above_profiles = apply_sine_correction(
#             self.teeth_profiles,
#             grinder_tip,
#             pixels_per_mm,
#             pitch_mm,
#             blade_edge_points=self.blade_edge_points,
#             min_teeth_for_fit=2,
#             baseline_poly_degree=1,
#         )

#         if corrected_apexes is None or corrected_valleys is None or len(corrected_apexes) < 2:
#             return None

#         self._sine_corrected_apexes = corrected_apexes
#         self._sine_corrected_valleys = corrected_valleys
#         self._sine_info = info

#         global last_sine_overlay
#         last_sine_overlay = {'apexes': corrected_apexes,
#                              'valleys': corrected_valleys, 'info': info}

#         sorted_valleys = sorted(corrected_valleys, key=lambda v: v[1])
#         closest_valley = None
#         min_distance = float('inf')

#         for (vx, vy) in sorted_valleys:
#             move_x_mm = (gt_x - vx) / pixels_per_mm
#             move_y_mm = (gt_y - vy) / pixels_per_mm
#             if move_y_mm < 0.5:
#                 continue
#             dist = (move_x_mm ** 2 + move_y_mm ** 2) ** 0.5
#             if dist < min_distance:
#                 min_distance = dist
#                 depth_x_mm = abs(info['A_mean']) / pixels_per_mm
#                 apexes_above = [a for a in corrected_apexes if a[1] < vy]
#                 ct_lbl = len(apexes_above)
#                 closest_valley = {
#                     'valley_x': vx,
#                     'valley_y': vy,
#                     'move_x_mm': move_x_mm,
#                     'move_y_mm': move_y_mm,
#                     'depth_x_mm': depth_x_mm,
#                     'between_teeth': f"{ct_lbl}-{ct_lbl + 1}",
#                     'distance_mm': dist,
#                 }

#         if not closest_valley:
#             return None

#         num_teeth = len([a for a in corrected_apexes if a[1] < gt_y])

#         return {
#             'valley_id': closest_valley['between_teeth'],
#             'x_mm': round(float(closest_valley['move_y_mm']), 2),
#             'y_mm': round(float(closest_valley['move_x_mm']), 2),
#             'depth_x_mm': round(float(closest_valley['depth_x_mm']), 2),
#             'valley_x_px': int(closest_valley['valley_x']),
#             'valley_y_px': int(closest_valley['valley_y']),
#             'grinder_tip_x_px': int(grinder_tip[0]),
#             'grinder_tip_y_px': int(grinder_tip[1]),
#             'num_teeth': num_teeth,
#             'distance_mm': round(float(closest_valley['distance_mm']), 2),
#             'status': 1,
#             'all_valleys': [],
#             'sine_fit': True,
#             'pitch_mm': pitch_mm,
#         }
#     def _fit_grinder_v(self, points, min_points_per_side=3, max_iter=3, trim_frac=0.15):
#         """
#         Fit two lines (upper + lower halves of V) to grinder edge points and return
#         the intersection (V-apex = grinder tip).

#         Iterative refinement:
#           1. Find point of minimum X → rough apex estimate
#           2. Split points into above/below apex by Y
#           3. Fit a line to each half using least squares on x = m*y + b
#              (swapped because the V is near-vertical; avoids infinite slopes)
#           4. Trim outliers (worst `trim_frac` residuals) and refit
#           5. Solve intersection of the two lines for refined apex
#           6. Repeat using refined apex as new split point

#         Args:
#             points: Nx2 array of (x, y) grinder edge points
#             min_points_per_side: need at least this many points per half
#             max_iter: refinement iterations (2–3 is enough)
#             trim_frac: fraction of worst-fit points to discard per iteration

#         Returns:
#             (tip, upper_line_params, lower_line_params) or (None, None, None) on failure
#             - tip = (x, y) integer tuple (V-apex)
#             - *_line_params = (m, b) for x = m*y + b
#         """
#         if len(points) < 2 * min_points_per_side:
#             return None, None, None, 0.0, 0.0, 0.0

#         pts = np.asarray(points, dtype=float)
#         xs, ys = pts[:, 0], pts[:, 1]

#         # ── Initial split: use argmin(x) as rough apex ────────────────────────────
#         split_y = ys[np.argmin(xs)]

#         upper_line = None
#         lower_line = None
#         tip = None

#         for _ in range(max_iter):
#             upper_mask = ys < split_y
#             lower_mask = ys > split_y

#             if upper_mask.sum() < min_points_per_side or lower_mask.sum() < min_points_per_side:
#                 break

#             upper_line = self._fit_line_trimmed(xs[upper_mask], ys[upper_mask], trim_frac)
#             lower_line = self._fit_line_trimmed(xs[lower_mask], ys[lower_mask], trim_frac)

#             if upper_line is None or lower_line is None:
#                 break

#             # Solve intersection: x = m1*y + b1 = m2*y + b2
#             # → y = (b1 - b2) / (m2 - m1), then x = m1*y + b1
#             m1, b1 = upper_line
#             m2, b2 = lower_line
#             denom = (m2 - m1)
#             if abs(denom) < 1e-6:
#                 # Lines are parallel — can't find intersection
#                 break

#             y_apex = (b1 - b2) / denom
#             x_apex = m1 * y_apex + b1
#             tip = (int(round(x_apex)), int(round(y_apex)))

#             # Use new apex as split point for next iteration
#             new_split = y_apex
#             if abs(new_split - split_y) < 0.5:
#                 break  # converged
#             split_y = new_split

#         if tip is None or upper_line is None or lower_line is None:
#             return None, None, None, 0.0, 0.0, 0.0

#         # Sanity check: the fitted tip should lie near the observed points
#         # (within the y-range and not wildly off in x)
#         y_min, y_max = ys.min(), ys.max()
#         if not (y_min - 20 <= tip[1] <= y_max + 20):
#             return None, None, None, 0.0, 0.0, 0.0

#         x_min = xs.min()
#         if tip[0] < x_min - 30 or tip[0] > xs.max() + 30:
#             return None, None, None, 0.0, 0.0, 0.0

#         import math
#         gradient = math.degrees(math.atan(abs((m1-m2)/(1+m1*m2))))
#         return tip, upper_line, lower_line, gradient, m1 , m2

#     @staticmethod
#     def _fit_line_trimmed(xs, ys, trim_frac=0.15):
#         """
#         Fit x = m*y + b using least squares, then discard the worst `trim_frac`
#         of points by residual and refit once. Returns (m, b) or None.

#         We fit x as a function of y (not y = f(x)) because the V-shape edges
#         are near-vertical in the image; x = m*y + b handles vertical lines
#         gracefully while y = m*x + b would blow up.
#         """
#         xs = np.asarray(xs, dtype=float)
#         ys = np.asarray(ys, dtype=float)

#         if len(xs) < 2:
#             return None

#         # First pass
#         try:
#             m, b = np.polyfit(ys, xs, 1)
#         except (np.linalg.LinAlgError, ValueError):
#             return None

#         if len(xs) < 4:
#             return (float(m), float(b))

#         # Trim worst residuals and refit
#         residuals = np.abs(xs - (m * ys + b))
#         threshold = np.quantile(residuals, 1.0 - trim_frac)
#         keep = residuals <= threshold

#         if keep.sum() < 2:
#             return (float(m), float(b))

#         try:
#             m2, b2 = np.polyfit(ys[keep], xs[keep], 1)
#             return (float(m2), float(b2))
#         except (np.linalg.LinAlgError, ValueError):
#             return (float(m), float(b))

#     def extract_tooth_profiles(self, window_size=10):
#         if self.blade_edge_points is None or len(self.blade_edge_points) == 0:
#             return []
#         x_coords = self.blade_edge_points[:, 0]
#         y_coords = self.blade_edge_points[:, 1]
#         x_smooth = ndimage.gaussian_filter1d(x_coords, sigma=3)

#         valid_mask = np.ones(len(y_coords), dtype=bool)
#         if self.image is not None:
#             img_array = np.array(self.image) if not isinstance(self.image, np.ndarray) else self.image
#             gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY) if img_array.ndim == 3 else img_array
#             for i, y in enumerate(y_coords.astype(int)):
#                 if 0 <= y < gray.shape[0] and np.all(gray[y, :] == 255):
#                     valid_mask[i] = False

#         n = len(x_smooth)
#         baseline_half = min(max(window_size * 4, n // 6), n // 3)
#         pad    = baseline_half
#         padded = np.pad(x_smooth, pad, mode='reflect')
#         baseline = np.array([np.median(padded[max(0, i): i + 2 * pad + 1]) for i in range(n)])
#         if not valid_mask.all():
#             valid_idx = np.where(valid_mask)[0]
#             if len(valid_idx) > 0:
#                 for i in np.where(~valid_mask)[0]:
#                     baseline[i] = baseline[valid_idx[np.argmin(np.abs(valid_idx - i))]]

#         deviation  = x_smooth - baseline
#         dev_valid  = deviation[valid_mask] if valid_mask.any() else deviation
#         prominence = max(2.0, (np.percentile(dev_valid, 75) - np.percentile(dev_valid, 25)) * 0.20) if len(dev_valid) > 4 else 2.0

#         peaks, valleys = [], []
#         for i in range(window_size, n - window_size):
#             if not valid_mask[i]: continue
#             window_dev = deviation[i - window_size: i + window_size]
#             if deviation[i] == np.max(window_dev) and deviation[i] > prominence:
#                 peaks.append(i)
#             elif deviation[i] == np.min(window_dev) and deviation[i] < -prominence:
#                 valleys.append(i)
#         peaks   = self._filter_close_points(peaks,   window_size)
#         valleys = self._filter_close_points(valleys, window_size)

#         # Debug visualisation — DISABLED by default. Writing a PNG on every
#         # analysis call (overlay poll = every 300 ms) is a major slowdown,
#         # especially on Windows where Defender scans each file write.
#         if DEBUG_SAVE_MASK and self.image is not None:
#             mask_img = img_array.copy()
#             for i, y in enumerate(y_coords.astype(int)):
#                 if 0 <= y < mask_img.shape[0]:
#                     x = int(x_coords[i])
#                     if 0 <= x < mask_img.shape[1]:
#                         cv2.circle(mask_img, (x, y), 3, (0,255,0) if valid_mask[i] else (0,0,255), -1)
#             for i, y in enumerate(y_coords.astype(int)):
#                 bx = int(baseline[i])
#                 if 0 <= y < mask_img.shape[0] and 0 <= bx < mask_img.shape[1]:
#                     cv2.circle(mask_img, (bx, y), 2, (0,165,255), -1)
#             cv2.imwrite("debug_valid_mask.png", mask_img)

#         tooth_profiles = []
#         for tooth_id, peak_idx in enumerate(peaks, start=1):
#             valleys_above = [v for v in valleys if v < peak_idx]
#             valleys_below = [v for v in valleys if v > peak_idx]
#             if len(valleys_above) == 0 and len(valleys_below) > 0:
#                 s  = [x_smooth[idx] for idx in range(0, min(window_size//2, peak_idx))]
#                 sy = [y_coords[idx] for idx in range(0, min(window_size//2, peak_idx))]
#                 top_valley    = (int(np.mean(s)),int(np.mean(sy))) if s else (int(x_smooth[0]),int(y_coords[0]))
#                 bottom_valley = (int(x_smooth[valleys_below[0]]),int(y_coords[valleys_below[0]]))
#             elif len(valleys_below) == 0 and len(valleys_above) > 0:
#                 start = peak_idx; end = min(len(x_smooth)-1, peak_idx+window_size*2)
#                 s  = [x_smooth[idx] for idx in range(start,end)]
#                 sy = [y_coords[idx] for idx in range(start,end)]
#                 top_valley    = (int(x_smooth[valleys_above[-1]]),int(y_coords[valleys_above[-1]]))
#                 bottom_valley = (int(np.mean(s)),int(np.mean(sy))) if s else (int(x_smooth[end]),int(y_coords[end]))
#             elif len(valleys_above) > 0 and len(valleys_below) > 0:
#                 top_valley    = (int(x_smooth[valleys_above[-1]]),int(y_coords[valleys_above[-1]]))
#                 bottom_valley = (int(x_smooth[valleys_below[0]]), int(y_coords[valleys_below[0]]))
#             else:
#                 continue
#             tooth_point = (int(x_smooth[peak_idx]),int(y_coords[peak_idx]))
#             height      = abs(tooth_point[0] - ((top_valley[0]+bottom_valley[0])/2))
#             angle       = self._calculate_tooth_angle(top_valley,tooth_point,bottom_valley)
#             move_to_grinder = ((self.grinder_tip[0]-tooth_point[0],self.grinder_tip[1]-tooth_point[1]) if self.grinder_tip else (0,0))
#             tooth_profiles.append(ToothProfile(
#                 tooth_id=tooth_id,apex_point=tooth_point,
#                 top_valley=top_valley,bottom_valley=bottom_valley,
#                 angle=angle,grinding_point=tooth_point,
#                 height=height,move_to_grinder=move_to_grinder))
#         return tooth_profiles

#     def draw_grinder_v_overlay(self, img):
#         """Draw the fitted V (two lines + apex point) on a BGR image in-place."""
#         if self.grinder_upper_line is None or self.grinder_lower_line is None:
#             return img
#         if self.grinder_edge_points is None or len(self.grinder_edge_points) == 0:
#             return img

#         h, w = img.shape[:2]
#         ys = self.grinder_edge_points[:, 1]
#         y_min, y_max = int(ys.min()), int(ys.max())

#         # Upper line (x = m*y + b) — draw in cyan
#         m1, b1 = self.grinder_upper_line
#         if self.grinder_tip:
#             y_end = self.grinder_tip[1]
#         else:
#             y_end = (y_min + y_max) // 2
#         pt1 = (int(round(m1 * y_min + b1)), y_min)
#         pt2 = (int(round(m1 * y_end + b1)), int(y_end))
#         cv2.line(img, pt1, pt2, (255, 255, 0), 2)

#         # Lower line — draw in magenta
#         m2, b2 = self.grinder_lower_line
#         if self.grinder_tip:
#             y_start = self.grinder_tip[1]
#         else:
#             y_start = (y_min + y_max) // 2
#         pt3 = (int(round(m2 * y_start + b2)), int(y_start))
#         pt4 = (int(round(m2 * y_max + b2)), y_max)
#         cv2.line(img, pt3, pt4, (255, 0, 255), 2)

#         # Apex (V-tip) — big yellow circle with crosshair
#         if self.grinder_tip:
#             tx, ty = int(self.grinder_tip[0]), int(self.grinder_tip[1])
#             cv2.circle(img, (tx, ty), 10, (0, 255, 255), 2)
#             cv2.line(img, (tx - 15, ty), (tx + 15, ty), (0, 255, 255), 1)
#             cv2.line(img, (tx, ty - 15), (tx, ty + 15), (0, 255, 255), 1)
#             cv2.putText(img, "V-APEX ", (tx + 12, ty - 12),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
#             cv2.putText(img, f"{float(self.grad)}", (tx + 100, ty - 12),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
#         # Raw edge points — small green dots
#         for x, y in self.grinder_edge_points:
#             cv2.circle(img, (int(x), int(y)), 1, (0, 200, 0), -1)

#         return img

#     def _filter_close_points(self, points, min_distance):
#         if not points: return []
#         filtered = [points[0]]
#         for p in points[1:]:
#             if p - filtered[-1] >= min_distance: filtered.append(p)
#         return filtered

#     def _calculate_tooth_angle(self, top_valley, tooth_point, bottom_valley):
#         try:
#             v1 = np.array(tooth_point) - np.array(top_valley)
#             v2 = np.array(bottom_valley) - np.array(tooth_point)
#             return float(np.degrees(np.arctan2(v2[1],v2[0]) - np.arctan2(v1[1],v1[0])))
#         except: return 0.0



#     def _groove_sharpness_score(self, ct_tip, nt_tip, perp_half=16):
#         """
#         Measure edge contrast in the V-groove by sampling perpendicular to
#         the blade edge at every detected edge pixel within the groove y-range.

#         At each edge point (x, y):
#           dark side  = gray[y, x - perp_half]  (a few px into the blade)
#           bright side = gray[y, x + perp_half]  (a few px into the background)
#           contrast   = bright - dark

#         Mean contrast = sharpness score.  Higher = sharper.
#         Immune to burrs because it measures intensity difference across the
#         edge, not the geometry of the edge itself.

#         perp_half : pixels to step each side of the edge (default 8).
#                     Increase to average over a wider sampling band.
#         """
#         if self.blade_edge_points is None or len(self.blade_edge_points) == 0:
#             return None

#         h, w = self.gray.shape

#         # Filter edge points to the groove y-range (between the two tooth tips)
#         y_min = min(ct_tip[1], nt_tip[1])
#         y_max = max(ct_tip[1], nt_tip[1])
#         ys   = self.blade_edge_points[:, 1]
#         mask = (ys >= y_min) & (ys <= y_max)
#         groove_pts = self.blade_edge_points[mask]

#         if len(groove_pts) == 0:
#             return None

#         contrasts = []
#         for x, y in groove_pts:
#             xi, yi = int(round(x)), int(round(y))
#             if not (0 <= yi < h):
#                 continue
#             x_dark   = max(0,     xi - perp_half)  # into blade (dark side)
#             x_bright = min(w - 1, xi + perp_half)  # into background (bright side)
#             contrast = float(self.gray[yi, x_bright]) - float(self.gray[yi, x_dark])
#             if contrast > 0:   # guard against inverted or invalid samples
#                 contrasts.append(contrast)

#         return float(np.mean(contrasts)) if contrasts else None

#     def _get_closest_pair_stats(self, sharp_threshold=150.0):
#         """
#         Uses cluster-deduped tooth list, then iterates all consecutive pairs.
#         Returns pitch, depth, sharpness for the pair closest to grinder.
#         """
#         global pixels_per_mm

#         grinder_tip = self.grinder_tip if self.grinder_tip else get_current_grinder_tip()
#         if not grinder_tip or len(self.teeth_profiles) < 2:
#             return None

#         # Dedupe clusters first
#         deduped = _dedupe_clusters(
#             self.teeth_profiles,
#             y_threshold_mm=1,
#             grinder_tip=grinder_tip,
#         )

#         if len(deduped) < 2:
#             return None

#         closest = None
#         min_dist = float("inf")

#         for i in range(len(deduped) - 1):
#             ct = deduped[i]
#             nt = deduped[i + 1]

#             valley_x = (ct.grinding_point[0] + nt.grinding_point[0]) / 2
#             valley_y = (ct.grinding_point[1] + nt.grinding_point[1]) / 2
#             move_x_mm = (grinder_tip[0] - valley_x) / pixels_per_mm
#             move_y_mm = (grinder_tip[1] - valley_y) / pixels_per_mm
#             dist = (move_x_mm ** 2 + move_y_mm ** 2) ** 0.5

#             if dist < min_dist:
#                 min_dist = dist
#                 closest = {
#                     "ct_id": ct.tooth_id,
#                     "nt_id": nt.tooth_id,
#                     "pitch_mm": abs(ct.grinding_point[1] - nt.grinding_point[1]) / pixels_per_mm,
#                     "depth_mm": abs(ct.grinding_point[0] - ct.bottom_valley[0]) / pixels_per_mm,
#                     "_ct_tip": ct.grinding_point,
#                     "_nt_tip": nt.grinding_point,
#                 }

#         if not closest:
#             return None

#         sharpness = self._groove_sharpness_score(
#             closest.pop("_ct_tip"),
#             closest.pop("_nt_tip"),
#         )
#         closest["sharpness_score"] = round(sharpness, 2) if sharpness is not None else None
#         closest["is_sharp"] = (sharpness is not None and sharpness >= sharp_threshold)
#         return closest

#     def measure_grinder_valley_depth(self):
#         """
#         Measure the groove depth of the valley DIRECTLY ACROSS from the grinder
#         tip — the tooth that was just cut. Depth is the SAME calculation as
#         detection depth: average X of the two neighbouring tooth tips minus the
#         valley bottom X. Only this one valley — no averaging across the blade.
#         Returns dict or None.
#         """
#         global pixels_per_mm
#         grinder_tip = self.grinder_tip if self.grinder_tip else get_current_grinder_tip()
#         if not grinder_tip or len(self.teeth_profiles) < 2:
#             return None
#         deduped = _dedupe_clusters(self.teeth_profiles, y_threshold_mm=1.0,
#                                    grinder_tip=grinder_tip)
#         if len(deduped) < 2:
#             return None
#         gt_y = grinder_tip[1]
#         best, best_d = None, float('inf')
#         for i in range(len(deduped) - 1):
#             ct, nt = deduped[i], deduped[i + 1]
#             valley_y = (ct.grinding_point[1] + nt.grinding_point[1]) / 2.0
#             d = abs(valley_y - gt_y)
#             if d < best_d:
#                 best_d, best = d, (ct, nt)
#         if best is None:
#             return None
#         ct, nt = best
#         avg_tip_x = (ct.grinding_point[0] + nt.grinding_point[0]) / 2.0
#         valley_x  = ct.bottom_valley[0]
#         depth_mm  = abs(avg_tip_x - valley_x) / pixels_per_mm
#         valley_y  = (ct.grinding_point[1] + nt.grinding_point[1]) / 2.0
#         return {
#             'depth_mm':          round(float(depth_mm), 3),
#             'valley_id':         f'{ct.tooth_id}-{nt.tooth_id}',
#             'valley_x_px':       int(valley_x),
#             'valley_y_px':       int(valley_y),
#             'grinder_offset_px': int(best_d),
#         }

#     def analyze_frame(self, use_stored_grinder=True):
#         try:
#             self.preprocess_image();
#             self.detect_blade_and_grinder()
#             if self.blade_edge_points is None or len(self.blade_edge_points) < 20: return None
#             stored = get_current_grinder_tip()
#             if use_stored_grinder and stored is not None:
#                 self.grinder_tip = stored
#             elif self.grinder_tip is not None:
#                 set_current_grinder_tip(self.grinder_tip)
#             self.teeth_profiles = self.extract_tooth_profiles()
#             if len(self.teeth_profiles) > 0 and self.grinder_tip:
#                 return self._generate_coordinates()
#             return None
#         except Exception as e:
#             print(f"Analysis error: {e}");import traceback;traceback.print_exc();return None


#     def _generate_coordinates(self):
#         """
#         NoSine / deduped method.
#           1. Dedupe detected tops (keep the TALLEST per cluster), pitch-relative threshold.
#           2. Fit the LINEAR ENVELOPE (+ measured pitch + A_mean) via apply_sine_correction
#              on the deduped tops. The envelope smooths the lateral/X tip line; the pitch is
#              MEASURED from the real tops (datasheet pitch is only a safeguard).
#           3. Each valley = a reliable top anchored + 1/2 measured pitch toward the grinder
#              (NOT the midpoint of two raw tops). Valley X from the envelope, depth = A_mean.
#           4. Pick the valley nearest the grinder (>= 0.5 mm above it).
#         The sine WAVE is never used for any value. No off-pitch rejection (yet).
#         """
#         global pixels_per_mm, pitch_mm, last_overlay_pts
#         if len(self.teeth_profiles) < 2:
#             return None
#         grinder_tip = self.grinder_tip if self.grinder_tip else get_current_grinder_tip()
#         if not grinder_tip:
#             return None
#         gt_x, gt_y = grinder_tip[0], grinder_tip[1]

#         # Datasheet pitch is only a SAFEGUARD; default 2 mm if nothing set.
#         nominal_pitch_mm = pitch_mm if pitch_mm > 0 else 2.0

#         # 1. Dedupe tops — keep the tallest per cluster, merge anything < 0.5 pitch apart.
#         deduped = _dedupe_clusters(
#             self.teeth_profiles,
#             y_threshold_mm=0.5 * nominal_pitch_mm,
#             select='tallest',
#         )
#         if len(deduped) < 2:
#             return None

#         # 2. Linear envelope + measured pitch + A_mean (from the deduped real tops).
#         corrected_apexes, _corrected_valleys, info, _above = apply_sine_correction(
#             deduped, grinder_tip, pixels_per_mm, nominal_pitch_mm,
#             blade_edge_points=self.blade_edge_points,
#             min_teeth_for_fit=2, baseline_poly_degree=1,
#         )
#         if not info or not corrected_apexes or len(corrected_apexes) < 2:
#             return None
#         f_envelope        = np.poly1d(info['poly_coeffs'])
#         measured_pitch_px = float(info['pitch_px'])              # from real tops, safeguarded to nominal
#         depth_x_mm        = abs(float(info['A_mean'])) / pixels_per_mm

#         apex_ys = sorted(float(a[1]) for a in corrected_apexes)

#         # 3. Valley = each top + 1/2 measured pitch (anchor to the upper/reliable tooth),
#         #    lateral X from the envelope.   4. Pick the nearest valley above the grinder.
#         cand_valleys = []
#         closest_valley = None
#         min_distance = float('inf')
#         for a_y in apex_ys:
#             v_y = a_y + 0.5 * measured_pitch_px
#             v_x = float(f_envelope(v_y))
#             cand_valleys.append((v_x, v_y))
#             move_x_mm = (gt_x - v_x) / pixels_per_mm
#             move_y_mm = (gt_y - v_y) / pixels_per_mm
#             if move_y_mm < 0.5:
#                 continue
#             dist = (move_x_mm ** 2 + move_y_mm ** 2) ** 0.5
#             if dist < min_distance:
#                 min_distance = dist
#                 n_above = sum(1 for ay in apex_ys if ay < v_y)
#                 closest_valley = {
#                     'valley_x': v_x,
#                     'valley_y': v_y,
#                     'move_x_mm': move_x_mm,
#                     'move_y_mm': move_y_mm,
#                     'depth_x_mm': depth_x_mm,
#                     'between_teeth': f"{n_above}-{n_above + 1}",
#                     'distance_mm': dist,
#                 }

#         # Store deduped tops + candidate valleys for the live overlay (debug detection).
#         last_overlay_pts = {
#             'apexes':  [(int(t.grinding_point[0]), int(t.grinding_point[1])) for t in deduped],
#             'valleys': [(int(vx), int(vy)) for (vx, vy) in cand_valleys],
#         }

#         if not closest_valley:
#             return None

#         return {
#             'valley_id': closest_valley['between_teeth'],
#             'x_mm':      round(float(closest_valley['move_y_mm']), 2),
#             'y_mm':      round(float(closest_valley['move_x_mm']), 2),
#             'depth_x_mm': round(float(closest_valley['depth_x_mm']), 2),
#             'valley_x_px': int(closest_valley['valley_x']),
#             'valley_y_px': int(closest_valley['valley_y']),
#             'grinder_tip_x_px': int(gt_x),
#             'grinder_tip_y_px': int(gt_y),
#             'num_teeth':  int(len(deduped)),
#             'distance_mm': round(float(closest_valley['distance_mm']), 2),
#             'status': 1,
#             'all_valleys': [],
#             'sine_fit': False,
#         }


# # ── Inspection helpers ────────────────────────────────────────────
# def _write_inspection_log(event_log, samples, blurry_samples):
#     from datetime import datetime
#     ts       = datetime.now().strftime('%Y%m%d_%H%M%S')
#     filename = 'inspection_log_' + ts + '.txt'
#     hdr = '{:>4}  {:>8}  {:>10}  {:>10}  {:>8}\n'.format('#','angle','depth_mm','pitch_mm','sharpness')
#     def row(s, idx):
#         return '{:>4}  {:>8.2f}  {:>10.4f}  {:>10.4f}  {:>8}\n'.format(
#             idx, s['angle'], s['depth_mm'], s['pitch_mm'], s['sharpness'])
#     try:
#         with open(filename, 'w') as f:
#             f.write('MKA Blade Inspection Log -- ' + datetime.now().isoformat() + '\n')
#             f.write('=' * 70 + '\n\n')
#             f.write('EVENT LOG\n---------\n')
#             for line in event_log:
#                 f.write(line + '\n')
#             f.write('\nSHARP SAMPLES (blur >= threshold)\n')
#             f.write('-' * 34 + '\n')
#             if samples:
#                 f.write(hdr)
#                 for idx, s in enumerate(samples, 1):
#                     f.write(row(s, idx))
#             else:
#                 f.write('None.\n')
#             f.write('\nBLURRY SAMPLES (blur < threshold)\n')
#             f.write('-' * 34 + '\n')
#             if blurry_samples:
#                 f.write(hdr)
#                 for idx, s in enumerate(blurry_samples, 1):
#                     f.write(row(s, idx))
#             else:
#                 f.write('None.\n')
#             f.write('\nSUMMARY\n-------\n')
#             f.write('Sharp accepted : {}\n'.format(len(samples)))
#             f.write('Blurry recorded: {}\n'.format(len(blurry_samples)))
#             if blurry_samples:
#                 t = blurry_samples[0]
#                 f.write('\nFIRST BLUR TRANSITION (result)\n')
#                 f.write('Angle      : {} deg\n'.format(t['angle']))
#                 f.write('Depth      : {} mm\n'.format(t['depth_mm']))
#                 f.write('Pitch      : {} mm\n'.format(t['pitch_mm']))
#                 f.write('Sharpness : {}\n'.format(t['sharpness']))
#             elif samples:
#                 t = samples[0]
#                 f.write('\nFIRST SHARP SAMPLE (no transition found)\n')
#                 f.write('Angle      : {} deg\n'.format(t['angle']))
#                 f.write('Depth      : {} mm\n'.format(t['depth_mm']))
#                 f.write('Pitch      : {} mm\n'.format(t['pitch_mm']))
#                 f.write('Sharpness : {}\n'.format(t['sharpness']))
#         print('Inspection log written: ' + filename)
#         return filename
#     except Exception as e:
#         print('Could not write inspection log: ' + str(e))
#         return None



# # ── Inspection background logic ───────────────────────────────────────────────
# def _run_inspection():
#     """
#     Records (angle, depth_mm, pitch_mm, sharpness) every time REG 142 changes
#     by ≥ ANGLE_STEP°. No sharpness threshold — finalises by selecting the
#     sample with the highest sharpness score.
#     """
#     global inspection_active, last_inspection_summary
#     global last_frame, modbus_client, last_robot_angle

#     ANGLE_STEP = 0.1   # minimum angular change (°) before taking a new sample

#     samples            = []
#     event_log          = []
#     last_sampled_angle = None

#     def _evt(tag, msg):
#         ts   = time.strftime('%H:%M:%S')
#         line = f"[{ts}] {tag:5s} {msg}"
#         event_log.append(line)
#         print(line)

#     _evt('START', 'Calibration inspection recording started (angle-change gated, peak-sharpness mode)')

#     while inspection_active:
#         try:
#             # ── 1. Read current blade angle from REG 142 ──────────────────────
#             angle = last_robot_angle
#             if modbus_client and modbus_client.connected:
#                 val = modbus_client.read_robot_angle()
#                 if val is not None:
#                     angle = val
#                     last_robot_angle = angle

#             # ── 2. Skip if angle hasn't changed enough ────────────────────────
#             if last_sampled_angle is not None and abs(angle - last_sampled_angle) < ANGLE_STEP:
#                 time.sleep(0.05)
#                 continue

#             with camera_lock:
#                 if last_frame is None:
#                     time.sleep(0.05)
#                     continue
#                 frame = last_frame.copy()

#             analyzer = SerratedBladeAnalyzer(frame)
#             analyzer.preprocess_image()
#             analyzer.detect_blade_and_grinder()
#             stored = get_current_grinder_tip()
#             if stored: analyzer.grinder_tip = stored
#             analyzer.teeth_profiles = analyzer.extract_tooth_profiles()
#             stats = analyzer._get_closest_pair_stats()  # threshold no longer matters

#             if not stats:
#                 _evt('SKIP ', 'angle={:.2f}°  — no tooth pair detected'.format(angle))
#             elif stats['sharpness_score'] is None:
#                 _evt('SKIP ', 'angle={:.2f}°  — sharpness unavailable'.format(angle))
#             else:
#                 last_sampled_angle = angle
#                 samples.append({
#                     'angle':     round(angle, 2),
#                     'depth_mm':  round(stats['depth_mm'], 4),
#                     'pitch_mm':  round(stats['pitch_mm'], 4),
#                     'sharpness': stats['sharpness_score'],
#                 })
#                 _evt('OK   ', 'angle={:.2f}°  depth={:.4f}mm  pitch={:.4f}mm  sharp={}'.format(
#                               angle, stats['depth_mm'], stats['pitch_mm'], stats['sharpness_score']))
#                 live = samples[-1]
#                 last_inspection_summary = {
#                     'status':         'running',
#                     'samples':        len(samples),
#                     'live_angle':     live['angle'],
#                     'live_depth':     live['depth_mm'],
#                     'live_pitch':     live['pitch_mm'],
#                     'live_sharpness': live['sharpness'],
#                     'event_log':      list(event_log),
#                 }

#         except Exception as e:
#             _evt('ERR  ', 'sample error: {}'.format(e))
#         time.sleep(0.1)

#     # ── Finalise: pick the sample with the highest sharpness score ───────────
#     if samples:
#         peak = max(samples, key=lambda s: s['sharpness'])
#         _evt('DONE ', 'peak_sharpness: angle={}°  depth={}mm  pitch={}mm  sharp={}  '
#                       'samples={}'.format(
#                       peak['angle'], peak['depth_mm'], peak['pitch_mm'],
#                       peak['sharpness'], len(samples)))
#         last_inspection_summary = {
#             'status':         'complete',
#             'samples':        len(samples),
#             'peak_angle':     peak['angle'],
#             'peak_depth_mm':  peak['depth_mm'],
#             'peak_pitch_mm':  peak['pitch_mm'],
#             'peak_sharpness': peak['sharpness'],
#             'event_log':      list(event_log),
#             'curve':          samples,
#         }
#     else:
#         _evt('DONE ', 'no samples collected')
#         last_inspection_summary = {
#             'status':    'error',
#             'message':   'No samples collected',
#             'event_log': list(event_log),
#         }

#     _write_inspection_log(event_log, samples, [])


# def _teeth_inspect_watcher():
#     """
#     Polls REG 141 (calibration flag) and REG 142 (robot angle) every 150 ms.
#     Rising edge  (0→1): start _run_inspection thread.
#     Falling edge (1→0): set inspection_active=False so thread exits cleanly.
#     """
#     global client_connected, modbus_client, inspection_active
#     global last_inspection_summary, last_teeth_inspect_reg, last_robot_angle

#     while client_connected:
#         try:
#             if modbus_client and modbus_client.connected:
#                 val   = modbus_client.read_teeth_inspect()
#                 angle = modbus_client.read_robot_angle()
#                 if angle is not None:
#                     last_robot_angle = angle
#                 if val is not None:
#                     if val and not last_teeth_inspect_reg:
#                         # Rising edge → start
#                         if not inspection_active and camera_active and last_frame is not None:
#                             print("🔍 REG 141=1 — starting calibration inspection")
#                             last_inspection_summary = {'status':'running','samples':0,
#                                                        'live_angle':0,'live_depth':0,'live_pitch':0}
#                             inspection_active = True
#                             Thread(target=_run_inspection, daemon=True).start()
#                     elif not val and last_teeth_inspect_reg:
#                         # Falling edge → stop
#                         if inspection_active:
#                             print("🔍 REG 141=0 — stopping inspection")
#                             inspection_active = False
#                     last_teeth_inspect_reg = val
#         except Exception:
#             pass
#         time.sleep(0.15)


# # ── Modbus client ─────────────────────────────────────────────────────────────
# class BladeDataModbusClient:
#     """
#     Register map:
#       128  REG_BAY_ID         PC→Robot
#       129  REG_GRINDER_ID     PC→Robot
#       130  REG_ANGLE          PC→Robot  ×10
#       131  REG_DEPTH          PC→Robot  ×100
#       132  REG_LENGTH         PC→Robot  mm
#       133  REG_CONFIG_VERSION PC→Robot
#       134  REG_DETECTION_X    PC→Robot  ×10 signed
#       135  REG_DETECTION_Y    PC→Robot  ×10 signed
#       136  REG_STATUS         PC→Robot  0=none 1=ok 2=err
#       137  REG_START          PC→Robot  1=start 0=idle
#       138  REG_GRINDER_READY  Robot→PC  1=at position
#       139  REG_GRIND_START    PC→Robot  1=grind
#       140  REG_ESTOP          PC→Robot  1=HALT
#       141  REG_TEETH_INSPECT  Robot→PC  1=record 0=stop
#       142  REG_ROBOT_ANGLE    Robot→PC  ×10 signed degrees
#       143  REG_DETECTION_DEPTH PC→Robot  ×100 signed mm  (valley depth between adjacent teeth)
#     """
#     REG_BAY_ID         = 128
#     REG_GRINDER_ID     = 129
#     REG_ANGLE          = 130
#     REG_DEPTH          = 131
#     REG_LENGTH         = 132
#     REG_CONFIG_VERSION = 133
#     REG_DETECTION_X    = 134
#     REG_DETECTION_Y    = 135
#     REG_STATUS         = 136
#     REG_START          = 137
#     REG_GRINDER_READY  = 138
#     REG_GRIND_START    = 139
#     REG_ESTOP          = 140
#     REG_TEETH_INSPECT  = 141
#     REG_ROBOT_ANGLE    = 142
#     REG_DETECTION_DEPTH = 143  # PC→Robot, X-depth of valley between teeth (×100, signed)
#     REG_POST_CUT_DEPTH  = 150  # PC→Robot, measured groove depth after cut (×100 signed)

#     STATUS_NO_TEETH = 0; STATUS_TEETH_OK = 1; STATUS_ERROR = 2

#     def __init__(self, host='172.24.9.20', port=502, unit=1):
#         self.host=host; self.port=port; self.unit=unit
#         self.client=ModbusTcpClient(host, port=port); self.connected=False

#     def _s16(self, v): return v if v < 32768 else v - 65536

#     def connect(self):
#         if self.client.connect():
#             self.connected=True; print(f"✓ Connected to robot at {self.host}:{self.port}"); return True
#         self.connected=False; print(f"✗ Could not connect to {self.host}:{self.port}"); return False

#     def write_configuration(self, bay_id, grinder_id, angle, depth, length, config_version):
#         if not self.connected: return None
#         values=[int(bay_id),int(grinder_id),int(angle*10),int(depth*100),int(length),int(config_version)]
#         result=self.client.write_registers(address=self.REG_BAY_ID,values=values)
#         if not result.isError(): print(f"✓ Config written")
#         return result

#     def write_detection(self, x_mm, y_mm, status, depth_mm=0.0):
#         if not self.connected: return None

#         # Write depth FIRST (REG 143) so it's stable before STATUS goes high
#         depth_val = int(depth_mm * 100)
#         depth_u16 = depth_val if depth_val >= 0 else 65536 + depth_val
#         self.client.write_register(address=self.REG_DETECTION_DEPTH, value=depth_u16)

#         # Then write X/Y/STATUS contiguously (REG 134-136)
#         x_val = int(x_mm * 100);
#         y_val = int(y_mm * 100)
#         x_u16 = x_val if x_val >= 0 else 65536 + x_val
#         y_u16 = y_val if y_val >= 0 else 65536 + y_val
#         result = self.client.write_registers(address=self.REG_DETECTION_X,
#                                              values=[x_u16, y_u16, int(status)])
#         if not result.isError():
#             print(f"✓ Detection written: X={x_mm:.2f}mm Y={y_mm:.2f}mm "
#                   f"depth={depth_mm:.2f}mm status={status}")
#         return result

#     def write_post_cut_depth(self, depth_mm):
#         if not self.connected: return None
#         val = int(depth_mm * 100)
#         u16 = val if val >= 0 else 65536 + val
#         r = self.client.write_register(address=self.REG_POST_CUT_DEPTH, value=u16)
#         if not r.isError():
#             print(f"✓ Post-cut depth → REG 150: {depth_mm:.2f}mm")
#         return r

#     def start_loop(self):
#         if not self.connected: return None
#         r=self.client.write_register(address=self.REG_START,value=1)
#         if not r.isError(): print("✓ START=1"); return r

#     def stop_loop(self):
#         if not self.connected: return None
#         r=self.client.write_register(address=self.REG_START,value=0)
#         if not r.isError(): print("✓ START=0"); return r

#     def send_grind_start(self):
#         if not self.connected: return None
#         r=self.client.write_register(address=self.REG_GRIND_START,value=1)
#         if not r.isError(): print("✓ GRIND_START=1"); return r

#     def emergency_stop(self):
#         if not self.connected: return None
#         self.client.write_register(address=self.REG_START,value=0)
#         self.client.write_register(address=self.REG_GRIND_START,value=0)
#         r=self.client.write_register(address=self.REG_ESTOP,value=1)
#         if not r.isError(): print("🚨 EMERGENCY STOP SENT")
#         else: print(f"✗ E-STOP failed: {r}")
#         return r

#     def clear_estop(self):
#         if not self.connected: return None
#         r=self.client.write_register(address=self.REG_ESTOP,value=0)
#         if not r.isError(): print("✓ E-STOP cleared"); return r

#     def read_teeth_inspect(self):
#         if not self.connected: return None
#         r=self.client.read_holding_registers(address=self.REG_TEETH_INSPECT,count=1)
#         if r.isError(): return None
#         return bool(r.registers[0])

#     def read_robot_angle(self):
#         """REG 142 — blade angle ×10 signed → float degrees."""
#         if not self.connected: return None
#         r=self.client.read_holding_registers(address=self.REG_ROBOT_ANGLE,count=1)
#         if r.isError(): return None
#         return self._s16(r.registers[0]) / 10.0

#     def read_all_status(self):
#         """Read REG 134–143 (10 registers) in one shot."""
#         if not self.connected: return None
#         r = self.client.read_holding_registers(address=self.REG_DETECTION_X, count=10)
#         if r.isError(): return None
#         reg = r.registers
#         return {
#             'detection_x_mm': self._s16(reg[0]) / 100.0,
#             'detection_y_mm': self._s16(reg[1]) / 100.0,
#             'status': reg[2],
#             'start': reg[3],
#             'grinder_ready': reg[4],
#             'grind_start': reg[5],
#             'estop': reg[6],
#             'teeth_inspect': bool(reg[7]),
#             'robot_angle': self._s16(reg[8]) / 10.0,
#             'detection_depth_mm': self._s16(reg[9]) / 100.0,
#         }

#     def close(self):
#         self.client.close(); self.connected=False; print("✓ Modbus connection closed")


# # ── Flask routes ──────────────────────────────────────────────────────────────
# @app.route('/')
# def index():
#     try:
#         with open('robot_control_dashboard.html', 'r', encoding='utf-8') as f:
#             return f.read()
#     except FileNotFoundError:
#         import os
#         return f"<h1>robot_control_dashboard.html not found</h1><p>cwd:{os.getcwd()}</p>", 404

# @app.route('/api/blade/<blade_id>',methods=['GET'])
# def get_blade(blade_id):
#     import sqlite3
#     try:
#         conn=sqlite3.connect("blade_database.sqlite"); conn.row_factory=sqlite3.Row
#         cur=conn.cursor(); cur.execute("SELECT * FROM blades WHERE bade_id=?",(blade_id,))
#         row=cur.fetchone(); conn.close()
#         if row: return jsonify({"success":True,"blade":dict(row)})
#         return jsonify({"success":False,"message":f"Blade '{blade_id}' not found"})
#     except Exception as e: return jsonify({"success":False,"message":str(e)})

# @app.route('/api/connect',methods=['POST'])
# def connect():
#     global modbus_client,client_connected
#     data=request.json; host=data.get('host','172.24.9.20')
#     port=int(data.get('port',502)); unit=int(data.get('unit',1))
#     try:
#         modbus_client=BladeDataModbusClient(host=host,port=port,unit=unit)
#         if modbus_client.connect():
#             client_connected=True
#             Thread(target=_teeth_inspect_watcher,daemon=True).start()
#             return jsonify({'success':True,'message':f'Connected to robot at {host}:{port}'})
#         client_connected=False
#         return jsonify({'success':False,'message':f'Failed to connect to {host}:{port}'}),500
#     except Exception as e:
#         client_connected=False; return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/disconnect',methods=['POST'])
# def disconnect():
#     global modbus_client,client_connected,inspection_active
#     if modbus_client:
#         try:
#             inspection_active=False
#             modbus_client.close(); modbus_client=None; client_connected=False
#             return jsonify({'success':True,'message':'Disconnected'})
#         except Exception as e: return jsonify({'success':False,'message':str(e)}),500
#     return jsonify({'success':True,'message':'Already disconnected'})

# @app.route('/api/status',methods=['GET'])
# def get_status():
#     return jsonify({'connected':client_connected and modbus_client is not None})

# @app.route('/api/configuration', methods=['POST'])
# def send_configuration():
#     global current_grinder_id
#     if not modbus_client or not modbus_client.connected:
#         return jsonify({'success': False, 'message': 'Not connected'}), 400
#     data = request.json
#     try:
#         new_gid = int(data.get('grinder_id'))
#         result = modbus_client.write_configuration(
#             bay_id=int(data.get('bay_id')), grinder_id=new_gid,
#             angle=float(data.get('angle')), depth=float(data.get('depth')),
#             length=int(data.get('length')), config_version=int(data.get('config_version')))
#         if not (result and not result.isError()):
#             return jsonify({'success': False, 'message': 'Failed to send configuration'}), 500

#         global last_commanded_depth_mm
#         last_commanded_depth_mm = float(data.get('depth'))

#         switched = False
#         if new_gid != current_grinder_id:
#             print(f"🔄 Auto-switching camera: grinder {current_grinder_id} → {new_gid}")
#             was_active = camera_active
#             if was_active:
#                 _stop_camera_internal()
#             current_grinder_id = new_gid
#             if was_active:
#                 ok, msg = _start_camera_internal(new_gid)
#                 if not ok:
#                     return jsonify({'success': False,
#                                     'message': f'Config sent but camera switch failed: {msg}'}), 500
#             switched = True
#         return jsonify({'success': True,
#                         'message': f'Configuration sent (REG 128-133)'
#                                    f'{" + camera switched" if switched else ""}',
#                         'grinder_id': current_grinder_id,
#                         'camera_switched': switched})
#     except Exception as e:
#         return jsonify({'success': False, 'message': str(e)}), 500

# @app.route('/api/detection',methods=['POST'])
# def send_detection():
#     if not modbus_client or not modbus_client.connected:
#         return jsonify({'success':False,'message':'Not connected'}),400
#     data=request.json
#     try:
#         result=modbus_client.write_detection(x_mm=float(data.get('x_mm')),y_mm=float(data.get('y_mm')),status=int(data.get('status',1)))
#         if result and not result.isError(): return jsonify({'success':True,'message':'Detection data sent'})
#         return jsonify({'success':False,'message':'Failed to send detection'}),500
#     except Exception as e: return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/start',methods=['POST'])
# def start_robot():
#     if not modbus_client or not modbus_client.connected:
#         return jsonify({'success':False,'message':'Not connected'}),400
#     try:
#         result=modbus_client.start_loop()
#         if result and not result.isError(): return jsonify({'success':True,'message':'Loop started (START=1)'})
#         return jsonify({'success':False,'message':'Failed to start loop'}),500
#     except Exception as e: return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/stop',methods=['POST'])
# def stop_robot():
#     if not modbus_client or not modbus_client.connected:
#         return jsonify({'success':False,'message':'Not connected'}),400
#     try:
#         result=modbus_client.stop_loop()
#         if result and not result.isError(): return jsonify({'success':True,'message':'Loop stopped (START=0)'})
#         return jsonify({'success':False,'message':'Failed to stop loop'}),500
#     except Exception as e: return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/estop',methods=['POST'])
# def emergency_stop():
#     if not modbus_client or not modbus_client.connected:
#         return jsonify({'success':False,'message':'Not connected to robot'}),400
#     try:
#         result=modbus_client.emergency_stop()
#         if result and not result.isError(): return jsonify({'success':True,'message':'EMERGENCY STOP — REG 140=1'})
#         return jsonify({'success':False,'message':'Failed to send E-STOP'}),500
#     except Exception as e: return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/estop/clear',methods=['POST'])
# def clear_estop():
#     if not modbus_client or not modbus_client.connected:
#         return jsonify({'success':False,'message':'Not connected'}),400
#     try:
#         result=modbus_client.clear_estop()
#         if result and not result.isError(): return jsonify({'success':True,'message':'E-STOP cleared (REG 140=0)'})
#         return jsonify({'success':False,'message':'Failed to clear E-STOP'}),500
#     except Exception as e: return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/grind_start',methods=['POST'])
# def grind_start():
#     if not modbus_client or not modbus_client.connected:
#         return jsonify({'success':False,'message':'Not connected'}),400
#     data=request.json or {}
#     try:
#         if 'x_mm' in data and 'y_mm' in data:
#             modbus_client.write_detection(
#                 x_mm=float(data['x_mm']),
#                 y_mm=float(data['y_mm']),
#                 status=int(data.get('status', 1)),
#                 depth_mm=float(data.get('depth_mm', 0.0)),
#             )
#             global last_grind_depth_mm
#             last_grind_depth_mm = float(data.get('depth_mm', 0.0))
#         result=modbus_client.send_grind_start()
#         if result and not result.isError(): return jsonify({'success':True,'message':'GRIND_START=1 sent'})
#         return jsonify({'success':False,'message':'Failed to send GRIND_START'}),500
#     except Exception as e: return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/robot_registers',methods=['GET'])
# def robot_registers():
#     if not modbus_client or not modbus_client.connected:
#         return jsonify({'success':False,'message':'Not connected'}),400
#     try:
#         status=modbus_client.read_all_status()
#         if status: return jsonify({'success':True,'registers':status})
#         return jsonify({'success':False,'message':'Failed to read registers'}),500
#     except Exception as e: return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/camera/ready', methods=['GET'])
# def camera_ready():
#     return jsonify({'ready': camera_active and last_frame is not None})

# # ── Inspection endpoints ──────────────────────────────────────────────────────
# @app.route('/api/inspection/start',methods=['POST'])
# def start_inspection():
#     global inspection_active,last_inspection_summary
#     if not camera_active or last_frame is None:
#         return jsonify({'success':False,'message':'Camera not active'}),400
#     if inspection_active:
#         return jsonify({'success':False,'message':'Inspection already running'}),400
#     last_inspection_summary={'status':'running','samples':0,'live_angle':0,'live_depth':0,'live_pitch':0}
#     inspection_active=True
#     Thread(target=_run_inspection,daemon=True).start()
#     return jsonify({'success':True,'message':'Inspection started'})

# @app.route('/api/inspection/stop',methods=['POST'])
# def stop_inspection():
#     global inspection_active
#     if not inspection_active:
#         return jsonify({'success':False,'message':'Inspection not running'}),400
#     inspection_active=False
#     return jsonify({'success':True,'message':'Inspection stopping…'})

# @app.route('/api/inspection/status',methods=['GET'])
# def inspection_status_route():
#     return jsonify({'active':inspection_active,'result':last_inspection_summary,'current_angle':last_robot_angle})


# # ── PySpin system management (KEEP ALIVE for the whole process) ───────────────
# # System.GetInstance() + GetCameras() triggers a full Spinnaker device
# # discovery, which on Windows can take 30-40+ seconds (it probes every
# # network interface). We therefore do it ONCE and keep both the System and
# # the CameraList alive. Camera switches only DeInit/Init the camera object.

# def _get_pyspin_system(refresh=False):
#     """
#     Initialise Spinnaker once and keep it alive for the whole process.
#     refresh=True re-enumerates the camera list (only safe while no camera
#     is acquiring) — used if cameras were plugged in after startup.
#     """
#     global pyspin_system, pyspin_cam_list
#     if pyspin_system is None:
#         print("🎥 Initialising Spinnaker system (one-time discovery — may take a while)…")
#         t0 = time.perf_counter()
#         pyspin_system = PySpin.System.GetInstance()
#         pyspin_cam_list = pyspin_system.GetCameras()
#         print(f"✓ Spinnaker ready in {time.perf_counter()-t0:.1f}s "
#               f"({pyspin_cam_list.GetSize()} camera(s) found)")
#     elif refresh and not camera_active:
#         try:
#             pyspin_cam_list.Clear()
#         except Exception:
#             pass
#         pyspin_cam_list = pyspin_system.GetCameras()
#         print(f"✓ Camera list refreshed ({pyspin_cam_list.GetSize()} camera(s))")
#     return pyspin_system, pyspin_cam_list


# @atexit.register
# def _release_pyspin():
#     """Release Spinnaker cleanly when the process exits."""
#     global pyspin_cam, pyspin_cam_list, pyspin_system
#     try:
#         if pyspin_cam:
#             try:
#                 pyspin_cam.EndAcquisition()
#             except Exception:
#                 pass
#             try:
#                 pyspin_cam.DeInit()
#             except Exception:
#                 pass
#             pyspin_cam = None
#         if pyspin_cam_list is not None:
#             try:
#                 pyspin_cam_list.Clear()
#             except Exception:
#                 pass
#             pyspin_cam_list = None
#         if pyspin_system is not None:
#             try:
#                 pyspin_system.ReleaseInstance()
#             except Exception:
#                 pass
#             pyspin_system = None
#         print("✓ Spinnaker released")
#     except Exception:
#         pass


# # ── Camera ────────────────────────────────────────────────────────────────────
# def _stop_camera_internal():
#     """Stop capture and DeInit the camera. The PySpin System and CameraList
#     are intentionally KEPT ALIVE so the next start/switch is fast."""
#     global pyspin_cam, camera_active, camera_thread, last_frame
#     camera_active = False
#     th = camera_thread
#     camera_thread = None
#     if th and th.is_alive():
#         th.join(timeout=2.0)
#     with camera_lock:
#         if pyspin_cam:
#             try:
#                 pyspin_cam.EndAcquisition()
#             except Exception:
#                 pass
#             try:
#                 pyspin_cam.DeInit()
#             except Exception:
#                 pass
#             pyspin_cam = None
#         last_frame = None
#         # NOTE: system + cam_list intentionally kept alive (see _get_pyspin_system)


# def _start_camera_internal(grinder_id):
#     """Initialise and start PySpin camera for the given grinder id. Returns (ok, msg).
#     Uses the persistent system/camera list — no Spinnaker re-discovery."""
#     global pyspin_cam, camera_active, camera_thread
#     if camera_active:
#         return False, 'Camera already running (stop first)'
#     serial = CAMERA_SERIALS.get(grinder_id, '')
#     print(f"🎥 Starting FLIR camera for grinder {grinder_id} "
#           f"(serial='{serial or 'auto-index ' + str(grinder_id - 1)}')")

#     system, cam_list = _get_pyspin_system()
#     n = cam_list.GetSize()
#     if n == 0:
#         # Maybe cameras were plugged in after startup — refresh the list once
#         system, cam_list = _get_pyspin_system(refresh=True)
#         n = cam_list.GetSize()
#         if n == 0:
#             return False, 'No FLIR cameras detected'

#     selected = None
#     selected_idx = None
#     if serial:
#         for i in range(n):
#             cam = cam_list[i]
#             cam_sn = ''
#             try:
#                 tldev = cam.GetTLDeviceNodeMap()
#                 sn_node = PySpin.CStringPtr(tldev.GetNode('DeviceSerialNumber'))
#                 if PySpin.IsReadable(sn_node):
#                     cam_sn = sn_node.GetValue()
#                 del sn_node, tldev
#             except Exception:
#                 cam_sn = ''
#             if cam_sn == serial:
#                 selected_idx = i
#                 del cam
#                 break
#             del cam
#         if selected_idx is None:
#             return False, f"Camera with serial '{serial}' not found for grinder {grinder_id}"
#         selected = cam_list[selected_idx]
#     else:
#         idx = grinder_id - 1
#         if not (0 <= idx < n):
#             return False, f'Camera index {idx} out of range (have {n})'
#         selected = cam_list[idx]

#     try:
#         pyspin_cam = selected
#         pyspin_cam.Init()
#         _configure_pyspin_camera()
#         pyspin_cam.BeginAcquisition()
#     except PySpin.SpinnakerException as ex:
#         # Clean up the half-initialised camera so a retry is possible
#         try:
#             if pyspin_cam:
#                 pyspin_cam.DeInit()
#         except Exception:
#             pass
#         pyspin_cam = None
#         return False, f'Camera init failed: {ex}'

#     camera_active = True
#     camera_thread = Thread(target=_camera_capture_thread, daemon=True)
#     camera_thread.start()
#     print(f"✓ FLIR camera started for grinder {grinder_id}")
#     return True, f'Camera started for grinder {grinder_id}'


# @app.route('/api/camera/start', methods=['POST'])
# def start_camera():
#     global current_grinder_id
#     data = request.json or {}
#     if 'grinder_id' in data:
#         current_grinder_id = int(data['grinder_id'])
#     ok, msg = _start_camera_internal(current_grinder_id)
#     if ok:
#         return jsonify({'success': True, 'message': msg, 'grinder_id': current_grinder_id})
#     return jsonify({'success': False, 'message': msg}), 500


# @app.route('/api/camera/stop', methods=['POST'])
# def stop_camera():
#     try:
#         _stop_camera_internal()
#         return jsonify({'success': True, 'message': 'Camera stopped'})
#     except Exception as e:
#         return jsonify({'success': False, 'message': str(e)}), 500

# @app.route('/api/camera/switch', methods=['POST'])
# def switch_camera():
#     """Switch active grinder/camera. Stops + restarts camera if it was running."""
#     global current_grinder_id
#     data = request.json or {}
#     new_gid = int(data.get('grinder_id', current_grinder_id))
#     if new_gid not in CAMERA_SERIALS:
#         return jsonify({'success': False, 'message': f'Unknown grinder_id {new_gid}'}), 400
#     was_active = camera_active
#     if was_active:
#         _stop_camera_internal()
#     current_grinder_id = new_gid
#     if was_active:
#         ok, msg = _start_camera_internal(new_gid)
#         if not ok:
#             return jsonify({'success': False, 'message': f'Switch failed: {msg}',
#                             'grinder_id': new_gid}), 500
#         return jsonify({'success': True, 'grinder_id': new_gid,
#                         'message': f'Switched to grinder {new_gid} (camera restarted)'})
#     return jsonify({'success': True, 'grinder_id': new_gid,
#                     'message': f'Switched to grinder {new_gid} (camera was off)'})

# @app.route('/api/camera/list', methods=['GET'])
# def list_cameras():
#     """Enumerate detected FLIR cameras. Camera must be stopped to (re)enumerate.
#     Uses the persistent Spinnaker system — no full re-discovery."""
#     if camera_active:
#         return jsonify({'success': False, 'message': 'Stop camera first to list devices',
#                         'mapping': CAMERA_SERIALS,
#                         'current_grinder_id': current_grinder_id}), 400
#     try:
#         # Refresh the persistent list (safe: camera is not active)
#         system, cl = _get_pyspin_system(refresh=True)
#         cams = []
#         n = cl.GetSize()
#         for i in range(n):
#             cam = cl[i]
#             sn_value = 'unknown'
#             md_value = 'unknown'
#             try:
#                 tldev = cam.GetTLDeviceNodeMap()
#                 sn = PySpin.CStringPtr(tldev.GetNode('DeviceSerialNumber'))
#                 md = PySpin.CStringPtr(tldev.GetNode('DeviceModelName'))
#                 if PySpin.IsReadable(sn): sn_value = sn.GetValue()
#                 if PySpin.IsReadable(md): md_value = md.GetValue()
#                 # Drop refs to nodes/nodemap BEFORE the camera goes out of scope
#                 del sn, md, tldev
#             except Exception as e:
#                 sn_value = 'error'
#                 md_value = str(e)
#             cams.append({'index': i, 'serial': sn_value, 'model': md_value})
#             # Drop the camera ref every iteration — critical for -1004 fix
#             del cam
#         return jsonify({'success': True, 'cameras': cams,
#                         'mapping': CAMERA_SERIALS,
#                         'current_grinder_id': current_grinder_id})
#     except Exception as e:
#         return jsonify({'success': False, 'message': str(e)}), 500

# @app.route('/api/camera/mapping', methods=['POST'])
# def set_camera_mapping():
#     """Update {grinder_id: serial} map and persist to disk."""
#     global CAMERA_SERIALS
#     data = request.json or {}
#     try:
#         new_map = {int(k): str(v) for k, v in (data.get('mapping') or {}).items()}
#         CAMERA_SERIALS.update(new_map)
#         save_camera_serials()
#         return jsonify({'success': True, 'mapping': CAMERA_SERIALS})
#     except Exception as e:
#         return jsonify({'success': False, 'message': str(e)}), 500

# @app.route('/api/grinder/current', methods=['GET'])
# def get_current_grinder():
#     return jsonify({'success': True,
#                     'current_grinder_id': current_grinder_id,
#                     'tip': (list(get_current_grinder_tip()) if get_current_grinder_tip() else None),
#                     'all_tips': {k: list(v) for k, v in stored_grinder_tips.items()},
#                     'mapping': CAMERA_SERIALS})

# def _configure_pyspin_camera():
#     global pyspin_cam,camera_config
#     try:
#         nodemap=pyspin_cam.GetNodeMap()
#         node_acq=PySpin.CEnumerationPtr(nodemap.GetNode('AcquisitionMode'))
#         if PySpin.IsWritable(node_acq): node_acq.SetIntValue(node_acq.GetEntryByName('Continuous').GetValue())
#         node_fr_en=PySpin.CBooleanPtr(nodemap.GetNode('AcquisitionFrameRateEnable'))
#         if PySpin.IsWritable(node_fr_en): node_fr_en.SetValue(True)
#         node_fr=PySpin.CFloatPtr(nodemap.GetNode('AcquisitionFrameRate'))
#         if PySpin.IsWritable(node_fr): node_fr.SetValue(min(node_fr.GetMax(),camera_config['frame_rate']))
#         # node_exp_auto=PySpin.CEnumerationPtr(nodemap.GetNode('ExposureAuto'))
#         # if PySpin.IsWritable(node_exp_auto): node_exp_auto.SetIntValue(node_exp_auto.GetEntryByName('Off').GetValue())
#         # node_exp=PySpin.CFloatPtr(nodemap.GetNode('ExposureTime'))
#         # if PySpin.IsWritable(node_exp): node_exp.SetValue(min(node_exp.GetMax(),camera_config['exposure_time']))
#         node_gain_auto=PySpin.CEnumerationPtr(nodemap.GetNode('GainAuto'))
#         if PySpin.IsWritable(node_gain_auto): node_gain_auto.SetIntValue(node_gain_auto.GetEntryByName('Off').GetValue())
#         # node_gain=PySpin.CFloatPtr(nodemap.GetNode('Gain'))
#         # if PySpin.IsWritable(node_gain): node_gain.SetValue(min(node_gain.GetMax(),camera_config['gain']))
#     except PySpin.SpinnakerException as ex: print(f"⚠ Camera config warning: {ex}")


# # ── Camera settings (live tuning: exposure / gain / white balance / fps …) ────
# # These read and write Spinnaker feature nodes on the running camera. Reads are
# # open to viewers; writes go through the control lock (POST is gated) so only the
# # controller can change the shared camera. Node names follow the GenICam SFNC
# # standard used by FLIR/Teledyne cameras.

# def _cam_read_enum(nm, name):
#     try:
#         node = PySpin.CEnumerationPtr(nm.GetNode(name))
#         if not PySpin.IsReadable(node):
#             return None
#         entries = []
#         for i in range(node.GetNumEntries()):
#             e = PySpin.CEnumEntryPtr(node.GetEntryByIndex(i))
#             if PySpin.IsAvailable(e) and PySpin.IsReadable(e):
#                 entries.append(e.GetSymbolic())
#         cur = PySpin.CEnumEntryPtr(node.GetCurrentEntry())
#         return {'value': cur.GetSymbolic() if PySpin.IsReadable(cur) else None,
#                 'entries': entries,
#                 'writable': bool(PySpin.IsWritable(node))}
#     except Exception:
#         return None

# def _cam_read_float(nm, name):
#     try:
#         node = PySpin.CFloatPtr(nm.GetNode(name))
#         if not PySpin.IsReadable(node):
#             return None
#         return {'value': round(float(node.GetValue()), 3),
#                 'min': round(float(node.GetMin()), 3),
#                 'max': round(float(node.GetMax()), 3),
#                 'writable': bool(PySpin.IsWritable(node))}
#     except Exception:
#         return None

# def _cam_read_bool(nm, name):
#     try:
#         node = PySpin.CBooleanPtr(nm.GetNode(name))
#         if not PySpin.IsReadable(node):
#             return None
#         return {'value': bool(node.GetValue()),
#                 'writable': bool(PySpin.IsWritable(node))}
#     except Exception:
#         return None

# def _cam_set_enum(nm, name, symbolic):
#     node = PySpin.CEnumerationPtr(nm.GetNode(name))
#     if not PySpin.IsWritable(node):
#         raise RuntimeError(f'{name} not writable')
#     entry = PySpin.CEnumEntryPtr(node.GetEntryByName(str(symbolic)))
#     if not PySpin.IsReadable(entry):
#         raise RuntimeError(f'{name}={symbolic} not available')
#     node.SetIntValue(entry.GetValue())

# def _cam_set_float(nm, name, value):
#     node = PySpin.CFloatPtr(nm.GetNode(name))
#     if not PySpin.IsWritable(node):
#         raise RuntimeError(f'{name} not writable (is its Auto mode still on?)')
#     v = max(node.GetMin(), min(node.GetMax(), float(value)))
#     node.SetValue(v)

# def _cam_set_bool(nm, name, value):
#     node = PySpin.CBooleanPtr(nm.GetNode(name))
#     if not PySpin.IsWritable(node):
#         raise RuntimeError(f'{name} not writable')
#     node.SetValue(bool(value))

# def _get_camera_settings():
#     global pyspin_cam
#     if not (camera_active and pyspin_cam):
#         return {'success': False, 'message': 'Camera not active'}
#     with camera_lock:
#         try:
#             nm = pyspin_cam.GetNodeMap()
#             return {
#                 'success': True,
#                 'exposure_auto':      _cam_read_enum(nm, 'ExposureAuto'),
#                 'exposure_time':      _cam_read_float(nm, 'ExposureTime'),   # microseconds
#                 'gain_auto':          _cam_read_enum(nm, 'GainAuto'),
#                 'gain':               _cam_read_float(nm, 'Gain'),           # dB
#                 'white_balance_auto': _cam_read_enum(nm, 'BalanceWhiteAuto'),# color cams only
#                 'frame_rate_enable':  _cam_read_bool(nm, 'AcquisitionFrameRateEnable'),
#                 'frame_rate':         _cam_read_float(nm, 'AcquisitionFrameRate'),
#                 'gamma_enable':       _cam_read_bool(nm, 'GammaEnable'),
#                 'gamma':              _cam_read_float(nm, 'Gamma'),
#                 'black_level':        _cam_read_float(nm, 'BlackLevel'),
#                 'grinder_id':         current_grinder_id,
#             }
#         except Exception as e:
#             return {'success': False, 'message': str(e)}

# @app.route('/api/camera/settings', methods=['GET'])
# def camera_settings_get():
#     return jsonify(_get_camera_settings())

# @app.route('/api/camera/settings', methods=['POST'])
# def camera_settings_set():
#     from flask import request
#     global pyspin_cam, camera_config
#     if not (camera_active and pyspin_cam):
#         return jsonify({'success': False, 'message': 'Camera not active'}), 400
#     data = request.json or {}
#     applied, errors = [], []

#     def _try(label, fn):
#         try:
#             fn(); applied.append(label)
#         except Exception as e:
#             errors.append(f'{label}: {e}')

#     def _is_auto(v):
#         return str(v) in ('Continuous', 'Once')

#     with camera_lock:
#         try:
#             nm = pyspin_cam.GetNodeMap()
#         except Exception as e:
#             return jsonify({'success': False, 'message': f'nodemap error: {e}'}), 500

#         # Order matters: set Auto modes BEFORE their manual values, because
#         # ExposureTime/Gain are only writable once their Auto is Off.
#         if 'exposure_auto' in data:
#             _try('exposure_auto', lambda: _cam_set_enum(nm, 'ExposureAuto', data['exposure_auto']))
#         if data.get('exposure_time') is not None and not _is_auto(data.get('exposure_auto')):
#             _try('exposure_time', lambda: _cam_set_float(nm, 'ExposureTime', data['exposure_time']))

#         if 'gain_auto' in data:
#             _try('gain_auto', lambda: _cam_set_enum(nm, 'GainAuto', data['gain_auto']))
#         if data.get('gain') is not None and not _is_auto(data.get('gain_auto')):
#             _try('gain', lambda: _cam_set_float(nm, 'Gain', data['gain']))

#         if 'white_balance_auto' in data:
#             _try('white_balance_auto', lambda: _cam_set_enum(nm, 'BalanceWhiteAuto', data['white_balance_auto']))

#         # Frame rate: must enable manual frame-rate control before setting it.
#         if 'frame_rate_enable' in data:
#             _try('frame_rate_enable', lambda: _cam_set_bool(nm, 'AcquisitionFrameRateEnable', data['frame_rate_enable']))
#         if data.get('frame_rate') is not None and data.get('frame_rate_enable', True):
#             _try('frame_rate', lambda: _cam_set_float(nm, 'AcquisitionFrameRate', data['frame_rate']))

#         if 'gamma_enable' in data:
#             _try('gamma_enable', lambda: _cam_set_bool(nm, 'GammaEnable', data['gamma_enable']))
#         if data.get('gamma') is not None:
#             _try('gamma', lambda: _cam_set_float(nm, 'Gamma', data['gamma']))

#         if data.get('black_level') is not None:
#             _try('black_level', lambda: _cam_set_float(nm, 'BlackLevel', data['black_level']))

#     # Persist frame rate so a camera restart keeps it.
#     if data.get('frame_rate') is not None:
#         try: camera_config['frame_rate'] = float(data['frame_rate'])
#         except Exception: pass

#     fresh = _get_camera_settings()
#     print(f"🎛  Camera settings applied={applied}" + (f" errors={errors}" if errors else ""))
#     return jsonify({'success': len(errors) == 0, 'applied': applied,
#                     'errors': errors, 'settings': fresh})


# def _camera_capture_thread():
#     global pyspin_cam,camera_active,last_frame
#     processor=PySpin.ImageProcessor()
#     processor.SetColorProcessing(PySpin.SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR)
#     while camera_active:
#         try:
#             image_result=pyspin_cam.GetNextImage(1000)
#             if not image_result.IsIncomplete():
#                 pf=image_result.GetPixelFormat()
#                 if pf==PySpin.PixelFormat_BGR8: frame=image_result.GetNDArray()
#                 elif pf==PySpin.PixelFormat_Mono8: frame=cv2.cvtColor(image_result.GetNDArray(),cv2.COLOR_GRAY2BGR)
#                 else: frame=processor.Convert(image_result,PySpin.PixelFormat_BGR8).GetNDArray()
#                 frame=cv2.rotate(frame,cv2.ROTATE_90_COUNTERCLOCKWISE)
#                 with camera_lock: last_frame=frame.copy()
#                 image_result.Release()
#         except PySpin.SpinnakerException: time.sleep(0.01)
#         except Exception as e:
#             if camera_active: print(f"⚠ Frame error: {e}")
#             time.sleep(0.01)

# def draw_detection_overlay(frame,detection_result):
#     overlay=frame.copy()
#     if not detection_result: return overlay
#     try:
#         gt=(detection_result.get('grinder_tip_x_px'),detection_result.get('grinder_tip_y_px'))
#         if gt and gt[0]>0:
#             gti=(int(gt[0]),int(gt[1]))
#             cv2.circle(overlay,gti,12,(0,255,255),3)
#             cv2.putText(overlay,"GRINDER",(gti[0]+20,gti[1]-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
#         vx,vy=detection_result.get('valley_x_px'),detection_result.get('valley_y_px')
#         if vx and vy:
#             vp=(int(vx),int(vy)); cv2.circle(overlay,vp,10,(255,0,255),-1); cv2.circle(overlay,vp,12,(255,255,255),2)
#             cv2.putText(overlay,f"({detection_result.get('x_mm',0):+.1f},{detection_result.get('y_mm',0):+.1f})mm",(vp[0]-35,vp[1]-15),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,255),2)
#             if gt and gt[0]>0: cv2.arrowedLine(overlay,vp,(int(gt[0]),int(gt[1])),(0,255,255),2,tipLength=0.02)
#         # NoSine overlay: deduped tops (green stars) + candidate valleys (blue dots)
#         if last_overlay_pts:
#             for (ax, ay) in last_overlay_pts.get('apexes', []):
#                 cv2.drawMarker(overlay, (int(ax), int(ay)), (0, 255, 0),
#                                markerType=cv2.MARKER_STAR, markerSize=12, thickness=2)
#             for (cvx, cvy) in last_overlay_pts.get('valleys', []):
#                 cv2.circle(overlay, (int(cvx), int(cvy)), 5, (255, 128, 0), -1)
#         # Sine envelope is drawn from the fresh per-frame fit in get_camera_frame (gated by the
#         # dashboard 'sine' overlay mode via sine_overlay_enabled), not from the stale loop fit here.
#     except Exception as e: print(f"Overlay error: {e}")
#     return overlay

# @app.route('/api/camera/frame')
# def get_camera_frame():
#     global camera_active,last_frame,last_detection_result
#     if not camera_active or last_frame is None:
#         blank=np.zeros((480,640,3),dtype=np.uint8); _,buf=cv2.imencode('.jpg',blank)
#         return Response(buf.tobytes(),mimetype='image/jpeg')
#     try:
#         with camera_lock: frame=last_frame.copy() if last_frame is not None else np.zeros((480,640,3),dtype=np.uint8)
#         if last_detection_result: frame=draw_detection_overlay(frame,last_detection_result)
#         if sine_overlay_enabled:
#             if live_sine_overlay and (time.time()-live_sine_overlay.get('t',0))<1.0:
#                 try:
#                     draw_sine_overlay(frame,live_sine_overlay['apexes'],
#                                       live_sine_overlay['valleys'],live_sine_overlay['info'])
#                 except Exception as _e:
#                     print(f"[sine_overlay] live draw error: {_e}")
#             else:
#                 hint=('SINE: set pitch > 0 to enable fit' if pitch_mm<=0
#                       else 'SINE: waiting for fit (need grinder tip + teeth)')
#                 cv2.putText(frame,hint,(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,128),2)
#         ret,buf=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])
#         return Response(buf.tobytes() if ret else np.zeros((480,640,3),dtype=np.uint8),mimetype='image/jpeg')
#     except:
#         blank=np.zeros((480,640,3),dtype=np.uint8); _,buf=cv2.imencode('.jpg',blank)
#         return Response(buf.tobytes(),mimetype='image/jpeg')

# @app.route('/api/camera/capture',methods=['POST'])
# def capture_frame():
#     if not camera_active or last_frame is None:
#         return jsonify({'success':False,'message':'Camera not active'}),400
#     try:
#         with camera_lock: frame=last_frame.copy()
#         filename=f'capture_{time.strftime("%Y%m%d_%H%M%S")}.jpg'
#         cv2.imwrite(filename,frame)   # explicit user action — keep the actual save
#         return jsonify({'success':True,'message':'Captured','filename':filename})
#     except Exception as e: return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/detection/analyze',methods=['POST'])
# def analyze_current_frame():
#     global camera_active,last_frame,last_detection_result
#     if not camera_active or last_frame is None:
#         return jsonify({'success':False,'message':'Camera not active'}),400
#     try:
#         with camera_lock: frame_to_process=last_frame.copy()
#         analyzer=SerratedBladeAnalyzer(frame_to_process); result=analyzer.analyze_frame()
#         if result:
#             last_detection_result=result
#             return jsonify({'success':True,'detection':result,'message':f"Valley {result.get('valley_id','N/A')}"})
#         return jsonify({'success':False,'message':'No teeth detected'}),404
#     except Exception as e: return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/detection/measure_post_cut', methods=['POST'])
# def measure_post_cut():
#     """Triggered on GRIND_START 1→0. Measures the just-cut valley's depth,
#     writes it to REG 150, and returns measured vs expected for validation."""
#     global last_post_cut_result
#     if not camera_active or last_frame is None:
#         return jsonify({'success': False, 'message': 'Camera not active'}), 400
#     data = request.json or {}
#     settle_ms = int(data.get('settle_ms', 150))
#     time.sleep(settle_ms / 1000.0)   # let grinder retract / frame settle
#     try:
#         with camera_lock:
#             frame = last_frame.copy()
#         an = SerratedBladeAnalyzer(frame)
#         an.preprocess_image(); an.detect_blade_and_grinder()
#         stored = get_current_grinder_tip()
#         if stored: an.grinder_tip = stored
#         an.teeth_profiles = an.extract_tooth_profiles()
#         meas = an.measure_grinder_valley_depth()
#         if not meas:
#             return jsonify({'success': False,
#                             'message': 'Could not measure post-cut valley'}), 404

#         commanded = last_commanded_depth_mm
#         pre_cut   = last_grind_depth_mm
#         measured  = meas['depth_mm']
#         # Expected FINAL valley depth = commanded depth (REG 131), measured from the
#         # tooth-tip line. The commanded value IS the target total depth, not an
#         # increment on the existing groove — so expected = commanded, NOT pre_cut + commanded.
#         expected  = commanded
#         delta     = (measured - expected) if expected is not None else None

#         if modbus_client and modbus_client.connected:
#             modbus_client.write_post_cut_depth(measured)

#         last_post_cut_result = {
#             'measured_depth_mm':  measured,
#             'commanded_depth_mm': commanded,
#             'pre_cut_depth_mm':   pre_cut,
#             'expected_depth_mm':  round(expected, 3) if expected is not None else None,
#             'delta_mm':           round(delta, 3) if delta is not None else None,
#             'valley_id':          meas['valley_id'],
#             'valley_x_px':        meas['valley_x_px'],
#             'valley_y_px':        meas['valley_y_px'],
#             'ts':                 time.strftime('%H:%M:%S'),
#         }
#         return jsonify({'success': True, 'result': last_post_cut_result})
#     except Exception as e:
#         import traceback; traceback.print_exc()
#         return jsonify({'success': False, 'message': str(e)}), 500

# @app.route('/api/detection/send_auto',methods=['POST'])
# def send_auto_detection():
#     global camera_active,last_frame,modbus_client
#     if not camera_active or last_frame is None:
#         return jsonify({'success':False,'message':'Camera not active'}),400
#     if not modbus_client or not modbus_client.connected:
#         return jsonify({'success':False,'message':'Not connected'}),400
#     try:
#         with camera_lock: frame_to_process=last_frame.copy()
#         analyzer=SerratedBladeAnalyzer(frame_to_process); result=analyzer.analyze_frame()
#         if not result: return jsonify({'success':False,'message':'No teeth detected'}),404
#         modbus_result = modbus_client.write_detection(
#             x_mm=result['x_mm'],
#             y_mm=result['y_mm'],
#             status=result['status'],
#             depth_mm=result.get('depth_x_mm', 0.0),
#         )
#         if modbus_result and not modbus_result.isError():
#             return jsonify({'success':True,'detection':result,'message':f"Valley {result.get('valley_id','N/A')} sent"})
#         return jsonify({'success':False,'message':'Failed to send to robot'}),500
#     except Exception as e: return jsonify({'success':False,'message':str(e)}),500

# @app.route('/api/detection/status',methods=['GET'])
# def get_detection_status():
#     return jsonify({'enabled':detection_enabled,'last_result':last_detection_result,'pixels_per_mm':pixels_per_mm,'pitch_mm':pitch_mm,'sine_overlay':sine_overlay_enabled})


# @app.route('/api/detection/sine_overlay', methods=['GET', 'POST'])
# def set_sine_overlay():
#     global sine_overlay_enabled
#     if request.method == 'POST':
#         data = request.json or {}
#         sine_overlay_enabled = bool(data.get('enabled', False))
#         print(f"[sine_overlay] live envelope {'SHOWN' if sine_overlay_enabled else 'HIDDEN'}")
#     return jsonify({'success': True, 'enabled': sine_overlay_enabled})

# @app.route('/api/detection/pitch', methods=['POST'])
# def set_pitch():
#     global pitch_mm
#     data = request.json or {}
#     val  = data.get('pitch_mm', 0)
#     try:
#         pitch_mm = max(0.0, float(val))
#         msg = (f'Pitch = {pitch_mm:.3f} mm — '
#                f"sine-fit {'ENABLED' if pitch_mm > 0 else 'DISABLED'}")
#         print(f'[pitch] {msg}')
#         return jsonify({'success': True, 'pitch_mm': pitch_mm, 'message': msg})
#     except (TypeError, ValueError) as e:
#         return jsonify({'success': False, 'message': str(e)}), 400

# @app.route('/api/detection/calibrate',methods=['POST'])
# def calibrate_detection():
#     global pixels_per_mm
#     data=request.json; new_ppm=data.get('pixels_per_mm')
#     if new_ppm and new_ppm>0:
#         pixels_per_mm=float(new_ppm); return jsonify({'success':True,'pixels_per_mm':pixels_per_mm})
#     return jsonify({'success':False,'message':'Invalid value'}),400

# @app.route('/api/detection/update_grinder', methods=['POST'])
# def update_grinder_position():
#     if not camera_active or last_frame is None:
#         return jsonify({'success': False, 'message': 'Camera not active'}), 400
#     try:
#         with camera_lock:
#             frame_to_process = last_frame.copy()
#         analyzer = SerratedBladeAnalyzer(frame_to_process)
#         analyzer.analyze_frame(use_stored_grinder=False)
#         if analyzer.grinder_tip:
#             set_current_grinder_tip(analyzer.grinder_tip)
#             tip = get_current_grinder_tip()
#             return jsonify({'success': True,
#                             'grinder_id': current_grinder_id,
#                             'grinder_tip': {'x': int(tip[0]), 'y': int(tip[1])},
#                             'message': f'Grinder {current_grinder_id} tip updated: {tip}'})
#         return jsonify({'success': False, 'message': 'Could not detect grinder'}), 404
#     except Exception as e:
#         return jsonify({'success': False, 'message': str(e)}), 500

# def _capture_grinder_average(duration_s=2.0, settle_ms=20):
#     """
#     Record grinder tip detections for `duration_s` and return a robust average.
#     The grinder vibrates laterally during operation, so a single-frame
#     'SET GRINDER' can land off-centre. Averaging ~50 frames and rejecting
#     gross V-fit failures (MAD on distance-from-median) gives a stable tip.
#     """
#     global last_frame
#     if not camera_active or last_frame is None:
#         return {'success': False, 'message': 'Camera not active'}

#     tips = []
#     deadline = time.time() + duration_s
#     while time.time() < deadline:
#         with camera_lock:
#             frame = last_frame.copy() if last_frame is not None else None
#         if frame is not None:
#             try:
#                 analyzer = SerratedBladeAnalyzer(frame)
#                 analyzer.preprocess_image()
#                 analyzer.detect_blade_and_grinder()
#                 if analyzer.grinder_tip is not None:
#                     tips.append((float(analyzer.grinder_tip[0]),
#                                  float(analyzer.grinder_tip[1])))
#             except Exception:
#                 pass
#         time.sleep(settle_ms / 1000.0)

#     if len(tips) < 3:
#         return {'success': False,
#                 'message': f'Too few valid detections ({len(tips)}) — check lighting/grinder'}

#     pts = np.array(tips, dtype=float)
#     med = np.median(pts, axis=0)
#     d   = np.linalg.norm(pts - med, axis=1)            # distance of each point from median
#     mad = np.median(np.abs(d - np.median(d))) or 1.0   # robust spread of those distances
#     keep = d <= (np.median(d) + 3.0 * 1.4826 * mad)    # 3σ-equivalent gate
#     kept = pts[keep] if keep.sum() >= 3 else pts

#     avg = kept.mean(axis=0)
#     tip = (int(round(avg[0])), int(round(avg[1])))
#     set_current_grinder_tip(tip)

#     return {
#         'success': True,
#         'tip': {'x': tip[0], 'y': tip[1]},
#         'samples':  int(len(tips)),
#         'kept':     int(keep.sum()),
#         'rejected': int(len(tips) - int(keep.sum())),
#         'x_std':    round(float(kept[:, 0].std()), 2),
#         'y_std':    round(float(kept[:, 1].std()), 2),
#         'grinder_id': current_grinder_id,
#     }

# @app.route('/api/detection/set_grinder_manual', methods=['POST'])
# def set_grinder_manual():
#     data = request.json or {}
#     try:
#         x = int(round(float(data['x'])))
#         y = int(round(float(data['y'])))
#     except (KeyError, TypeError, ValueError):
#         return jsonify({'success': False, 'message': 'Provide numeric x and y'}), 400
#     set_current_grinder_tip((x, y))
#     return jsonify({'success': True, 'grinder_id': current_grinder_id,
#                     'grinder_tip': {'x': x, 'y': y},
#                     'message': f'Grinder {current_grinder_id} tip set manually: ({x}, {y})'})


# @app.route('/api/detection/set_grinder_average', methods=['POST'])
# def set_grinder_average():
#     if not camera_active or last_frame is None:
#         return jsonify({'success': False, 'message': 'Camera not active'}), 400
#     data = request.json or {}
#     try:
#         duration = max(0.5, min(float(data.get('duration_s', 2.0)), 10.0))
#     except (TypeError, ValueError):
#         duration = 2.0
#     result = _capture_grinder_average(duration_s=duration)
#     return jsonify(result), (200 if result.get('success') else 404)

# @app.route('/api/detection/teeth_profiles', methods=['GET'])
# def get_teeth_profiles():
#     try:
#         frame_to_process = None
#         if camera_active and last_frame is not None:
#             with camera_lock: frame_to_process = last_frame.copy()
#         stored = get_current_grinder_tip()
#         if frame_to_process is None:
#             grinder = {'x': int(stored[0]), 'y': int(stored[1])} if stored else None
#             return jsonify({'success': True, 'teeth': [], 'grinder_tip': grinder, 'num_teeth': 0,
#                             'grinder_id': current_grinder_id})
#         analyzer = SerratedBladeAnalyzer(frame_to_process)
#         analyzer.preprocess_image(); analyzer.detect_blade_and_grinder()
#         analyzer.draw_grinder_v_overlay(frame_to_process)

#         profiles = analyzer.extract_tooth_profiles()
#         grinder_tip = None
#         if pitch_mm > 0 and stored:
#             global live_sine_overlay
#             _apx, _vly, _info, _ = apply_sine_correction(
#                 profiles, stored, pixels_per_mm, pitch_mm,
#                 blade_edge_points=analyzer.blade_edge_points,
#                 min_teeth_for_fit=2,
#                 baseline_poly_degree=1)
#             if _info:
#                 # Cache the fresh fit so the live feed (get_camera_frame) can draw it
#                 # when the dashboard overlay selector is in 'sine' mode.
#                 live_sine_overlay = {'apexes': _apx, 'valleys': _vly,
#                                      'info': _info, 't': time.time()}
#         if stored: analyzer.grinder_tip = stored
#         if analyzer.grinder_tip:
#             grinder_tip = {'x': int(analyzer.grinder_tip[0]), 'y': int(analyzer.grinder_tip[1])}
#         elif stored:
#             grinder_tip = {'x': int(stored[0]), 'y': int(stored[1])}
#         teeth = [{'tooth_id': t.tooth_id,
#                   'tip': {'x': int(t.grinding_point[0]), 'y': int(t.grinding_point[1])},
#                   'top_valley': {'x': int(t.top_valley[0]), 'y': int(t.top_valley[1])},
#                   'bottom_valley': {'x': int(t.bottom_valley[0]), 'y': int(t.bottom_valley[1])},
#                   'angle': round(float(t.angle), 2), 'height': round(float(t.height), 2)}
#                  for t in profiles]
#         return jsonify({'success': True, 'teeth': teeth, 'grinder_tip': grinder_tip,
#                         'num_teeth': len(teeth), 'grinder_id': current_grinder_id})
#     except Exception as e:
#         import traceback; traceback.print_exc()
#         return jsonify({'success': False, 'message': str(e)}), 500


# @app.route('/api/detection/grinder_status', methods=['GET'])
# def get_grinder_status():
#     tip = get_current_grinder_tip()
#     return jsonify({
#         'success': True,
#         'grinder_id': current_grinder_id,
#         'grinder_tip': ({'x': int(tip[0]), 'y': int(tip[1])} if tip else None),
#         'stored': tip is not None,
#         'all_tips': {str(k): {'x': int(v[0]), 'y': int(v[1])} for k, v in stored_grinder_tips.items()},
#         'mapping': CAMERA_SERIALS,
#     })


# if __name__=='__main__':
#     import logging
#     logging.getLogger('werkzeug').setLevel(logging.ERROR)   # stop logging every request

#     print("="*70)
#     print("🤖 BLADE GRINDER CONTROL SYSTEM")
#     print("   REG 134-136: Detection X/Y/Status")
#     print("   REG 137-140: START / GRINDER_READY / GRIND_START / E-STOP")
#     print("   REG 141:     TEETH_INSPECT  (Robot→PC, 1=record ON, 0=record OFF)")
#     print("   REG 142:     ROBOT_ANGLE    (Robot→PC, ×10 signed degrees)")
#     print("="*70)

#     # Warm up Spinnaker at startup so the slow one-time discovery happens
#     # BEFORE the operator starts working — camera start/switch is then fast.
#     try:
#         _get_pyspin_system()
#     except Exception as e:
#         print(f"⚠ Spinnaker warm-up failed (camera will retry on first start): {e}")

#     app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
"""
Standalone Flask Backend for Robot Control Dashboard
Blade grinder system – updated Modbus loop structure:

  PC writes X/Y + status  →  START=1
  Robot moves              →  sets GRINDER_READY=1
  PC detects (camera on)   →  writes new X/Y, sends GRIND_START=1
  Robot grinds, resets     →  GRIND_START=0  (ready for next cut)
  Repeat per tooth

  REG 141 = TEETH_INSPECT : Robot sets 1 to start calibration, 0 to stop.
  REG 142 = ROBOT_ANGLE   : Robot continuously writes current blade angle (×10, signed).
  While REG 141 = 1 the system records (angle, depth, pitch) only when
  REG 142 changes by ≥ 0.1° — no duplicate samples at the same angle.
  On falling edge (1→0) results are finalised; dashboard shows the
  angle and pitch at the maximum-depth point.

PERFORMANCE NOTES (Windows):
  * The PySpin System + CameraList are now initialised ONCE and kept alive for
    the whole process. Camera switches only DeInit/Init the camera itself —
    no more 40 s Spinnaker re-discovery on every switch.
  * debug_valid_mask.png write is disabled (DEBUG_SAVE_MASK flag).
  * werkzeug per-request logging silenced, debug=False, threaded=True.
"""

from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from pymodbus.client import ModbusTcpClient
import PySpin
import cv2
import numpy as np
from scipy import ndimage
from scipy.stats import theilslopes   # robust line fit (median of pairwise slopes)
from threading import Lock, RLock, Thread
import time
import atexit
from dataclasses import dataclass
from typing import List, Tuple

from sine_fit_core import apply_sine_correction, draw_sine_overlay
import blade_scan   # whole-blade pre-grind scan (stitching, plan, calibration)

app = Flask(__name__)
CORS(app)

# ══════════════════════════════════════════════════════════════════════════════
# ONE CONTROLLER, MANY VIEWERS
# ------------------------------------------------------------------------------
# Exactly one browser ("the controller") may perform actions that change the
# machine (connect, config, start/stop, grind, camera, calibration, etc.).
# Everyone else is a read-only VIEWER: they see the live camera + status but
# their control actions are rejected with HTTP 423.
#
# EXCEPTION: EMERGENCY STOP (/api/estop) is allowed from ANY device, always.
#
# Enforcement is a single before_request hook keyed on the URL path, so no
# individual route needs to change. The controller proves identity with an
# opaque token (X-Control-Token header). A heartbeat keeps the lock alive;
# if the controller's tab closes or freezes, the lock auto-frees after
# CONTROL_TIMEOUT so the machine can't get stuck view-only forever.
# ══════════════════════════════════════════════════════════════════════════════
import uuid as _uuid
import hmac as _hmac
import os as _os
control_lock  = Lock()
control_state = {'token': None, 'name': None, 'last_heartbeat': 0.0}
CONTROL_TIMEOUT = 15.0   # seconds without a heartbeat before control auto-releases

# Control PIN — required to TAKE control (and to force a takeover). The current
# holder refreshing its own lock does NOT need it. Set it by creating a file
# named control_pin.txt next to this script; otherwise the default below is used.
CONTROL_PIN = '2468'
_pin_file = 'control_pin.txt'
if _os.path.exists(_pin_file):
    try:
        _p = open(_pin_file).read().strip()
        if _p:
            CONTROL_PIN = _p
            print(f"🔐 Control PIN loaded from {_pin_file}")
    except Exception as _e:
        print(f"⚠ Could not read {_pin_file}: {_e} — using default PIN")
else:
    print(f"🔐 Using DEFAULT control PIN. Create {_pin_file} with your own PIN to change it.")

def _check_pin(pin):
    # constant-time compare so the PIN can't be guessed by timing
    return _hmac.compare_digest(str(pin), str(CONTROL_PIN))

# POST paths that a viewer IS allowed to hit (everything else POST is gated)
CONTROL_EXEMPT_PATHS = {
    '/api/estop',              # EMERGENCY STOP — always allowed, any device
    '/api/control/acquire',
    '/api/control/release',
    '/api/control/heartbeat',
    '/api/control/status',
}

def _controller_active():
    """True if someone currently holds control and their heartbeat is fresh."""
    return (control_state['token'] is not None
            and (time.time() - control_state['last_heartbeat']) < CONTROL_TIMEOUT)

def _path_needs_control(path, method):
    # Only mutating actions are gated. GET/HEAD/OPTIONS (status, camera frame,
    # register reads, etc.) are always open so viewers can watch everything.
    if method != 'POST':
        return False
    if not path.startswith('/api/'):
        return False
    if path in CONTROL_EXEMPT_PATHS:
        return False
    return True

@app.before_request
def _enforce_single_controller():
    from flask import request
    if not _path_needs_control(request.path, request.method):
        return  # not a gated action → let it through
    token = request.headers.get('X-Control-Token', '')
    with control_lock:
        if not _controller_active():
            return jsonify({'success': False, 'control_error': True,
                            'message': 'No device has taken control yet. '
                                       'Click “Take Control” first.'}), 423
        if token != control_state['token']:
            return jsonify({'success': False, 'control_error': True,
                            'message': f"View-only mode — {control_state['name']} "
                                       f"currently has control."}), 423
    # token matches active controller → allowed to proceed

# ── Dashboard input values (shared by every device) ──────────────────────────
# Fields the dashboard has no other source for (robot IP, bay / grinder / angle /
# depth / length, V-blade inputs, ...). Saved here, not in each browser, so a page
# refresh — on any device — shows the last values typed on the controlling device.
# Saving needs control (it is a POST); reading is open so viewers mirror the values.
import json as _ui_json
import math as _ui_math
import re as _ui_re
UI_INPUTS_FILE = 'dashboard_inputs.json'
_ui_inputs_lock = Lock()
_ui_inputs = {'values': {}, 'rev': 0}
try:
    with open(UI_INPUTS_FILE) as _f:
        _d = _ui_json.load(_f)
    if isinstance(_d, dict) and isinstance(_d.get('values'), dict):
        _ui_inputs = {'values': _d['values'], 'rev': int(_d.get('rev', 0))}
    print(f"✓ Dashboard inputs loaded ({len(_ui_inputs['values'])} fields)")
except FileNotFoundError:
    pass
except Exception as _e:
    print(f"⚠ Could not read {UI_INPUTS_FILE}: {_e}")


def _ui_clean_value(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return v if _ui_math.isfinite(v) else None
    return str(v)[:200]


@app.route('/api/ui/inputs', methods=['GET'])
def ui_inputs_get():
    with _ui_inputs_lock:
        return jsonify({'success': True, 'values': dict(_ui_inputs['values']),
                        'rev': _ui_inputs['rev']})


@app.route('/api/ui/inputs', methods=['POST'])
def ui_inputs_set():
    data = request.json or {}
    vals = data.get('values')
    if not isinstance(vals, dict):
        return jsonify({'success': False, 'message': 'values must be an object'}), 400
    clean = {k: _ui_clean_value(v) for k, v in vals.items()
             if isinstance(k, str) and _ui_re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,39}', k)}
    with _ui_inputs_lock:
        merged = dict(_ui_inputs['values']); merged.update(clean)
        if len(merged) > 200:
            return jsonify({'success': False, 'message': 'too many fields'}), 400
        rev = _ui_inputs['rev'] + 1
        tmp = UI_INPUTS_FILE + '.tmp'
        try:
            with open(tmp, 'w') as f:
                _ui_json.dump({'values': merged, 'rev': rev}, f, indent=1)
            _os.replace(tmp, UI_INPUTS_FILE)         # atomic: never a half-written file
        except Exception as e:
            return jsonify({'success': False, 'message': f'could not save: {e}'}), 500
        _ui_inputs['values'] = merged; _ui_inputs['rev'] = rev
    return jsonify({'success': True, 'rev': rev, 'saved': list(clean)})


@app.route('/api/control/status', methods=['GET'])
def control_status():
    from flask import request
    token = request.headers.get('X-Control-Token', '') or request.args.get('token', '')
    with control_lock:
        active = _controller_active()
        return jsonify({
            'success': True,
            'has_controller': active,
            'controller_name': control_state['name'] if active else None,
            'you_are_controller': bool(active and token and token == control_state['token']),
            'timeout_s': CONTROL_TIMEOUT,
        })

@app.route('/api/control/acquire', methods=['POST'])
def control_acquire():
    from flask import request
    data  = request.json or {}
    name  = (str(data.get('name') or 'Operator')).strip()[:40] or 'Operator'
    force = bool(data.get('force', False))
    pin   = data.get('pin', '')
    hdr_token = request.headers.get('X-Control-Token', '')
    with control_lock:
        active = _controller_active()
        # Current holder refreshing its own lock (heartbeat / rename) → no PIN.
        if active and hdr_token and hdr_token == control_state['token']:
            control_state['last_heartbeat'] = time.time()
            if name:
                control_state['name'] = name
            return jsonify({'success': True, 'token': hdr_token,
                            'name': control_state['name'], 'reacquired': True})
        # Any real take-over of control requires the PIN.
        if not _check_pin(pin):
            return jsonify({'success': False, 'pin_error': True,
                            'message': 'Incorrect control PIN.'}), 403
        if active and not force:
            return jsonify({'success': False, 'control_error': True,
                            'held_by': control_state['name'],
                            'message': f"{control_state['name']} currently has control."}), 409
        # PIN OK and (free, expired, or forced) → grant a fresh token.
        new_token = _uuid.uuid4().hex
        control_state['token'] = new_token
        control_state['name']  = name
        control_state['last_heartbeat'] = time.time()
        print(f"🕹  Control acquired by '{name}'"
              f"{' (FORCED takeover)' if (active and force) else ''}")
        return jsonify({'success': True, 'token': new_token, 'name': name,
                        'forced': bool(active and force)})

@app.route('/api/control/heartbeat', methods=['POST'])
def control_heartbeat():
    from flask import request
    token = request.headers.get('X-Control-Token', '') or (request.json or {}).get('token', '')
    with control_lock:
        if _controller_active() and token == control_state['token']:
            control_state['last_heartbeat'] = time.time()
            return jsonify({'success': True, 'you_are_controller': True})
        active = _controller_active()
        return jsonify({'success': True, 'you_are_controller': False,
                        'has_controller': active,
                        'controller_name': control_state['name'] if active else None})

@app.route('/api/control/release', methods=['POST'])
def control_release():
    from flask import request
    # Accept token via header, ?token= (for navigator.sendBeacon), or JSON body.
    token = (request.headers.get('X-Control-Token', '')
             or request.args.get('token', '')
             or (request.get_json(silent=True) or {}).get('token', ''))
    with control_lock:
        if control_state['token'] is not None and token == control_state['token']:
            print(f"🕹  Control released by '{control_state['name']}'")
            control_state['token'] = None
            control_state['name']  = None
            control_state['last_heartbeat'] = 0.0
            return jsonify({'success': True, 'released': True})
        return jsonify({'success': True, 'released': False})

# ── Debug flags ───────────────────────────────────────────────────────────────
DEBUG_SAVE_MASK = False   # True → write debug_valid_mask.png on every analysis (SLOW on Windows)

# ── Grinder detection tuning ──────────────────────────────────────────────────
# Search area for the grinder's left edge. The scan starts to the RIGHT of the
# blade's actual right edge (+ GRINDER_GAP_FRAC) and covers rows from
# GRINDER_SCAN_TOP_FRAC*h down to GRINDER_SCAN_BOT_FRAC*h.
GRINDER_SCAN_TOP_FRAC = 1.0 / 3.0   # top of scan band (fraction of image height)
GRINDER_SCAN_BOT_FRAC = 1.0         # bottom of scan band
GRINDER_GAP_FRAC      = 0.02        # gap right of the blade edge (fraction of width)
GRINDER_MIN_DARK_PX   = 5           # min dark pixels in a row to count as grinder
BLADE_LIMIT_FRAC      = 0.70        # blade lives in the left N of the frame

# Threshold for "grinder dark". 'otsu' self-calibrates on the scan region and is
# strongly recommended: the grinder is near-black (~18 grey) while the background
# is ~150-190 WITH a top-to-bottom gradient, so any fixed fraction of a
# background mean sampled at the top can fall below the background at the bottom
# and make the scan return vignette contours instead of the grinder.
# Set to a number (e.g. 100) to force an absolute grey level instead.
GRINDER_THRESH_MODE = 'otsu'        # 'otsu' | <int absolute grey level>

# A real V-grinder has a known included angle. If the fitted V is outside this
# range the fit is not a grinder (glare, blade, empty frame) → report no tip
# rather than silently handing the robot a bogus coordinate.
GRINDER_ANGLE_MIN = 50.0
GRINDER_ANGLE_MAX = 105.0
# If the V-fit fails, fall back to the leftmost dark pixel (the ROUNDED NOSE,
# ~12 px / 0.16 mm right of the true vertex)? False = safer: report no tip.
GRINDER_ALLOW_NOSE_FALLBACK = False

# ── Teeth detection tuning (LATTICE method) ───────────────────────────────────
# The blade is water-jet cut, so the teeth form a REGULAR LATTICE: every tooth
# sits at y_k = phase + k*pitch. Instead of finding each tooth independently
# (which produces duplicates/misses and needs a dedupe hack), we fit those two
# numbers using every sample of the edge, then generate the teeth from the model.
#
# Why this survives damage: bending/breakage is LATERAL (X) and amplitude.
# The lattice constrains LONGITUDINAL (Y). They are orthogonal, so a bent or
# broken tooth cannot move the lattice — it becomes a measurable residual
# against the model instead of contaminating it.
DETECTION_METHOD = 'lattice'          # 'lattice' | 'legacy'

LATTICE_SUBPIX_EDGE     = True        # interpolate the grey ramp for the edge (13um -> ~3um)
LATTICE_DETREND_DEGREE  = 2           # polynomial for the blade's own curve/tilt
LATTICE_PITCH_SEARCH_LO = 0.85        # coherence search bracket, x nominal pitch
LATTICE_PITCH_SEARCH_HI = 1.15        # ±15 % of nominal — tight enough to exclude the 3/2
                                      # harmonic (222 px at 2 mm nominal) while still
                                      # tolerating real manufacturing spread and pixel
                                      # quantisation.  Water-jet blades are cut to < 0.5 %
                                      # pitch error, so ±15 % gives enormous headroom.
                                      # NOTE: do NOT widen above ~1.40 — the 3/2 sub-harmonic
                                      # of P (at 1.5×P) is fully coherent and will win.
LATTICE_SNAP_TOL_FRAC   = 0.20        # snap lattice->real peak within +/- this fraction of pitch
LATTICE_FREEZE_PITCH    = True        # measure pitch once per blade, then reuse (it cannot
                                      # legitimately change mid-blade on a water-jet blade)

# Confidence gates. Below any of these the frame REFUSES to produce coordinates
# (returns None -> status 2) rather than handing the robot a guess.
LATTICE_MIN_QUALITY        = 0.15     # coherence gate: "is this periodic at all?"
                                      # Lowered from 0.20 → 0.15 because during grinding
                                      # the wheel briefly occludes some teeth, dropping
                                      # coherence to ~0.18 on otherwise-good blades.
                                      # The sine_fit seed provides a validated pitch even
                                      # when the phasor is noisy, so a slightly lower gate
                                      # is safe — a non-blade surface gives coherence < 0.05.
LATTICE_MIN_PHASE_STRENGTH = 0.15     # phasor phase gate (same reasoning as above)
LATTICE_MIN_SNAP_FRAC      = 0.50     # fraction of lattice teeth actually seen in the image
LATTICE_PITCH_TOLERANCE    = 0.1     # measured vs configured pitch mismatch -> reject
                                      # (catches "wrong blade loaded for this config")

# ── Damaged-tooth handling ────────────────────────────────────────────────────
# Classification thresholds, relative to the blade's own robust (median) geometry.
LATTICE_BENT_FRAC = 0.25   # |lateral residual| > this * tooth depth  -> BENT (also floored
                           # at 3*MAD of the blade's own residual scatter)
LATTICE_WORN_FRAC = 0.50   # tip amplitude     < this * median amp    -> WORN/BROKEN
# Policy:
#   True  = grind at the IDEAL lattice position (restores intended geometry;
#           a bent tooth gets more taken off its bent side). Recommended.
#   False = follow the observed (deformed) tooth positions, like the legacy code.
LATTICE_GRIND_IDEAL    = True
LATTICE_GRIND_MISSING  = True   # still grind the groove beside a missing tooth?
LATTICE_MAX_DAMAGED    = 0      # 0 = no limit; else refuse the blade above this many
                                # BENT+MISSING+WORN teeth (scrap threshold)

# What does the reported lateral position (robot Y) point AT?
#   'tip_line'    = the tooth-tip line (what the legacy detector reported).
#                   The robot positions to the tips and then plunges by the
#                   depth sent on REG 143. Y and depth are INDEPENDENT.
#   'valley_floor'= the bottom of the groove. Y then ALREADY INCLUDES the depth,
#                   so the robot must NOT plunge by REG 143 as well or it will
#                   over-cut by exactly the tooth depth (~0.6 mm on your blades).
# Keep 'tip_line' unless the robot program is changed to match.
LATTICE_VALLEY_X_REF = 'tip_line'

# Minimum distance (mm) a candidate valley must be ABOVE the grinder before it
# is considered a valid target.  Valleys closer than this are assumed to be
# already-ground (or still under the grinder wheel) and are skipped.
# Increase if the same valley is being ground twice; decrease if the nearest
# unground valley is being skipped on the first approach.
# Rule of thumb: pitch_mm × 0.4 is safe (avoids re-grinding the last cut),
# pitch_mm × 0.6 forces at least one full tooth gap.
VALLEY_MIN_ABOVE_MM = 1.0   # default: 0.5× the 2mm pitch = one half-tooth clearance

# Which teeth may define the LATERAL model (tip line + tooth depth)?
# Teeth at/below the grinder have already been cut and are shorter; including
# them pulls the tip line inward at the grinder end and makes the extrapolated
# valley X too shallow (this is why sine_fit_core filters to above-grinder,
# full-height teeth — see its section 4). The Y model (pitch/phase) is NOT
# filtered: grinding changes tooth depth, not tooth spacing, so every tooth in
# frame is a valid vote for the lattice.
LATTICE_FIT_ABOVE_GRINDER_ONLY = True
LATTICE_FULL_HEIGHT_FRAC       = 0.85   # tooth must be >= this * median height to
                                        # define the tip line / depth

# ── Global state ──────────────────────────────────────────────────────────────
modbus_client    = None
client_connected = False

pyspin_system   = None   # kept alive for the whole process (see _get_pyspin_system)
pyspin_cam      = None
pyspin_cam_list = None   # kept alive for the whole process
camera_lock     = Lock()
camera_active   = False
camera_thread   = None
last_frame      = None
camera_config   = {'frame_rate': 30.0 }

blade_analyzer        = None
last_detection_result = None
last_sine_overlay     = None   # {'apexes','valleys','info'} from last successful sine fit (for live overlay)
last_overlay_pts      = None   # NoSine build: {'apexes','valleys'} deduped tops + candidate valleys for overlay
sine_overlay_enabled  = False  # toggled by the dashboard overlay selector ('sine' mode); hides the live envelope otherwise
live_sine_overlay     = None   # {'apexes','valleys','info','t'} fresh per-frame fit cached by /teeth_profiles for the live feed
detection_enabled     = False
pixels_per_mm           = 76.812
pitch_mm                = 0.0    # 0.0 = disabled; set from dashboard
grinder_positions_file  = 'grinder_positions.json'   # was grinder_position.json (singular)
stored_grinder_tips     = {}                         # {grinder_id: (x, y)}

# Camera-per-grinder mapping. Edit camera_serials.json after first run to assign
# FLIR serial numbers to each grinder. Empty string = fall back to index (gid-1).
camera_serials_file = 'camera_serials.json'
CAMERA_SERIALS      = {1: '', 2: ''}
current_grinder_id  = 1

# ── Inspection state ──────────────────────────────────────────────────────────
inspection_active       = False
inspection_thread       = None
last_inspection_summary = None
last_teeth_inspect_reg  = False
last_robot_angle        = 0.0

# ── Post-cut depth validation ─────────────────────────────────────────────────
last_grind_depth_mm     = None   # pre-cut groove depth (depth sent with last GRIND_START)
last_commanded_depth_mm = None   # commanded depth from last config (REG 131)
last_post_cut_result    = None   # last post-cut measurement (for dashboard + REG 150)
last_frame_ts           = 0.0    # time.time() when last_frame arrived (scan needs post-stop frames)

# ── Whole-blade pre-grind scan (see blade_scan.py) ────────────────────────────
# The robot steps the blade past the fixed camera BEFORE grinding (REG 160-170),
# every frame is placed in blade coordinates from the robot position, the whole
# edge is fitted once (pitch, straight tip line, every valley), and grinding
# then takes its moves from that plan instead of from each local frame.
SCAN_SETTLE_S           = 0.05   # extra wait after the robot reports a stop
SCAN_RESULT_TIMEOUT_S   = 30.0
SCAN_LENGTH_MARGIN_MM   = 5.0    # auto scan length = blade length + this
SCAN_CROSSCHECK_DX_MM   = 0.15   # warn if plan and live detector disagree along the blade
calib_store             = blade_scan.CalibrationStore('camera_calibration.json',
                                                      default_ppm=pixels_per_mm)
scan_settings_file      = 'scan_settings.json'
scan_settings           = {'enabled': False,   # REG 160: robot scans before grinding
                           'use_plan': True,   # grind from the plan when one is ready
                           'step_mm': 0.0,     # 0 = auto (50 % overlap)
                           'length_mm': 0.0,   # 0 = auto (blade length + margin)
                           'pre_mm': 0.0,      # 0 = auto
                           'depth_mode': 'fixed',  # 'fixed' = REG 131 from the configuration
                                                   # 'auto'  = deepest valley + min_cut_mm
                           'min_cut_mm': 0.05,
                           'max_depth_mm': 0.0,    # auto mode safety limit (0 = no limit)
                           'valley_offsets': True, # grind off-pitch valleys at their measured position
                           'cut_mode': 'sweep',    # 'sweep' = up & down stepped cuts, 'direct' = straight plunge
                           'plunge_vel_mm_s': 0.5, # direct-in feed speed
                           'plunge_dwell_s': 1.0,  # dwell at full depth
                           'plunge_z_mm': 0.0,     # height on the wheel (offset from the sweep centre)
                           'sweep_up_vel_mm_s': 3.0,    # up & down: up stroke at constant depth
                           'sweep_down_vel_mm_s': 5.0,  # up & down: down stroke (steps the depth)
                           'spark_vel_mm_s': 10.0,      # up & down: spark-out pass
                           'offset_min_mm': 0.03,  # ignore smaller shifts
                           'frame_h': 0,       # remembered so auto works with camera off
                           # V-edge blade (REG 186-189). Set per blade with SEND CONFIGURATION.
                           'review_before_grind': False,  # hold each plan until the operator picks valleys
                           # Multiple passes: each pass removes at most its own depth of cut, with
                           # its own cutting motion; the blade is rescanned before every pass after
                           # the first; the last pass finishes at the target depth.
                           'multi_pass': False,
                           'passes': [{'cut_mm': 0.30, 'cut_mode': 'sweep', 'plunge_vel_mm_s': 0.5,
                                       'plunge_dwell_s': 1.0, 'plunge_z_mm': 0.0,
                                       'sweep_up_vel_mm_s': 3.0, 'sweep_down_vel_mm_s': 5.0,
                                       'spark_vel_mm_s': 10.0},
                                      {'cut_mm': 0.05, 'cut_mode': 'sweep', 'plunge_vel_mm_s': 0.3,
                                       'plunge_dwell_s': 1.5, 'plunge_z_mm': 0.0,
                                       'sweep_up_vel_mm_s': 2.0, 'sweep_down_vel_mm_s': 3.0,
                                       'spark_vel_mm_s': 5.0}],
                           'v_blade': False,
                           'v_angle_deg': 0.0,  # tilt of EACH side away from straight
                           'v_len1_mm': 0.0,    # start end -> V point, along the tooth line
                           'v_invert': False}   # flip the robot's turn direction
V_APEX_MARGIN_MM        = 10.0   # must match v_apex_margin in modbus.drl (scanned past the V point)
V_HALF2_LEAD_MM         = 3.0    # must match v_half2_lead in modbus.drl (V point this far before the grinder)
# Locate scan (straight scan of a V blade): the PC keeps the tooth tip closest to the
# grinder V_TRACK_GAP_MM away from it, moving the robot out at once when the tips come
# closer than V_TRACK_MIN_MM and back in (at most V_TRACK_MAX_IN_MM per stop) when they
# drift further than V_TRACK_MAX_MM. The camera sees ~half a frame ahead of the grinder,
# so a rising tip is seen before it gets there.
V_TRACK_GAP_MM          = 3.0
V_TRACK_MIN_MM          = 2.5
V_TRACK_MAX_MM          = 4.0
V_TRACK_MAX_IN_MM       = 1.5
V_TRACK_MAX_OUT_MM      = 5.0

last_config_length_mm   = None
# Robot axis mapping per grinder (REG 171). Use it when a grinder's along-blade
# direction is the robot's Y axis, or runs the other way.
axis_map_file           = 'axis_map.json'
axis_maps               = {}     # {grinder_id: {'swap_xy','invert_along','invert_lateral'}}
scan_lock               = RLock()
scan_session            = None   # blade_scan.ScanSession while/after scanning
scan_plan               = None   # dict from blade_scan.fit_plan (None = no plan)
scan_profile_plot       = None   # decimated merged profile for the dashboard
scan_state              = {'phase': 'idle', 'message': 'No scan yet', 'robot_state': 0,
                           'frames': 0, 'started': None, 'finished': None, 'saved': None,
                           'issued': 0, 'last_move': None, 'crosscheck': None,
                           'refine': None, 'coverage': None, 'warnings': []}
robot_pos               = {'seq': 0, 'x': None, 'y': None, 'z': None, 't': 0.0}
# What the robot reports it used on its last cut (REG 182-185), mm/s; 0 = no cut yet
cut_used                = {'up': 0.0, 'down': 0.0, 'spark': 0.0, 'plunge': 0.0, 't': 0.0}




# ── Grinder position persistence ──────────────────────────────────────────────
def load_grinder_positions():
    """Load per-grinder tip positions. Migrates old single-file format if found."""
    global stored_grinder_tips
    import os, json
    if os.path.exists(grinder_positions_file):
        try:
            with open(grinder_positions_file, 'r') as f:
                data = json.load(f)
                stored_grinder_tips = {int(k): tuple(v) for k, v in data.items()}
                print(f"✓ Loaded grinder positions: {stored_grinder_tips}")
        except Exception as e:
            print(f"⚠ Could not load grinder positions: {e}")
            stored_grinder_tips = {}
    elif os.path.exists('grinder_position.json'):
        # Migrate old single-position file → grinder 1
        try:
            with open('grinder_position.json', 'r') as f:
                data = json.load(f)
                stored_grinder_tips = {1: tuple(data['grinder_tip'])}
                print(f"✓ Migrated old grinder position → grinder 1: {stored_grinder_tips[1]}")
                save_grinder_positions()
        except Exception as e:
            print(f"⚠ Migration failed: {e}")
            stored_grinder_tips = {}
    else:
        stored_grinder_tips = {}


def save_grinder_positions():
    import json
    try:
        data = {str(k): [int(v[0]), int(v[1])] for k, v in stored_grinder_tips.items()}
        with open(grinder_positions_file, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"✓ Saved grinder positions: {stored_grinder_tips}")
    except Exception as e:
        print(f"⚠ Could not save grinder positions: {e}")


def get_current_grinder_tip():
    return stored_grinder_tips.get(current_grinder_id)


def set_current_grinder_tip(tip):
    stored_grinder_tips[current_grinder_id] = (int(tip[0]), int(tip[1]))
    save_grinder_positions()


def load_camera_serials():
    global CAMERA_SERIALS
    import os, json
    if os.path.exists(camera_serials_file):
        try:
            with open(camera_serials_file, 'r') as f:
                data = json.load(f)
                CAMERA_SERIALS = {int(k): str(v) for k, v in data.items()}
                print(f"✓ Loaded camera serials: {CAMERA_SERIALS}")
        except Exception as e:
            print(f"⚠ Could not load camera serials: {e}")
    else:
        save_camera_serials()  # write default file so user can edit it


def save_camera_serials():
    import json
    try:
        with open(camera_serials_file, 'w') as f:
            json.dump({str(k): v for k, v in CAMERA_SERIALS.items()}, f, indent=4)
    except Exception as e:
        print(f"⚠ Could not save camera serials: {e}")


load_grinder_positions()
load_camera_serials()


def _dedupe_clusters(profiles, y_threshold_mm=0.2, grinder_tip=None, select=None):
    """
    Collapse groups of teeth at nearly-identical Y positions into a single
    representative tooth per cluster. This removes duplicate detections
    without skipping any real teeth.

    Clustering rule: consecutive teeth within `y_threshold_mm` of each other
    are treated as the same physical tooth.

    Representative selection:
      - If grinder_tip provided → closest to grinder
      - Otherwise → rightmost (max X)  [original behavior]

    Args:
        profiles: list of ToothProfile, ordered by Y
        y_threshold_mm: cluster spacing threshold in millimeters
        grinder_tip: optional (x, y) to bias selection toward grinder

    Returns:
        New list with one representative tooth per cluster.
    """
    global pixels_per_mm

    if not profiles:
        return []

    threshold_px = y_threshold_mm * pixels_per_mm
    gt = grinder_tip if grinder_tip else get_current_grinder_tip()

    deduped = []
    i = 0
    while i < len(profiles):
        # Build cluster starting at i
        cluster = [profiles[i]]
        j = i + 1
        while j < len(profiles):
            if abs(cluster[-1].grinding_point[1] - profiles[j].grinding_point[1]) < threshold_px:
                cluster.append(profiles[j])
                j += 1
            else:
                break

        # Pick representative
        if len(cluster) == 1:
            best = cluster[0]
        elif select == 'tallest':
            # Most-protruding tip = the real tooth; a duplicate is a smaller bump beside it
            best = max(cluster, key=lambda t: t.height)
        elif gt:
            # Closest to grinder
            best = min(cluster, key=lambda t: (
                                                      (t.grinding_point[0] - gt[0]) ** 2 +
                                                      (t.grinding_point[1] - gt[1]) ** 2
                                              ) ** 0.5)
        else:
            # Rightmost (original behavior)
            best = max(cluster, key=lambda t: t.grinding_point[0])

        deduped.append(best)
        i = j  # jump past the entire cluster

    return deduped


# ══════════════════════════════════════════════════════════════════════════════
# LATTICE MATH — pitch, phase, sub-pixel refinement
# Pure functions (no camera/state) so they can be unit-tested.
# ══════════════════════════════════════════════════════════════════════════════

def _parabolic_offset(y0, y1, y2):
    """Sub-sample offset of a peak from the 3 samples straddling it (-1..1)."""
    den = y0 - 2.0 * y1 + y2
    if abs(den) < 1e-9:
        return 0.0
    return float(np.clip(0.5 * (y0 - y2) / den, -1.0, 1.0))


def _subpix_edge_x(row_gray, x_int, level):
    """
    Refine an edge to sub-pixel by linear-interpolating where the grey level
    crosses `level` between pixel x_int and x_int+1.

    The thresholded pixel is quantised to 1 px (= 13 um at 76.8 px/mm) and moves
    with threshold/lighting drift; the intensity ramp does not.
    """
    n = len(row_gray)
    x0 = int(x_int)
    if x0 < 0 or x0 >= n - 1:
        return float(x0)
    v0 = float(row_gray[x0]); v1 = float(row_gray[x0 + 1])
    if v1 == v0:
        return float(x0)
    t = (level - v0) / (v1 - v0)
    if not (0.0 <= t <= 1.0):
        return float(x0)
    return x0 + t


def _coherence(y, w, tot, P):
    """Phasor coherence 0..1 of weighted samples at trial period P."""
    return float(abs(np.sum(w * np.exp(2j * np.pi * y / P))) / tot)


def _measure_pitch_px(y_coords, deviation, ppm, nominal_mm,
                      lo=LATTICE_PITCH_SEARCH_LO, hi=LATTICE_PITCH_SEARCH_HI,
                      coarse=256, fine=64):
    """
    Measure the tooth pitch by maximising PHASE COHERENCE over trial pitches:

        P* = argmax_P | SUM_i w_i * exp(2*pi*i*y_i/P) | / SUM_i w_i

    with w = positive part of the deviation (i.e. tooth tips vote).

    Why not autocorrelation: with only ~9 pitches in frame, a couple of broken
    teeth smear the autocorrelation peak and shift it badly — measured on a
    synthetic blade with 2 teeth broken off, autocorrelation put the pitch 8.8%
    low (140 px vs a true 153.6 px) and the frame got rejected. Coherence is
    sharp because a MISSING tooth simply casts no vote instead of distorting the
    estimate; the same case comes out +10.7 um (0.5%).

    Bracket note: the coherence function is periodic in 1/P, so harmonics of P
    are also highly coherent.  Specifically:
      • P/2, P/3, … (sub-harmonics): fully coherent; `lo` must stay > 0.5.
      • 3/2 × P (222 px at 2 mm nominal): the phase at this period has every
        alternate tooth at 0 and every alternate tooth at P — those two groups
        add constructively, giving high coherence.  With the old bracket of 1.6×
        this beat the true peak and locked to 2.89 mm instead of 2.00 mm.
      • 2P: NOT coherent (alternate teeth cancel at 2P), so the upper bound only
        needs to clear the 3/2 harmonic, not reach 2P.
    The bracket is now ±15 % of nominal, which excludes all dangerous harmonics
    while tolerating real cutting tolerances.

    Returns (pitch_px, coherence 0..1). Coherence ~0.7-0.8 on a good blade,
    near 0 when the edge isn't periodic.
    """
    y = np.asarray(y_coords, dtype=float)
    d = np.asarray(deviation, dtype=float)
    if y.size < 8:
        return float(nominal_mm * ppm), 0.0
    w = np.clip(d, 0.0, None)
    tot = float(w.sum())
    if tot <= 0:
        return float(nominal_mm * ppm), 0.0

    p_nom = nominal_mm * ppm               # e.g. 153.62 px for 2 mm @ 76.8 px/mm
    p_lo = max(2.0, lo * p_nom)
    p_hi = max(p_lo + 1.0, hi * p_nom)

    # Coarse scan for the main lobe, then a fine scan around it (keeps this at
    # ~300 evaluations instead of thousands — a few ms per frame).
    Ps = np.linspace(p_lo, p_hi, coarse)
    C = np.array([_coherence(y, w, tot, P) for P in Ps])

    # ── Harmonic suppression (belt-and-suspenders) ───────────────────────────
    # Even with a tight bracket the 3/2 harmonic can sneak in if the bracket
    # is ever widened.  Suppress any candidate within ±5 % of a known harmonic
    # of the nominal pitch: 3/2, 4/3, 2/3, 3/4 — the ratios most likely to
    # fall inside a ±40 % search window.
    _HARMONIC_RATIOS = (3/2, 4/3, 2/3, 3/4)
    _NOTCH_HALF = 0.05   # ±5 % of nominal
    for _hr in _HARMONIC_RATIOS:
        _h_center = _hr * p_nom
        _mask = np.abs(Ps - _h_center) < _NOTCH_HALF * p_nom
        C[_mask] = 0.0   # zero out that region of the coherence landscape

    k = int(np.argmax(C))
    step = (p_hi - p_lo) / (coarse - 1)
    f_lo = max(p_lo, Ps[k] - 2 * step)
    f_hi = min(p_hi, Ps[k] + 2 * step)
    Pf = np.linspace(f_lo, f_hi, fine)
    Cf = np.array([_coherence(y, w, tot, P) for P in Pf])
    # Apply the same notch on the fine grid.
    for _hr in _HARMONIC_RATIOS:
        _h_center = _hr * p_nom
        _mask_f = np.abs(Pf - _h_center) < _NOTCH_HALF * p_nom
        Cf[_mask_f] = 0.0
    j = int(np.argmax(Cf))
    P_best, C_best = float(Pf[j]), float(Cf[j])
    if 0 < j < len(Pf) - 1:      # parabolic refine on the fine grid
        off = _parabolic_offset(Cf[j - 1], Cf[j], Cf[j + 1])
        P_best += off * (Pf[1] - Pf[0])
    return float(P_best), max(0.0, min(1.0, C_best))


def _measure_phase(y_coords, deviation, P):
    """
    Given the pitch, find WHERE the lattice starts, using a phasor (circular
    mean) over every sample weighted by how tooth-like it is.

    Correct way to average a periodic quantity: no "first tooth" special case,
    no error accumulating along the blade.

    Returns (y0 in [0,P), strength 0..1) or (None, 0.0).
    """
    y = np.asarray(y_coords, dtype=float)
    w = np.clip(np.asarray(deviation, dtype=float), 0.0, None)   # tips are positive
    tot = w.sum()
    if tot <= 0 or P <= 0:
        return None, 0.0
    z = np.sum(w * np.exp(2j * np.pi * y / P))
    strength = float(abs(z) / tot)
    return float(((float(np.angle(z)) / (2.0 * np.pi)) * P) % P), max(0.0, min(1.0, strength))


# Pitch lock — a water-jet blade's pitch cannot change mid-blade, so measure it
# once and reuse. Keyed on the configured nominal, so changing blade/config
# re-measures automatically.
_pitch_lock = {'nominal_mm': None, 'pitch_px': None, 'quality': 0.0}

# Sine-fit pitch seed — sine_fit_core measures pitch very accurately from apex Y
# spacings.  When sine_fit has enough consistent readings, we trust it over the
# phasor coherence scan (which can alias onto harmonics of the tooth pitch).
# Structure: deque of recent sine_fit pitch_px values (cleared on config change).
import collections as _collections
_sine_pitch_history = _collections.deque(maxlen=8)  # keep last 8 good sine_fit readings
_SINE_SEED_MIN_SAMPLES   = 4     # need at least this many before seeding the lock
_SINE_SEED_MAX_STD_FRAC  = 0.02  # reject seed if std > 2 % of mean (inconsistent)
_SINE_SEED_MAX_RMS       = 3.0   # only accumulate readings with rms < this (px)

def _record_sine_pitch(pitch_px, rms_px):
    """Called by the /api/detection/teeth_profiles endpoint after a good sine_fit."""
    if rms_px < _SINE_SEED_MAX_RMS and pitch_px > 10:
        _sine_pitch_history.append(float(pitch_px))

def _get_sine_seed_pitch():
    """
    Return a reliable pitch estimate from sine_fit history, or None.
    Requires ≥ _SINE_SEED_MIN_SAMPLES readings whose std is < 2 % of mean.
    """
    if len(_sine_pitch_history) < _SINE_SEED_MIN_SAMPLES:
        return None
    arr = list(_sine_pitch_history)
    mean_p = float(np.mean(arr))
    std_p  = float(np.std(arr))
    if mean_p <= 0:
        return None
    if (std_p / mean_p) > _SINE_SEED_MAX_STD_FRAC:
        return None  # too noisy
    return mean_p

def _reset_pitch_lock(reason=''):
    _pitch_lock.update({'nominal_mm': None, 'pitch_px': None, 'quality': 0.0})
    _sine_pitch_history.clear()
    if reason:
        print(f"🔓 Pitch lock reset ({reason})")


# ── Blade detection ───────────────────────────────────────────────────────────
@dataclass
class ToothProfile:
    tooth_id:        int
    apex_point:      Tuple[int, int]
    top_valley:      Tuple[int, int]
    bottom_valley:   Tuple[int, int]
    angle:           float
    grinding_point:  Tuple[int, int]
    height:          float
    move_to_grinder: Tuple[float, float]


class SerratedBladeAnalyzer:
    def __init__(self, image):
        self.image  = image
        self.gray   = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        self.height, self.width = self.gray.shape
        self.teeth_profiles     = []
        self.grinder_tip        = None
        self.blade_edge_points  = None
        self.grinder_edge_points = None
        self.grinder_upper_line = None
        self.grinder_lower_line = None
        self.grinder_edge_center = None
        self.grinder_roi = None
        self.grinder_thresh = None
        self.grad = 0.0
        self.m1 = 0
        self.m2 = 0

    def preprocess_image(self, blur_kernel=5):
        """
        Preprocess for grey-background images.

        Uses Otsu thresholding (auto-selects the blade/background boundary)
        instead of adaptive threshold which required near-white background.
        Morphological close removes small burr noise before edge extraction.
        """
        self.blurred = cv2.GaussianBlur(self.gray, (blur_kernel, blur_kernel), 0)

        # Otsu: automatically finds threshold between dark blade and grey background
        self._otsu_thresh, self.binary = cv2.threshold(
            self.blurred, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # Morphological close: fills in burr gaps, smooths edge noise
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.binary = cv2.morphologyEx(self.binary, cv2.MORPH_CLOSE, kernel, iterations=2)

        return self.binary

    def detect_blade_and_grinder(self, sampling_step=1):
        """
        Detect blade edge (left) and grinder tip (right) for grey-background images.

        Blade edge
        ----------
        Scans every row for the rightmost dark (blade) pixel in the left
        BLADE_LIMIT_FRAC of the image. Uses the Otsu binary from preprocess_image().

        Grinder edge
        ------------
        The grinder is a separate, near-black object to the right of the blade.
        For each row in the scan band we take the LEFTMOST dark pixel — that is
        the grinder's left edge. Those points feed _fit_grinder_v, which fits a
        line to each flank of the V and intersects them; the intersection (the
        virtual sharp vertex) is the tip, NOT the leftmost pixel.

        Thresholding (see GRINDER_THRESH_MODE)
        --------------------------------------
        Otsu is computed on the scan region itself. The previous approach —
        0.82 x (mean of a background patch sampled at the TOP of the frame) —
        is unsafe: measured on a real frame the background runs ~191 grey at the
        top but ~157 at the bottom (vignetting), so the threshold (157) landed
        BELOW the background it was applied to and every "grinder" point was
        actually background. Otsu on the region self-calibrates and sits in the
        wide gap between grinder (~18) and background (~150+).
        """
        h, w = self.gray.shape
        blade_limit = int(w * BLADE_LIMIT_FRAC)

        # ── Blade edge ────────────────────────────────────────────────────────────
        blade_edge = []
        for y in range(0, h, sampling_step):
            row = self.binary[y, :blade_limit]
            dark = np.where(row > 0)[0]
            if len(dark) > 10:  # skip rows with barely any blade
                blade_edge.append((int(dark.max()), y))

        self.blade_edge_points = np.array(blade_edge) if blade_edge else None

        # ── Grinder scan area ─────────────────────────────────────────────────────
        # Anchor the left boundary to where the blade REALLY ends in this frame
        # (+ a gap), so the scan follows the grinder wherever it advances while
        # keeping the blade teeth out of it.
        if self.blade_edge_points is not None and len(self.blade_edge_points):
            blade_right = int(self.blade_edge_points[:, 0].max())
        else:
            blade_right = blade_limit
        gap_px  = max(8, int(w * GRINDER_GAP_FRAC))
        scan_x0 = min(blade_right + gap_px, w - 1)
        scan_y0 = max(0, int(h * GRINDER_SCAN_TOP_FRAC))
        scan_y1 = min(h, int(h * GRINDER_SCAN_BOT_FRAC))
        self.grinder_roi = (scan_x0, scan_y0, w - 1, scan_y1)   # for overlay/debug

        # ── Grinder threshold ─────────────────────────────────────────────────────
        region = self.gray[scan_y0:scan_y1, scan_x0:]
        if GRINDER_THRESH_MODE == 'otsu' and region.size:
            _t, _ = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            grinder_thresh = int(_t)
        elif isinstance(GRINDER_THRESH_MODE, (int, float)):
            grinder_thresh = int(GRINDER_THRESH_MODE)
        else:
            grinder_thresh = 100
        self.grinder_thresh = grinder_thresh

        # ── Grinder edge (leftmost dark pixel per row) ────────────────────────────
        grinder_points = []
        for y in range(scan_y0, scan_y1, sampling_step):
            row = self.gray[y, scan_x0:]
            dark = np.where(row < grinder_thresh)[0]
            if len(dark) > GRINDER_MIN_DARK_PX:
                grinder_points.append((int(dark.min()) + scan_x0, y))

        self.grinder_edge_points = np.array(grinder_points) if grinder_points else None

        # ── V-fit: tip = intersection of the two fitted flank lines ───────────────
        self.grinder_tip = None
        self.grinder_edge_center = None
        self.grinder_upper_line = None
        self.grinder_lower_line = None

        if self.grinder_edge_points is not None and len(self.grinder_edge_points) >= 6:
            tip, upper, lower, self.grad, self.m1, self.m2 = \
                self._fit_grinder_v(self.grinder_edge_points)

            # Reject an implausible V (glare / blade / empty frame). Otsu always
            # returns *some* threshold, so this is what stops a bogus tip from
            # reaching the robot.
            if tip is not None and not (GRINDER_ANGLE_MIN <= self.grad <= GRINDER_ANGLE_MAX):
                print(f"⚠ Grinder V rejected: included angle {self.grad:.1f}° outside "
                      f"{GRINDER_ANGLE_MIN}-{GRINDER_ANGLE_MAX}°")
                tip = None

            if tip is not None:
                self.grinder_tip = tip                 # the virtual sharp vertex
                self.grinder_edge_center = tip
                self.grinder_upper_line = upper
                self.grinder_lower_line = lower
            elif GRINDER_ALLOW_NOSE_FALLBACK:
                # Rounded nose — ~12 px (0.16 mm) right of the true vertex. Off by
                # default: a wrong tip is worse than no tip on a live machine.
                min_x_idx = np.argmin(self.grinder_edge_points[:, 0])
                self.grinder_tip = tuple(self.grinder_edge_points[min_x_idx])
                min_x = self.grinder_edge_points[min_x_idx, 0]
                tip_pts = self.grinder_edge_points[
                    np.abs(self.grinder_edge_points[:, 0] - min_x) < 10]
                self.grinder_edge_center = (
                    int(np.mean(tip_pts[:, 0])), int(np.mean(tip_pts[:, 1])))
                print("⚠ Grinder V-fit failed — using leftmost-pixel fallback (less accurate)")

        return self.blade_edge_points, self.grinder_tip

    def _generate_coordinates_sine(self, grinder_tip):
        global pixels_per_mm, pitch_mm

        gt_y = grinder_tip[1]
        gt_x = grinder_tip[0]

        corrected_apexes, corrected_valleys, info, above_profiles = apply_sine_correction(
            self.teeth_profiles,
            grinder_tip,
            pixels_per_mm,
            pitch_mm,
            blade_edge_points=self.blade_edge_points,
            min_teeth_for_fit=2,
            baseline_poly_degree=1,
        )

        if corrected_apexes is None or corrected_valleys is None or len(corrected_apexes) < 2:
            return None

        self._sine_corrected_apexes = corrected_apexes
        self._sine_corrected_valleys = corrected_valleys
        self._sine_info = info

        global last_sine_overlay
        last_sine_overlay = {'apexes': corrected_apexes,
                             'valleys': corrected_valleys, 'info': info}

        sorted_valleys = sorted(corrected_valleys, key=lambda v: v[1])
        closest_valley = None
        min_distance = float('inf')

        for (vx, vy) in sorted_valleys:
            move_x_mm = (gt_x - vx) / pixels_per_mm
            move_y_mm = (gt_y - vy) / pixels_per_mm
            if move_y_mm < VALLEY_MIN_ABOVE_MM:
                continue
            dist = (move_x_mm ** 2 + move_y_mm ** 2) ** 0.5
            if dist < min_distance:
                min_distance = dist
                depth_x_mm = abs(info['A_mean']) / pixels_per_mm
                apexes_above = [a for a in corrected_apexes if a[1] < vy]
                ct_lbl = len(apexes_above)
                closest_valley = {
                    'valley_x': vx,
                    'valley_y': vy,
                    'move_x_mm': move_x_mm,
                    'move_y_mm': move_y_mm,
                    'depth_x_mm': depth_x_mm,
                    'between_teeth': f"{ct_lbl}-{ct_lbl + 1}",
                    'distance_mm': dist,
                }

        if not closest_valley:
            return None

        num_teeth = len([a for a in corrected_apexes if a[1] < gt_y])

        return {
            'valley_id': closest_valley['between_teeth'],
            'x_mm': round(float(closest_valley['move_y_mm']), 2),
            'y_mm': round(float(closest_valley['move_x_mm']), 2),
            'depth_x_mm': round(float(closest_valley['depth_x_mm']), 2),
            'valley_x_px': int(closest_valley['valley_x']),
            'valley_y_px': int(closest_valley['valley_y']),
            'grinder_tip_x_px': int(grinder_tip[0]),
            'grinder_tip_y_px': int(grinder_tip[1]),
            'num_teeth': num_teeth,
            'distance_mm': round(float(closest_valley['distance_mm']), 2),
            'status': 1,
            'all_valleys': [],
            'sine_fit': True,
            'pitch_mm': pitch_mm,
        }
    def _fit_grinder_v(self, points, min_points_per_side=3, max_iter=3, trim_frac=0.15):
        """
        Fit two lines (upper + lower halves of V) to grinder edge points and return
        the intersection (V-apex = grinder tip).

        Iterative refinement:
          1. Find point of minimum X → rough apex estimate
          2. Split points into above/below apex by Y
          3. Fit a line to each half using least squares on x = m*y + b
             (swapped because the V is near-vertical; avoids infinite slopes)
          4. Trim outliers (worst `trim_frac` residuals) and refit
          5. Solve intersection of the two lines for refined apex
          6. Repeat using refined apex as new split point

        Args:
            points: Nx2 array of (x, y) grinder edge points
            min_points_per_side: need at least this many points per half
            max_iter: refinement iterations (2–3 is enough)
            trim_frac: fraction of worst-fit points to discard per iteration

        Returns:
            (tip, upper_line_params, lower_line_params) or (None, None, None) on failure
            - tip = (x, y) integer tuple (V-apex)
            - *_line_params = (m, b) for x = m*y + b
        """
        if len(points) < 2 * min_points_per_side:
            return None, None, None, 0.0, 0.0, 0.0

        pts = np.asarray(points, dtype=float)
        xs, ys = pts[:, 0], pts[:, 1]

        # ── Initial split: use argmin(x) as rough apex ────────────────────────────
        split_y = ys[np.argmin(xs)]

        upper_line = None
        lower_line = None
        tip = None

        for _ in range(max_iter):
            upper_mask = ys < split_y
            lower_mask = ys > split_y

            if upper_mask.sum() < min_points_per_side or lower_mask.sum() < min_points_per_side:
                break

            upper_line = self._fit_line_trimmed(xs[upper_mask], ys[upper_mask], trim_frac)
            lower_line = self._fit_line_trimmed(xs[lower_mask], ys[lower_mask], trim_frac)

            if upper_line is None or lower_line is None:
                break

            # Solve intersection: x = m1*y + b1 = m2*y + b2
            # → y = (b1 - b2) / (m2 - m1), then x = m1*y + b1
            m1, b1 = upper_line
            m2, b2 = lower_line
            denom = (m2 - m1)
            if abs(denom) < 1e-6:
                # Lines are parallel — can't find intersection
                break

            y_apex = (b1 - b2) / denom
            x_apex = m1 * y_apex + b1
            tip = (int(round(x_apex)), int(round(y_apex)))

            # Use new apex as split point for next iteration
            new_split = y_apex
            if abs(new_split - split_y) < 0.5:
                break  # converged
            split_y = new_split

        if tip is None or upper_line is None or lower_line is None:
            return None, None, None, 0.0, 0.0, 0.0

        # Sanity check: the fitted tip should lie near the observed points
        # (within the y-range and not wildly off in x)
        y_min, y_max = ys.min(), ys.max()
        if not (y_min - 20 <= tip[1] <= y_max + 20):
            return None, None, None, 0.0, 0.0, 0.0

        x_min = xs.min()
        if tip[0] < x_min - 30 or tip[0] > xs.max() + 30:
            return None, None, None, 0.0, 0.0, 0.0

        import math
        gradient = math.degrees(math.atan(abs((m1-m2)/(1+m1*m2))))
        return tip, upper_line, lower_line, gradient, m1 , m2

    @staticmethod
    def _fit_line_trimmed(xs, ys, trim_frac=0.15):
        """
        Fit x = m*y + b using least squares, then discard the worst `trim_frac`
        of points by residual and refit once. Returns (m, b) or None.

        We fit x as a function of y (not y = f(x)) because the V-shape edges
        are near-vertical in the image; x = m*y + b handles vertical lines
        gracefully while y = m*x + b would blow up.
        """
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)

        if len(xs) < 2:
            return None

        # First pass
        try:
            m, b = np.polyfit(ys, xs, 1)
        except (np.linalg.LinAlgError, ValueError):
            return None

        if len(xs) < 4:
            return (float(m), float(b))

        # Trim worst residuals and refit
        residuals = np.abs(xs - (m * ys + b))
        threshold = np.quantile(residuals, 1.0 - trim_frac)
        keep = residuals <= threshold

        if keep.sum() < 2:
            return (float(m), float(b))

        try:
            m2, b2 = np.polyfit(ys[keep], xs[keep], 1)
            return (float(m2), float(b2))
        except (np.linalg.LinAlgError, ValueError):
            return (float(m), float(b))

    def extract_tooth_profiles(self, window_size=10):
        if self.blade_edge_points is None or len(self.blade_edge_points) == 0:
            return []
        x_coords = self.blade_edge_points[:, 0]
        y_coords = self.blade_edge_points[:, 1]
        x_smooth = ndimage.gaussian_filter1d(x_coords, sigma=3)

        valid_mask = np.ones(len(y_coords), dtype=bool)
        if self.image is not None:
            img_array = np.array(self.image) if not isinstance(self.image, np.ndarray) else self.image
            gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY) if img_array.ndim == 3 else img_array
            for i, y in enumerate(y_coords.astype(int)):
                if 0 <= y < gray.shape[0] and np.all(gray[y, :] == 255):
                    valid_mask[i] = False

        n = len(x_smooth)
        baseline_half = min(max(window_size * 4, n // 6), n // 3)
        pad    = baseline_half
        padded = np.pad(x_smooth, pad, mode='reflect')
        baseline = np.array([np.median(padded[max(0, i): i + 2 * pad + 1]) for i in range(n)])
        if not valid_mask.all():
            valid_idx = np.where(valid_mask)[0]
            if len(valid_idx) > 0:
                for i in np.where(~valid_mask)[0]:
                    baseline[i] = baseline[valid_idx[np.argmin(np.abs(valid_idx - i))]]

        deviation  = x_smooth - baseline
        dev_valid  = deviation[valid_mask] if valid_mask.any() else deviation
        prominence = max(2.0, (np.percentile(dev_valid, 75) - np.percentile(dev_valid, 25)) * 0.20) if len(dev_valid) > 4 else 2.0

        peaks, valleys = [], []
        for i in range(window_size, n - window_size):
            if not valid_mask[i]: continue
            window_dev = deviation[i - window_size: i + window_size]
            if deviation[i] == np.max(window_dev) and deviation[i] > prominence:
                peaks.append(i)
            elif deviation[i] == np.min(window_dev) and deviation[i] < -prominence:
                valleys.append(i)
        peaks   = self._filter_close_points(peaks,   window_size)
        valleys = self._filter_close_points(valleys, window_size)

        # Debug visualisation — DISABLED by default. Writing a PNG on every
        # analysis call (overlay poll = every 300 ms) is a major slowdown,
        # especially on Windows where Defender scans each file write.
        if DEBUG_SAVE_MASK and self.image is not None:
            mask_img = img_array.copy()
            for i, y in enumerate(y_coords.astype(int)):
                if 0 <= y < mask_img.shape[0]:
                    x = int(x_coords[i])
                    if 0 <= x < mask_img.shape[1]:
                        cv2.circle(mask_img, (x, y), 3, (0,255,0) if valid_mask[i] else (0,0,255), -1)
            for i, y in enumerate(y_coords.astype(int)):
                bx = int(baseline[i])
                if 0 <= y < mask_img.shape[0] and 0 <= bx < mask_img.shape[1]:
                    cv2.circle(mask_img, (bx, y), 2, (0,165,255), -1)
            cv2.imwrite("debug_valid_mask.png", mask_img)

        tooth_profiles = []
        for tooth_id, peak_idx in enumerate(peaks, start=1):
            valleys_above = [v for v in valleys if v < peak_idx]
            valleys_below = [v for v in valleys if v > peak_idx]
            if len(valleys_above) == 0 and len(valleys_below) > 0:
                s  = [x_smooth[idx] for idx in range(0, min(window_size//2, peak_idx))]
                sy = [y_coords[idx] for idx in range(0, min(window_size//2, peak_idx))]
                top_valley    = (int(np.mean(s)),int(np.mean(sy))) if s else (int(x_smooth[0]),int(y_coords[0]))
                bottom_valley = (int(x_smooth[valleys_below[0]]),int(y_coords[valleys_below[0]]))
            elif len(valleys_below) == 0 and len(valleys_above) > 0:
                start = peak_idx; end = min(len(x_smooth)-1, peak_idx+window_size*2)
                s  = [x_smooth[idx] for idx in range(start,end)]
                sy = [y_coords[idx] for idx in range(start,end)]
                top_valley    = (int(x_smooth[valleys_above[-1]]),int(y_coords[valleys_above[-1]]))
                bottom_valley = (int(np.mean(s)),int(np.mean(sy))) if s else (int(x_smooth[end]),int(y_coords[end]))
            elif len(valleys_above) > 0 and len(valleys_below) > 0:
                top_valley    = (int(x_smooth[valleys_above[-1]]),int(y_coords[valleys_above[-1]]))
                bottom_valley = (int(x_smooth[valleys_below[0]]), int(y_coords[valleys_below[0]]))
            else:
                continue
            tooth_point = (int(x_smooth[peak_idx]),int(y_coords[peak_idx]))
            height      = abs(tooth_point[0] - ((top_valley[0]+bottom_valley[0])/2))
            angle       = self._calculate_tooth_angle(top_valley,tooth_point,bottom_valley)
            move_to_grinder = ((self.grinder_tip[0]-tooth_point[0],self.grinder_tip[1]-tooth_point[1]) if self.grinder_tip else (0,0))
            tooth_profiles.append(ToothProfile(
                tooth_id=tooth_id,apex_point=tooth_point,
                top_valley=top_valley,bottom_valley=bottom_valley,
                angle=angle,grinding_point=tooth_point,
                height=height,move_to_grinder=move_to_grinder))
        return tooth_profiles

    def draw_grinder_v_overlay(self, img):
        """Draw the fitted V (two lines + apex point) on a BGR image in-place."""
        if self.grinder_upper_line is None or self.grinder_lower_line is None:
            return img
        if self.grinder_edge_points is None or len(self.grinder_edge_points) == 0:
            return img

        h, w = img.shape[:2]
        ys = self.grinder_edge_points[:, 1]
        y_min, y_max = int(ys.min()), int(ys.max())

        # Upper line (x = m*y + b) — draw in cyan
        m1, b1 = self.grinder_upper_line
        if self.grinder_tip:
            y_end = self.grinder_tip[1]
        else:
            y_end = (y_min + y_max) // 2
        pt1 = (int(round(m1 * y_min + b1)), y_min)
        pt2 = (int(round(m1 * y_end + b1)), int(y_end))
        cv2.line(img, pt1, pt2, (255, 255, 0), 2)

        # Lower line — draw in magenta
        m2, b2 = self.grinder_lower_line
        if self.grinder_tip:
            y_start = self.grinder_tip[1]
        else:
            y_start = (y_min + y_max) // 2
        pt3 = (int(round(m2 * y_start + b2)), int(y_start))
        pt4 = (int(round(m2 * y_max + b2)), y_max)
        cv2.line(img, pt3, pt4, (255, 0, 255), 2)

        # Apex (V-tip) — big yellow circle with crosshair
        if self.grinder_tip:
            tx, ty = int(self.grinder_tip[0]), int(self.grinder_tip[1])
            cv2.circle(img, (tx, ty), 10, (0, 255, 255), 2)
            cv2.line(img, (tx - 15, ty), (tx + 15, ty), (0, 255, 255), 1)
            cv2.line(img, (tx, ty - 15), (tx, ty + 15), (0, 255, 255), 1)
            cv2.putText(img, "V-APEX ", (tx + 12, ty - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(img, f"{float(self.grad)}", (tx + 100, ty - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        # Raw edge points — small green dots
        for x, y in self.grinder_edge_points:
            cv2.circle(img, (int(x), int(y)), 1, (0, 200, 0), -1)

        return img

    def _filter_close_points(self, points, min_distance):
        if not points: return []
        filtered = [points[0]]
        for p in points[1:]:
            if p - filtered[-1] >= min_distance: filtered.append(p)
        return filtered

    def _calculate_tooth_angle(self, top_valley, tooth_point, bottom_valley):
        try:
            v1 = np.array(tooth_point) - np.array(top_valley)
            v2 = np.array(bottom_valley) - np.array(tooth_point)
            return float(np.degrees(np.arctan2(v2[1],v2[0]) - np.arctan2(v1[1],v1[0])))
        except: return 0.0



    def _groove_sharpness_score(self, ct_tip, nt_tip, perp_half=16):
        """
        Measure edge contrast in the V-groove by sampling perpendicular to
        the blade edge at every detected edge pixel within the groove y-range.

        At each edge point (x, y):
          dark side  = gray[y, x - perp_half]  (a few px into the blade)
          bright side = gray[y, x + perp_half]  (a few px into the background)
          contrast   = bright - dark

        Mean contrast = sharpness score.  Higher = sharper.
        Immune to burrs because it measures intensity difference across the
        edge, not the geometry of the edge itself.

        perp_half : pixels to step each side of the edge (default 8).
                    Increase to average over a wider sampling band.
        """
        if self.blade_edge_points is None or len(self.blade_edge_points) == 0:
            return None

        h, w = self.gray.shape

        # Filter edge points to the groove y-range (between the two tooth tips)
        y_min = min(ct_tip[1], nt_tip[1])
        y_max = max(ct_tip[1], nt_tip[1])
        ys   = self.blade_edge_points[:, 1]
        mask = (ys >= y_min) & (ys <= y_max)
        groove_pts = self.blade_edge_points[mask]

        if len(groove_pts) == 0:
            return None

        contrasts = []
        for x, y in groove_pts:
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= yi < h):
                continue
            x_dark   = max(0,     xi - perp_half)  # into blade (dark side)
            x_bright = min(w - 1, xi + perp_half)  # into background (bright side)
            contrast = float(self.gray[yi, x_bright]) - float(self.gray[yi, x_dark])
            if contrast > 0:   # guard against inverted or invalid samples
                contrasts.append(contrast)

        return float(np.mean(contrasts)) if contrasts else None

    def _get_closest_pair_stats(self, sharp_threshold=150.0):
        """
        Uses cluster-deduped tooth list, then iterates all consecutive pairs.
        Returns pitch, depth, sharpness for the pair closest to grinder.
        """
        global pixels_per_mm

        grinder_tip = self.grinder_tip if self.grinder_tip else get_current_grinder_tip()
        if not grinder_tip or len(self.teeth_profiles) < 2:
            return None

        # Dedupe clusters first
        deduped = _dedupe_clusters(
            self.teeth_profiles,
            y_threshold_mm=1,
            grinder_tip=grinder_tip,
        )

        if len(deduped) < 2:
            return None

        closest = None
        min_dist = float("inf")

        for i in range(len(deduped) - 1):
            ct = deduped[i]
            nt = deduped[i + 1]

            valley_x = (ct.grinding_point[0] + nt.grinding_point[0]) / 2
            valley_y = (ct.grinding_point[1] + nt.grinding_point[1]) / 2
            move_x_mm = (grinder_tip[0] - valley_x) / pixels_per_mm
            move_y_mm = (grinder_tip[1] - valley_y) / pixels_per_mm
            dist = (move_x_mm ** 2 + move_y_mm ** 2) ** 0.5

            if dist < min_dist:
                min_dist = dist
                closest = {
                    "ct_id": ct.tooth_id,
                    "nt_id": nt.tooth_id,
                    "pitch_mm": abs(ct.grinding_point[1] - nt.grinding_point[1]) / pixels_per_mm,
                    "depth_mm": abs(ct.grinding_point[0] - ct.bottom_valley[0]) / pixels_per_mm,
                    "_ct_tip": ct.grinding_point,
                    "_nt_tip": nt.grinding_point,
                }

        if not closest:
            return None

        sharpness = self._groove_sharpness_score(
            closest.pop("_ct_tip"),
            closest.pop("_nt_tip"),
        )
        closest["sharpness_score"] = round(sharpness, 2) if sharpness is not None else None
        closest["is_sharp"] = (sharpness is not None and sharpness >= sharp_threshold)
        return closest

    def measure_grinder_valley_depth(self):
        """
        Measure the groove depth of the valley DIRECTLY ACROSS from the grinder
        tip — the tooth that was just cut. Depth is the SAME calculation as
        detection depth: average X of the two neighbouring tooth tips minus the
        valley bottom X. Only this one valley — no averaging across the blade.
        Returns dict or None.
        """
        global pixels_per_mm
        grinder_tip = self.grinder_tip if self.grinder_tip else get_current_grinder_tip()
        if not grinder_tip or len(self.teeth_profiles) < 2:
            return None
        deduped = _dedupe_clusters(self.teeth_profiles, y_threshold_mm=1.0,
                                   grinder_tip=grinder_tip)
        if len(deduped) < 2:
            return None
        gt_y = grinder_tip[1]
        best, best_d = None, float('inf')
        for i in range(len(deduped) - 1):
            ct, nt = deduped[i], deduped[i + 1]
            valley_y = (ct.grinding_point[1] + nt.grinding_point[1]) / 2.0
            d = abs(valley_y - gt_y)
            if d < best_d:
                best_d, best = d, (ct, nt)
        if best is None:
            return None
        ct, nt = best
        avg_tip_x = (ct.grinding_point[0] + nt.grinding_point[0]) / 2.0
        valley_x  = ct.bottom_valley[0]
        depth_mm  = abs(avg_tip_x - valley_x) / pixels_per_mm
        valley_y  = (ct.grinding_point[1] + nt.grinding_point[1]) / 2.0
        return {
            'depth_mm':          round(float(depth_mm), 3),
            'valley_id':         f'{ct.tooth_id}-{nt.tooth_id}',
            'valley_x_px':       int(valley_x),
            'valley_y_px':       int(valley_y),
            'grinder_offset_px': int(best_d),
        }

    def _edge_signal(self):
        """
        Build the 1-D edge signal used by the lattice method.

        Returns dict(y, x, dev, baseline_fn) or None:
          y   : row coordinate along the blade
          x   : lateral edge position (sub-pixel if LATTICE_SUBPIX_EDGE)
          dev : x - baseline  (the teeth as a wave centred on zero)
          baseline_fn(y) : the blade's own curve/tilt

        The baseline is a low-order polynomial, NOT a rolling median: the blade
        edge is essentially straight, the teeth average out over the fit, and a
        median window only a few pitches wide can absorb the very periodicity
        we're trying to measure (and its width changed with how much blade was
        in frame).
        """
        if self.blade_edge_points is None or len(self.blade_edge_points) < 20:
            return None
        pts = np.asarray(self.blade_edge_points, dtype=float)
        y = pts[:, 1].copy()
        x = pts[:, 0].copy()

        if LATTICE_SUBPIX_EDGE:
            level = float(getattr(self, '_otsu_thresh', 0) or 0)
            if level > 0:
                h, w = self.gray.shape
                for i in range(len(x)):
                    yi = int(y[i])
                    if 0 <= yi < h:
                        x[i] = _subpix_edge_x(self.gray[yi, :], int(x[i]), level)

        # Mild smoothing (sigma=3 px out of a ~154 px pitch — harmless)
        x_s = ndimage.gaussian_filter1d(x, sigma=3)

        # Fit the baseline polynomial using only "clean" rows — exclude the
        # region near the grinder tip where the wheel/arm can produce a dense
        # burst of fake edge points that skew the detrend.
        deg = max(1, int(LATTICE_DETREND_DEGREE))
        grinder = self.grinder_tip if self.grinder_tip else get_current_grinder_tip()
        fit_mask = np.ones(len(y), dtype=bool)
        if grinder is not None:
            gt_y_val = float(grinder[1])
            # Use locked pitch for exclusion window; fall back to configured nominal.
            _p_excl = (_pitch_lock['pitch_px'] if _pitch_lock['pitch_px']
                       else (pitch_mm if pitch_mm > 0 else 2.0) * pixels_per_mm)
            fit_mask &= np.abs(y - gt_y_val) > 1.5 * _p_excl
        if fit_mask.sum() < 10:
            fit_mask = np.ones(len(y), dtype=bool)   # not enough clean rows — use all
        try:
            coeffs = np.polyfit(y[fit_mask], x_s[fit_mask], deg)
        except (np.linalg.LinAlgError, ValueError):
            return None
        baseline_fn = np.poly1d(coeffs)
        dev = x_s - baseline_fn(y)
        return {'y': y, 'x': x_s, 'dev': dev, 'baseline': baseline_fn}

    def _generate_coordinates_lattice(self):
        """
        LATTICE method — see the DETECTION_METHOD config block.

        1. Build the edge signal and detrend it.
        2. Measure the pitch P from the whole signal (autocorrelation).
        3. Measure the phase (phasor over all samples)  ->  teeth at y0 + k*P.
        4. Snap each lattice tooth to the nearest real peak (keep the prediction
           if there isn't one — that's a MISSING/broken tooth, not a gap).
        5. Classify each tooth OK / BENT / WORN / MISSING against the blade's own
           robust (median) geometry.
        6. Valleys = lattice + P/2, X from the baseline + median valley depth.
        7. Pick the valley nearest the grinder; refuse the frame if confidence
           is low or the measured pitch disagrees with the configured blade.
        """
        global pixels_per_mm, pitch_mm, last_overlay_pts

        grinder_tip = self.grinder_tip if self.grinder_tip else get_current_grinder_tip()
        if not grinder_tip:
            return None
        gt_x, gt_y = float(grinder_tip[0]), float(grinder_tip[1])

        sig = self._edge_signal()
        if sig is None:
            return None
        y, dev, baseline = sig['y'], sig['dev'], sig['baseline']
        x_s = sig['x']

        nominal_mm = pitch_mm if pitch_mm > 0 else 2.0

        # ── 2. Pitch (measured, with optional lock) ───────────────────────────
        if (LATTICE_FREEZE_PITCH and _pitch_lock['pitch_px']
                and _pitch_lock['nominal_mm'] == nominal_mm):
            P = float(_pitch_lock['pitch_px'])
            quality = float(_pitch_lock['quality'])
        else:
            # Check if the sine_fit (running in parallel on /api/detection/teeth_profiles)
            # has already measured a stable, consistent pitch.  If so, trust it — sine_fit
            # measures pitch from real apex-to-apex Y spacings (not a coherence scan),
            # so it cannot alias onto harmonics the way the phasor method can.
            seed = _get_sine_seed_pitch()
            if seed is not None:
                ratio_check = seed / (nominal_mm * pixels_per_mm)
                if (1.0 - LATTICE_PITCH_TOLERANCE) <= ratio_check <= (1.0 + LATTICE_PITCH_TOLERANCE):
                    P, quality = seed, 0.75   # treat sine-seeded value as high-quality
                    if LATTICE_FREEZE_PITCH:
                        _pitch_lock.update({'nominal_mm': nominal_mm, 'pitch_px': P,
                                            'quality': quality})
                        print(f"🔒 Pitch locked from sine_fit seed: {P:.2f} px = "
                              f"{P/pixels_per_mm:.3f} mm (configured {nominal_mm:.2f} mm)")
                else:
                    P, quality = _measure_pitch_px(y, dev, pixels_per_mm, nominal_mm)
            else:
                P, quality = _measure_pitch_px(y, dev, pixels_per_mm, nominal_mm)

            if quality >= LATTICE_MIN_QUALITY and LATTICE_FREEZE_PITCH and not _pitch_lock['pitch_px']:
                _pitch_lock.update({'nominal_mm': nominal_mm, 'pitch_px': P,
                                    'quality': quality})
                print(f"🔒 Pitch locked: {P:.2f} px = {P/pixels_per_mm:.3f} mm "
                      f"(configured {nominal_mm:.2f} mm, quality {quality:.2f})")

        if quality < LATTICE_MIN_QUALITY:
            print(f"⚠ Lattice: edge is not periodic (quality {quality:.2f} < "
                  f"{LATTICE_MIN_QUALITY}) — no teeth?")
            return None

        # Cross-check the blade against the configuration.
        ratio = (P / pixels_per_mm) / nominal_mm
        if not (1.0 - LATTICE_PITCH_TOLERANCE <= ratio <= 1.0 + LATTICE_PITCH_TOLERANCE):
            print(f"⚠ Pitch mismatch: configured {nominal_mm:.2f} mm but measured "
                  f"{P/pixels_per_mm:.2f} mm — wrong blade or wrong config?")
            return None

        # ── 3. Phase → the lattice ────────────────────────────────────────────
        # First try: measure phase from the (possibly noisy) edge signal.
        y0, strength = _measure_phase(y, dev, P)

        if y0 is None or strength < LATTICE_MIN_PHASE_STRENGTH:
            # Second try: exclude rows near the grinder (grinder wheel in frame
            # produces dense chaotic "teeth" that kill coherence).  Mask out a
            # ±1.5P window around the grinder Y and retry.
            grinder_mask = np.abs(y - gt_y) > 1.5 * P
            if grinder_mask.sum() >= 8:
                y0_m, strength_m = _measure_phase(y[grinder_mask], dev[grinder_mask], P)
                if y0_m is not None and strength_m > strength:
                    y0, strength = y0_m, strength_m
                    if strength >= LATTICE_MIN_PHASE_STRENGTH:
                        pass  # recovered — continue normally

        if y0 is None or strength < LATTICE_MIN_PHASE_STRENGTH:
            # Third try: if pitch is locked and we have a recent good detection,
            # derive the phase from the last known valley Y position rather than
            # measuring it from a corrupted signal.  The lattice Y positions are
            # fixed on a water-jet blade; if we know one point on the lattice we
            # know all of them.
            phase_derived = False
            if _pitch_lock['pitch_px'] and last_detection_result:
                prev_y = last_detection_result.get('valley_y_px')
                if prev_y is not None:
                    y0 = float(prev_y) % P
                    strength = LATTICE_MIN_PHASE_STRENGTH   # treat as just-passing
                    phase_derived = True
                    print(f"[lattice] phase derived from last detection "
                          f"(coherence was {strength:.2f}) — prev_valley_y={prev_y:.0f}px")

            if not phase_derived and (y0 is None or strength < LATTICE_MIN_PHASE_STRENGTH):
                print(f"⚠ Lattice: weak phase coherence ({strength:.2f})")
                return None

        y_min, y_max = float(y.min()), float(y.max())
        k0 = int(np.floor((y_min - y0) / P))
        k1 = int(np.ceil((y_max - y0) / P))
        lattice_ys = np.array([y0 + k * P for k in range(k0, k1 + 1)], dtype=float)
        lattice_ys = lattice_ys[(lattice_ys >= y_min) & (lattice_ys <= y_max)]
        if lattice_ys.size < 2:
            return None

        # ── 4. Snap to the real image (trust the model, verify with pixels) ───
        tol = LATTICE_SNAP_TOL_FRAC * P
        teeth = []          # dicts: ty, tx, amp, observed
        for ty_pred in lattice_ys:
            m = np.abs(y - ty_pred) <= tol
            if not m.any():
                teeth.append({'ty': float(ty_pred),
                              'tx': float(baseline(ty_pred)),
                              'amp': 0.0, 'observed': False})
                continue
            idx = np.where(m)[0]
            j = int(idx[np.argmax(dev[idx])])
            off = 0.0
            if 0 < j < len(dev) - 1:
                off = _parabolic_offset(dev[j - 1], dev[j], dev[j + 1])
            teeth.append({'ty': float(y[j] + off), 'tx': float(x_s[j]),
                          'amp': float(dev[j]), 'observed': True})

        # ── 5. Robust geometry + damage classification ────────────────────────
        # The LATERAL model (tip line + depth) must come only from teeth that
        # still have their full profile. Teeth at/below the grinder are already
        # cut and are shorter — including them drags the tip line inward and
        # makes the valley X too shallow. (Same reasoning as sine_fit_core's
        # above-grinder + >=85%-of-median-height filter.)
        snapped = [t for t in teeth if t['observed']]
        snap_frac = len(snapped) / float(len(teeth))
        if snap_frac < LATTICE_MIN_SNAP_FRAC:
            print(f"⚠ Lattice: only {snap_frac*100:.0f}% of teeth visible")
            return None

        fit_pool = snapped
        if LATTICE_FIT_ABOVE_GRINDER_ONLY:
            above = [t for t in snapped if t['ty'] < gt_y]
            if len(above) >= 2:
                fit_pool = above
            else:
                print(f"⚠ Lattice: only {len(above)} teeth above grinder — "
                      f"using all teeth for the lateral fit")

        # Drop partially-ground / broken teeth from the model (but still classify
        # them below). Medians throughout: one damaged tooth must not set depth.
        _amps = np.array([t['amp'] for t in fit_pool], dtype=float)
        _med = float(np.median(_amps)) if _amps.size else 0.0
        full = [t for t in fit_pool if t['amp'] >= LATTICE_FULL_HEIGHT_FRAC * _med]
        if len(full) < 2:
            full = fit_pool
        A_tip = float(np.median([t['amp'] for t in full]))

        # Tip line: robust straight fit through the FULL-HEIGHT tip points only.
        # (polyfit least-squares would let one bent tooth tilt the whole line.)
        tip_line = None
        if len(full) >= 3:
            fx = np.array([t['tx'] for t in full], dtype=float)
            fy = np.array([t['ty'] for t in full], dtype=float)
            try:
                _sl, _ic, _, _ = theilslopes(fx, fy)     # median of pairwise slopes
                tip_line = (float(_sl), float(_ic))
            except Exception:
                tip_line = None

        def _tip_x(yy):
            if tip_line is not None:
                return tip_line[0] * float(yy) + tip_line[1]
            return float(baseline(yy)) + A_tip

        # Valley depth from the signal at the half-offset positions (full-height
        # teeth only, so an already-ground gullet doesn't shrink the depth).
        val_devs = []
        for t in full:
            vy = t['ty'] + 0.5 * P
            m = np.abs(y - vy) <= tol
            if m.any():
                val_devs.append(float(np.min(dev[np.where(m)[0]])))
        A_val = float(np.median(val_devs)) if val_devs else -A_tip
        depth_px = max(1e-6, A_tip - A_val)          # peak-to-peak tooth depth
        depth_mm = depth_px / pixels_per_mm

        bent_lim = LATTICE_BENT_FRAC * depth_px
        worn_lim = LATTICE_WORN_FRAC * A_tip

        # Teeth at the very ends of the signal are partial/unreliable (the snap
        # window runs off the end and the detrend is least constrained there),
        # so classify them as EDGE rather than inventing damage.
        edge_guard = 0.5 * P

        # Adaptive floor: measure the blade's own residual noise (MAD) and don't
        # call anything BENT that's within it. Without this, ~0.1 mm of ordinary
        # residual scatter trips a fixed threshold and every blade looks bent.
        _res = []
        for t in teeth:
            if t['observed'] and (y_min + edge_guard) <= t['ty'] <= (y_max - edge_guard):
                _res.append(t['tx'] - _tip_x(t['ty']))
        if len(_res) >= 4:
            _res = np.asarray(_res, dtype=float)
            _mad = float(np.median(np.abs(_res - np.median(_res))))
            bent_lim = max(bent_lim, 3.0 * 1.4826 * _mad)

        n_bent = n_worn = n_missing = n_edge = 0
        for i, t in enumerate(teeth, start=1):
            t['id'] = i
            t['resid_x'] = 0.0
            if not (y_min + edge_guard) <= t['ty'] <= (y_max - edge_guard):
                t['status'] = 'EDGE'; n_edge += 1
                continue
            if not t['observed']:
                t['status'] = 'MISSING'; n_missing += 1
                continue
            # Lateral deviation from the IDEAL (robust) tip line
            resid = t['tx'] - _tip_x(t['ty'])
            t['resid_x'] = resid
            if t['amp'] < worn_lim:
                # NOTE: a tooth bent INWARD also reads as low amplitude from this
                # 2-D view — WORN and "bent away from camera" are not separable here.
                t['status'] = 'WORN'; n_worn += 1
            elif abs(resid) > bent_lim:
                t['status'] = 'BENT'; n_bent += 1
            else:
                t['status'] = 'OK'

        n_damaged = n_bent + n_worn + n_missing
        if LATTICE_MAX_DAMAGED and n_damaged > LATTICE_MAX_DAMAGED:
            print(f"⚠ Blade rejected: {n_damaged} damaged teeth "
                  f"(limit {LATTICE_MAX_DAMAGED}) — bent {n_bent}, worn {n_worn}, "
                  f"missing {n_missing}")
            return None

        # ── 6. Valleys = lattice + P/2 ────────────────────────────────────────
        # X from the model, not from the (possibly deformed) neighbouring teeth:
        # resharpening should restore the INTENDED geometry, not trace the damage.
        #
        # IMPORTANT — what X refers to (see LATTICE_VALLEY_X_REF):
        # the legacy detector reported the TOOTH-TIP LINE here and sent the cut
        # depth separately on REG 143, so the robot positions to the tips and
        # then plunges. Reporting the valley FLOOR instead would fold the depth
        # into Y, and the robot would plunge again on top of it — over-cutting
        # every groove by the full tooth depth.
        cand_valleys = []
        for t in teeth:
            vy = t['ty'] + 0.5 * P
            if LATTICE_GRIND_IDEAL:
                vy = (y0 + round((t['ty'] - y0) / P) * P) + 0.5 * P   # ideal lattice
            if LATTICE_VALLEY_X_REF == 'tip_line':
                vx = _tip_x(vy)                       # legacy semantics: Y excludes depth
            else:
                vx = _tip_x(vy) - depth_px            # groove floor: Y INCLUDES depth
            cand_valleys.append({'vx': vx, 'vy': vy, 'upper': t})

        # ── 7. Nearest valley to the grinder ──────────────────────────────────
        closest = None
        min_dist = float('inf')
        for c in cand_valleys:
            if (not LATTICE_GRIND_MISSING) and c['upper']['status'] == 'MISSING':
                continue
            move_x_mm = (gt_x - c['vx']) / pixels_per_mm
            move_y_mm = (gt_y - c['vy']) / pixels_per_mm
            if move_y_mm < VALLEY_MIN_ABOVE_MM:
                continue
            d = (move_x_mm ** 2 + move_y_mm ** 2) ** 0.5
            if d < min_dist:
                min_dist = d
                n_above = sum(1 for t in teeth if t['ty'] < c['vy'])
                closest = {'c': c, 'move_x_mm': move_x_mm, 'move_y_mm': move_y_mm,
                           'dist': d, 'between': f"{n_above}-{n_above + 1}"}

        # Overlay: observed tops + generated valleys
        last_overlay_pts = {
            'apexes':  [(int(t['tx']), int(t['ty'])) for t in teeth if t['observed']],
            'valleys': [(int(c['vx']), int(c['vy'])) for c in cand_valleys],
        }

        if not closest:
            return None

        confidence = round(float(min(quality, strength, snap_frac)), 3)
        return {
            'valley_id':   closest['between'],
            'x_mm':        round(float(closest['move_y_mm']), 2),   # robot X <- image Y
            'y_mm':        round(float(closest['move_x_mm']), 2),   # robot Y <- image X
            'depth_x_mm':  round(float(depth_mm), 2),
            'valley_x_px': int(closest['c']['vx']),
            'valley_y_px': int(closest['c']['vy']),
            'grinder_tip_x_px': int(gt_x),
            'grinder_tip_y_px': int(gt_y),
            'num_teeth':   int(len(teeth)),
            'distance_mm': round(float(closest['dist']), 2),
            'status': 1,
            'all_valleys': [],
            'sine_fit': False,
            # ── lattice extras ──
            'method': 'lattice',
            'valley_x_ref': LATTICE_VALLEY_X_REF,   # 'tip_line' = Y excludes depth
            'pitch_mm':      round(float(P / pixels_per_mm), 4),
            'pitch_px':      round(float(P), 2),
            'pitch_quality': round(float(quality), 3),
            'phase_strength': round(float(strength), 3),
            'snap_frac':     round(float(snap_frac), 3),
            'confidence':    confidence,
            'damage': {'bent': n_bent, 'worn': n_worn, 'missing': n_missing,
                       'edge': n_edge, 'total': n_damaged},
            'teeth_status': [
                {'id': t['id'], 'status': t['status'],
                 'y_px': int(t['ty']), 'x_px': int(t['tx']),
                 'resid_mm': round(float(t['resid_x']) / pixels_per_mm, 3),
                 'observed': bool(t['observed'])}
                for t in teeth],
        }

    def analyze_frame(self, use_stored_grinder=True):
        try:
            self.preprocess_image();
            self.detect_blade_and_grinder()
            if self.blade_edge_points is None or len(self.blade_edge_points) < 20: return None
            stored = get_current_grinder_tip()
            if use_stored_grinder and stored is not None:
                self.grinder_tip = stored
            elif self.grinder_tip is not None:
                set_current_grinder_tip(self.grinder_tip)
            if not self.grinder_tip:
                return None
            if DETECTION_METHOD == 'lattice':
                # Works straight off the edge signal — no per-tooth peak hunt,
                # no dedupe pass, so it's also cheaper than the legacy path.
                return self._generate_coordinates_lattice()
            self.teeth_profiles = self.extract_tooth_profiles()
            if len(self.teeth_profiles) > 0:
                return self._generate_coordinates()
            return None
        except Exception as e:
            print(f"Analysis error: {e}");import traceback;traceback.print_exc();return None


    def _generate_coordinates(self):
        """
        NoSine / deduped method.
          1. Dedupe detected tops (keep the TALLEST per cluster), pitch-relative threshold.
          2. Fit the LINEAR ENVELOPE (+ measured pitch + A_mean) via apply_sine_correction
             on the deduped tops. The envelope smooths the lateral/X tip line; the pitch is
             MEASURED from the real tops (datasheet pitch is only a safeguard).
          3. Each valley = a reliable top anchored + 1/2 measured pitch toward the grinder
             (NOT the midpoint of two raw tops). Valley X from the envelope, depth = A_mean.
          4. Pick the valley nearest the grinder (>= 0.5 mm above it).
        The sine WAVE is never used for any value. No off-pitch rejection (yet).
        """
        global pixels_per_mm, pitch_mm, last_overlay_pts
        if len(self.teeth_profiles) < 2:
            return None
        grinder_tip = self.grinder_tip if self.grinder_tip else get_current_grinder_tip()
        if not grinder_tip:
            return None
        gt_x, gt_y = grinder_tip[0], grinder_tip[1]

        # Datasheet pitch is only a SAFEGUARD; default 2 mm if nothing set.
        nominal_pitch_mm = pitch_mm if pitch_mm > 0 else 2.0

        # 1. Dedupe tops — keep the tallest per cluster, merge anything < 0.5 pitch apart.
        deduped = _dedupe_clusters(
            self.teeth_profiles,
            y_threshold_mm=0.5 * nominal_pitch_mm,
            select='tallest',
        )
        if len(deduped) < 2:
            return None

        # 2. Linear envelope + measured pitch + A_mean (from the deduped real tops).
        corrected_apexes, _corrected_valleys, info, _above = apply_sine_correction(
            deduped, grinder_tip, pixels_per_mm, nominal_pitch_mm,
            blade_edge_points=self.blade_edge_points,
            min_teeth_for_fit=2, baseline_poly_degree=1,
        )
        if not info or not corrected_apexes or len(corrected_apexes) < 2:
            return None
        f_envelope        = np.poly1d(info['poly_coeffs'])
        measured_pitch_px = float(info['pitch_px'])              # from real tops, safeguarded to nominal
        depth_x_mm        = abs(float(info['A_mean'])) / pixels_per_mm

        apex_ys = sorted(float(a[1]) for a in corrected_apexes)

        # 3. Valley = each top + 1/2 measured pitch (anchor to the upper/reliable tooth),
        #    lateral X from the envelope.   4. Pick the nearest valley above the grinder.
        cand_valleys = []
        closest_valley = None
        min_distance = float('inf')
        for a_y in apex_ys:
            v_y = a_y + 0.5 * measured_pitch_px
            v_x = float(f_envelope(v_y))
            cand_valleys.append((v_x, v_y))
            move_x_mm = (gt_x - v_x) / pixels_per_mm
            move_y_mm = (gt_y - v_y) / pixels_per_mm
            if move_y_mm < VALLEY_MIN_ABOVE_MM:
                continue
            dist = (move_x_mm ** 2 + move_y_mm ** 2) ** 0.5
            if dist < min_distance:
                min_distance = dist
                n_above = sum(1 for ay in apex_ys if ay < v_y)
                closest_valley = {
                    'valley_x': v_x,
                    'valley_y': v_y,
                    'move_x_mm': move_x_mm,
                    'move_y_mm': move_y_mm,
                    'depth_x_mm': depth_x_mm,
                    'between_teeth': f"{n_above}-{n_above + 1}",
                    'distance_mm': dist,
                }

        # Store deduped tops + candidate valleys for the live overlay (debug detection).
        last_overlay_pts = {
            'apexes':  [(int(t.grinding_point[0]), int(t.grinding_point[1])) for t in deduped],
            'valleys': [(int(vx), int(vy)) for (vx, vy) in cand_valleys],
        }

        if not closest_valley:
            return None

        return {
            'valley_id': closest_valley['between_teeth'],
            'x_mm':      round(float(closest_valley['move_y_mm']), 2),
            'y_mm':      round(float(closest_valley['move_x_mm']), 2),
            'depth_x_mm': round(float(closest_valley['depth_x_mm']), 2),
            'valley_x_px': int(closest_valley['valley_x']),
            'valley_y_px': int(closest_valley['valley_y']),
            'grinder_tip_x_px': int(gt_x),
            'grinder_tip_y_px': int(gt_y),
            'num_teeth':  int(len(deduped)),
            'distance_mm': round(float(closest_valley['distance_mm']), 2),
            'status': 1,
            'all_valleys': [],
            'sine_fit': False,
        }


# ── Inspection helpers ────────────────────────────────────────────
def _write_inspection_log(event_log, samples, blurry_samples):
    from datetime import datetime
    ts       = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = 'inspection_log_' + ts + '.txt'
    hdr = '{:>4}  {:>8}  {:>10}  {:>10}  {:>8}\n'.format('#','angle','depth_mm','pitch_mm','sharpness')
    def row(s, idx):
        return '{:>4}  {:>8.2f}  {:>10.4f}  {:>10.4f}  {:>8}\n'.format(
            idx, s['angle'], s['depth_mm'], s['pitch_mm'], s['sharpness'])
    try:
        with open(filename, 'w') as f:
            f.write('MKA Blade Inspection Log -- ' + datetime.now().isoformat() + '\n')
            f.write('=' * 70 + '\n\n')
            f.write('EVENT LOG\n---------\n')
            for line in event_log:
                f.write(line + '\n')
            f.write('\nSHARP SAMPLES (blur >= threshold)\n')
            f.write('-' * 34 + '\n')
            if samples:
                f.write(hdr)
                for idx, s in enumerate(samples, 1):
                    f.write(row(s, idx))
            else:
                f.write('None.\n')
            f.write('\nBLURRY SAMPLES (blur < threshold)\n')
            f.write('-' * 34 + '\n')
            if blurry_samples:
                f.write(hdr)
                for idx, s in enumerate(blurry_samples, 1):
                    f.write(row(s, idx))
            else:
                f.write('None.\n')
            f.write('\nSUMMARY\n-------\n')
            f.write('Sharp accepted : {}\n'.format(len(samples)))
            f.write('Blurry recorded: {}\n'.format(len(blurry_samples)))
            if blurry_samples:
                t = blurry_samples[0]
                f.write('\nFIRST BLUR TRANSITION (result)\n')
                f.write('Angle      : {} deg\n'.format(t['angle']))
                f.write('Depth      : {} mm\n'.format(t['depth_mm']))
                f.write('Pitch      : {} mm\n'.format(t['pitch_mm']))
                f.write('Sharpness : {}\n'.format(t['sharpness']))
            elif samples:
                t = samples[0]
                f.write('\nFIRST SHARP SAMPLE (no transition found)\n')
                f.write('Angle      : {} deg\n'.format(t['angle']))
                f.write('Depth      : {} mm\n'.format(t['depth_mm']))
                f.write('Pitch      : {} mm\n'.format(t['pitch_mm']))
                f.write('Sharpness : {}\n'.format(t['sharpness']))
        print('Inspection log written: ' + filename)
        return filename
    except Exception as e:
        print('Could not write inspection log: ' + str(e))
        return None



# ── Inspection background logic ───────────────────────────────────────────────
def _run_inspection():
    """
    Records (angle, depth_mm, pitch_mm, sharpness) every time REG 142 changes
    by ≥ ANGLE_STEP°. No sharpness threshold — finalises by selecting the
    sample with the highest sharpness score.
    """
    global inspection_active, last_inspection_summary
    global last_frame, modbus_client, last_robot_angle

    ANGLE_STEP = 0.1   # minimum angular change (°) before taking a new sample

    samples            = []
    event_log          = []
    last_sampled_angle = None

    def _evt(tag, msg):
        ts   = time.strftime('%H:%M:%S')
        line = f"[{ts}] {tag:5s} {msg}"
        event_log.append(line)
        print(line)

    _evt('START', 'Calibration inspection recording started (angle-change gated, peak-sharpness mode)')

    while inspection_active:
        try:
            # ── 1. Read current blade angle from REG 142 ──────────────────────
            angle = last_robot_angle
            if modbus_client and modbus_client.connected:
                val = modbus_client.read_robot_angle()
                if val is not None:
                    angle = val
                    last_robot_angle = angle

            # ── 2. Skip if angle hasn't changed enough ────────────────────────
            if last_sampled_angle is not None and abs(angle - last_sampled_angle) < ANGLE_STEP:
                time.sleep(0.05)
                continue

            with camera_lock:
                if last_frame is None:
                    time.sleep(0.05)
                    continue
                frame = last_frame.copy()

            analyzer = SerratedBladeAnalyzer(frame)
            analyzer.preprocess_image()
            analyzer.detect_blade_and_grinder()
            stored = get_current_grinder_tip()
            if stored: analyzer.grinder_tip = stored
            analyzer.teeth_profiles = analyzer.extract_tooth_profiles()
            stats = analyzer._get_closest_pair_stats()  # threshold no longer matters

            if not stats:
                _evt('SKIP ', 'angle={:.2f}°  — no tooth pair detected'.format(angle))
            elif stats['sharpness_score'] is None:
                _evt('SKIP ', 'angle={:.2f}°  — sharpness unavailable'.format(angle))
            else:
                last_sampled_angle = angle
                samples.append({
                    'angle':     round(angle, 2),
                    'depth_mm':  round(stats['depth_mm'], 4),
                    'pitch_mm':  round(stats['pitch_mm'], 4),
                    'sharpness': stats['sharpness_score'],
                })
                _evt('OK   ', 'angle={:.2f}°  depth={:.4f}mm  pitch={:.4f}mm  sharp={}'.format(
                              angle, stats['depth_mm'], stats['pitch_mm'], stats['sharpness_score']))
                live = samples[-1]
                last_inspection_summary = {
                    'status':         'running',
                    'samples':        len(samples),
                    'live_angle':     live['angle'],
                    'live_depth':     live['depth_mm'],
                    'live_pitch':     live['pitch_mm'],
                    'live_sharpness': live['sharpness'],
                    'event_log':      list(event_log),
                }

        except Exception as e:
            _evt('ERR  ', 'sample error: {}'.format(e))
        time.sleep(0.1)

    # ── Finalise: pick the sample with the highest sharpness score ───────────
    if samples:
        peak = max(samples, key=lambda s: s['sharpness'])
        _evt('DONE ', 'peak_sharpness: angle={}°  depth={}mm  pitch={}mm  sharp={}  '
                      'samples={}'.format(
                      peak['angle'], peak['depth_mm'], peak['pitch_mm'],
                      peak['sharpness'], len(samples)))
        last_inspection_summary = {
            'status':         'complete',
            'samples':        len(samples),
            'peak_angle':     peak['angle'],
            'peak_depth_mm':  peak['depth_mm'],
            'peak_pitch_mm':  peak['pitch_mm'],
            'peak_sharpness': peak['sharpness'],
            'event_log':      list(event_log),
            'curve':          samples,
        }
    else:
        _evt('DONE ', 'no samples collected')
        last_inspection_summary = {
            'status':    'error',
            'message':   'No samples collected',
            'event_log': list(event_log),
        }

    _write_inspection_log(event_log, samples, [])


def _teeth_inspect_watcher():
    """
    Polls REG 141 (calibration flag) and REG 142 (robot angle) every 150 ms.
    Rising edge  (0→1): start _run_inspection thread.
    Falling edge (1→0): set inspection_active=False so thread exits cleanly.
    """
    global client_connected, modbus_client, inspection_active
    global last_inspection_summary, last_teeth_inspect_reg, last_robot_angle

    while client_connected:
        try:
            if modbus_client and modbus_client.connected:
                val   = modbus_client.read_teeth_inspect()
                angle = modbus_client.read_robot_angle()
                if angle is not None:
                    last_robot_angle = angle
                if val is not None:
                    if val and not last_teeth_inspect_reg:
                        # Rising edge → start
                        if not inspection_active and camera_active and last_frame is not None:
                            print("🔍 REG 141=1 — starting calibration inspection")
                            last_inspection_summary = {'status':'running','samples':0,
                                                       'live_angle':0,'live_depth':0,'live_pitch':0}
                            inspection_active = True
                            Thread(target=_run_inspection, daemon=True).start()
                    elif not val and last_teeth_inspect_reg:
                        # Falling edge → stop
                        if inspection_active:
                            print("🔍 REG 141=0 — stopping inspection")
                            inspection_active = False
                    last_teeth_inspect_reg = val
        except Exception:
            pass
        time.sleep(0.15)


# ── Modbus client ─────────────────────────────────────────────────────────────
class _LockedModbus:
    """
    Wraps a pymodbus client so every call holds one lock. The sync client is not
    thread-safe; with Flask threads, the REG 141 watcher and the scan watcher all
    talking to it, two transactions could otherwise interleave on the socket.
    """
    def __init__(self, client):
        self._c = client
        self._lock = RLock()

    def __getattr__(self, name):
        attr = getattr(self._c, name)
        if not callable(attr):
            return attr
        def _locked(*a, **k):
            with self._lock:
                return attr(*a, **k)
        return _locked


class BladeDataModbusClient:
    """
    Register map:
      128  REG_BAY_ID         PC→Robot
      129  REG_GRINDER_ID     PC→Robot
      130  REG_ANGLE          PC→Robot  ×10
      131  REG_DEPTH          PC→Robot  ×100
      132  REG_LENGTH         PC→Robot  mm
      133  REG_CONFIG_VERSION PC→Robot
      134  REG_DETECTION_X    PC→Robot  ×10 signed
      135  REG_DETECTION_Y    PC→Robot  ×10 signed
      136  REG_STATUS         PC→Robot  0=none 1=ok 2=err
      137  REG_START          PC→Robot  1=start 0=idle
      138  REG_GRINDER_READY  Robot→PC  1=at position
      139  REG_GRIND_START    PC→Robot  1=grind
      140  REG_ESTOP          PC→Robot  1=HALT
      141  REG_TEETH_INSPECT  Robot→PC  1=record 0=stop
      142  REG_ROBOT_ANGLE    Robot→PC  ×10 signed degrees
      143  REG_DETECTION_DEPTH PC→Robot  ×100 signed mm  (valley depth between adjacent teeth)
      150  REG_POST_CUT_DEPTH  PC→Robot  ×100 signed mm  (measured after each cut)
      (134/135 are written ×100, matching the robot's /100 — older notes said ×10)

    Pre-grind scan (all ×100 values are signed int16, two's complement):
      160  REG_SCAN_ENABLE    PC→Robot  1 = scan the blade before grinding
      161  REG_SCAN_STEP      PC→Robot  ×100 mm  robot step between stops
      162  REG_SCAN_LENGTH    PC→Robot  ×10  mm  total +X travel of the scan
      163  REG_SCAN_PRE       PC→Robot  ×100 mm  back-off (-X) before the first stop
      164  REG_SCAN_ACK       PC→Robot  = POS_SEQ of the stop the PC has captured
      165  REG_SCAN_RESULT    PC→Robot  0 = pending, 1 = plan OK, 2 = scan failed
      166  REG_SCAN_STATE     Robot→PC  0 idle, 1 scanning, 2 scan done, 3 grinding from plan
      167  REG_POS_SEQ        Robot→PC  +1 every time the robot publishes its position
      168  REG_POS_X          Robot→PC  ×100 mm  grind_coord X relative to the scan origin
      169  REG_POS_Y          Robot→PC  ×100 mm  grind_coord Y relative to the scan origin
      170  REG_POS_Z          Robot→PC  ×100 mm  grind_coord Z relative to the scan origin

    Axis mapping (per grinder, see axis_map.json / dashboard):
      171  REG_AXIS_MAP       PC→Robot  bit0 swap X/Y, bit1 invert along-blade, bit2 invert lateral
      172  REG_POS_X_HI       Robot→PC  high word of X ×100 (X is 32-bit: low word in 168)
      173  REG_POS_Y_HI       Robot→PC  high word of Y ×100 (low word in 169)
      174  REG_POS_FORMAT     Robot→PC  2 = 32-bit X/Y (16-bit only reaches ±327.67 mm)
    Cutting motion (read by the robot before every cut):
      175  REG_CUT_MODE       PC→Robot  0 = up & down sweep (stepped), 1 = direct in (plunge)
      176  REG_PLUNGE_VEL     PC→Robot  ×100 mm/s  direct-in feed speed
      177  REG_PLUNGE_DWELL   PC→Robot  ×10 s      dwell at full depth
      178  REG_PLUNGE_Z       PC→Robot  ×100 mm    height on the wheel (signed, ±5 mm)
      179  REG_SWEEP_UP_VEL   PC→Robot  ×100 mm/s  up & down: up stroke (+Z, constant depth), 0 = 3.0
      180  REG_SWEEP_DOWN_VEL PC→Robot  ×100 mm/s  up & down: down stroke (-Z, steps depth), 0 = 5.0
      181  REG_SPARK_VEL      PC→Robot  ×100 mm/s  up & down: finishing spark-out pass, 0 = 10.0
      182-185 REG_USED_*      Robot→PC  ×100 mm/s  speeds the LAST cut used: up, down, spark-out,
                                                   direct-in feed (0 = no cut yet)
    V-edge blades (one half at a time, see modbus.drl v_blade()):
      186  REG_V_BLADE        PC→Robot  0 straight, 1 V-edge
      187  REG_V_ANGLE        PC→Robot  ×100 deg, tilt of each side away from straight
      188  REG_V_LEN1         PC→Robot  ×10 mm, start end → V point, along the tooth line
                                        (0 = find it: straight locate scan first)
      189  REG_V_FLAGS        PC→Robot  bit0 = invert the turn direction
      190  REG_V_HALF         Robot→PC  half being scanned/ground (0 none, 1, 2, 3 = locate scan)
      191  REG_V_APEX_DIST    PC→Robot  ×10 mm, V point found in the half-1 scan: along travel
                                        from the half-1 start to bring it to the grinder
      192  REG_V_LOCATED_LEN1 PC→Robot  ×10 mm, start end → V point found by the locate scan
      193  REG_V_SCAN_LATERAL PC→Robot  ×100 mm signed, locate scan only: lateral move before the
                                        next stop (+ = toward the grinder), written before each ACK
      165 = 3 (PC→Robot)      every valley of the current plan is ground
      The PC always computes ALONG-blade and LATERAL moves. write_detection()
      encodes them into REG 134/135 with this map, read_scan_block() decodes
      REG 168/169 back, and the robot uses the same map for its own moves.
    """
    REG_BAY_ID         = 128
    REG_GRINDER_ID     = 129
    REG_ANGLE          = 130
    REG_DEPTH          = 131
    REG_LENGTH         = 132
    REG_CONFIG_VERSION = 133
    REG_DETECTION_X    = 134
    REG_DETECTION_Y    = 135
    REG_STATUS         = 136
    REG_START          = 137
    REG_GRINDER_READY  = 138
    REG_GRIND_START    = 139
    REG_ESTOP          = 140
    REG_TEETH_INSPECT  = 141
    REG_ROBOT_ANGLE    = 142
    REG_DETECTION_DEPTH = 143  # PC→Robot, X-depth of valley between teeth (×100, signed)
    REG_POST_CUT_DEPTH  = 150  # PC→Robot, measured groove depth after cut (×100 signed)

    REG_SCAN_ENABLE     = 160
    REG_SCAN_STEP       = 161
    REG_SCAN_LENGTH     = 162
    REG_SCAN_PRE        = 163
    REG_SCAN_ACK        = 164
    REG_SCAN_RESULT     = 165
    REG_SCAN_STATE      = 166
    REG_POS_SEQ         = 167
    REG_POS_X           = 168
    REG_POS_Y           = 169
    REG_POS_Z           = 170
    REG_AXIS_MAP        = 171
    REG_POS_X_HI        = 172   # Robot->PC high word of X x100 (32-bit position)
    REG_POS_Y_HI        = 173   # Robot->PC high word of Y x100
    REG_POS_FORMAT      = 174   # Robot->PC 2 = X/Y are 32-bit
    POS_FORMAT_32       = 2
    POS16_LIMIT_MM      = 327.0 # what a 16-bit x100 register can hold (minus margin)
    REG_CUT_MODE        = 175   # PC->Robot 0 = up & down sweep, 1 = direct in (plunge)
    REG_PLUNGE_VEL      = 176   # x100 mm/s feed speed of the direct-in plunge
    REG_PLUNGE_DWELL    = 177   # x10 s dwell at full depth
    REG_PLUNGE_Z        = 178   # x100 mm signed height on the wheel (offset from sweep centre)
    REG_SWEEP_UP_VEL    = 179   # x100 mm/s up & down sweep: up stroke   (robot reads it every cut)
    REG_SWEEP_DOWN_VEL  = 180   # x100 mm/s up & down sweep: down stroke
    REG_SPARK_VEL       = 181   # x100 mm/s up & down sweep: spark-out pass
    REG_USED_UP_VEL     = 182   # Robot->PC x100 mm/s speeds the last cut actually used
    REG_USED_DOWN_VEL   = 183
    REG_USED_SPARK_VEL  = 184
    REG_USED_PLUNGE_VEL = 185
    REG_V_BLADE         = 186   # PC→Robot 0 straight, 1 V-edge blade
    REG_V_ANGLE         = 187   # PC→Robot ×100 deg, tilt of each side
    REG_V_LEN1          = 188   # PC→Robot ×10 mm, start end → V point along the tooth line
    REG_V_FLAGS         = 189   # PC→Robot bit0 invert the turn direction
    REG_V_HALF          = 190   # Robot→PC 0 none, 1 first half, 2 second half
    REG_V_APEX_DIST     = 191   # PC→Robot ×10 mm: measured along travel, half-1 start → V point
    REG_V_LOCATED_LEN1  = 192   # PC→Robot ×10 mm: start end → V point found by the locate scan
    REG_PASS_NUM        = 194   # Robot→PC: pass number of the scan running now (1, 2, …; 0 = idle)
    REG_PASS_MORE       = 195   # PC→Robot: 1 = after this plan, rescan and grind another pass
    REG_V_SCAN_LATERAL  = 193   # PC→Robot ×100 mm signed: locate scan only, lateral move before the
                                #   next stop (+ = toward the grinder) to keep the tips in view
    V_HALF_LOCATE       = 3     # REG 190 value during the straight "find the V point" scan

    SCAN_STATE_IDLE = 0; SCAN_STATE_SCANNING = 1; SCAN_STATE_DONE = 2; SCAN_STATE_GRINDING = 3
    SCAN_RESULT_PENDING = 0; SCAN_RESULT_OK = 1; SCAN_RESULT_FAIL = 2; SCAN_RESULT_PLAN_DONE = 3

    STATUS_NO_TEETH = 0; STATUS_TEETH_OK = 1; STATUS_ERROR = 2

    def __init__(self, host='192.168.100.138', port=502, unit=1):
        self.host=host; self.port=port; self.unit=unit
        # Every call is serialised: the pymodbus sync client is not thread-safe, and
        # it is used from Flask request threads plus the inspection and scan watchers.
        self.client=_LockedModbus(ModbusTcpClient(host, port=port)); self.connected=False
        self.axis_code_fn = None   # set by the backend: () -> REG 171 code of the current grinder
        self.pos_format_32 = None  # learned from REG 174 on every read_scan_block()

    def _s16(self, v): return v if v < 32768 else v - 65536

    @staticmethod
    def _u16(v):
        """Signed int -> 16-bit two's complement, ROUNDED (int() truncation turned
        e.g. 1.15 mm into 114 instead of 115)."""
        return int(round(v)) & 0xFFFF

    def connect(self):
        if self.client.connect():
            self.connected=True; print(f"✓ Connected to robot at {self.host}:{self.port}"); return True
        self.connected=False; print(f"✗ Could not connect to {self.host}:{self.port}"); return False

    def write_configuration(self, bay_id, grinder_id, angle, depth, length, config_version):
        if not self.connected: return None
        values=[int(bay_id),int(grinder_id),self._u16(angle*10),self._u16(depth*100),
                int(round(length)),int(config_version)]
        result=self.client.write_registers(address=self.REG_BAY_ID,values=values)
        if not result.isError(): print(f"✓ Config written")
        return result

    def write_detection(self, x_mm, y_mm, status, depth_mm=0.0):
        if not self.connected: return None

        # Write depth FIRST (REG 143) so it's stable before STATUS goes high
        depth_u16 = self._u16(float(depth_mm) * 100)
        self.client.write_register(address=self.REG_DETECTION_DEPTH, value=depth_u16)

        # Then write X/Y/STATUS contiguously (REG 134-136).
        # x_mm = ALONG-blade, y_mm = LATERAL; the axis map decides which register
        # and sign each one goes out as (identity when REG 171 = 0).
        rx, ry = self.encode_axes(float(x_mm), float(y_mm))
        x_u16 = self._u16(rx * 100)
        y_u16 = self._u16(ry * 100)
        result = self.client.write_registers(address=self.REG_DETECTION_X,
                                             values=[x_u16, y_u16, int(status)])
        if not result.isError():
            mapped = '' if (rx, ry) == (float(x_mm), float(y_mm)) else \
                f" → REG134={rx:+.2f} REG135={ry:+.2f} (axis map)"
            print(f"✓ Detection written: along={float(x_mm):.2f}mm lateral={float(y_mm):.2f}mm "
                  f"depth={depth_mm:.2f}mm status={status}{mapped}")
        return result

    def write_pass_more(self, more):
        """REG 195 — 1: the robot rescans and grinds another pass after this plan."""
        if not self.connected: return None
        return self.client.write_register(address=self.REG_PASS_MORE, value=1 if more else 0)

    def write_depth_quiet(self, depth_mm):
        """REG 131 without the log line (multi-pass: written before every cut)."""
        if not self.connected: return None
        return self.client.write_register(address=self.REG_DEPTH, value=self._u16(float(depth_mm) * 100))

    def write_target_depth(self, depth_mm):
        """REG 131 — the depth the robot cuts to (grind_v2 reads it before every cut)."""
        if not self.connected: return None
        r = self.client.write_register(address=self.REG_DEPTH, value=self._u16(float(depth_mm) * 100))
        if not r.isError():
            print(f"✓ Auto target depth → REG 131: {depth_mm:.2f}mm")
        return r

    def write_post_cut_depth(self, depth_mm):
        if not self.connected: return None
        u16 = self._u16(float(depth_mm) * 100)
        r = self.client.write_register(address=self.REG_POST_CUT_DEPTH, value=u16)
        if not r.isError():
            print(f"✓ Post-cut depth → REG 150: {depth_mm:.2f}mm")
        return r

    def start_loop(self):
        if not self.connected: return None
        r=self.client.write_register(address=self.REG_START,value=1)
        if not r.isError(): print("✓ START=1"); return r

    def stop_loop(self):
        if not self.connected: return None
        r=self.client.write_register(address=self.REG_START,value=0)
        if not r.isError(): print("✓ START=0"); return r

    def send_grind_start(self):
        if not self.connected: return None
        r=self.client.write_register(address=self.REG_GRIND_START,value=1)
        if not r.isError(): print("✓ GRIND_START=1"); return r

    def emergency_stop(self):
        if not self.connected: return None
        self.client.write_register(address=self.REG_START,value=0)
        self.client.write_register(address=self.REG_GRIND_START,value=0)
        r=self.client.write_register(address=self.REG_ESTOP,value=1)
        if not r.isError(): print("🚨 EMERGENCY STOP SENT")
        else: print(f"✗ E-STOP failed: {r}")
        return r

    def clear_estop(self):
        if not self.connected: return None
        r=self.client.write_register(address=self.REG_ESTOP,value=0)
        if not r.isError(): print("✓ E-STOP cleared"); return r

    def read_teeth_inspect(self):
        if not self.connected: return None
        r=self.client.read_holding_registers(address=self.REG_TEETH_INSPECT,count=1)
        if r.isError(): return None
        return bool(r.registers[0])

    def read_robot_angle(self):
        """REG 142 — blade angle ×10 signed → float degrees."""
        if not self.connected: return None
        r=self.client.read_holding_registers(address=self.REG_ROBOT_ANGLE,count=1)
        if r.isError(): return None
        return self._s16(r.registers[0]) / 10.0

    def read_all_status(self):
        """Read REG 134–143 (10 registers) in one shot."""
        if not self.connected: return None
        r = self.client.read_holding_registers(address=self.REG_DETECTION_X, count=10)
        if r.isError(): return None
        reg = r.registers
        return {
            'detection_x_mm': self._s16(reg[0]) / 100.0,
            'detection_y_mm': self._s16(reg[1]) / 100.0,
            'status': reg[2],
            'start': reg[3],
            'grinder_ready': reg[4],
            'grind_start': reg[5],
            'estop': reg[6],
            'teeth_inspect': bool(reg[7]),
            'robot_angle': self._s16(reg[8]) / 10.0,
            'detection_depth_mm': self._s16(reg[9]) / 100.0,
        }

    # ── Axis mapping (REG 171) ────────────────────────────────────────────────
    def _axis_code(self):
        try:
            return int(self.axis_code_fn()) if self.axis_code_fn else 0
        except Exception:
            return 0

    def encode_axes(self, along, lateral):
        """(along, lateral) -> (REG 134 value, REG 135 value) in mm."""
        c = self._axis_code()
        a = -along if c & 2 else along
        l = -lateral if c & 4 else lateral
        return (l, a) if c & 1 else (a, l)

    def decode_axes(self, rx, ry):
        """Robot X/Y (mm) -> (along, lateral). Inverse of encode_axes."""
        c = self._axis_code()
        a, l = (ry, rx) if c & 1 else (rx, ry)
        return (-a if c & 2 else a), (-l if c & 4 else l)

    def write_axis_map(self, code):
        if not self.connected: return None
        r = self.client.write_register(address=self.REG_AXIS_MAP, value=int(code) & 0x7)
        if not r.isError():
            print(f"✓ Axis map → REG 171 = {int(code)}")
        return r

    # ── Pre-grind scan registers (160-170) ────────────────────────────────────
    def write_scan_settings(self, enable, step_mm, length_mm, pre_mm):
        if not self.connected: return None
        values = [1 if enable else 0, self._u16(step_mm * 100),
                  self._u16(length_mm * 10), self._u16(pre_mm * 100)]
        r = self.client.write_registers(address=self.REG_SCAN_ENABLE, values=values)
        if not r.isError():
            print(f"✓ Scan settings → REG 160-163: enable={int(bool(enable))} "
                  f"step={step_mm:.2f}mm length={length_mm:.1f}mm pre={pre_mm:.2f}mm")
        return r

    def write_cut_settings(self, mode, vel_mm_s, dwell_s, z_mm,
                           up_mm_s=3.0, down_mm_s=5.0, spark_mm_s=10.0):
        """REG 175-181 in one write — the robot reads them at the start of every cut."""
        if not self.connected: return None
        values = [1 if mode == 'direct' else 0, self._u16(vel_mm_s * 100),
                  self._u16(dwell_s * 10), self._u16(z_mm * 100),
                  self._u16(up_mm_s * 100), self._u16(down_mm_s * 100), self._u16(spark_mm_s * 100)]
        r = self.client.write_registers(address=self.REG_CUT_MODE, values=values)
        if not r.isError():
            print(f"✓ Cutting motion → REG 175-181: {mode} "
                  + (f"feed={vel_mm_s:.2f}mm/s dwell={dwell_s:.1f}s height={z_mm:+.2f}mm" if mode == 'direct'
                     else f"up={up_mm_s:.2f} down={down_mm_s:.2f} spark-out={spark_mm_s:.2f} mm/s"))
        return r


    def write_v_settings(self, enabled, angle_deg, len1_mm, invert):
        """REG 186-189: V-edge blade settings (the robot reads them once per job)."""
        if not self.connected: return None
        values = [1 if enabled else 0, self._u16(float(angle_deg) * 100),
                  self._u16(float(len1_mm) * 10), 1 if invert else 0]
        r = self.client.write_registers(address=self.REG_V_BLADE, values=values)
        if not r.isError():
            print(f"✓ V blade → REG 186-189: {'V' if enabled else 'straight'} "
                  f"angle={float(angle_deg):.2f}° len1={float(len1_mm):.1f}mm invert={int(bool(invert))}")
        return r
    def write_scan_ack(self, seq):
        if not self.connected: return None
        return self.client.write_register(address=self.REG_SCAN_ACK, value=int(seq) & 0xFFFF)

    def write_scan_result(self, code):
        if not self.connected: return None
        r = self.client.write_register(address=self.REG_SCAN_RESULT, value=int(code))
        if not r.isError():
            print(f"✓ SCAN_RESULT={code}")
        return r

    @staticmethod
    def _s32(lo, hi):
        v = ((int(hi) & 0xFFFF) << 16) | (int(lo) & 0xFFFF)
        return v - (1 << 32) if v >= (1 << 31) else v

    def read_scan_block(self):
        """REG 160-190 in one read. X/Y are 32-bit (low 168/169, high 172/173) when
        the robot program sets REG 174 = 2; older programs send 16-bit X/Y, which
        only reach +/-327.67 mm (longer blades wrapped round). REG 190 = V-blade half."""
        if not self.connected: return None
        r = self.client.read_holding_registers(address=self.REG_SCAN_ENABLE, count=35)  # 160-194
        if r.isError(): return None
        g = r.registers
        fmt32 = (g[14] == self.POS_FORMAT_32)
        self.pos_format_32 = fmt32
        if fmt32:
            rx, ry = self._s32(g[8], g[12]) / 100.0, self._s32(g[9], g[13]) / 100.0
        else:
            rx, ry = self._s16(g[8]) / 100.0, self._s16(g[9]) / 100.0
        along, lateral = self.decode_axes(rx, ry)
        return {
            'enable':      g[0],
            'step_mm':     self._s16(g[1]) / 100.0,
            'length_mm':   self._s16(g[2]) / 10.0,
            'pre_mm':      self._s16(g[3]) / 100.0,
            'ack':         g[4],
            'result':      g[5],
            'scan_state':  g[6],
            'pos_seq':     g[7],
            'pos_x':       along,       # ALONG-blade (axis map applied)
            'pos_y':       lateral,     # LATERAL      (axis map applied)
            'pos_z':       self._s16(g[10]) / 100.0,
            'raw_x':       rx,          # robot grind_coord X as published
            'raw_y':       ry,
            'pos_32bit':   fmt32,
            # speeds the robot used on its last cut (REG 182-185, x100 mm/s; 0 = none yet)
            'used_up':     g[22] / 100.0 if len(g) > 25 else 0.0,
            'used_down':   g[23] / 100.0 if len(g) > 25 else 0.0,
            'used_spark':  g[24] / 100.0 if len(g) > 25 else 0.0,
            'used_plunge': g[25] / 100.0 if len(g) > 25 else 0.0,
            'v_half':      g[30] if len(g) > 30 else 0,     # REG 190
            'pass_no':     g[34] if len(g) > 34 else 0,     # REG 194 (0 = robot program without passes)
        }

    def read_register(self, address):
        if not self.connected: return None
        r = self.client.read_holding_registers(address=int(address), count=1)
        if r.isError(): return None
        return r.registers[0]

    def close(self):
        self.client.close(); self.connected=False; print("✓ Modbus connection closed")


# ── Flask routes ──────────────────────────────────────────────────────────────
@app.route('/')
def index():
    try:
        with open('robot_control_dashboard.html', 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        import os
        return f"<h1>robot_control_dashboard.html not found</h1><p>cwd:{os.getcwd()}</p>", 404

# ── Blade database: save (LOAD is get_blade below) ─────────────────────────────
# Same SQLite file and 'blades' table as LOAD. The table's own columns decide what is
# written (read with PRAGMA table_info), so columns this code does not know are still
# shown and saved, and fields the table does not have are skipped. Before every write
# the database is copied to blade_database.backup.sqlite.
BLADE_DB_FILE = 'blade_database.sqlite'
BLADE_DB_BACKUP = 'blade_database.backup.sqlite'
BLADE_DB_LABELS = {'reach_angle': 'Reach angle (°)', 'depth1': 'Depth 1 (mm)', 'depth2': 'Depth 2 (mm)',
                   'length': 'Length (mm)', 'thickness': 'Thickness (mm)', 'tip_angle': 'Tip angle (°)',
                   'depth_of_cut_from_angle': 'Depth of cut (mm)', 'blade_edge': 'Blade edge',
                   'v_angle_deg': 'V angle/side (°)', 'v_point_mm': 'V point (mm)'}


BLADE_DB_TABLE = 'blades'      # the table actually found (name as stored in the file)
_blade_db_found = None         # (path, table) once located


def _blade_db_tables(path):
    """{table name: [column names]} of an SQLite file, opened read-only (never created)."""
    import sqlite3
    conn = sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=5)
    try:
        return {t: [r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')]
                for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
    finally:
        conn.close()


def _blade_db_locate():
    """Find the blade database: BLADE_DB env, then next to this backend, then the folder
    it was started from; also any other .sqlite/.db file there. The file must hold a
    'blades' table (any case), or else one table with a bade_id / blade_id column.
    Returns (path, table); raises with what was looked at."""
    global _blade_db_found
    if _blade_db_found and _os.path.isfile(_blade_db_found[0]):
        return _blade_db_found
    import glob
    here = _os.path.dirname(_os.path.abspath(__file__))
    cands = []
    if _os.environ.get('BLADE_DB'):
        cands.append(_os.path.abspath(_os.environ['BLADE_DB']))
    for d in (here, _os.getcwd()):
        cands.append(_os.path.join(d, BLADE_DB_FILE))
    for d in (here, _os.getcwd()):
        for pat in ('*.sqlite', '*.sqlite3', '*.db'):
            cands += sorted(glob.glob(_os.path.join(d, pat)))
    seen, notes = set(), []
    for path in cands:
        path = _os.path.realpath(path)
        if path in seen or not _os.path.isfile(path) or path.endswith(BLADE_DB_BACKUP):
            continue
        seen.add(path)
        try:
            tables = _blade_db_tables(path)
        except Exception as e:
            notes.append(f'{path}: {e}')
            continue
        table = next((t for t in tables if t.lower() == 'blades'), None)
        if table is None:
            keyed = [t for t, cols in tables.items() if {'bade_id', 'blade_id'} & {c.lower() for c in cols}]
            table = keyed[0] if len(keyed) == 1 else None
        if table:
            _blade_db_found = (path, table)
            print(f'🗄 Blade database: {path} (table {table})')
            return _blade_db_found
        size = _os.path.getsize(path)
        notes.append(f"{path}: " + ('empty file (0 bytes)' if size == 0 else
                                    f"tables {', '.join(tables) or 'none'}"))
    raise LookupError('blade database not found. Looked at: ' + ('; '.join(notes) or
                      f'{BLADE_DB_FILE} in {here} and {_os.getcwd()} (missing)')
                      + '. Put blade_database.sqlite next to the backend, or set BLADE_DB=/path/to/file.')


def _blade_db_open(must_exist=True):
    import sqlite3
    global BLADE_DB_TABLE
    path, BLADE_DB_TABLE = _blade_db_locate()
    conn = sqlite3.connect(f'file:{path}?mode=rw', uri=True, timeout=5)   # never creates a file
    conn.row_factory = sqlite3.Row
    return conn


def _bt():
    return '"' + BLADE_DB_TABLE.replace('"', '""') + '"'


def _blade_db_columns(conn):
    cols = [{'name': r['name'], 'type': (r['type'] or '').upper(), 'notnull': bool(r['notnull']),
             'default': r['dflt_value'], 'pk': bool(r['pk'])}
            for r in conn.execute(f'PRAGMA table_info({_bt()})').fetchall()]
    if not cols:
        raise LookupError(f"no '{BLADE_DB_TABLE}' table in {_blade_db_found and _blade_db_found[0]}")
    names = [c['name'] for c in cols]
    key = 'bade_id' if 'bade_id' in names else 'blade_id' if 'blade_id' in names else \
        next((c['name'] for c in cols if c['pk']), names[0])
    for c in cols:
        t = c['type']
        c['kind'] = 'int' if 'INT' in t else 'real' if any(k in t for k in ('REAL', 'FLOA', 'DOUB', 'NUM', 'DEC')) else 'text'
        c['label'] = BLADE_DB_LABELS.get(c['name'], c['name'].replace('_', ' '))
    return cols, key


def _blade_db_value(col, v):
    if v is None or (isinstance(v, str) and v.strip() == ''):
        return None
    if col['kind'] == 'int':
        return int(round(float(v)))
    if col['kind'] == 'real':
        return float(v)
    return str(v).strip()


@app.route('/api/blade-db/schema', methods=['GET'])
def blade_db_schema():
    try:
        conn = _blade_db_open()
        try:
            cols, key = _blade_db_columns(conn)
            n = conn.execute(f'SELECT COUNT(*) FROM {_bt()}').fetchone()[0]
        finally:
            conn.close()
        return jsonify({'success': True, 'key': key, 'columns': cols, 'count': n,
                        'file': _blade_db_found[0], 'table': BLADE_DB_TABLE})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)})


@app.route('/api/blade-db/save', methods=['POST'])
def blade_db_save():
    """Body: {"blade_id": "...", "values": {column: value}, "overwrite": bool}.
    A new ID is added; an existing one is only replaced with overwrite=true."""
    import sqlite3
    data = request.json or {}
    bid = str(data.get('blade_id') or '').strip()
    vals = data.get('values') or {}
    if not bid:
        return jsonify({'success': False, 'message': 'enter a Blade ID'}), 400
    if len(bid) > 64:
        return jsonify({'success': False, 'message': 'Blade ID is too long (64 characters max)'}), 400
    try:
        conn = _blade_db_open()
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 400
    try:
        cols, key = _blade_db_columns(conn)
        by = {c['name']: c for c in cols}
        row, skipped = {}, []
        for k, v in vals.items():
            if k == key:
                continue
            if k not in by:
                skipped.append(k)
                continue
            try:
                row[k] = _blade_db_value(by[k], v)
            except (TypeError, ValueError):
                return jsonify({'success': False, 'message': f"{by[k]['label']}: '{v}' is not a number"}), 400
        exists = conn.execute(f'SELECT 1 FROM {_bt()} WHERE "{key}"=?', (bid,)).fetchone() is not None
        if exists and not data.get('overwrite'):
            return jsonify({'success': False, 'exists': True,
                            'message': f"Blade '{bid}' is already in the database"}), 409
        try:                                   # keep the state before this write
            dst = sqlite3.connect(_os.path.join(_os.path.dirname(_blade_db_found[0]), BLADE_DB_BACKUP))
            conn.backup(dst)
            dst.close()
        except Exception as e:
            print(f'⚠ Blade database backup failed: {e}')
        names = list(row)
        if exists:
            if names:
                conn.execute(f'UPDATE {_bt()} SET ' + ', '.join(f'"{n}"=?' for n in names) + f' WHERE "{key}"=?',
                             [row[n] for n in names] + [bid])
        else:
            conn.execute(f'INSERT INTO {_bt()} ("{key}"' + ''.join(f', "{n}"' for n in names) + ') VALUES (?'
                         + ', ?' * len(names) + ')', [bid] + [row[n] for n in names])
        conn.commit()
        saved = dict(conn.execute(f'SELECT * FROM {_bt()} WHERE "{key}"=?', (bid,)).fetchone())
        msg = (f"Updated blade '{bid}'" if exists else f"Added blade '{bid}'") + ' in the database'
        print(f'💾 {msg}: ' + ', '.join(f'{k}={v}' for k, v in row.items()))
        return jsonify({'success': True, 'message': msg, 'created': not exists, 'blade': saved,
                        'skipped': skipped, 'backup': BLADE_DB_BACKUP})
    except sqlite3.Error as e:
        return jsonify({'success': False, 'message': f'database error: {e}'}), 500
    finally:
        conn.close()


@app.route('/api/blade/<blade_id>',methods=['GET'])
def get_blade(blade_id):
    import sqlite3
    try:
        conn=_blade_db_open()
        try:
            cols, key = _blade_db_columns(conn)
            row=conn.execute(f'SELECT * FROM {_bt()} WHERE "{key}"=?',(blade_id,)).fetchone()
        finally:
            conn.close()
        if row: return jsonify({"success":True,"blade":dict(row)})
        return jsonify({"success":False,"message":f"Blade '{blade_id}' not found"})
    except Exception as e: return jsonify({"success":False,"message":str(e)})

@app.route('/api/connect',methods=['POST'])
def connect():
    global modbus_client,client_connected
    data=request.json; host=data.get('host','192.168.100.138')
    port=int(data.get('port',502)); unit=int(data.get('unit',1))
    try:
        modbus_client=BladeDataModbusClient(host=host,port=port,unit=unit)
        if modbus_client.connect():
            client_connected=True
            Thread(target=_teeth_inspect_watcher,daemon=True).start()
            modbus_client.axis_code_fn = _axis_code     # REG 134/135 + 168/169 axis mapping
            _start_scan_watcher()
            try:
                _push_scan_settings()          # robot always holds valid scan values
            except Exception as _e:
                print(f"⚠ Could not write scan settings on connect: {_e}")
            return jsonify({'success':True,'message':f'Connected to robot at {host}:{port}'})
        client_connected=False
        return jsonify({'success':False,'message':f'Failed to connect to {host}:{port}'}),500
    except Exception as e:
        client_connected=False; return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/disconnect',methods=['POST'])
def disconnect():
    global modbus_client,client_connected,inspection_active
    if modbus_client:
        try:
            inspection_active=False
            modbus_client.close(); modbus_client=None; client_connected=False
            return jsonify({'success':True,'message':'Disconnected'})
        except Exception as e: return jsonify({'success':False,'message':str(e)}),500
    return jsonify({'success':True,'message':'Already disconnected'})

@app.route('/api/status',methods=['GET'])
def get_status():
    return jsonify({'connected':client_connected and modbus_client is not None})

@app.route('/api/configuration', methods=['POST'])
def send_configuration():
    global current_grinder_id
    if not modbus_client or not modbus_client.connected:
        return jsonify({'success': False, 'message': 'Not connected'}), 400
    data = request.json
    try:
        new_gid = int(data.get('grinder_id'))
        if 'blade_type' in data:
            is_v = str(data.get('blade_type')).lower() == 'v'
            v_ang = float(data.get('v_angle_deg') or 0)
            v_len = float(data.get('v_len1_mm') or 0)
            blade_len = float(data.get('length') or 0)
            if is_v:
                if not (0 < v_ang <= 15):
                    return jsonify({'success': False, 'message': 'V angle must be > 0 and ≤ 15° (tilt of each side)'}), 400
                if not (0 <= v_len < blade_len):
                    return jsonify({'success': False, 'message': 'Length to the V point must be 0 (find it with a '
                                                                'straight scan) or shorter than the blade'}), 400
            if plan_driver_busy() or scan_state.get('robot_state') in (_SC.SCAN_STATE_SCANNING, _SC.SCAN_STATE_DONE):
                return jsonify({'success': False, 'message': 'Robot is scanning/grinding — change the blade type between blades'}), 409
            scan_settings.update({'v_blade': is_v, 'v_angle_deg': v_ang if is_v else scan_settings.get('v_angle_deg', 0.0),
                                  'v_len1_mm': v_len if is_v else scan_settings.get('v_len1_mm', 0.0),
                                  'v_invert': bool(data.get('v_invert', False))})
            _save_scan_settings()
        result = modbus_client.write_configuration(
            bay_id=int(data.get('bay_id')), grinder_id=new_gid,
            angle=float(data.get('angle')), depth=float(data.get('depth')),
            length=int(data.get('length')), config_version=int(data.get('config_version')))
        if not (result and not result.isError()):
            return jsonify({'success': False, 'message': 'Failed to send configuration'}), 500

        global last_commanded_depth_mm
        last_commanded_depth_mm = float(data.get('depth'))
        _reset_pitch_lock('new configuration sent')

        switched = False
        if new_gid != current_grinder_id:
            print(f"🔄 Auto-switching camera: grinder {current_grinder_id} → {new_gid}")
            was_active = camera_active
            if was_active:
                _stop_camera_internal()
            current_grinder_id = new_gid
            if was_active:
                ok, msg = _start_camera_internal(new_gid)
                if not ok:
                    return jsonify({'success': False,
                                    'message': f'Config sent but camera switch failed: {msg}'}), 500
            switched = True

        # Keep the scan registers (160-163) in step with this blade's length.
        global last_config_length_mm
        last_config_length_mm = float(data.get('length'))
        scan_msg = ''
        try:
            eff = _push_scan_settings()
            if eff and eff.get('enabled'):
                scan_msg = (f" + scan ON (step {eff['step_mm']} mm, "
                            f"length {eff['length_mm']} mm)")
                vb = eff.get('v_blade') or {}
                if vb.get('v_blade'):
                    if vb['v_len1_mm'] > 0:
                        scan_msg += (f" + V blade {vb['v_angle_deg']:g}°/side, V point at "
                                     f"{vb['v_len1_mm']:g} mm (scans {vb.get('half1_scan_mm')} + "
                                     f"{vb.get('half2_scan_mm')} mm, REG 186-189)")
                    else:
                        scan_msg += (f" + V blade {vb['v_angle_deg']:g}°/side, V point found by a straight "
                                     f"scan first (REG 186-189)")
                else:
                    scan_msg += ' + straight blade (REG 186 = 0)'
        except Exception as _e:
            scan_msg = f' (scan settings not written: {_e})'
        return jsonify({'success': True,
                        'message': f'Configuration sent (REG 128-133)'
                                   f'{" + camera switched" if switched else ""}{scan_msg}',
                        'grinder_id': current_grinder_id,
                        'camera_switched': switched})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/detection',methods=['POST'])
def send_detection():
    if not modbus_client or not modbus_client.connected:
        return jsonify({'success':False,'message':'Not connected'}),400
    if plan_driver_busy() and int((request.json or {}).get('status', 1)) != 0:   # STATUS=0 (stop) always allowed
        return jsonify({'success':False,'message':'Blocked: the PC is driving the cuts from the scan plan'}),409
    data=request.json
    try:
        result=modbus_client.write_detection(x_mm=float(data.get('x_mm')),y_mm=float(data.get('y_mm')),status=int(data.get('status',1)))
        if result and not result.isError(): return jsonify({'success':True,'message':'Detection data sent'})
        return jsonify({'success':False,'message':'Failed to send detection'}),500
    except Exception as e: return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/start',methods=['POST'])
def start_robot():
    if not modbus_client or not modbus_client.connected:
        return jsonify({'success':False,'message':'Not connected'}),400
    try:
        result=modbus_client.start_loop()
        if result and not result.isError(): return jsonify({'success':True,'message':'Loop started (START=1)'})
        return jsonify({'success':False,'message':'Failed to start loop'}),500
    except Exception as e: return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/stop',methods=['POST'])
def stop_robot():
    if not modbus_client or not modbus_client.connected:
        return jsonify({'success':False,'message':'Not connected'}),400
    try:
        result=modbus_client.stop_loop()
        if result and not result.isError(): return jsonify({'success':True,'message':'Loop stopped (START=0)'})
        return jsonify({'success':False,'message':'Failed to stop loop'}),500
    except Exception as e: return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/estop',methods=['POST'])
def emergency_stop():
    if not modbus_client or not modbus_client.connected:
        return jsonify({'success':False,'message':'Not connected to robot'}),400
    try:
        result=modbus_client.emergency_stop()
        if result and not result.isError(): return jsonify({'success':True,'message':'EMERGENCY STOP — REG 140=1'})
        return jsonify({'success':False,'message':'Failed to send E-STOP'}),500
    except Exception as e: return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/estop/clear',methods=['POST'])
def clear_estop():
    if not modbus_client or not modbus_client.connected:
        return jsonify({'success':False,'message':'Not connected'}),400
    try:
        result=modbus_client.clear_estop()
        if result and not result.isError(): return jsonify({'success':True,'message':'E-STOP cleared (REG 140=0)'})
        return jsonify({'success':False,'message':'Failed to clear E-STOP'}),500
    except Exception as e: return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/grind_start',methods=['POST'])
def grind_start():
    if not modbus_client or not modbus_client.connected:
        return jsonify({'success':False,'message':'Not connected'}),400
    if plan_driver_busy():
        return jsonify({'success':False,'message':'Blocked: the PC is driving the cuts from the scan plan'}),409
    data=request.json or {}
    try:
        if 'x_mm' in data and 'y_mm' in data:
            modbus_client.write_detection(
                x_mm=float(data['x_mm']),
                y_mm=float(data['y_mm']),
                status=int(data.get('status', 1)),
                depth_mm=float(data.get('depth_mm', 0.0)),
            )
            global last_grind_depth_mm
            last_grind_depth_mm = float(data.get('depth_mm', 0.0))
        result=modbus_client.send_grind_start()
        if result and not result.isError(): return jsonify({'success':True,'message':'GRIND_START=1 sent'})
        return jsonify({'success':False,'message':'Failed to send GRIND_START'}),500
    except Exception as e: return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/robot_registers',methods=['GET'])
def robot_registers():
    if not modbus_client or not modbus_client.connected:
        return jsonify({'success':False,'message':'Not connected'}),400
    try:
        status=modbus_client.read_all_status()
        if status: return jsonify({'success':True,'registers':status})
        return jsonify({'success':False,'message':'Failed to read registers'}),500
    except Exception as e: return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/camera/ready', methods=['GET'])
def camera_ready():
    return jsonify({'ready': camera_active and last_frame is not None})

# ── Inspection endpoints ──────────────────────────────────────────────────────
@app.route('/api/inspection/start',methods=['POST'])
def start_inspection():
    global inspection_active,last_inspection_summary
    if not camera_active or last_frame is None:
        return jsonify({'success':False,'message':'Camera not active'}),400
    if inspection_active:
        return jsonify({'success':False,'message':'Inspection already running'}),400
    last_inspection_summary={'status':'running','samples':0,'live_angle':0,'live_depth':0,'live_pitch':0}
    inspection_active=True
    Thread(target=_run_inspection,daemon=True).start()
    return jsonify({'success':True,'message':'Inspection started'})

@app.route('/api/inspection/stop',methods=['POST'])
def stop_inspection():
    global inspection_active
    if not inspection_active:
        return jsonify({'success':False,'message':'Inspection not running'}),400
    inspection_active=False
    return jsonify({'success':True,'message':'Inspection stopping…'})

@app.route('/api/inspection/status',methods=['GET'])
def inspection_status_route():
    return jsonify({'active':inspection_active,'result':last_inspection_summary,'current_angle':last_robot_angle})


# ── PySpin system management (KEEP ALIVE for the whole process) ───────────────
# System.GetInstance() + GetCameras() triggers a full Spinnaker device
# discovery, which on Windows can take 30-40+ seconds (it probes every
# network interface). We therefore do it ONCE and keep both the System and
# the CameraList alive. Camera switches only DeInit/Init the camera object.

def _get_pyspin_system(refresh=False):
    """
    Initialise Spinnaker once and keep it alive for the whole process.
    refresh=True re-enumerates the camera list (only safe while no camera
    is acquiring) — used if cameras were plugged in after startup.
    """
    global pyspin_system, pyspin_cam_list
    if pyspin_system is None:
        print("🎥 Initialising Spinnaker system (one-time discovery — may take a while)…")
        t0 = time.perf_counter()
        pyspin_system = PySpin.System.GetInstance()
        pyspin_cam_list = pyspin_system.GetCameras()
        print(f"✓ Spinnaker ready in {time.perf_counter()-t0:.1f}s "
              f"({pyspin_cam_list.GetSize()} camera(s) found)")
    elif refresh and not camera_active:
        try:
            pyspin_cam_list.Clear()
        except Exception:
            pass
        pyspin_cam_list = pyspin_system.GetCameras()
        print(f"✓ Camera list refreshed ({pyspin_cam_list.GetSize()} camera(s))")
    return pyspin_system, pyspin_cam_list


@atexit.register
def _release_pyspin():
    """Release Spinnaker cleanly when the process exits."""
    global pyspin_cam, pyspin_cam_list, pyspin_system
    try:
        if pyspin_cam:
            try:
                pyspin_cam.EndAcquisition()
            except Exception:
                pass
            try:
                pyspin_cam.DeInit()
            except Exception:
                pass
            pyspin_cam = None
        if pyspin_cam_list is not None:
            try:
                pyspin_cam_list.Clear()
            except Exception:
                pass
            pyspin_cam_list = None
        if pyspin_system is not None:
            try:
                pyspin_system.ReleaseInstance()
            except Exception:
                pass
            pyspin_system = None
        print("✓ Spinnaker released")
    except Exception:
        pass


# ── Camera ────────────────────────────────────────────────────────────────────
def _stop_camera_internal():
    """Stop capture and DeInit the camera. The PySpin System and CameraList
    are intentionally KEPT ALIVE so the next start/switch is fast."""
    global pyspin_cam, camera_active, camera_thread, last_frame
    camera_active = False
    th = camera_thread
    camera_thread = None
    if th and th.is_alive():
        th.join(timeout=2.0)
    with camera_lock:
        if pyspin_cam:
            try:
                pyspin_cam.EndAcquisition()
            except Exception:
                pass
            try:
                pyspin_cam.DeInit()
            except Exception:
                pass
            pyspin_cam = None
        last_frame = None
        # NOTE: system + cam_list intentionally kept alive (see _get_pyspin_system)


def _start_camera_internal(grinder_id):
    """Initialise and start PySpin camera for the given grinder id. Returns (ok, msg).
    Uses the persistent system/camera list — no Spinnaker re-discovery."""
    global pyspin_cam, camera_active, camera_thread
    if camera_active:
        return False, 'Camera already running (stop first)'
    serial = CAMERA_SERIALS.get(grinder_id, '')
    print(f"🎥 Starting FLIR camera for grinder {grinder_id} "
          f"(serial='{serial or 'auto-index ' + str(grinder_id - 1)}')")

    system, cam_list = _get_pyspin_system()
    n = cam_list.GetSize()
    if n == 0:
        # Maybe cameras were plugged in after startup — refresh the list once
        system, cam_list = _get_pyspin_system(refresh=True)
        n = cam_list.GetSize()
        if n == 0:
            return False, 'No FLIR cameras detected'

    selected = None
    selected_idx = None
    if serial:
        for i in range(n):
            cam = cam_list[i]
            cam_sn = ''
            try:
                tldev = cam.GetTLDeviceNodeMap()
                sn_node = PySpin.CStringPtr(tldev.GetNode('DeviceSerialNumber'))
                if PySpin.IsReadable(sn_node):
                    cam_sn = sn_node.GetValue()
                del sn_node, tldev
            except Exception:
                cam_sn = ''
            if cam_sn == serial:
                selected_idx = i
                del cam
                break
            del cam
        if selected_idx is None:
            return False, f"Camera with serial '{serial}' not found for grinder {grinder_id}"
        selected = cam_list[selected_idx]
    else:
        idx = grinder_id - 1
        if not (0 <= idx < n):
            return False, f'Camera index {idx} out of range (have {n})'
        selected = cam_list[idx]

    try:
        pyspin_cam = selected
        pyspin_cam.Init()
        _configure_pyspin_camera()
        pyspin_cam.BeginAcquisition()
    except PySpin.SpinnakerException as ex:
        # Clean up the half-initialised camera so a retry is possible
        try:
            if pyspin_cam:
                pyspin_cam.DeInit()
        except Exception:
            pass
        pyspin_cam = None
        return False, f'Camera init failed: {ex}'

    camera_active = True
    camera_thread = Thread(target=_camera_capture_thread, daemon=True)
    camera_thread.start()
    print(f"✓ FLIR camera started for grinder {grinder_id}")
    return True, f'Camera started for grinder {grinder_id}'


@app.route('/api/camera/start', methods=['POST'])
def start_camera():
    global current_grinder_id
    data = request.json or {}
    if camera_active:
        # Already running (e.g. the scan watcher started it) — adopt it instead
        # of failing, so the dashboard just picks up the live feed.
        return jsonify({'success': True, 'grinder_id': current_grinder_id,
                        'message': f'Camera already running for grinder {current_grinder_id}'})
    if 'grinder_id' in data:
        current_grinder_id = int(data['grinder_id'])
    ok, msg = _start_camera_internal(current_grinder_id)
    if ok:
        return jsonify({'success': True, 'message': msg, 'grinder_id': current_grinder_id})
    return jsonify({'success': False, 'message': msg}), 500


@app.route('/api/camera/stop', methods=['POST'])
def stop_camera():
    try:
        _stop_camera_internal()
        return jsonify({'success': True, 'message': 'Camera stopped'})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/camera/switch', methods=['POST'])
def switch_camera():
    """Switch active grinder/camera. Stops + restarts camera if it was running."""
    global current_grinder_id
    data = request.json or {}
    new_gid = int(data.get('grinder_id', current_grinder_id))
    if new_gid not in CAMERA_SERIALS:
        return jsonify({'success': False, 'message': f'Unknown grinder_id {new_gid}'}), 400
    was_active = camera_active
    if was_active:
        _stop_camera_internal()
    current_grinder_id = new_gid
    if was_active:
        ok, msg = _start_camera_internal(new_gid)
        if not ok:
            return jsonify({'success': False, 'message': f'Switch failed: {msg}',
                            'grinder_id': new_gid}), 500
        return jsonify({'success': True, 'grinder_id': new_gid,
                        'message': f'Switched to grinder {new_gid} (camera restarted)'})
    return jsonify({'success': True, 'grinder_id': new_gid,
                    'message': f'Switched to grinder {new_gid} (camera was off)'})

@app.route('/api/camera/list', methods=['GET'])
def list_cameras():
    """Enumerate detected FLIR cameras. Camera must be stopped to (re)enumerate.
    Uses the persistent Spinnaker system — no full re-discovery."""
    if camera_active:
        return jsonify({'success': False, 'message': 'Stop camera first to list devices',
                        'mapping': CAMERA_SERIALS,
                        'current_grinder_id': current_grinder_id}), 400
    try:
        # Refresh the persistent list (safe: camera is not active)
        system, cl = _get_pyspin_system(refresh=True)
        cams = []
        n = cl.GetSize()
        for i in range(n):
            cam = cl[i]
            sn_value = 'unknown'
            md_value = 'unknown'
            try:
                tldev = cam.GetTLDeviceNodeMap()
                sn = PySpin.CStringPtr(tldev.GetNode('DeviceSerialNumber'))
                md = PySpin.CStringPtr(tldev.GetNode('DeviceModelName'))
                if PySpin.IsReadable(sn): sn_value = sn.GetValue()
                if PySpin.IsReadable(md): md_value = md.GetValue()
                # Drop refs to nodes/nodemap BEFORE the camera goes out of scope
                del sn, md, tldev
            except Exception as e:
                sn_value = 'error'
                md_value = str(e)
            cams.append({'index': i, 'serial': sn_value, 'model': md_value})
            # Drop the camera ref every iteration — critical for -1004 fix
            del cam
        return jsonify({'success': True, 'cameras': cams,
                        'mapping': CAMERA_SERIALS,
                        'current_grinder_id': current_grinder_id})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/camera/mapping', methods=['POST'])
def set_camera_mapping():
    """Update {grinder_id: serial} map and persist to disk."""
    global CAMERA_SERIALS
    data = request.json or {}
    try:
        new_map = {int(k): str(v) for k, v in (data.get('mapping') or {}).items()}
        CAMERA_SERIALS.update(new_map)
        save_camera_serials()
        return jsonify({'success': True, 'mapping': CAMERA_SERIALS})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/grinder/current', methods=['GET'])
def get_current_grinder():
    return jsonify({'success': True,
                    'current_grinder_id': current_grinder_id,
                    'tip': (list(get_current_grinder_tip()) if get_current_grinder_tip() else None),
                    'all_tips': {k: list(v) for k, v in stored_grinder_tips.items()},
                    'mapping': CAMERA_SERIALS})

def _configure_pyspin_camera():
    global pyspin_cam,camera_config
    try:
        nodemap=pyspin_cam.GetNodeMap()
        node_acq=PySpin.CEnumerationPtr(nodemap.GetNode('AcquisitionMode'))
        if PySpin.IsWritable(node_acq): node_acq.SetIntValue(node_acq.GetEntryByName('Continuous').GetValue())
        node_fr_en=PySpin.CBooleanPtr(nodemap.GetNode('AcquisitionFrameRateEnable'))
        if PySpin.IsWritable(node_fr_en): node_fr_en.SetValue(True)
        node_fr=PySpin.CFloatPtr(nodemap.GetNode('AcquisitionFrameRate'))
        if PySpin.IsWritable(node_fr): node_fr.SetValue(min(node_fr.GetMax(),camera_config['frame_rate']))
        # node_exp_auto=PySpin.CEnumerationPtr(nodemap.GetNode('ExposureAuto'))
        # if PySpin.IsWritable(node_exp_auto): node_exp_auto.SetIntValue(node_exp_auto.GetEntryByName('Off').GetValue())
        # node_exp=PySpin.CFloatPtr(nodemap.GetNode('ExposureTime'))
        # if PySpin.IsWritable(node_exp): node_exp.SetValue(min(node_exp.GetMax(),camera_config['exposure_time']))
        node_gain_auto=PySpin.CEnumerationPtr(nodemap.GetNode('GainAuto'))
        if PySpin.IsWritable(node_gain_auto): node_gain_auto.SetIntValue(node_gain_auto.GetEntryByName('Off').GetValue())
        # node_gain=PySpin.CFloatPtr(nodemap.GetNode('Gain'))
        # if PySpin.IsWritable(node_gain): node_gain.SetValue(min(node_gain.GetMax(),camera_config['gain']))
    except PySpin.SpinnakerException as ex: print(f"⚠ Camera config warning: {ex}")


# ── Camera settings (live tuning: exposure / gain / white balance / fps …) ────
# These read and write Spinnaker feature nodes on the running camera. Reads are
# open to viewers; writes go through the control lock (POST is gated) so only the
# controller can change the shared camera. Node names follow the GenICam SFNC
# standard used by FLIR/Teledyne cameras.

def _cam_read_enum(nm, name):
    try:
        node = PySpin.CEnumerationPtr(nm.GetNode(name))
        if not PySpin.IsReadable(node):
            return None
        entries = []
        for i in range(node.GetNumEntries()):
            e = PySpin.CEnumEntryPtr(node.GetEntryByIndex(i))
            if PySpin.IsAvailable(e) and PySpin.IsReadable(e):
                entries.append(e.GetSymbolic())
        cur = PySpin.CEnumEntryPtr(node.GetCurrentEntry())
        return {'value': cur.GetSymbolic() if PySpin.IsReadable(cur) else None,
                'entries': entries,
                'writable': bool(PySpin.IsWritable(node))}
    except Exception:
        return None

def _cam_read_float(nm, name):
    try:
        node = PySpin.CFloatPtr(nm.GetNode(name))
        if not PySpin.IsReadable(node):
            return None
        return {'value': round(float(node.GetValue()), 3),
                'min': round(float(node.GetMin()), 3),
                'max': round(float(node.GetMax()), 3),
                'writable': bool(PySpin.IsWritable(node))}
    except Exception:
        return None

def _cam_read_bool(nm, name):
    try:
        node = PySpin.CBooleanPtr(nm.GetNode(name))
        if not PySpin.IsReadable(node):
            return None
        return {'value': bool(node.GetValue()),
                'writable': bool(PySpin.IsWritable(node))}
    except Exception:
        return None

def _cam_set_enum(nm, name, symbolic):
    node = PySpin.CEnumerationPtr(nm.GetNode(name))
    if not PySpin.IsWritable(node):
        raise RuntimeError(f'{name} not writable')
    entry = PySpin.CEnumEntryPtr(node.GetEntryByName(str(symbolic)))
    if not PySpin.IsReadable(entry):
        raise RuntimeError(f'{name}={symbolic} not available')
    node.SetIntValue(entry.GetValue())

def _cam_set_float(nm, name, value):
    node = PySpin.CFloatPtr(nm.GetNode(name))
    if not PySpin.IsWritable(node):
        raise RuntimeError(f'{name} not writable (is its Auto mode still on?)')
    v = max(node.GetMin(), min(node.GetMax(), float(value)))
    node.SetValue(v)

def _cam_set_bool(nm, name, value):
    node = PySpin.CBooleanPtr(nm.GetNode(name))
    if not PySpin.IsWritable(node):
        raise RuntimeError(f'{name} not writable')
    node.SetValue(bool(value))

def _get_camera_settings():
    global pyspin_cam
    if not (camera_active and pyspin_cam):
        return {'success': False, 'message': 'Camera not active'}
    with camera_lock:
        try:
            nm = pyspin_cam.GetNodeMap()
            return {
                'success': True,
                'exposure_auto':      _cam_read_enum(nm, 'ExposureAuto'),
                'exposure_time':      _cam_read_float(nm, 'ExposureTime'),   # microseconds
                'gain_auto':          _cam_read_enum(nm, 'GainAuto'),
                'gain':               _cam_read_float(nm, 'Gain'),           # dB
                'white_balance_auto': _cam_read_enum(nm, 'BalanceWhiteAuto'),# color cams only
                'frame_rate_enable':  _cam_read_bool(nm, 'AcquisitionFrameRateEnable'),
                'frame_rate':         _cam_read_float(nm, 'AcquisitionFrameRate'),
                'gamma_enable':       _cam_read_bool(nm, 'GammaEnable'),
                'gamma':              _cam_read_float(nm, 'Gamma'),
                'black_level':        _cam_read_float(nm, 'BlackLevel'),
                'grinder_id':         current_grinder_id,
            }
        except Exception as e:
            return {'success': False, 'message': str(e)}

@app.route('/api/camera/settings', methods=['GET'])
def camera_settings_get():
    return jsonify(_get_camera_settings())

@app.route('/api/camera/settings', methods=['POST'])
def camera_settings_set():
    from flask import request
    global pyspin_cam, camera_config
    if not (camera_active and pyspin_cam):
        return jsonify({'success': False, 'message': 'Camera not active'}), 400
    data = request.json or {}
    applied, errors = [], []

    def _try(label, fn):
        try:
            fn(); applied.append(label)
        except Exception as e:
            errors.append(f'{label}: {e}')

    def _is_auto(v):
        return str(v) in ('Continuous', 'Once')

    with camera_lock:
        try:
            nm = pyspin_cam.GetNodeMap()
        except Exception as e:
            return jsonify({'success': False, 'message': f'nodemap error: {e}'}), 500

        # Order matters: set Auto modes BEFORE their manual values, because
        # ExposureTime/Gain are only writable once their Auto is Off.
        if 'exposure_auto' in data:
            _try('exposure_auto', lambda: _cam_set_enum(nm, 'ExposureAuto', data['exposure_auto']))
        if data.get('exposure_time') is not None and not _is_auto(data.get('exposure_auto')):
            _try('exposure_time', lambda: _cam_set_float(nm, 'ExposureTime', data['exposure_time']))

        if 'gain_auto' in data:
            _try('gain_auto', lambda: _cam_set_enum(nm, 'GainAuto', data['gain_auto']))
        if data.get('gain') is not None and not _is_auto(data.get('gain_auto')):
            _try('gain', lambda: _cam_set_float(nm, 'Gain', data['gain']))

        if 'white_balance_auto' in data:
            _try('white_balance_auto', lambda: _cam_set_enum(nm, 'BalanceWhiteAuto', data['white_balance_auto']))

        # Frame rate: must enable manual frame-rate control before setting it.
        if 'frame_rate_enable' in data:
            _try('frame_rate_enable', lambda: _cam_set_bool(nm, 'AcquisitionFrameRateEnable', data['frame_rate_enable']))
        if data.get('frame_rate') is not None and data.get('frame_rate_enable', True):
            _try('frame_rate', lambda: _cam_set_float(nm, 'AcquisitionFrameRate', data['frame_rate']))

        if 'gamma_enable' in data:
            _try('gamma_enable', lambda: _cam_set_bool(nm, 'GammaEnable', data['gamma_enable']))
        if data.get('gamma') is not None:
            _try('gamma', lambda: _cam_set_float(nm, 'Gamma', data['gamma']))

        if data.get('black_level') is not None:
            _try('black_level', lambda: _cam_set_float(nm, 'BlackLevel', data['black_level']))

    # Persist frame rate so a camera restart keeps it.
    if data.get('frame_rate') is not None:
        try: camera_config['frame_rate'] = float(data['frame_rate'])
        except Exception: pass

    fresh = _get_camera_settings()
    print(f"🎛  Camera settings applied={applied}" + (f" errors={errors}" if errors else ""))
    return jsonify({'success': len(errors) == 0, 'applied': applied,
                    'errors': errors, 'settings': fresh})


def _camera_capture_thread():
    global pyspin_cam,camera_active,last_frame,last_frame_ts
    processor=PySpin.ImageProcessor()
    processor.SetColorProcessing(PySpin.SPINNAKER_COLOR_PROCESSING_ALGORITHM_HQ_LINEAR)
    while camera_active:
        try:
            image_result=pyspin_cam.GetNextImage(1000)
            if not image_result.IsIncomplete():
                pf=image_result.GetPixelFormat()
                if pf==PySpin.PixelFormat_BGR8: frame=image_result.GetNDArray()
                elif pf==PySpin.PixelFormat_Mono8: frame=cv2.cvtColor(image_result.GetNDArray(),cv2.COLOR_GRAY2BGR)
                else: frame=processor.Convert(image_result,PySpin.PixelFormat_BGR8).GetNDArray()
                frame=cv2.rotate(frame,cv2.ROTATE_90_COUNTERCLOCKWISE)
                with camera_lock:
                    last_frame=frame.copy()
                    last_frame_ts=time.time()
                image_result.Release()
        except PySpin.SpinnakerException: time.sleep(0.01)
        except Exception as e:
            if camera_active: print(f"⚠ Frame error: {e}")
            time.sleep(0.01)

def draw_detection_overlay(frame,detection_result):
    overlay=frame.copy()
    if not detection_result: return overlay
    try:
        gt=(detection_result.get('grinder_tip_x_px'),detection_result.get('grinder_tip_y_px'))
        if gt and gt[0]>0:
            gti=(int(gt[0]),int(gt[1]))
            cv2.circle(overlay,gti,12,(0,255,255),3)
            cv2.putText(overlay,"GRINDER",(gti[0]+20,gti[1]-10),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
        vx,vy=detection_result.get('valley_x_px'),detection_result.get('valley_y_px')
        if vx and vy:
            vp=(int(vx),int(vy)); cv2.circle(overlay,vp,10,(255,0,255),-1); cv2.circle(overlay,vp,12,(255,255,255),2)
            cv2.putText(overlay,f"({detection_result.get('x_mm',0):+.1f},{detection_result.get('y_mm',0):+.1f})mm",(vp[0]-35,vp[1]-15),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,0,255),2)
            if gt and gt[0]>0: cv2.arrowedLine(overlay,vp,(int(gt[0]),int(gt[1])),(0,255,255),2,tipLength=0.02)
        # NoSine overlay: deduped tops (green stars) + candidate valleys (blue dots)
        if last_overlay_pts:
            for (ax, ay) in last_overlay_pts.get('apexes', []):
                cv2.drawMarker(overlay, (int(ax), int(ay)), (0, 255, 0),
                               markerType=cv2.MARKER_STAR, markerSize=12, thickness=2)
            for (cvx, cvy) in last_overlay_pts.get('valleys', []):
                cv2.circle(overlay, (int(cvx), int(cvy)), 5, (255, 128, 0), -1)
        # Sine envelope is drawn from the fresh per-frame fit in get_camera_frame (gated by the
        # dashboard 'sine' overlay mode via sine_overlay_enabled), not from the stale loop fit here.
    except Exception as e: print(f"Overlay error: {e}")
    return overlay

@app.route('/api/camera/frame')
def get_camera_frame():
    global camera_active,last_frame,last_detection_result
    if not camera_active or last_frame is None:
        blank=np.zeros((480,640,3),dtype=np.uint8); _,buf=cv2.imencode('.jpg',blank)
        return Response(buf.tobytes(),mimetype='image/jpeg')
    try:
        with camera_lock: frame=last_frame.copy() if last_frame is not None else np.zeros((480,640,3),dtype=np.uint8)
        if scan_state.get('phase') in ('starting', 'scanning', 'fitting') and scan_session is not None:
            # Show the rows the scan uses (everything outside is ignored).
            _g = scan_session.geom
            _w = frame.shape[1]
            for _r in (_g['row_lo'], _g['row_hi']):
                cv2.line(frame, (0, int(_r)), (_w - 1, int(_r)), (0, 200, 255), 2)
            cv2.putText(frame, f"SCAN {scan_state.get('phase','').upper()}  stops: "
                               f"{scan_state.get('frames', 0)}",
                        (10, max(30, int(_g['row_lo']) - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 200, 255), 2)
        elif last_detection_result: frame=draw_detection_overlay(frame,last_detection_result)
        if sine_overlay_enabled:
            if live_sine_overlay and (time.time()-live_sine_overlay.get('t',0))<1.0:
                try:
                    draw_sine_overlay(frame,live_sine_overlay['apexes'],
                                      live_sine_overlay['valleys'],live_sine_overlay['info'])
                except Exception as _e:
                    print(f"[sine_overlay] live draw error: {_e}")
            else:
                hint=('SINE: set pitch > 0 to enable fit' if pitch_mm<=0
                      else 'SINE: waiting for fit (need grinder tip + teeth)')
                cv2.putText(frame,hint,(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,255,128),2)
        ret,buf=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,85])
        return Response(buf.tobytes() if ret else np.zeros((480,640,3),dtype=np.uint8),mimetype='image/jpeg')
    except:
        blank=np.zeros((480,640,3),dtype=np.uint8); _,buf=cv2.imencode('.jpg',blank)
        return Response(buf.tobytes(),mimetype='image/jpeg')

@app.route('/api/camera/capture',methods=['POST'])
def capture_frame():
    if not camera_active or last_frame is None:
        return jsonify({'success':False,'message':'Camera not active'}),400
    try:
        with camera_lock: frame=last_frame.copy()
        filename=f'capture_{time.strftime("%Y%m%d_%H%M%S")}.jpg'
        cv2.imwrite(filename,frame)   # explicit user action — keep the actual save
        return jsonify({'success':True,'message':'Captured','filename':filename})
    except Exception as e: return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/detection/analyze',methods=['POST'])
def analyze_current_frame():
    global camera_active,last_frame,last_detection_result
    if not camera_active or last_frame is None:
        return jsonify({'success':False,'message':'Camera not active'}),400
    try:
        with camera_lock: frame_to_process=last_frame.copy()
        analyzer=SerratedBladeAnalyzer(frame_to_process); result=analyzer.analyze_frame()
        if result:
            last_detection_result=result
            return jsonify({'success':True,'detection':result,'message':f"Valley {result.get('valley_id','N/A')}"})
        return jsonify({'success':False,'message':'No teeth detected'}),404
    except Exception as e: return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/detection/measure_post_cut', methods=['POST'])
def measure_post_cut():
    """Triggered on GRIND_START 1→0. Measures the just-cut valley's depth,
    writes it to REG 150, and returns measured vs expected for validation."""
    global last_post_cut_result
    if not camera_active or last_frame is None:
        return jsonify({'success': False, 'message': 'Camera not active'}), 400
    data = request.json or {}
    settle_ms = int(data.get('settle_ms', 150))
    time.sleep(settle_ms / 1000.0)   # let grinder retract / frame settle
    try:
        with camera_lock:
            frame = last_frame.copy()
        an = SerratedBladeAnalyzer(frame)
        an.preprocess_image(); an.detect_blade_and_grinder()
        stored = get_current_grinder_tip()
        if stored: an.grinder_tip = stored
        an.teeth_profiles = an.extract_tooth_profiles()
        meas = an.measure_grinder_valley_depth()
        if not meas:
            return jsonify({'success': False,
                            'message': 'Could not measure post-cut valley'}), 404

        commanded = _expected_depth()
        pre_cut   = last_grind_depth_mm
        measured  = meas['depth_mm']
        # Expected FINAL valley depth = commanded depth (REG 131), measured from the
        # tooth-tip line. The commanded value IS the target total depth, not an
        # increment on the existing groove — so expected = commanded, NOT pre_cut + commanded.
        expected  = commanded
        delta     = (measured - expected) if expected is not None else None

        if modbus_client and modbus_client.connected:
            modbus_client.write_post_cut_depth(measured)

        last_post_cut_result = {
            'measured_depth_mm':  measured,
            'commanded_depth_mm': commanded,
            'pre_cut_depth_mm':   pre_cut,
            'expected_depth_mm':  round(expected, 3) if expected is not None else None,
            'delta_mm':           round(delta, 3) if delta is not None else None,
            'valley_id':          meas['valley_id'],
            'valley_x_px':        meas['valley_x_px'],
            'valley_y_px':        meas['valley_y_px'],
            'ts':                 time.strftime('%H:%M:%S'),
        }
        return jsonify({'success': True, 'result': last_post_cut_result})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/detection/send_auto',methods=['POST'])
def send_auto_detection():
    global camera_active,last_frame,modbus_client
    # Live per-frame grinding has been removed: moves come only from the
    # whole-blade scan plan, and the PC drives those cuts itself (_drive_plan).
    if modbus_client and modbus_client.connected and _plan_active(fresh=True):
        return _send_plan_move()
    return jsonify({'success': False,
                    'message': 'Live detection grinding is removed — cuts come only from the '
                               'scan plan, which the PC drives automatically'}), 409
    if not camera_active or last_frame is None:
        return jsonify({'success':False,'message':'Camera not active'}),400
    if not modbus_client or not modbus_client.connected:
        return jsonify({'success':False,'message':'Not connected'}),400
    try:
        with camera_lock: frame_to_process=last_frame.copy()
        analyzer=SerratedBladeAnalyzer(frame_to_process); result=analyzer.analyze_frame()
        if not result: return jsonify({'success':False,'message':'No teeth detected'}),404
        modbus_result = modbus_client.write_detection(
            x_mm=result['x_mm'],
            y_mm=result['y_mm'],
            status=result['status'],
            depth_mm=result.get('depth_x_mm', 0.0),
        )
        if modbus_result and not modbus_result.isError():
            return jsonify({'success':True,'detection':result,'message':f"Valley {result.get('valley_id','N/A')} sent"})
        return jsonify({'success':False,'message':'Failed to send to robot'}),500
    except Exception as e: return jsonify({'success':False,'message':str(e)}),500

@app.route('/api/detection/status',methods=['GET'])
def get_detection_status():
    return jsonify({'enabled':detection_enabled,'last_result':last_detection_result,'pixels_per_mm':pixels_per_mm,'pitch_mm':pitch_mm,'sine_overlay':sine_overlay_enabled})


@app.route('/api/detection/sine_overlay', methods=['GET', 'POST'])
def set_sine_overlay():
    global sine_overlay_enabled
    if request.method == 'POST':
        data = request.json or {}
        sine_overlay_enabled = bool(data.get('enabled', False))
        print(f"[sine_overlay] live envelope {'SHOWN' if sine_overlay_enabled else 'HIDDEN'}")
    return jsonify({'success': True, 'enabled': sine_overlay_enabled})

@app.route('/api/detection/pitch', methods=['POST'])
def set_pitch():
    global pitch_mm
    data = request.json or {}
    val  = data.get('pitch_mm', 0)
    try:
        pitch_mm = max(0.0, float(val))
        _reset_pitch_lock('pitch changed')
        msg = (f'Pitch = {pitch_mm:.3f} mm — '
               f"sine-fit {'ENABLED' if pitch_mm > 0 else 'DISABLED'}")
        print(f'[pitch] {msg}')
        return jsonify({'success': True, 'pitch_mm': pitch_mm, 'message': msg})
    except (TypeError, ValueError) as e:
        return jsonify({'success': False, 'message': str(e)}), 400


@app.route('/api/detection/method', methods=['GET', 'POST'])
def detection_method():
    """Switch between the lattice and legacy detectors live (for A/B on the machine)."""
    global DETECTION_METHOD
    if request.method == 'POST':
        data = request.json or {}
        m = str(data.get('method', '')).lower()
        if m not in ('lattice', 'legacy'):
            return jsonify({'success': False,
                            'message': "method must be 'lattice' or 'legacy'"}), 400
        DETECTION_METHOD = m
        _reset_pitch_lock('method changed')
        print(f"🔬 Detection method → {m}")
    return jsonify({'success': True, 'method': DETECTION_METHOD,
                    'pitch_lock': {'pitch_px': _pitch_lock['pitch_px'],
                                   'pitch_mm': (_pitch_lock['pitch_px'] / pixels_per_mm
                                                if _pitch_lock['pitch_px'] else None),
                                   'quality': _pitch_lock['quality']}})


@app.route('/api/detection/reset_pitch_lock', methods=['POST'])
def reset_pitch_lock_route():
    _reset_pitch_lock('manual reset')
    return jsonify({'success': True, 'message': 'Pitch lock cleared — will re-measure'})

@app.route('/api/detection/calibrate',methods=['POST'])
def calibrate_detection():
    global pixels_per_mm
    data=request.json; new_ppm=data.get('pixels_per_mm')
    if new_ppm and new_ppm>0:
        pixels_per_mm=float(new_ppm); return jsonify({'success':True,'pixels_per_mm':pixels_per_mm})
    return jsonify({'success':False,'message':'Invalid value'}),400

@app.route('/api/detection/update_grinder', methods=['POST'])
def update_grinder_position():
    if not camera_active or last_frame is None:
        return jsonify({'success': False, 'message': 'Camera not active'}), 400
    try:
        with camera_lock:
            frame_to_process = last_frame.copy()
        analyzer = SerratedBladeAnalyzer(frame_to_process)
        analyzer.analyze_frame(use_stored_grinder=False)
        if analyzer.grinder_tip:
            set_current_grinder_tip(analyzer.grinder_tip)
            tip = get_current_grinder_tip()
            return jsonify({'success': True,
                            'grinder_id': current_grinder_id,
                            'grinder_tip': {'x': int(tip[0]), 'y': int(tip[1])},
                            'message': f'Grinder {current_grinder_id} tip updated: {tip}'})
        return jsonify({'success': False, 'message': 'Could not detect grinder'}), 404
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

def _capture_grinder_average(duration_s=2.0, settle_ms=20):
    """
    Record grinder tip detections for `duration_s` and return a robust average.
    The grinder vibrates laterally during operation, so a single-frame
    'SET GRINDER' can land off-centre. Averaging ~50 frames and rejecting
    gross V-fit failures (MAD on distance-from-median) gives a stable tip.
    """
    global last_frame
    if not camera_active or last_frame is None:
        return {'success': False, 'message': 'Camera not active'}

    tips = []
    deadline = time.time() + duration_s
    while time.time() < deadline:
        with camera_lock:
            frame = last_frame.copy() if last_frame is not None else None
        if frame is not None:
            try:
                analyzer = SerratedBladeAnalyzer(frame)
                analyzer.preprocess_image()
                analyzer.detect_blade_and_grinder()
                if analyzer.grinder_tip is not None:
                    tips.append((float(analyzer.grinder_tip[0]),
                                 float(analyzer.grinder_tip[1])))
            except Exception:
                pass
        time.sleep(settle_ms / 1000.0)

    if len(tips) < 3:
        return {'success': False,
                'message': f'Too few valid detections ({len(tips)}) — check lighting/grinder'}

    pts = np.array(tips, dtype=float)
    med = np.median(pts, axis=0)
    d   = np.linalg.norm(pts - med, axis=1)            # distance of each point from median
    mad = np.median(np.abs(d - np.median(d))) or 1.0   # robust spread of those distances
    keep = d <= (np.median(d) + 3.0 * 1.4826 * mad)    # 3σ-equivalent gate
    kept = pts[keep] if keep.sum() >= 3 else pts

    avg = kept.mean(axis=0)
    tip = (int(round(avg[0])), int(round(avg[1])))
    set_current_grinder_tip(tip)

    return {
        'success': True,
        'tip': {'x': tip[0], 'y': tip[1]},
        'samples':  int(len(tips)),
        'kept':     int(keep.sum()),
        'rejected': int(len(tips) - int(keep.sum())),
        'x_std':    round(float(kept[:, 0].std()), 2),
        'y_std':    round(float(kept[:, 1].std()), 2),
        'grinder_id': current_grinder_id,
    }

@app.route('/api/detection/set_grinder_manual', methods=['POST'])
def set_grinder_manual():
    data = request.json or {}
    try:
        x = int(round(float(data['x'])))
        y = int(round(float(data['y'])))
    except (KeyError, TypeError, ValueError):
        return jsonify({'success': False, 'message': 'Provide numeric x and y'}), 400
    set_current_grinder_tip((x, y))
    return jsonify({'success': True, 'grinder_id': current_grinder_id,
                    'grinder_tip': {'x': x, 'y': y},
                    'message': f'Grinder {current_grinder_id} tip set manually: ({x}, {y})'})


@app.route('/api/detection/set_grinder_average', methods=['POST'])
def set_grinder_average():
    if not camera_active or last_frame is None:
        return jsonify({'success': False, 'message': 'Camera not active'}), 400
    data = request.json or {}
    try:
        duration = max(0.5, min(float(data.get('duration_s', 2.0)), 10.0))
    except (TypeError, ValueError):
        duration = 2.0
    result = _capture_grinder_average(duration_s=duration)
    return jsonify(result), (200 if result.get('success') else 404)

@app.route('/api/detection/teeth_profiles', methods=['GET'])
def get_teeth_profiles():
    try:
        frame_to_process = None
        if camera_active and last_frame is not None:
            with camera_lock: frame_to_process = last_frame.copy()
        stored = get_current_grinder_tip()
        if frame_to_process is None:
            grinder = {'x': int(stored[0]), 'y': int(stored[1])} if stored else None
            return jsonify({'success': True, 'teeth': [], 'grinder_tip': grinder, 'num_teeth': 0,
                            'grinder_id': current_grinder_id})
        analyzer = SerratedBladeAnalyzer(frame_to_process)
        analyzer.preprocess_image(); analyzer.detect_blade_and_grinder()
        analyzer.draw_grinder_v_overlay(frame_to_process)

        profiles = analyzer.extract_tooth_profiles()
        grinder_tip = None
        if pitch_mm > 0 and stored:
            global live_sine_overlay
            _apx, _vly, _info, _ = apply_sine_correction(
                profiles, stored, pixels_per_mm, pitch_mm,
                blade_edge_points=analyzer.blade_edge_points,
                min_teeth_for_fit=2,
                baseline_poly_degree=1)
            if _info:
                # Cache the fresh fit so the live feed (get_camera_frame) can draw it
                # when the dashboard overlay selector is in 'sine' mode.
                live_sine_overlay = {'apexes': _apx, 'valleys': _vly,
                                     'info': _info, 't': time.time()}
                # Feed the measured pitch into the lattice seed buffer so the lattice
                # detector can use it instead of the phasor coherence scan (which is
                # prone to aliasing onto harmonics like 3/2×P).
                # Only record when sine_fit actually MEASURED a pitch (not fell back to
                # nominal) — detected by pitch_px != nominal_pitch_px.
                _sf_pitch   = float(_info.get('pitch_px', 0))
                _sf_nominal = float(_info.get('nominal_pitch_px', 0))
                if _sf_pitch > 0 and abs(_sf_pitch - _sf_nominal) > 0.1:
                    # Genuine measurement, not the nominal fallback — use it.
                    _record_sine_pitch(_sf_pitch, 0.0)   # rms already gated inside sine_fit
        if stored: analyzer.grinder_tip = stored
        if analyzer.grinder_tip:
            grinder_tip = {'x': int(analyzer.grinder_tip[0]), 'y': int(analyzer.grinder_tip[1])}
        elif stored:
            grinder_tip = {'x': int(stored[0]), 'y': int(stored[1])}
        teeth = [{'tooth_id': t.tooth_id,
                  'tip': {'x': int(t.grinding_point[0]), 'y': int(t.grinding_point[1])},
                  'top_valley': {'x': int(t.top_valley[0]), 'y': int(t.top_valley[1])},
                  'bottom_valley': {'x': int(t.bottom_valley[0]), 'y': int(t.bottom_valley[1])},
                  'angle': round(float(t.angle), 2), 'height': round(float(t.height), 2)}
                 for t in profiles]
        return jsonify({'success': True, 'teeth': teeth, 'grinder_tip': grinder_tip,
                        'num_teeth': len(teeth), 'grinder_id': current_grinder_id})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'success': False, 'message': str(e)}), 500


@app.route('/api/detection/grinder_status', methods=['GET'])
def get_grinder_status():
    tip = get_current_grinder_tip()
    return jsonify({
        'success': True,
        'grinder_id': current_grinder_id,
        'grinder_tip': ({'x': int(tip[0]), 'y': int(tip[1])} if tip else None),
        'stored': tip is not None,
        'all_tips': {str(k): {'x': int(v[0]), 'y': int(v[1])} for k, v in stored_grinder_tips.items()},
        'mapping': CAMERA_SERIALS,
    })


# ══════════════════════════════════════════════════════════════════════════════
# WHOLE-BLADE PRE-GRIND SCAN
# ------------------------------------------------------------------------------
# Robot side (modbus.drl, scan_blade): after approach_grinder() and BEFORE
# GRIND_READY, if REG 160 = 1 the robot backs off REG 163 mm, then steps +X by
# REG 161 mm over REG 162 mm. At every stop it settles, writes its position
# (REG 168-170) and bumps REG 167, then waits for REG 164 (ACK) = REG 167.
# This watcher grabs SCAN_FRAMES_PER_STEP fresh frames at each stop, extracts
# the edge, places it in blade coordinates and ACKs. When the robot reports
# REG 166 = 2 (back at the start) the whole blade is fitted and REG 165 is
# written (1 = plan OK -> robot sets REG 166 = 3 and grinds, 2 = failed ->
# robot returns the blade without grinding).
#
# While REG 166 = 3, /api/detection/send_auto takes every move from the plan
# and the robot's CURRENT position (REG 168/169) — so nothing accumulates, and
# a rejected/repeated request simply returns the same valley again.
# ══════════════════════════════════════════════════════════════════════════════
import json as _json
import math
from dataclasses import asdict as _asdict

_SC = BladeDataModbusClient   # register / state constants


def _load_scan_settings():
    if _os.path.exists(scan_settings_file):
        try:
            with open(scan_settings_file, 'r') as f:
                scan_settings.update(_json.load(f))
            print(f"✓ Scan settings loaded: {scan_settings}")
        except Exception as e:
            print(f"⚠ Could not read {scan_settings_file}: {e}")


def _save_scan_settings():
    try:
        with open(scan_settings_file, 'w') as f:
            _json.dump(scan_settings, f, indent=4)
    except Exception as e:
        print(f"⚠ Could not save {scan_settings_file}: {e}")


_load_scan_settings()


def _nominal_pitch():
    """Pitch for scan geometry (needs a number). The FIT gets _configured_pitch()."""
    return pitch_mm if pitch_mm > 0 else 2.0


def _configured_pitch():
    """Dashboard pitch, or None when it is not set (the fit then detects it)."""
    return pitch_mm if pitch_mm > 0 else None


def _frame_height():
    h = 0
    with camera_lock:
        if last_frame is not None:
            h = int(last_frame.shape[0])
    if h and scan_settings.get('frame_h') != h:
        scan_settings['frame_h'] = h
        _save_scan_settings()
    return h or int(scan_settings.get('frame_h') or 0)


def _blade_length_mm():
    global last_config_length_mm
    if last_config_length_mm is None and modbus_client and modbus_client.connected:
        v = modbus_client.read_register(_SC.REG_LENGTH)
        if v:
            last_config_length_mm = float(v)
    return last_config_length_mm


def _effective_scan_settings():
    """scan_settings with the 0 = auto values filled in."""
    calib = calib_store.get(current_grinder_id)
    tip = get_current_grinder_tip()
    h = _frame_height()
    geom, notes = None, []
    if tip and h:
        try:
            geom = blade_scan.scan_geometry(h, tip, calib, _nominal_pitch())
        except ValueError as e:
            notes.append(str(e))
    else:
        notes.append('grinder tip or frame size unknown — auto step/pre use defaults '
                     '(start the camera and set the grinder tip)')
    step = float(scan_settings.get('step_mm') or 0) or (geom['step_mm'] if geom else 4.0)
    pre = float(scan_settings.get('pre_mm') or 0) or (geom['pre_mm'] if geom else 4.0)
    length = float(scan_settings.get('length_mm') or 0)
    if not length:
        L = _blade_length_mm()
        length = (L if L else 150.0) + SCAN_LENGTH_MARGIN_MM
    if geom and step > geom['strip_mm']:
        notes.append(f"step {step} mm is longer than the usable strip "
                     f"{geom['strip_mm']} mm — parts of the blade will not be seen")
    if modbus_client and modbus_client.connected and modbus_client.pos_format_32 is False:
        notes.append('robot program is the old version (16-bit positions, max ±327 mm): '
                     + ('THIS SCAN WILL BE REFUSED — ' if length > _SC.POS16_LIMIT_MM else '')
                     + 'load the updated modbus.drl for blades over ~320 mm')
    if scan_settings.get('depth_mode') == 'auto' and not float(scan_settings.get('max_depth_mm') or 0):
        notes.append('auto depth has no max-depth limit — set one so a damaged blade cannot be '
                     'ground too deep')
    if not (pitch_mm > 0):
        notes.append('tooth pitch is not set on the dashboard — the scan will detect it '
                     '(set it to catch a wrong blade / wrong px per mm)')
    if not calib_store.is_set(current_grinder_id):
        notes.append(f'no calibration saved for grinder {current_grinder_id} — '
                     f'using px/mm {calib.px_per_mm} and angle 0°')
    vb = _v_settings()
    if vb['v_blade']:
        L = _blade_length_mm() or 0.0
        th = math.radians(vb['v_angle_deg'] or 0.0)
        if vb['v_len1_mm'] > 0:
            vb['half1_scan_mm'] = round(vb['v_len1_mm'] + V_APEX_MARGIN_MM, 1)
            vb['half2_scan_mm'] = round(max(0.0, L / max(1e-6, math.cos(th)) - vb['v_len1_mm'])
                                        + 5.0 + V_APEX_MARGIN_MM, 1)
        else:
            vb['half1_scan_mm'] = vb['half2_scan_mm'] = None     # set by the locate scan
        vb['located_len1_mm'] = v_state.get('located_len1_mm')
        if not L:
            notes.append('V blade: blade length unknown — send the configuration first')
        if (vb['half1_scan_mm'] or 0) > 1000 or (vb['half2_scan_mm'] or 0) > 1000:
            notes.append('V blade: a half is longer than the robot scan limit (1000 mm)')
    return {'enabled': True,          # the scan + plan program is the only grind program
            'use_plan': True,
            'step_mm': round(step, 2), 'length_mm': round(length, 1), 'pre_mm': round(pre, 2),
            'step_auto': not scan_settings.get('step_mm'),
            'length_auto': not scan_settings.get('length_mm'),
            'pre_auto': not scan_settings.get('pre_mm'),
            'geometry': geom, 'notes': notes, 'grinder_id': current_grinder_id,
            'calibration': _asdict(calib),
            'axis_map': dict(_axis_map(), code=_axis_code(), text=_axis_describe()),
            'depth_mode': scan_settings.get('depth_mode', 'fixed'),
            'min_cut_mm': float(scan_settings.get('min_cut_mm', 0.05)),
            'max_depth_mm': float(scan_settings.get('max_depth_mm') or 0),
            'valley_offsets': bool(scan_settings.get('valley_offsets', True)),
            'review_before_grind': bool(scan_settings.get('review_before_grind', False)),
            'offset_min_mm': float(scan_settings.get('offset_min_mm', 0.03)),
            'cut_mode': scan_settings.get('cut_mode', 'sweep'),
            'plunge_vel_mm_s': float(scan_settings.get('plunge_vel_mm_s', 0.5)),
            'plunge_dwell_s': float(scan_settings.get('plunge_dwell_s', 1.0)),
            'plunge_z_mm': float(scan_settings.get('plunge_z_mm', 0.0)),
            'sweep_up_vel_mm_s': float(scan_settings.get('sweep_up_vel_mm_s', 3.0)),
            'sweep_down_vel_mm_s': float(scan_settings.get('sweep_down_vel_mm_s', 5.0)),
            'spark_vel_mm_s': float(scan_settings.get('spark_vel_mm_s', 10.0)),
            'cut_used': dict(cut_used),
            'multi_pass': bool(scan_settings.get('multi_pass')),
            'passes': scan_settings.get('passes') or [],
            'v_blade': vb}



def _v_settings():
    return {'v_blade': bool(scan_settings.get('v_blade')),
            'v_angle_deg': float(scan_settings.get('v_angle_deg') or 0.0),
            'v_len1_mm': float(scan_settings.get('v_len1_mm') or 0.0),
            'v_invert': bool(scan_settings.get('v_invert'))}


def _v_fit_params(half, calib, grinder_px):
    """blade_scan.fit_plan(vblade=...) for half 1/2 of a V blade, else None."""
    vb = _v_settings()
    if not vb['v_blade'] or int(half or 0) not in (1, 2):
        return None
    Ga = float(calib.img_to_cam(grinder_px[0], grinder_px[1])[0])
    # half 2: the robot parks the V point V_HALF2_LEAD_MM before the grinder
    return {'half': int(half), 'angle_deg': vb['v_angle_deg'],
            'len1_mm': _v_len1(),
            'grinder_a': Ga - (V_HALF2_LEAD_MM if int(half) == 2 else 0.0)}


v_state = {'half1_target_mm': None,   # target depth half 1 of the current V blade was ground to
           'located_len1_mm': None}  # start end -> V point found by this blade's locate scan


def _v_len1():
    """Start end -> V point: the entered value, or (0 entered) the locate scan's result."""
    entered = float(scan_settings.get('v_len1_mm') or 0.0)
    return entered if entered > 0 else float(v_state.get('located_len1_mm') or 0.0)


def _v_label(v_half):
    v_half = int(v_half or 0)
    return 'V locate: ' if v_half == _SC.V_HALF_LOCATE else (f'V half {v_half}: ' if v_half else '')


def _v_half1_target():
    """Auto depth on a V blade: half 2 goes at least as deep as half 1 was ground."""
    if scan_settings.get('depth_mode', 'fixed') != 'auto':
        return None
    return v_state.get('half1_target_mm')


def _load_axis_maps():
    global axis_maps
    if _os.path.exists(axis_map_file):
        try:
            with open(axis_map_file, 'r') as f:
                axis_maps = {int(k): {'swap_xy': bool(v.get('swap_xy', False)),
                                      'invert_along': bool(v.get('invert_along', False)),
                                      'invert_lateral': bool(v.get('invert_lateral', False))}
                             for k, v in _json.load(f).items()}
            print(f"✓ Axis maps loaded: {axis_maps}")
        except Exception as e:
            print(f"⚠ Could not read {axis_map_file}: {e}")


def _save_axis_maps():
    try:
        with open(axis_map_file, 'w') as f:
            _json.dump({str(k): v for k, v in axis_maps.items()}, f, indent=4)
    except Exception as e:
        print(f"⚠ Could not save {axis_map_file}: {e}")


_load_axis_maps()


def _axis_map(gid=None):
    gid = current_grinder_id if gid is None else int(gid)
    return dict(axis_maps.get(gid, {'swap_xy': False, 'invert_along': False,
                                    'invert_lateral': False}))


def _axis_code(gid=None):
    m = _axis_map(gid)
    return (1 if m['swap_xy'] else 0) | (2 if m['invert_along'] else 0) | \
           (4 if m['invert_lateral'] else 0)


def _axis_describe(gid=None):
    m = _axis_map(gid)
    a = ('-' if m['invert_along'] else '+') + 'along'
    l = ('-' if m['invert_lateral'] else '+') + 'lateral'
    return (f"REG134 = {l}, REG135 = {a}" if m['swap_xy']
            else f"REG134 = {a}, REG135 = {l}")


def _push_cut_settings(src=None):
    """REG 175-181 from the Cutting motion settings, or from one pass of a
    multi-pass blade (src = that pass's dict)."""
    c = src or scan_settings
    if modbus_client and modbus_client.connected:
        modbus_client.write_cut_settings(c.get('cut_mode', 'sweep'),
                                         float(c.get('plunge_vel_mm_s', 0.5)),
                                         float(c.get('plunge_dwell_s', 1.0)),
                                         float(c.get('plunge_z_mm', 0.0)),
                                         float(c.get('sweep_up_vel_mm_s', 3.0)),
                                         float(c.get('sweep_down_vel_mm_s', 5.0)),
                                         float(c.get('spark_vel_mm_s', 10.0)))


# ── Multiple passes ─────────────────────────────────────────────────────────
# One record per blade half (0 = straight blade, 1/2 = V halves), opened by the
# robot's first scan of that half (REG 194 = 1). It freezes the final target
# depth (an auto target would otherwise move deeper after every pass) and keeps
# the operator's skipped valleys from pass to pass.
pass_state = {}


def _passes_cfg():
    """The pass list in use, or None for one pass (the Cutting motion settings)."""
    ps = scan_settings.get('passes') or []
    if scan_settings.get('multi_pass') and len(ps) >= 2:
        return ps
    return None


def _pass_remember_selection(plan):
    """Before a rescan replaces the plan: remember which valleys the operator skipped."""
    try:
        ps = pass_state.get(int(plan.get('v_half') or 0))
        if ps is not None and plan.get('ok') and plan.get('valleys'):
            ps['skip_u'] = [float(v['u']) for v in plan['valleys']
                            if v.get('grind') and v.get('selected', True) is False]
    except Exception:
        pass


def _pass_apply(plan, v_half, pass_no):
    """Turn a fresh plan into the plan for this blade half's current pass.
    Returns the pass dict whose cutting motion to use, or None (single pass)."""
    cfg = _passes_cfg()
    ps = pass_state.get(v_half)
    if cfg and pass_no == 0:
        # robot program without passes (REG 194 never set): it would stop after pass 1
        plan.setdefault('warnings', []).insert(0, 'multiple passes are on but the robot program does not '
                                                  'support them (REG 194 = 0) — load the updated modbus.drl; '
                                                  'this blade is ground in one pass')
        cfg = None
    if pass_no <= 1 or ps is None:
        if not cfg:
            pass_state.pop(v_half, None)
            return None
        ps = {'final_target': float(plan['target_depth_mm']), 'cuts': [float(c['cut_mm']) for c in cfg],
              'cfg': [dict(c) for c in cfg], 'next_k': 0, 'repeat': 0, 'history': [],
              'skip_u': [], 'started': time.time()}
        pass_state[v_half] = ps
    cuts, n = ps['cuts'], len(ps['cuts'])
    # the operator's skipped valleys carry over (same scan start: matched by position)
    if ps['skip_u']:
        P = float(plan['pitch_mm'])
        for v in plan['valleys']:
            if v.get('grind') and any(abs(float(v['u']) - u) < 0.35 * P for u in ps['skip_u']):
                v['selected'] = False
    plan['target_depth_mm'] = ps['final_target']
    k = min(ps['next_k'], n - 1)
    skipped = []
    while True:
        info = blade_scan.pass_targets(plan, cuts, k, ps['final_target'])
        if info['valleys'] > 0 or k >= n - 1:
            break
        skipped.append(k + 1)                  # nothing to cut in this pass: same scan, next pass
        k += 1
        ps['repeat'] = 0
    ps['k'] = k
    repeat_needed = (k < n - 1 and info['remaining_mm'] > info['reserve_mm'] + blade_scan.PASS_REPEAT_TOL_MM)
    if repeat_needed and ps['repeat'] < blade_scan.PASS_MAX_REPEATS:
        ps['next_k'], ps['repeat'] = k, ps['repeat'] + 1
    else:
        ps['next_k'], ps['repeat'] = k + 1, 0
    info.update({'scan': pass_no, 'repeat_next': ps['next_k'] == k, 'more': ps['next_k'] < n,
                 'skipped': skipped, 'mode': ps['cfg'][k].get('cut_mode', 'sweep'),
                 'history': list(ps['history'])})
    plan['passes'] = info
    warn = []
    if skipped:
        warn.append(f"pass {', '.join(map(str, skipped))}: nothing to cut — went straight to pass {k + 1}")
    if repeat_needed and not info['repeat_next']:
        warn.append(f"pass {k + 1} already repeated {blade_scan.PASS_MAX_REPEATS} times — the later "
                    f"passes will remove more than their depth of cut")
    elif info['repeat_next']:
        warn.append(f"a valley needs {info['remaining_mm'] + info['cut_max_mm']:.2f} mm more but the "
                    f"later passes only remove {info['reserve_mm']:.2f} mm — pass {k + 1} runs again "
                    f"after this one")
    if info['last_overload']:
        b, c = max(info['last_overload'], key=lambda x: x[1])
        warn.append(f"last pass removes up to {c:.2f} mm (valley {b}), more than its "
                    f"{cuts[-1]:.2f} mm depth of cut")
    plan['warnings'] = warn + list(plan.get('warnings', []))
    plan['message'] = (f"Pass {k + 1}/{n}: {info['valleys']} valleys, up to {info['cut_max_mm']:.2f} mm "
                       f"each (target {ps['final_target']:.2f} mm) — " + plan.get('message', ''))
    print(f"🔁 Pass {k + 1}/{n} (scan {pass_no}): {info['valleys']} valleys, depth of cut {cuts[k]:.2f} mm, "
          f"max {info['cut_max_mm']:.3f} mm, still to go after it {info['remaining_mm']:.3f} mm"
          + (f" → pass {k + 1} again" if info['repeat_next'] else ''))
    return ps['cfg'][k]


def _pass_finished(plan):
    """A multi-pass plan was ground to the end: log it, say whether another pass follows."""
    info = plan.get('passes')
    if not info:
        return False
    ps = pass_state.get(int(plan.get('v_half') or 0))
    if ps is None:
        return False
    ps['history'].append({'pass': info['pass'], 'scan': info['scan'], 'valleys': info['valleys'],
                          'cut_max_mm': info['cut_max_mm'], 't': time.strftime('%H:%M:%S')})
    return bool(info.get('more'))


def _push_scan_settings():
    eff = _effective_scan_settings()
    if modbus_client and modbus_client.connected:
        modbus_client.axis_code_fn = _axis_code
        modbus_client.write_axis_map(_axis_code())
        _push_cut_settings()
        modbus_client.write_scan_settings(eff['enabled'], eff['step_mm'],
                                          eff['length_mm'], eff['pre_mm'])
        vb = eff['v_blade']
        modbus_client.write_v_settings(vb['v_blade'], vb['v_angle_deg'], vb['v_len1_mm'],
                                       vb['v_invert'])
    return eff


def _plan_blade(U, V, frames=None, vblade=None, min_target_mm=None, fixed_target_mm=None):
    """fit + depth target + spacing correction with the current settings.
    vblade: one half of a V blade (see _v_fit_params). min_target_mm: auto mode never
    goes shallower than this (V half 2 uses half 1's target). fixed_target_mm: the
    target this blade was given on its first pass (multi-pass rescans)."""
    target = last_commanded_depth_mm
    if target is None and modbus_client and modbus_client.connected:
        v = modbus_client.read_register(_SC.REG_DEPTH)
        target = modbus_client._s16(v) / 100.0 if v is not None else None
    mode = scan_settings.get('depth_mode', 'fixed')
    if fixed_target_mm is not None:
        target, mode = float(fixed_target_mm), 'fixed'
    return blade_scan.plan_blade(
        U, V, _configured_pitch(), target,
        depth_mode=mode,
        min_cut_mm=float(scan_settings.get('min_cut_mm', 0.05)),
        max_depth_mm=float(scan_settings.get('max_depth_mm') or 0) or None,
        frames=frames, valley_offsets=bool(scan_settings.get('valley_offsets', True)),
        offset_min_mm=float(scan_settings.get('offset_min_mm', 0.03)),
        vblade=vblade, min_target_mm=min_target_mm)


def _expected_depth():
    """Depth a finished valley should have: the plan's target (auto mode) or REG 131."""
    p = scan_plan
    if p and p.get('ok') and p.get('depth_mode') == 'auto' and p.get('target_depth_mm') is not None:
        return float(p['target_depth_mm'])
    return last_commanded_depth_mm


def _plan_active(fresh=False):
    """fresh=True re-reads REG 166 instead of trusting the watcher's last poll."""
    p = scan_plan
    if not (p and p.get('ok') and p.get('grinder_id') == current_grinder_id):
        return False
    st = scan_state.get('robot_state')
    if fresh and modbus_client and modbus_client.connected:
        v = modbus_client.read_register(_SC.REG_SCAN_STATE)
        if v is not None:
            st = v
            scan_state['robot_state'] = v
    return st == _SC.SCAN_STATE_GRINDING


def _scan_fail(msg):
    with scan_lock:
        scan_state.update({'phase': 'failed', 'message': msg, 'finished': time.time()})
    print(f"✗ Scan failed: {msg}")
    try:
        if modbus_client and modbus_client.connected:
            modbus_client.write_scan_result(_SC.SCAN_RESULT_FAIL)   # robot aborts the scan
    except Exception:
        pass
    return False


def _scan_begin(v_half=0, pass_no=0):
    """Robot raised REG 166 to 1: open a new session. v_half = REG 190 (V blades),
    pass_no = REG 194 (1 = first scan of this blade half, 2+ = rescan for another pass)."""
    global scan_session, scan_plan, scan_profile_plot
    if scan_plan and int(pass_no or 0) > 1:
        _pass_remember_selection(scan_plan)
    if int(pass_no or 0) <= 1 and int(v_half or 0) != _SC.V_HALF_LOCATE:
        pass_state.pop(int(v_half or 0), None)     # first scan of this half: a new pass record
    with scan_lock:
        scan_session = None
        scan_plan = None
        scan_profile_plot = None
        scan_state.update({'phase': 'starting', 'message': 'Robot started the scan',
                           'frames': 0, 'started': time.time(), 'finished': None,
                           'saved': None, 'issued': 0, 'last_move': None,
                           'crosscheck': None, 'refine': None, 'coverage': None,
                           'warnings': [], 'v_half': int(v_half or 0), 'pass_no': int(pass_no or 0)})
    if int(v_half or 0) != 2:
        v_state['half1_target_mm'] = None          # new blade (or half 1): forget the last one
    if int(v_half or 0) in (0, _SC.V_HALF_LOCATE):
        v_state['located_len1_mm'] = None          # new blade: the V point is found again
    if int(v_half or 0) == 1 and _v_len1() <= 0:
        return _scan_fail('V half 1 started but the V point is unknown — enter the length to the '
                          'V point, or let the robot run its locate scan first (REG 188 = 0)')
    if v_half and not scan_settings.get('v_blade'):
        return _scan_fail(f'robot is scanning V-blade half {v_half} but the PC is set to a straight '
                          f'blade — send the configuration again')
    tip = get_current_grinder_tip()
    if tip is None:
        return _scan_fail(f'Grinder {current_grinder_id} tip not set — use SET GRINDER first')
    if modbus_client and modbus_client.pos_format_32 is False:
        blk0 = modbus_client.read_scan_block()
        far = (blk0['length_mm'] if blk0 else 0.0)
        if far > _SC.POS16_LIMIT_MM:
            return _scan_fail(f'robot program sends 16-bit positions (REG 174 ≠ 2), which only reach '
                              f'±327 mm, but this scan travels {far:.0f} mm — load the updated '
                              f'modbus.drl on the robot')
    if not camera_active:
        ok, msg = _start_camera_internal(current_grinder_id)
        if not ok:
            return _scan_fail(f'Camera: {msg}')
    t0 = time.time()
    while last_frame is None and time.time() - t0 < 8.0:
        time.sleep(0.05)
    with camera_lock:
        shape = None if last_frame is None else last_frame.shape
    if shape is None:
        return _scan_fail('Camera produced no frames')
    calib = calib_store.get(current_grinder_id)
    try:
        sess = blade_scan.ScanSession(calib, tip, shape, _nominal_pitch(), current_grinder_id)
    except ValueError as e:
        return _scan_fail(str(e))
    sess.extra = {'v_half': int(v_half or 0), 'pass_no': int(pass_no or 0)}
    with scan_lock:
        scan_session = sess
        scan_state.update({'phase': 'scanning',
                           'message': _v_label(v_half) + f"Scanning — rows {sess.geom['row_lo']}-{sess.geom['row_hi']}, "
                                      f"px/mm {calib.px_per_mm:.3f}, angle {calib.angle_deg:.3f}°"})
    print(f"🔎 Scan started (grinder {current_grinder_id}"
          f"{', ' + _v_label(v_half).rstrip(': ') if v_half else ''}): {sess.geom}")
    return True


def _grab_fresh_frames(n, after_ts, timeout=3.0):
    """n distinct frames that ARRIVED after after_ts (i.e. after the robot stopped)."""
    frames, last_ts = [], after_ts
    deadline = time.time() + timeout
    while len(frames) < n and time.time() < deadline:
        fr = None
        with camera_lock:
            if last_frame is not None and last_frame_ts > last_ts:
                fr, last_ts = last_frame.copy(), last_frame_ts
        if fr is None:
            time.sleep(0.005)
            continue
        frames.append(fr)
    return frames


def _scan_capture_step(seq, pos):
    sess = scan_session
    if sess is None:
        return
    frames = _grab_fresh_frames(blade_scan.SCAN_FRAMES_PER_STEP, time.time() + SCAN_SETTLE_S)
    edges = []
    for fr in frames:
        xs, ys, _lvl = blade_scan.extract_scan_edge(
            fr, sess.geom['row_lo'], sess.geom['row_hi'], sess.grinder_px[0],
            gap_ppm=sess.calib.px_per_mm)
        edges.append((xs, ys))
    if not edges:
        print(f"⚠ Scan stop seq={seq}: no fresh camera frame")
    sess.add_step(seq, pos, edges)
    track = ''
    if int(sess.extra.get('v_half') or 0) == _SC.V_HALF_LOCATE:
        adj, gap = _v_track_adjust(sess)
        track = f", tips {gap:.2f} mm from the grinder, move {adj:+.2f} mm" if gap is not None else ''
        sess._note(f"locate tracking: gap {gap if gap is None else round(gap, 3)} mm → lateral {adj:+.2f} mm")
        if modbus_client and modbus_client.connected:
            modbus_client.client.write_register(address=_SC.REG_V_SCAN_LATERAL,
                                                value=modbus_client._u16(adj * 100))   # BEFORE the ACK
    with scan_lock:
        scan_state['frames'] = len(sess.frames)
        scan_state['message'] = (_v_label(sess.extra.get('v_half')) +
                                 f"Scanning — stop {len(sess.frames)} at X={pos[0]:.2f} mm "
                                 f"({sess.frames[-1]['x_px'].size} edge rows{track})")


def _v_track_adjust(sess):
    """Locate scan: lateral move (+ toward the grinder) that keeps the closest tip
    V_TRACK_GAP_MM from the grinder. (0, None) when this stop saw no edge."""
    fr = sess.frames[-1]
    if fr['x_px'].size < 20:
        return 0.0, None
    _a, b = sess.calib.img_to_cam(fr['x_px'], fr['y_px'])
    _ga, gb = sess.calib.img_to_cam(sess.grinder_px[0], sess.grinder_px[1])
    gap = float(gb) - float(np.max(b))
    if gap < V_TRACK_MIN_MM:
        adj = -min(V_TRACK_GAP_MM - gap, V_TRACK_MAX_OUT_MM)
    elif gap > V_TRACK_MAX_MM:
        adj = min(gap - V_TRACK_GAP_MM, V_TRACK_MAX_IN_MM)
    else:
        adj = 0.0
    return round(adj, 2), gap


def _crosscheck(plan, calib, tip, after_ts):
    """
    Robot is back at the scan start: run the LIVE detector on a fresh frame and
    compare its move with the plan's move for the same valley. A large
    difference means the calibration (angle / px/mm) or the grinder tip is off.
    """
    global last_overlay_pts
    frames = _grab_fresh_frames(1, after_ts, timeout=2.0)
    if not frames:
        return {'ok': None, 'message': 'no fresh frame for cross-check'}
    # Run the live detector WITHOUT side effects (it would otherwise lock a pitch
    # from this single frame and overwrite the overlay points).
    _saved_lock, _saved_pts = dict(_pitch_lock), last_overlay_pts
    try:
        det = SerratedBladeAnalyzer(frames[0]).analyze_frame()
    finally:
        _pitch_lock.clear(); _pitch_lock.update(_saved_lock)
        last_overlay_pts = _saved_pts
    if not det or det.get('valley_x_px') is None:
        return {'ok': None, 'message': 'live detector found no valley to compare'}
    blk = modbus_client.read_scan_block() if (modbus_client and modbus_client.connected) else None
    pos = ((blk['pos_x'], blk['pos_y']) if blk and blk['pos_seq']
           else (robot_pos['x'] or 0.0, robot_pos['y'] or 0.0))
    Ga, Gb = [float(v) for v in calib.img_to_cam(tip[0], tip[1])]
    # The live detector's valley PIXEL, put through the same calibration (its own
    # x_mm/y_mm assume a 0° camera, so they are not comparable directly).
    La, Lb = [float(v) for v in calib.img_to_cam(det['valley_x_px'], det['valley_y_px'])]
    live_x, live_y = Ga - La, Gb - Lb
    tip_line = np.poly1d(plan['tip_line']['coeffs'])
    best = None
    for vl in plan['valleys']:
        if not vl.get('grind'):
            continue
        px_ = Ga - vl['u'] - pos[0]
        py_ = Gb - float(tip_line(vl['u'])) - pos[1]
        d = abs(px_ - live_x)
        if best is None or d < best[0]:
            best = (d, px_, py_, vl)
    if best is None:
        return {'ok': None, 'message': 'plan has no valleys'}
    _, px_, py_, vl = best
    dx, dy = px_ - live_x, py_ - live_y
    # Only the along-blade position is a pass/fail check. A lateral difference is
    # expected: the live detector follows the LOCAL tip line, the plan uses one
    # straight line for the whole blade (that difference is the straightening).
    ok = abs(dx) <= SCAN_CROSSCHECK_DX_MM
    return {'ok': bool(ok), 'valley': vl.get('between'),
            'plan_x_mm': round(px_, 3), 'plan_y_mm': round(py_, 3),
            'live_x_mm': round(live_x, 3), 'live_y_mm': round(live_y, 3),
            'dx_mm': round(dx, 3), 'dy_mm': round(dy, 3),
            'message': (f"plan vs live detector at valley {vl.get('between')}: "
                        f"Δalong {dx*1000:+.0f} µm (limit {SCAN_CROSSCHECK_DX_MM*1000:.0f}), "
                        f"Δlateral {dy*1000:+.0f} µm (local vs straight tip line)")}


def _scan_finalize():
    """Robot reported REG 166 = 2 (scan done, blade back at start). Fit + plan."""
    global scan_plan, scan_profile_plot
    sess = scan_session
    t_done = time.time()
    if sess is None:
        return _scan_fail('robot finished a scan the PC did not record')
    with scan_lock:
        scan_state.update({'phase': 'fitting', 'message': f'Fitting {len(sess.frames)} stops…'})
    try:
        prof = sess.merged_profile()
        if prof is None:
            return _scan_fail('no blade edge found in any scan frame')
        U, V = prof['U'], prof['V']
        coverage = float(np.isfinite(V).mean())
        v_half = int(sess.extra.get('v_half') or 0)
        if v_half == _SC.V_HALF_LOCATE:
            return _v_locate_finalize(sess, U, V, coverage)
        vb = _v_fit_params(v_half, sess.calib, sess.grinder_px)
        sess.extra['vblade'] = vb
        pass_no = int(sess.extra.get('pass_no') or 0)
        ps0 = pass_state.get(v_half) if pass_no > 1 else None
        plan = _plan_blade(U, V, frames=sess.frame_edges(), vblade=vb,
                           min_target_mm=_v_half1_target() if v_half == 2 else None,
                           fixed_target_mm=ps0['final_target'] if ps0 else None)
        plan['v_half'] = v_half
        if ps0 and plan.get('ok'):
            plan['depth_mode'] = ps0.get('depth_mode', plan.get('depth_mode'))
        if plan.get('ok') and plan.get('depth_mode') == 'auto':
            # The robot cuts to REG 131: give it this blade's auto target BEFORE
            # SCAN_RESULT=1. Grinding must not start on a stale depth.
            r = modbus_client.write_target_depth(plan['target_depth_mm']) \
                if (modbus_client and modbus_client.connected) else None
            if r is None or r.isError():
                plan = {'ok': False, 'message': 'could not write the auto target depth to REG 131',
                        'v_half': v_half}
        if v_half == 1 and plan.get('ok'):
            v_state['half1_target_mm'] = plan.get('target_depth_mm')
        if v_half == 1 and plan.get('ok') and plan.get('v') and modbus_client and modbus_client.connected:
            # along travel from this half's start that brings the V point to the grinder
            Ga = float(sess.calib.img_to_cam(sess.grinder_px[0], sess.grinder_px[1])[0])
            d1 = Ga - float(plan['v']['apex_u'])
            plan['v']['apex_travel_mm'] = round(d1, 2)
            modbus_client.client.write_register(address=_SC.REG_V_APEX_DIST,
                                                value=modbus_client._u16(d1 * 10))
            print(f"✓ V point at {d1:.2f} mm travel → REG 191")
        refine = sess.refine_stats()
        warnings = list(plan.get('warnings', []))
        if coverage < 0.95:
            warnings.append(f'only {coverage*100:.0f}% of the scanned length has edge data '
                            f'(step too long, or blade end/holder in view)')
        ipe = refine.get('implied_ppm_error_pct')
        if ipe is not None and abs(ipe) > 0.25:
            warnings.append(f'frame overlap suggests px/mm is {ipe:+.2f}% off — '
                            f're-check the calibration')
        plan.update({'warnings': warnings, 'grinder_id': sess.grinder_id,
                     'calib': _asdict(sess.calib), 'grinder_px': list(sess.grinder_px),
                     'created': time.time(), 'frames': len(sess.frames),
                     'refine': refine, 'coverage': round(coverage, 4),
                     'geometry': sess.geom, 'scan_log': sess.log[-300:]})

        stamp = time.strftime('%Y%m%d_%H%M%S')
        saved = None
        try:
            _os.makedirs('scans', exist_ok=True)
            saved = f'scans/scan_{stamp}.npz'
            sess.save(saved)
            with open(f'scans/scan_{stamp}_plan.json', 'w') as f:
                _json.dump(plan, f, indent=1)
        except Exception as e:
            print(f"⚠ Could not save scan: {e}")

        cross = None
        if plan.get('ok') and v_half == 2:
            # Half 2 starts with the V point next to the grinder: the live detector sees
            # the kink and picks the wrong valley, so its comparison means nothing here.
            cross = {'ok': None, 'message': 'live cross-check not done on V half 2 '
                                            '(the V point is next to the grinder)'}
        elif plan.get('ok'):
            try:
                cross = _crosscheck(plan, sess.calib, sess.grinder_px, t_done)
                if cross and cross.get('ok') is False:
                    plan['warnings'].append(cross['message'])
            except Exception as e:
                cross = {'ok': None, 'message': f'cross-check error: {e}'}

        pass_cut = None
        if plan.get('ok'):
            try:
                pass_cut = _pass_apply(plan, v_half, pass_no)
                if pass_cut is not None and pass_no <= 1:
                    pass_state[v_half]['depth_mode'] = plan.get('depth_mode')
            except Exception as e:
                import traceback; traceback.print_exc()
                plan = {'ok': False, 'message': f'multi-pass planning failed: {e}', 'v_half': v_half}
        if plan.get('ok'):
            try:
                _push_cut_settings(pass_cut)        # this pass's cutting motion (or the normal one)
                if modbus_client and modbus_client.connected:
                    modbus_client.write_pass_more(False)
            except Exception as e:
                print(f"⚠ could not write the cutting motion: {e}")
        pu, pv = blade_scan.profile_for_plot(U, V)
        # review only the first scan of a blade half; later passes keep its selection
        review = bool(plan.get('ok') and scan_settings.get('review_before_grind') and pass_no <= 1)
        with scan_lock:
            scan_plan = plan
            scan_profile_plot = {'u': pu, 'v': pv}
            scan_state.update({'phase': 'review' if review else ('ready' if plan.get('ok') else 'failed'),
                               'message': (_v_label(v_half) + 'Plan ready — pick the valleys to grind, then '
                                           'press GRIND SELECTED' if review else plan.get('message', '')),
                               'finished': time.time(), 'saved': saved, 'crosscheck': cross,
                               'refine': refine, 'coverage': round(coverage, 4),
                               'warnings': plan.get('warnings', [])})
        if plan.get('ok'):
            st = plan['stats']
            print(f"✓ Scan plan: {plan['message']} | pitch {plan['pitch_mm']:.4f} mm | "
                  f"floor before {st.get('floor_before_pp_mm')} mm p-p | "
                  f"max removal {st.get('removal_max_mm')} mm")
            for w in plan['warnings']:
                print(f"  ⚠ {w}")
            if review:
                print("⏸ Holding the plan for review — the robot waits until GRIND SELECTED or CANCEL")
                return 'hold'                   # the watcher does NOT write SCAN_RESULT yet
            return True
        print(f"✗ Scan plan failed: {plan.get('message')}")
        try:
            modbus_client.write_scan_result(_SC.SCAN_RESULT_FAIL)
        except Exception:
            pass
        return False
    except Exception as e:
        import traceback; traceback.print_exc()
        return _scan_fail(f'fit error: {e}')


def _v_locate_finalize(sess, U, V, coverage):
    """
    Straight "find the V point" scan of a V blade (REG 190 = 3). No grinding plan is
    made: the V point is found from the tooth tips and the start end -> V point
    length goes to the robot in REG 192. The robot then runs the two turned halves.
    """
    global scan_plan, scan_profile_plot
    vb = _v_settings()
    res = blade_scan.locate_v_apex(U, V, _configured_pitch(), vb['v_angle_deg'])
    res.update({'v_half': _SC.V_HALF_LOCATE, 'locate': True, 'grinder_id': sess.grinder_id,
                'calib': _asdict(sess.calib), 'grinder_px': list(sess.grinder_px),
                'created': time.time(), 'frames': len(sess.frames), 'coverage': round(coverage, 4),
                'geometry': sess.geom, 'scan_log': sess.log[-300:]})
    warnings = list(res.get('warnings') or [])
    if coverage < 0.95:
        warnings.append(f'only {coverage*100:.0f}% of the scanned length has edge data '
                        f'(blade edge out of view? check the V angle / back-off)')
    res['warnings'] = warnings
    if res.get('ok'):
        L = _blade_length_mm() or 0.0
        if L and not (2.0 < res['len1_mm'] < L / max(1e-6, math.cos(math.radians(vb['v_angle_deg'] or 0))) - 2.0):
            res.update({'ok': False, 'message': f"V locate: V point {res['len1_mm']:.1f} mm from the start "
                                                f"end does not fit a {L:.0f} mm blade"})
    if res.get('ok'):
        r = modbus_client.client.write_register(address=_SC.REG_V_LOCATED_LEN1,
                                                value=modbus_client._u16(res['len1_mm'] * 10)) \
            if (modbus_client and modbus_client.connected) else None
        if r is None or r.isError():
            res.update({'ok': False, 'message': 'V locate: could not write the V point to REG 192'})
        else:
            v_state['located_len1_mm'] = float(res['len1_mm'])
            print(f"✓ V point located: {res['len1_mm']:.2f} mm from the start end → REG 192")
    stamp = time.strftime('%Y%m%d_%H%M%S')
    saved = None
    try:
        _os.makedirs('scans', exist_ok=True)
        saved = f'scans/scan_{stamp}_locate.npz'
        sess.save(saved)
        with open(f'scans/scan_{stamp}_locate.json', 'w') as f:
            _json.dump(res, f, indent=1)
    except Exception as e:
        print(f"⚠ Could not save scan: {e}")
    pu, pv = blade_scan.profile_for_plot(U, V)
    with scan_lock:
        scan_plan = res
        scan_profile_plot = {'u': pu, 'v': pv}
        scan_state.update({'phase': 'located' if res.get('ok') else 'failed',
                           'message': res.get('message', ''), 'finished': time.time(),
                           'saved': saved, 'crosscheck': None, 'refine': sess.refine_stats(),
                           'coverage': round(coverage, 4), 'warnings': warnings})
    if res.get('ok'):
        print(f"✓ {res['message']}")
        for w in warnings:
            print(f"  ⚠ {w}")
        return True
    print(f"✗ {res.get('message')}")
    return False


_scan_watcher_gen = 0
_drive_last_seq = None


def plan_driver_busy():
    """True while the robot is grinding from a valid plan (the PC drives the cuts)."""
    p = scan_plan
    return bool(p and p.get('ok') and scan_state.get('robot_state') == _SC.SCAN_STATE_GRINDING)


def _drive_plan(mc, blk):
    """
    The PC drives every cut of the plan itself — no dashboard loop involved.
    A cut is issued when the robot is at the grinder (GRINDER_READY=1), idle
    (GRIND_START=0) and has published a NEW position (REG 167). The robot
    publishes after every cut, and also after a rejected move without moving,
    so each published position gets exactly one command.
    """
    global _drive_last_seq, last_grind_depth_mm
    seq = blk['pos_seq']
    if not seq:
        return _drive_wait('robot has not published its position (REG 167 = 0)')
    if seq == _drive_last_seq:
        return _drive_wait(None)                   # normal: robot is cutting / moving
    regs = mc.read_all_status()
    if not regs:
        return _drive_wait('cannot read REG 134-143')
    if regs.get('grinder_ready') != 1:
        return _drive_wait('waiting for GRINDER_READY (REG 138) = 1')
    if regs.get('grind_start') == 1:
        return _drive_wait('GRIND_START (REG 139) is 1 but the robot has published a new '
                           'position — waiting for it to drop to 0')
    _drive_last_seq = seq
    r = _plan_issue(blk)
    if r['kind'] == 'move':
        last_grind_depth_mm = r['result']['depth_x_mm']
        mc.send_grind_start()
        _drive_wait(None)
    elif r['kind'] == 'wait':
        _drive_last_seq = None                     # try again on the next poll
        _drive_wait(r['message'])
    elif r['kind'] == 'error':
        # Unsafe or impossible move: stop this blade. SCAN_RESULT=2 is written FIRST so a
        # V blade never goes on to its next half; STATUS=0 ends grind_v2, and
        # SCAN_RESULT=2 also releases the robot from its "wait for the first move" loop.
        mc.write_scan_result(_SC.SCAN_RESULT_FAIL)
        mc.write_detection(x_mm=0, y_mm=0, status=0, depth_mm=0.0)
        with scan_lock:
            scan_state.update({'phase': 'stopped', 'driver_wait': None,
                               'message': f"{r['message']} — grinding stopped, blade returned"})
        print(f"✗ {r['message']} — grinding stopped (STATUS=0, SCAN_RESULT=2)")


_drive_wait_last = {'reason': None, 't': 0.0}


def _drive_wait(reason):
    """Record (and print, at most every 5 s) why the PC is not sending a cut."""
    scan_state['driver_wait'] = reason
    if reason and (reason != _drive_wait_last['reason'] or time.time() - _drive_wait_last['t'] > 5):
        print(f"⏳ Plan driver: {reason}")
        _drive_wait_last.update({'reason': reason, 't': time.time()})
    if not reason:
        _drive_wait_last['reason'] = None


def _start_scan_watcher():
    global _scan_watcher_gen
    _scan_watcher_gen += 1
    Thread(target=_scan_watcher, args=(_scan_watcher_gen,), daemon=True).start()


def _scan_watcher(gen):
    """Polls REG 160-170 every ~40 ms and drives the scan handshake."""
    global _drive_last_seq
    prev_state, last_acked = None, None
    while client_connected and gen == _scan_watcher_gen:
        try:
            mc = modbus_client
            if not (mc and mc.connected):
                time.sleep(0.2); continue
            blk = mc.read_scan_block()
            if blk is None:
                time.sleep(0.2); continue
            st, seq = blk['scan_state'], blk['pos_seq']
            robot_pos.update({'seq': seq, 'x': blk['pos_x'], 'y': blk['pos_y'],
                              'z': blk['pos_z'], 't': time.time()})
            _u = (blk['used_up'], blk['used_down'], blk['used_spark'], blk['used_plunge'])
            if _u != (cut_used['up'], cut_used['down'], cut_used['spark'], cut_used['plunge']):
                cut_used.update({'up': _u[0], 'down': _u[1], 'spark': _u[2], 'plunge': _u[3],
                                 't': time.time()})
            scan_state['robot_state'] = st

            if st == _SC.SCAN_STATE_SCANNING and prev_state != _SC.SCAN_STATE_SCANNING:
                last_acked = None
                _scan_begin(blk.get('v_half', 0), blk.get('pass_no', 0))
            if (st == _SC.SCAN_STATE_SCANNING and seq and seq != last_acked
                    and scan_state['phase'] == 'scanning'):
                _scan_capture_step(seq, (blk['pos_x'], blk['pos_y'], blk['pos_z']))
                mc.write_scan_ack(seq)
                last_acked = seq
            if st == _SC.SCAN_STATE_DONE and prev_state != _SC.SCAN_STATE_DONE:
                if scan_state['phase'] == 'scanning':
                    ok = _scan_finalize()
                    if ok != 'hold':            # 'hold' = waiting for the operator's valley selection
                        mc.write_scan_result(_SC.SCAN_RESULT_OK if ok else _SC.SCAN_RESULT_FAIL)
                else:
                    _scan_fail(scan_state.get('message') or 'scan was not recorded')
            if st == _SC.SCAN_STATE_GRINDING and prev_state != _SC.SCAN_STATE_GRINDING:
                _drive_last_seq = None
                # Nothing has been cut yet on this blade, so a GRIND_START=1 now is
                # left over (earlier run / manual button). Left in place it blocks
                # the first cut forever: the PC waits for it to drop, the robot
                # waits for STATUS=1.
                regs0 = mc.read_all_status()
                if regs0 and regs0.get('grind_start') == 1:
                    mc.client.write_register(address=_SC.REG_GRIND_START, value=0)
                    print("⚠ GRIND_START (REG 139) was still 1 from before this blade — cleared to 0")
                with scan_lock:
                    scan_state.update({'phase': 'grinding', 'driver_wait': None,
                                       'message': 'Grinding from the whole-blade plan'})
            if st == _SC.SCAN_STATE_GRINDING:
                ph = scan_state.get('phase')
                if not (scan_plan and scan_plan.get('ok')):
                    _drive_wait('robot is in plan mode (REG 166 = 3) but the PC has no valid plan')
                elif ph in ('grinding', 'ready'):
                    _drive_plan(mc, blk)
                elif ph not in ('complete', 'stopped'):
                    _drive_wait(f"plan phase is '{ph}' — not driving cuts")
            if (st == _SC.SCAN_STATE_IDLE and prev_state == _SC.SCAN_STATE_DONE
                    and scan_state.get('phase') == 'review'):
                with scan_lock:                 # robot gave up waiting (STOP pressed, or its time-out)
                    scan_state.update({'phase': 'aborted', 'finished': time.time(),
                                       'message': 'Robot stopped waiting for the valley selection — '
                                                  'blade returned unground'})
            if st == _SC.SCAN_STATE_IDLE and prev_state in (_SC.SCAN_STATE_SCANNING,
                                                           _SC.SCAN_STATE_GRINDING):
                with scan_lock:
                    if prev_state == _SC.SCAN_STATE_SCANNING:
                        if scan_state['phase'] != 'failed':      # keep the PC's reason if it has one
                            scan_state.update({'phase': 'aborted',
                                               'message': 'Robot aborted the scan'})
                    elif scan_state['phase'] != 'complete':
                        scan_state.update({'phase': 'finished',
                                           'message': f"Robot left plan mode after "
                                                      f"{scan_state['issued']} valleys"})
            prev_state = st
        except Exception as e:
            print(f"⚠ scan watcher: {e}")
            time.sleep(0.2)
        time.sleep(0.04)


def _plan_issue(blk=None):
    """
    Next valley from the plan + the robot's current position -> REG 134/135/143/136.
    Returns {'kind': 'move'|'done'|'error'|'wait', 'message', 'result'?}.
    Used by the plan driver (REG watcher) and by /api/detection/send_auto.
    """
    global last_detection_result, last_overlay_pts
    mc = modbus_client
    plan = scan_plan
    try:
        regs = mc.read_all_status()
        if regs and regs.get('grind_start') == 1:
            return {'kind': 'wait', 'message': 'Plan: robot still cutting (GRIND_START=1)'}
        blk = blk or mc.read_scan_block()
        if not blk or not blk['pos_seq']:
            return {'kind': 'wait', 'message': 'Plan: robot has not published its position (REG 167=0)'}
        pos = (blk['pos_x'], blk['pos_y'])
        if not blk.get('pos_32bit') and abs(blk['raw_x']) > _SC.POS16_LIMIT_MM - 15:
            return {'kind': 'error', 'message': 'Plan: robot position is near the ±327 mm limit of the '
                                                 'old 16-bit format — load the updated modbus.drl'}
        tip = get_current_grinder_tip()
        if tip is None:
            return {'kind': 'error', 'message': 'Plan: grinder tip not set'}
        calib = blade_scan.CameraCalib(**plan['calib'])
        with scan_lock:
            first = scan_state['issued'] == 0
        mv = blade_scan.next_move(plan, calib, tip, pos, first=first)
        if mv.get('done'):
            info = plan.get('passes')
            more = _pass_finished(plan) if info else False
            if info:
                mc.write_pass_more(more)                                 # BEFORE the result below
                if not more:                                             # blade done: normal settings back
                    mc.write_target_depth(plan['target_depth_mm'])
                    _push_cut_settings()
            mc.write_scan_result(_SC.SCAN_RESULT_PLAN_DONE)              # BEFORE STATUS=0: the robot
            mc.write_detection(x_mm=0, y_mm=0, status=0, depth_mm=0.0)   # checks it once its loop ends
            vh = (f"V half {plan.get('v_half')}: " if plan.get('v_half') else '')
            if info:
                nxt = pass_state.get(int(plan.get('v_half') or 0), {}).get('next_k', 0) + 1
                msg = (f"Pass {info['pass']}/{info['of']} done ({mv['total']} valleys) — "
                       + ((f"rescanning, pass {nxt} runs again" if nxt == info['pass'] else
                           f"rescanning for pass {nxt}") if more else 'all passes done'))
            else:
                msg = f"All {mv['total']} planned valleys ground"
            with scan_lock:
                scan_state.update({'phase': 'complete', 'message': vh + msg})
            print(f"✓ {vh}{msg} — STATUS=0 written")
            return {'kind': 'done', 'message': f"{vh}{msg} (STATUS=0 sent)"}
        if 'error' in mv:
            with scan_lock:
                scan_state['message'] = f"Plan refused a move: {mv['error']}"
            print(f"⚠ Plan move refused: {mv['error']}")
            return {'kind': 'error', 'message': f"Plan: {mv['error']}"}

        vl = mv['valley']
        x_mm, y_mm = round(mv['x_mm'], 2), round(mv['y_mm'], 2)
        depth = round(float(mv['depth_mm'] or 0.0), 2)
        u_mark = vl['u_floor'] if vl.get('u_floor') is not None else vl['u']
        v_mark = vl['v_floor'] if vl.get('v_floor') is not None else vl.get('v_tip', 0.0)
        vx, vy = blade_scan.project_to_image(calib, pos, u_mark, v_mark)
        result = {
            'valley_id': f"{vl.get('between')} ({mv['done_count'] + 1}/{mv['total']})",
            'x_mm': x_mm, 'y_mm': y_mm, 'depth_x_mm': depth,
            'valley_x_px': int(round(float(vx))), 'valley_y_px': int(round(float(vy))),
            'grinder_tip_x_px': int(tip[0]), 'grinder_tip_y_px': int(tip[1]),
            'num_teeth': len(plan['teeth']),
            'distance_mm': round(float(math.hypot(x_mm, y_mm)), 2),
            'status': 1, 'all_valleys': [], 'sine_fit': False,
            'method': 'plan', 'plan_index': mv['index'], 'plan_total': mv['total'],
            'plan_remaining': mv['remaining'],
            'removal_mm': None if mv['removal_mm'] is None else round(mv['removal_mm'], 3),
            'flags': vl.get('flags', []),
            'offset_mm': vl.get('offset_mm', 0.0),
            'robot_pos': {'x': blk['pos_x'], 'y': blk['pos_y'], 'seq': blk['pos_seq']},
        }
        if mv.get('target_mm') is not None:                # multi-pass: this valley's depth for this pass
            r = mc.write_depth_quiet(mv['target_mm'])
            if r is None or r.isError():
                return {'kind': 'error', 'message': 'Plan: failed to write the pass depth (REG 131)'}
            result['target_mm'] = round(float(mv['target_mm']), 2)
        r = mc.write_detection(x_mm=x_mm, y_mm=y_mm, status=1, depth_mm=depth)
        if r is None or r.isError():
            return {'kind': 'error', 'message': 'Plan: failed to write to robot'}

        # Live overlay: plan tips/valleys projected into the current frame.
        try:
            with camera_lock:
                hw = None if last_frame is None else last_frame.shape[:2]
            if hw:
                tu = [t['u'] for t in plan['teeth'] if t.get('v') is not None]
                tv = [t['v'] for t in plan['teeth'] if t.get('v') is not None]
                fu = [v['u_floor'] for v in plan['valleys'] if v.get('v_floor') is not None]
                fv = [v['v_floor'] for v in plan['valleys'] if v.get('v_floor') is not None]
                ax, ay = blade_scan.project_to_image(calib, pos, tu, tv)
                bx, by = blade_scan.project_to_image(calib, pos, fu, fv)
                inside = lambda x, y: 0 <= x < hw[1] and 0 <= y < hw[0]
                last_overlay_pts = {
                    'apexes': [(int(x), int(y)) for x, y in zip(ax, ay) if inside(x, y)],
                    'valleys': [(int(x), int(y)) for x, y in zip(bx, by) if inside(x, y)]}
        except Exception:
            pass
        last_detection_result = result
        with scan_lock:
            scan_state['issued'] += 1
            scan_state['last_move'] = {'valley': vl.get('between'), 'x_mm': x_mm, 'y_mm': y_mm,
                                       'depth_mm': depth, 'removal_mm': result['removal_mm'],
                                       'index': mv['index'], 'done': mv['done_count'],
                                       'total': mv['total'], 't': time.strftime('%H:%M:%S')}
            scan_state['message'] = (f"Plan valley {vl.get('between')} "
                                     f"({mv['done_count'] + 1}/{mv['total']})")
        _off = vl.get('offset_mm') or 0.0
        print(f"📐 Plan move: valley {vl.get('between')} X={x_mm:.2f} Y={y_mm:.2f} "
              f"depth={depth:.2f}" + (f" → {mv['target_mm']:.2f}" if mv.get('target_mm') is not None else '')
              + f" (robot at X={pos[0]:.2f} Y={pos[1]:.2f})"
              + (f" | spacing offset {_off:+.3f} mm" if _off else ""))
        return {'kind': 'move', 'result': result, 'message': f"Plan valley {vl.get('between')} sent"}
    except Exception as e:
        import traceback; traceback.print_exc()
        return {'kind': 'error', 'message': f'Plan error: {e}'}


def _send_plan_move():
    """/api/detection/send_auto while a plan is active (manual / diagnostic use)."""
    if plan_driver_busy():
        return jsonify({'success': False, 'message': 'The PC is driving the cuts from the plan — '
                                                     'manual moves are blocked while grinding'}), 409
    r = _plan_issue()
    if r['kind'] == 'move':
        return jsonify({'success': True, 'detection': r['result'], 'message': r['message']})
    if r['kind'] == 'done':
        return jsonify({'success': False, 'plan_complete': True, 'message': r['message']})
    return jsonify({'success': False, 'message': r['message']}), 409


def _plan_summary():
    p = scan_plan
    if not p:
        return None
    sel = _selection_counts(p)
    keys = ('ok', 'message', 'pitch_mm', 'pitch_nominal_mm', 'pitch_quality', 'stats',
            'warnings', 'target_depth_mm', 'coverage', 'frames', 'refine', 'grinder_id',
            'created', 'calib', 'depth_mode', 'auto_target', 'v', 'v_half',
            'locate', 'len1_mm', 'angle_half1_deg', 'angle_half2_deg', 'angle_mean_deg', 'passes')
    return dict({k: p.get(k) for k in keys}, selection=sel)


@app.route('/api/scan/status', methods=['GET'])
def scan_status():
    with scan_lock:
        st = dict(scan_state)
    return jsonify({'success': True, **st, 'robot_pos': dict(robot_pos),
                    'plan_active': _plan_active(), 'plan': _plan_summary(),
                    'settings': _effective_scan_settings(),
                    'calibrations': calib_store.as_dict()})


_scan_live_cache = {'key': None, 'data': None}


@app.route('/api/scan/live', methods=['GET'])
def scan_live_route():
    """
    Raw scan data for the dashboard's live view: every stop's edge in blade mm,
    the merged profile, and the periodicity spectrum (why a fit has low
    coherence, and which tooth period the camera actually sees).
    """
    sess = scan_session
    if sess is None:
        return jsonify({'success': False, 'message': 'No scan data yet'})
    key = (id(sess), len(sess.frames), scan_plan.get('created') if scan_plan else None)
    if _scan_live_cache['key'] == key:
        return jsonify(_scan_live_cache['data'])
    try:
        stops = []
        for f in sess.frames:
            if f['u'].size:
                pu, pv = blade_scan.profile_for_plot(f['u'], f['v'], 500)
            else:
                pu, pv = [], []
            stops.append({'seq': f['seq'], 'x': round(f['pos'][0], 3), 'y': round(f['pos'][1], 3),
                          'rows': int(f['x_px'].size), 'note': f['note'], 'u': pu, 'v': pv})
        merged, spec = None, None
        prof = sess.merged_profile()
        if prof is not None:
            mu, mv = blade_scan.profile_for_plot(prof['U'], prof['V'], 3000)
            merged = {'u': mu, 'v': mv, 'coverage': round(float(np.isfinite(prof['V']).mean()), 4)}
            sp = blade_scan.periodicity_spectrum(prof['U'], prof['V'])
            if sp is not None:
                det, det_c, _ = blade_scan.detect_pitch(prof['U'], prof['V'])
                spec = {'period_mm': [round(float(x), 4) for x in sp['period_mm']],
                        'coherence': [round(float(x), 4) for x in sp['coherence']],
                        'detected_mm': det, 'detected_c': round(det_c, 3)}
        data = {'success': True, 'phase': scan_state.get('phase'),
                'configured_pitch_mm': _configured_pitch(),
                'used_pitch_mm': (scan_plan or {}).get('pitch_nominal_mm'),
                'plan_ok': bool(scan_plan and scan_plan.get('ok')),
                'plan_message': (scan_plan or {}).get('message'),
                'geometry': sess.geom, 'calib': _asdict(sess.calib),
                'stops': stops, 'merged': merged, 'spectrum': spec}
        _scan_live_cache.update({'key': key, 'data': data})
        return jsonify(data)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'success': False, 'message': str(e)}), 500


def _selection_counts(p):
    vs = (p or {}).get('valleys') or []
    grindable = [v for v in vs if v.get('grind')]
    return {'grindable': len(grindable), 'selected': sum(1 for v in grindable if v.get('selected', True)),
            'this_pass': sum(1 for v in vs if blade_scan.in_pass(v, p)) if (p or {}).get('passes') else None,
            'review': scan_state.get('phase') == 'review', 'rev': int((p or {}).get('sel_rev', 0))}


def _valleys_passed(plan):
    """Indices of valleys the robot has already moved past on this blade (locked)."""
    if scan_state.get('phase') not in ('grinding',) or not plan.get('calib'):
        return set()
    tip = get_current_grinder_tip()
    blk = modbus_client.read_scan_block() if (modbus_client and modbus_client.connected) else None
    if not tip or not blk or not blk.get('pos_seq'):
        return set()
    Ga = float(blade_scan.CameraCalib(**plan['calib']).img_to_cam(tip[0], tip[1])[0])
    lim = blk['pos_x'] + blade_scan.PLAN_MIN_ADVANCE_FRAC * plan['pitch_mm']
    return {v['i'] for v in plan['valleys'] if Ga - v['u'] < lim}


@app.route('/api/scan/selection', methods=['POST'])
def scan_selection_route():
    """Which valleys to grind. Body: {"selected": [valley index, ...]} = exactly these.
    Allowed while the plan is ready / held for review / grinding; valleys the robot
    has already passed cannot be changed."""
    p = scan_plan
    if not (p and p.get('ok') and p.get('valleys')) or p.get('locate'):
        return jsonify({'success': False, 'message': 'No grinding plan to select from'}), 400
    if scan_state.get('phase') not in ('ready', 'review', 'grinding'):
        return jsonify({'success': False, 'message': f"Plan is {scan_state.get('phase')} — nothing left to select"}), 409
    data = request.json or {}
    want = data.get('selected')
    if not isinstance(want, list):
        return jsonify({'success': False, 'message': 'selected must be a list of valley numbers'}), 400
    want = {int(i) for i in want}
    passed = _valleys_passed(p)
    changed = 0
    with scan_lock:
        for v in p['valleys']:
            if not v.get('grind') or v['i'] in passed:
                continue
            new = v['i'] in want
            if bool(v.get('selected', True)) != new:
                v['selected'] = new
                changed += 1
        if changed:
            p['sel_rev'] = int(p.get('sel_rev', 0)) + 1     # other screens reload the plan when this moves
    sel = _selection_counts(p)
    msg = f"{sel['selected']} of {sel['grindable']} valleys selected"
    if passed:
        msg += f" ({len(passed)} already passed — locked)"
    print(f"☑ Valley selection: {msg}")
    return jsonify({'success': True, 'message': msg, 'changed': changed, 'selection': sel})


@app.route('/api/scan/review', methods=['POST'])
def scan_review_route():
    """Release a plan held for review: {"action": "grind"} or {"action": "cancel"}."""
    action = (request.json or {}).get('action')
    if scan_state.get('phase') != 'review':
        return jsonify({'success': False, 'message': 'No plan is waiting for review'}), 409
    mc = modbus_client
    if not (mc and mc.connected):
        return jsonify({'success': False, 'message': 'Not connected to the robot'}), 400
    if action == 'grind':
        sel = _selection_counts(scan_plan)
        if sel['selected'] == 0:
            return jsonify({'success': False, 'message': 'No valleys selected — select some, or CANCEL'}), 400
        mc.write_scan_result(_SC.SCAN_RESULT_OK)
        with scan_lock:
            scan_state.update({'phase': 'ready', 'message': f"Grinding {sel['selected']} of "
                                                            f"{sel['grindable']} selected valleys"})
        print(f"▶ Review done — grinding {sel['selected']} of {sel['grindable']} valleys")
        return jsonify({'success': True, 'message': f"Grinding {sel['selected']} of {sel['grindable']} valleys"})
    if action == 'cancel':
        mc.write_scan_result(_SC.SCAN_RESULT_FAIL)
        with scan_lock:
            scan_state.update({'phase': 'stopped', 'message': 'Cancelled at review — blade returned unground'})
        print("✕ Review cancelled — blade returned unground")
        return jsonify({'success': True, 'message': 'Cancelled — the robot returns the blade unground'})
    return jsonify({'success': False, 'message': "action must be 'grind' or 'cancel'"}), 400


@app.route('/api/scan/plan', methods=['GET'])
def scan_plan_route():
    p = scan_plan
    if not p:
        return jsonify({'success': False, 'message': 'No scan yet'})
    out = {k: v for k, v in p.items() if k != 'scan_log'}
    try:   # grinder position on the blade axis at the scan start (plot axis = mm to grinder)
        gpx = p.get('grinder_px') or get_current_grinder_tip()
        if gpx and p.get('calib'):
            out['grinder_a'] = float(blade_scan.CameraCalib(**p['calib']).img_to_cam(gpx[0], gpx[1])[0])
    except Exception:
        pass
    # mark valleys the robot has already passed (for the progress plot)
    try:
        tip = get_current_grinder_tip()
        if p.get('ok') and tip and robot_pos.get('x') is not None and \
                scan_state['phase'] in ('grinding', 'complete', 'finished'):
            calib = blade_scan.CameraCalib(**p['calib'])
            Ga = float(calib.img_to_cam(tip[0], tip[1])[0])
            lim = robot_pos['x'] + blade_scan.PLAN_MIN_ADVANCE_FRAC * p['pitch_mm']
            out['valleys'] = [dict(v, passed=bool(Ga - v['u'] < lim),
                                   done=bool(blade_scan.in_pass(v, p) and Ga - v['u'] < lim))
                              for v in p['valleys']]
    except Exception:
        pass
    out['profile'] = scan_profile_plot
    return jsonify({'success': True, 'plan': out})


@app.route('/api/scan/settings', methods=['GET', 'POST'])
def scan_settings_route():
    if request.method == 'POST':
        data = request.json or {}
        try:
            for k in ('enabled', 'use_plan'):
                if k in data:
                    scan_settings[k] = bool(data[k])
            for k in ('step_mm', 'length_mm', 'pre_mm'):
                if k in data:
                    v = float(data[k] or 0)
                    if v < 0:
                        raise ValueError(f'{k} must be >= 0 (0 = auto)')
                    scan_settings[k] = v
            if scan_settings['step_mm'] and not (0.5 <= scan_settings['step_mm'] <= 20):
                raise ValueError('step must be 0.5-20 mm (0 = auto)')
            if 'depth_mode' in data:
                if data['depth_mode'] not in ('fixed', 'auto'):
                    raise ValueError("depth_mode must be 'fixed' or 'auto'")
                scan_settings['depth_mode'] = data['depth_mode']
            if 'min_cut_mm' in data:
                v = float(data['min_cut_mm'])
                if not (0.0 <= v <= 1.0):
                    raise ValueError('min cut must be 0-1 mm')
                scan_settings['min_cut_mm'] = v
            if 'valley_offsets' in data:
                scan_settings['valley_offsets'] = bool(data['valley_offsets'])
            if 'review_before_grind' in data:
                scan_settings['review_before_grind'] = bool(data['review_before_grind'])
            if 'offset_min_mm' in data:
                v = float(data['offset_min_mm'])
                if not (0.005 <= v <= 0.5):
                    raise ValueError('min spacing offset must be 0.005-0.5 mm')
                scan_settings['offset_min_mm'] = v
            if 'max_depth_mm' in data:
                v = float(data['max_depth_mm'] or 0)
                if v < 0:
                    raise ValueError('max depth must be >= 0 (0 = no limit)')
                scan_settings['max_depth_mm'] = v
        except (TypeError, ValueError) as e:
            return jsonify({'success': False, 'message': str(e)}), 400
        _save_scan_settings()
        try:
            eff = _push_scan_settings()
        except Exception as e:
            return jsonify({'success': False, 'message': f'saved, but robot write failed: {e}'}), 500
        written = bool(modbus_client and modbus_client.connected)
        return jsonify({'success': True, 'settings': eff,
                        'message': ('Scan settings written to REG 160-163' if written
                                    else 'Scan settings saved (robot not connected)')})
    return jsonify({'success': True, 'settings': _effective_scan_settings()})


CUT_KEYS = ('cut_mode', 'plunge_vel_mm_s', 'plunge_dwell_s', 'plunge_z_mm',
            'sweep_up_vel_mm_s', 'sweep_down_vel_mm_s', 'spark_vel_mm_s')
CUT_DEFAULTS = {'cut_mode': 'sweep', 'plunge_vel_mm_s': 0.5, 'plunge_dwell_s': 1.0,
                'plunge_z_mm': 0.0, 'sweep_up_vel_mm_s': 3.0, 'sweep_down_vel_mm_s': 5.0,
                'spark_vel_mm_s': 10.0}
SWEEP_VEL_RANGE = (0.2, 50.0)     # the robot clamps to the same range


def _cut_desc(c):
    if c['cut_mode'] == 'direct':
        return (f"Direct in — feed {c['plunge_vel_mm_s']:.2f} mm/s, dwell {c['plunge_dwell_s']:.1f} s, "
                f"height {c['plunge_z_mm']:+.2f} mm")
    return (f"Up & down — up {c['sweep_up_vel_mm_s']:.2f}, down {c['sweep_down_vel_mm_s']:.2f}, "
            f"spark-out {c['spark_vel_mm_s']:.2f} mm/s")


@app.route('/api/cut/settings', methods=['GET', 'POST'])
def cut_settings_route():
    """Cutting motion. Written to REG 175-181 at once; the robot reads them at the
    start of every cut, so a change (even mid-blade) applies from the next valley.
    POST may carry only the keys that changed (the dashboard's live speed sliders
    send one value at a time); the rest keep their current setting."""
    cur = {k: scan_settings.get(k, CUT_DEFAULTS[k]) for k in CUT_KEYS}
    if request.method == 'POST':
        data = request.json or {}
        new = dict(cur)
        try:
            for k in CUT_KEYS:
                if k in data and data[k] is not None:
                    new[k] = data[k] if k == 'cut_mode' else float(data[k])
            if new['cut_mode'] not in ('sweep', 'direct'):
                raise ValueError("cut_mode must be 'sweep' or 'direct'")
            if not (0.05 <= new['plunge_vel_mm_s'] <= 10.0):
                raise ValueError('feed speed must be 0.05-10 mm/s')
            if not (0.0 <= new['plunge_dwell_s'] <= 10.0):
                raise ValueError('dwell must be 0-10 s')
            if not (-5.0 <= new['plunge_z_mm'] <= 5.0):
                raise ValueError('height on the wheel must be -5 to +5 mm')
            lo, hi = SWEEP_VEL_RANGE
            for k, name in (('sweep_up_vel_mm_s', 'up stroke'), ('sweep_down_vel_mm_s', 'down stroke'),
                            ('spark_vel_mm_s', 'spark-out')):
                if not (lo <= new[k] <= hi):
                    raise ValueError(f'{name} speed must be {lo:g}-{hi:g} mm/s')
        except (TypeError, ValueError) as e:
            return jsonify({'success': False, 'message': str(e)}), 400
        changed = [k for k in CUT_KEYS if new[k] != cur[k]]
        scan_settings.update(new)
        _save_scan_settings()
        in_pass = bool(scan_plan and scan_plan.get('passes') and
                       scan_state.get('phase') in ('review', 'ready', 'grinding'))
        if in_pass:     # a multi-pass blade uses each pass's own motion: keep it until the blade is done
            return jsonify({'success': True, **new, 'changed': changed, 'written': False,
                            'cut_used': dict(cut_used),
                            'message': f'{_cut_desc(new)} — saved; this blade is being ground in passes '
                                       f'with their own speeds, so it applies to single-pass blades'})
        try:
            _push_cut_settings()
        except Exception as e:
            return jsonify({'success': False, 'message': f'saved, but robot write failed: {e}'}), 500
        written = bool(modbus_client and modbus_client.connected)
        desc = _cut_desc(new)
        return jsonify({'success': True, **new, 'changed': changed, 'written': written,
                        'cut_used': dict(cut_used),
                        'message': (f'{desc} — written to REG 175-181, applies from the next cut'
                                    if written else f'{desc} — saved (robot not connected)')})
    return jsonify({'success': True, **cur, 'cut_used': dict(cut_used)})


PASS_LIMITS = {'n': (2, 6), 'cut_mm': (0.01, 2.0)}


def _check_pass(c, i):
    """One pass from the dashboard -> clean dict (same limits as Cutting motion)."""
    d = {k: c.get(k, CUT_DEFAULTS[k]) for k in CUT_KEYS}
    d['cut_mm'] = float(c.get('cut_mm', 0))
    for k in CUT_KEYS:
        if k != 'cut_mode':
            d[k] = float(d[k])
    lo, hi = PASS_LIMITS['cut_mm']
    if not (lo <= d['cut_mm'] <= hi):
        raise ValueError(f'pass {i}: depth of cut must be {lo:g}-{hi:g} mm')
    if d['cut_mode'] not in ('sweep', 'direct'):
        raise ValueError(f"pass {i}: mode must be 'sweep' or 'direct'")
    if not (0.05 <= d['plunge_vel_mm_s'] <= 10.0):
        raise ValueError(f'pass {i}: feed speed must be 0.05-10 mm/s')
    if not (0.0 <= d['plunge_dwell_s'] <= 10.0):
        raise ValueError(f'pass {i}: dwell must be 0-10 s')
    if not (-5.0 <= d['plunge_z_mm'] <= 5.0):
        raise ValueError(f'pass {i}: height on the wheel must be -5 to +5 mm')
    lo, hi = SWEEP_VEL_RANGE
    for k, name in (('sweep_up_vel_mm_s', 'up stroke'), ('sweep_down_vel_mm_s', 'down stroke'),
                    ('spark_vel_mm_s', 'spark-out')):
        if not (lo <= d[k] <= hi):
            raise ValueError(f'pass {i}: {name} speed must be {lo:g}-{hi:g} mm/s')
    return d


@app.route('/api/cut/passes', methods=['GET', 'POST'])
def cut_passes_route():
    """Multiple passes per blade. Body: {"enabled": bool, "passes": [{cut_mm, cut_mode,
    plunge_vel_mm_s, plunge_dwell_s, plunge_z_mm, sweep_up_vel_mm_s, sweep_down_vel_mm_s,
    spark_vel_mm_s}, ...]}. Applies from the next blade (a blade already being ground
    keeps the passes it started with)."""
    if request.method == 'POST':
        data = request.json or {}
        try:
            en = bool(data.get('enabled', scan_settings.get('multi_pass')))
            raw = data.get('passes', scan_settings.get('passes') or [])
            if not isinstance(raw, list):
                raise ValueError('passes must be a list')
            lo, hi = PASS_LIMITS['n']
            if en and not (lo <= len(raw) <= hi):
                raise ValueError(f'use {lo}-{hi} passes (one pass = turn multiple passes off)')
            if len(raw) > hi:
                raise ValueError(f'at most {hi} passes')
            clean = [_check_pass(c or {}, i + 1) for i, c in enumerate(raw)]
        except (TypeError, ValueError) as e:
            return jsonify({'success': False, 'message': str(e)}), 400
        scan_settings['multi_pass'] = en
        scan_settings['passes'] = clean
        _save_scan_settings()
        tot = sum(c['cut_mm'] for c in clean)
        parts = ' + '.join('%.2f' % c['cut_mm'] for c in clean)
        msg = (f"{len(clean)} passes ({parts} = {tot:.2f} mm) — from the next blade" if en
               else 'Multiple passes off — one pass with the Cutting motion settings')
        print(f"🔁 {msg}")
        return jsonify({'success': True, 'message': msg, 'enabled': en, 'passes': clean})
    return jsonify({'success': True, 'enabled': bool(scan_settings.get('multi_pass')),
                    'passes': scan_settings.get('passes') or [],
                    'state': {str(k): {kk: v.get(kk) for kk in ('final_target', 'k', 'next_k', 'repeat', 'history')}
                              for k, v in pass_state.items()}})


@app.route('/api/scan/calibration', methods=['GET', 'POST'])
def scan_calibration_route():
    if request.method == 'POST':
        data = request.json or {}
        gid = int(data.get('grinder_id', current_grinder_id))
        try:
            c = calib_store.set(gid, data.get('px_per_mm'), data.get('angle_deg'),
                                data.get('flip_lateral'))
        except (TypeError, ValueError) as e:
            return jsonify({'success': False, 'message': str(e)}), 400
        try:
            _push_scan_settings()        # auto step/pre depend on px/mm
        except Exception:
            pass
        return jsonify({'success': True, 'grinder_id': gid, 'calibration': _asdict(c),
                        'message': f'Grinder {gid}: {c.px_per_mm:.4f} px/mm, '
                                   f'{c.angle_deg:.4f}°, flip={c.flip_lateral}'})
    return jsonify({'success': True, 'current_grinder_id': current_grinder_id,
                    'calibrations': calib_store.as_dict(),
                    'current': _asdict(calib_store.get(current_grinder_id))})


# ── Camera angle from the 5-hole target plate (blade_angle.py) ─────────────────
# The dashboard's 🎯 button: measure the plate on the CURRENT camera frames with
# blade_angle.py's own detection (frames are already rotated ccw90 by the capture
# thread, exactly like blade_angle.FRAME_ROTATION), and write the camera angle of
# the current grinder's calibration.
#
# Conventions:
#   blade_angle  : plate angle phi = direction of the plate's +X axis (handle -> tip)
#                  on screen, counter-clockwise, 0 = pointing right (image y UP)
#   calibration  : angle_deg t = direction robot +X (along the blade, REG 134)
#                  moves on screen, image y DOWN: robot +X = (sin t, cos t),
#                  0 = straight down, also counter-clockwise on screen
#   so with the plate's +X along robot +X:  t = phi + 90
# The plate can be mounted another way: 'plate_mount' says which plate axis points
# along robot +X ('+X', '-X', '+Y', '-Y'); a +/-Y mount uses the normal/mirrored
# view blade_angle detects. 'plate_offset_deg' adds a fixed correction.
try:
    import blade_angle as _plate
    _plate_import_error = None
except Exception as _e:                      # missing file / missing package: button reports it
    _plate, _plate_import_error = None, str(_e)
PLATE_FRAMES = 10                 # fresh frames averaged per measurement
PLATE_MAX_STD_DEG = 0.3           # frame-to-frame scatter above this: not applied
PLATE_MIN_FRAMES = 3
plate_last = {}                   # last result (for the dashboard pop-up)


def _plate_to_calib_angle(phi_deg, mirrored, mount='+X', offset_deg=0.0):
    a = math.radians(phi_deg)
    px = np.array([math.cos(a), math.sin(a)])                     # plate +X, image y up
    py = np.array([math.sin(a), -math.cos(a)]) if mirrored else np.array([-math.sin(a), math.cos(a)])
    ex = {'+X': px, '-X': -px, '+Y': py, '-Y': -py}[mount]        # robot +X on screen (y up)
    t = math.degrees(math.atan2(ex[0], -ex[1])) + float(offset_deg)
    return (t + 180.0) % 360.0 - 180.0


def _plate_measure(frames):
    """blade_angle.measure(), but frames are grouped by WHICH holes were used, not by
    the order they came out in. (The order follows hole size, and the five holes are
    the same size, so camera noise reshuffles it and measure() discarded most frames.)
    Returns (result, std_deg, n_frames) like measure(), or None."""
    dets = []
    for fr in frames:
        r, _bw = _plate.detect(fr)
        if r:
            dets.append(r)
    if not dets:
        return None
    groups = {}
    for r in dets:
        groups.setdefault((r['mirrored'], tuple(sorted(r['ids']))), []).append(r)
    key, rs = max(groups.items(), key=lambda kv: (len(kv[1]), len(kv[0][1])))
    A = np.mean([r['A'] for r in rs], axis=0)
    cov = np.mean([r['cov'] for r in rs], axis=0)
    out = _plate.analyse(A, cov, key[0])
    out.update({'mirrored': key[0], 'ids': list(key[1]),
                'err_mm': float(np.mean([r['err_mm'] for r in rs])),
                'centre': tuple(np.mean([r['centre'] for r in rs], axis=0))})
    std = float(np.std([_plate.wrap180(r['angle'] - out['angle']) for r in rs]))
    return out, std, len(rs)


def _plate_overlay_b64(frame, res_detect):
    import base64
    img = _plate.draw(frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), res_detect)
    h, w = img.shape[:2]
    if w > 900:
        img = cv2.resize(img, (900, int(h * 900 / w)))
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return ('data:image/jpeg;base64,' + base64.b64encode(buf.tobytes()).decode()) if ok else None


@app.route('/api/calibration/plate', methods=['GET'])
def plate_calibration_get():
    return jsonify({'success': True, 'mount': scan_settings.get('plate_mount', '+X'),
                    'offset_deg': float(scan_settings.get('plate_offset_deg', 0.0)),
                    'available': _plate is not None, 'import_error': _plate_import_error,
                    'last': {k: v for k, v in plate_last.items() if k != 'overlay'} or None})


@app.route('/api/calibration/plate', methods=['POST'])
def plate_calibration_run():
    """Measure the target plate on fresh frames; write the camera angle (and, on
    request, px/mm) of the CURRENT grinder. Body: {apply, apply_ppm, mount, offset_deg}."""
    global plate_last
    data = request.json or {}
    if _plate is None:
        return jsonify({'success': False, 'message': f'blade_angle.py could not be loaded: '
                                                     f'{_plate_import_error}'}), 500
    if 'mount' in data or 'offset_deg' in data:
        mount = str(data.get('mount', scan_settings.get('plate_mount', '+X')))
        if mount not in ('+X', '-X', '+Y', '-Y'):
            return jsonify({'success': False, 'message': f'bad mount {mount}'}), 400
        scan_settings['plate_mount'] = mount
        scan_settings['plate_offset_deg'] = float(data.get('offset_deg', scan_settings.get('plate_offset_deg', 0.0)))
        _save_scan_settings()
    mount = scan_settings.get('plate_mount', '+X')
    offset = float(scan_settings.get('plate_offset_deg', 0.0))
    apply = bool(data.get('apply', True))
    apply_ppm = bool(data.get('apply_ppm', False))
    if (apply or apply_ppm) and scan_state.get('robot_state') in (
            _SC.SCAN_STATE_SCANNING, _SC.SCAN_STATE_DONE, _SC.SCAN_STATE_GRINDING):
        return jsonify({'success': False, 'message': 'Robot is scanning/grinding — calibrate between blades'}), 409
    if not camera_active:
        return jsonify({'success': False, 'message': 'Camera is not running — start the camera first'}), 400
    gid = current_grinder_id
    frames = _grab_fresh_frames(PLATE_FRAMES, time.time(), timeout=PLATE_FRAMES / 5.0 + 3.0)
    if not frames:
        return jsonify({'success': False, 'message': 'No fresh camera frames'}), 500
    try:
        m = _plate_measure(frames)
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'success': False, 'message': f'plate detection error: {e}'}), 500
    det, _bw = _plate.detect(frames[-1])
    overlay = _plate_overlay_b64(frames[-1], det)
    if m is None:
        plate_last = {'ok': False, 't': time.time(), 'grinder_id': gid, 'overlay': overlay}
        return jsonify({'success': False, 'overlay': overlay,
                        'message': 'Target plate not found (or hole match ambiguous) — need at least 3 holes '
                                   'fully in view, in focus, plate darker than the holes'})
    res, std, n = m
    _o = calib_store.get(gid)                # a COPY: set() below changes the stored object in place
    old = blade_scan.CameraCalib(_o.px_per_mm, _o.angle_deg, _o.flip_lateral)
    new_angle = _plate_to_calib_angle(res['angle'], res['mirrored'], mount, offset)
    warnings = []
    if n < PLATE_MIN_FRAMES:
        warnings.append(f'plate found in only {n} of {len(frames)} frames')
    if std > PLATE_MAX_STD_DEG:
        warnings.append(f'angle scatters ±{std:.3f}° between frames (vibration? blur?)')
    tilt = max(res['hole_tilt'], res['pat_tilt'])
    if tilt > _plate.TILT_WARN_DEG:
        warnings.append(f'camera/plate tilted {tilt:.1f}° — consider squaring it up')
    if len(res['ids']) == 3:
        warnings.append('only 3 holes in view: no cross-check of the hole match')
    trustworthy = n >= PLATE_MIN_FRAMES and std <= PLATE_MAX_STD_DEG
    applied = []
    if trustworthy and (apply or apply_ppm):
        c = calib_store.set(gid, angle_deg=round(new_angle, 4) if apply else None,
                            px_per_mm=round(float(res['scale']), 4) if apply_ppm else None)
        applied = (['angle'] if apply else []) + (['px_per_mm'] if apply_ppm else [])
        try:
            _push_scan_settings()        # auto step/pre depend on px/mm
        except Exception:
            pass
        print(f"🎯 Plate calibration grinder {gid}: plate {res['angle']:.3f}° "
              f"({'mirrored' if res['mirrored'] else 'normal'}, mount {mount}) → camera angle "
              f"{old.angle_deg:.4f}° → {c.angle_deg:.4f}°"
              + (f", px/mm {old.px_per_mm:.4f} → {c.px_per_mm:.4f}" if apply_ppm else ''))
    elif apply or apply_ppm:
        warnings.insert(0, 'NOT applied — the measurement is not steady enough')
    out = {'ok': True, 't': time.time(), 'grinder_id': gid,
           'plate_angle_deg': round(res['angle'], 4), 'std_deg': round(std, 4), 'frames': n,
           'frames_grabbed': len(frames), 'holes': [_plate.HOLE_NAMES[i] for i in res['ids']],
           'mirrored': bool(res['mirrored']), 'fit_err_mm': round(res['err_mm'], 4),
           'scale_px_per_mm': round(float(res['scale']), 4),
           'tilt_holes_deg': round(res['hole_tilt'], 2), 'tilt_pattern_deg': round(res['pat_tilt'], 2),
           'mount': mount, 'offset_deg': offset, 'camera_angle_deg': round(new_angle, 4),
           'old': _asdict(old), 'new': _asdict(calib_store.get(gid)), 'applied': applied,
           'warnings': warnings}
    plate_last = dict(out, overlay=overlay)
    msg = (f"Grinder {gid}: camera angle {old.angle_deg:.3f}° → {new_angle:.3f}°" if 'angle' in applied
           else f"Grinder {gid}: plate measured, camera angle would be {new_angle:.3f}° (not applied)")
    return jsonify(dict(out, success=True, message=msg, overlay=overlay))


@app.route('/api/axis_map', methods=['GET', 'POST'])
def axis_map_route():
    """Per-grinder robot axis mapping for REG 134/135 and 168/169 (REG 171 to the robot)."""
    if request.method == 'POST':
        data = request.json or {}
        gid = int(data.get('grinder_id', current_grinder_id))
        if scan_state.get('robot_state') in (_SC.SCAN_STATE_SCANNING, _SC.SCAN_STATE_DONE,
                                             _SC.SCAN_STATE_GRINDING) and gid == current_grinder_id:
            return jsonify({'success': False,
                            'message': 'Robot is scanning/grinding — change the axis map between blades'}), 409
        m = _axis_map(gid)
        for k in ('swap_xy', 'invert_along', 'invert_lateral'):
            if k in data:
                m[k] = bool(data[k])
        axis_maps[gid] = m
        _save_axis_maps()
        written = False
        if gid == current_grinder_id and modbus_client and modbus_client.connected:
            modbus_client.axis_code_fn = _axis_code
            modbus_client.write_axis_map(_axis_code())
            written = True
        return jsonify({'success': True, 'grinder_id': gid, 'axis_map': m,
                        'code': _axis_code(gid), 'text': _axis_describe(gid),
                        'message': f'Grinder {gid}: {_axis_describe(gid)} (REG 171 = {_axis_code(gid)})'
                                   + ('' if written else ' — saved, written to the robot on next connect/config')})
    gid = int(request.args.get('grinder_id', current_grinder_id))
    return jsonify({'success': True, 'grinder_id': gid, 'axis_map': _axis_map(gid),
                    'code': _axis_code(gid), 'text': _axis_describe(gid)})


@app.route('/api/scan/clear', methods=['POST'])
def scan_clear_route():
    global scan_plan, scan_profile_plot
    with scan_lock:
        scan_plan = None
        scan_profile_plot = None
        scan_state.update({'phase': 'idle', 'message': 'Plan cleared — scan the blade again to grind it',
                           'issued': 0, 'last_move': None, 'crosscheck': None,
                           'warnings': []})
    return jsonify({'success': True, 'message': 'Plan cleared — scan the blade again to grind it'})


@app.route('/api/scan/refit', methods=['POST'])
def scan_refit_route():
    """Re-stitch + re-fit the last scan with the CURRENT calibration / pitch / depth."""
    global scan_plan, scan_profile_plot
    path = scan_state.get('saved')
    if not path or not _os.path.exists(path):
        return jsonify({'success': False, 'message': 'No saved scan to re-fit'}), 400
    if scan_state.get('robot_state') == _SC.SCAN_STATE_GRINDING and scan_state.get('issued'):
        return jsonify({'success': False,
                        'message': 'Grinding from this plan has started — cannot re-fit now'}), 409
    try:
        old_gid = scan_plan.get('grinder_id') if scan_plan else current_grinder_id
        sess = blade_scan.ScanSession.load(path, calib=calib_store.get(old_gid))
        prof = sess.merged_profile()
        v_half = int(sess.extra.get('v_half') or 0)
        vb = _v_fit_params(v_half, sess.calib, sess.grinder_px)
        plan = _plan_blade(prof['U'], prof['V'], frames=sess.frame_edges(), vblade=vb,
                           min_target_mm=_v_half1_target() if v_half == 2 else None)
        plan['v_half'] = v_half
        plan.update({'grinder_id': sess.grinder_id, 'calib': _asdict(sess.calib),
                     'grinder_px': list(sess.grinder_px), 'created': time.time(),
                     'frames': len(sess.frames), 'refine': sess.refine_stats(),
                     'coverage': round(float(np.isfinite(prof['V']).mean()), 4),
                     'geometry': sess.geom, 'refit_of': path})
        pu, pv = blade_scan.profile_for_plot(prof['U'], prof['V'])
        # keep the operator's valley picks when the re-fit finds the same valleys
        old = scan_plan or {}
        old_skip = [v['i'] for v in (old.get('valleys') or []) if v.get('grind') and v.get('selected', True) is False]
        if old_skip and plan.get('ok'):
            if len(old.get('valleys') or []) == len(plan['valleys']):
                for v in plan['valleys']:
                    if v['i'] in old_skip and v.get('grind'):
                        v['selected'] = False
            else:
                plan.setdefault('warnings', []).append(
                    f"Re-fit found {len(plan['valleys'])} valleys (was {len(old['valleys'])}) — "
                    f"the valley selection was reset to all; pick again")
        with scan_lock:
            scan_plan = plan
            scan_profile_plot = {'u': pu, 'v': pv}
            held = scan_state.get('phase') == 'review'
            scan_state.update({'message': 'Re-fit: ' + plan.get('message', ''),
                               'phase': 'review' if held else ('ready' if plan.get('ok') else 'failed'),
                               'warnings': plan.get('warnings', [])})
        return jsonify({'success': bool(plan.get('ok')), 'message': plan.get('message'),
                        'plan': _plan_summary()})
    except Exception as e:
        import traceback; traceback.print_exc()
        return jsonify({'success': False, 'message': str(e)}), 500



# ══ Robot program (DRL): start / stop the robot's program from the dashboard ═══
# Uses Doosan's PC library (DRFL) through drl_remote.py and sends modbus.drl from
# this folder, so the robot always runs the file next to this backend. Needs
# DRFLWin64.dll + PocoFoundation64.dll + PocoNet64.dll in a 'drfl' folder here
# (see drl_remote.py). Every POST below needs dashboard control, like the rest.
try:
    import drl_remote as _drl_mod
    _drl_import_error = None
except Exception as _e:
    _drl_mod, _drl_import_error = None, str(_e)
_drl = None
_drl_init_lock = Lock()
PROGRAM_FILE = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'modbus.drl')


def _drl_get():
    global _drl
    with _drl_init_lock:
        if _drl is None and _drl_mod is not None:
            _drl = _drl_mod.DrlRemote(here=_os.path.dirname(_os.path.abspath(__file__)))
        return _drl


def _program_ip(data=None):
    """Controller IP: as given, else the robot IP of the Modbus connection."""
    ip = (data or {}).get('ip')
    if not ip and modbus_client is not None:
        ip = getattr(modbus_client, 'host', None)
    return ip


def _workcell():
    """Tools + TCPs from the DART-Studio .rcm next to this backend (newest if several).
    Returns (workcell dict or None, message)."""
    import glob
    here = _os.path.dirname(_os.path.abspath(__file__))
    files = sorted(glob.glob(_os.path.join(here, '*.rcm')), key=_os.path.getmtime, reverse=True)
    if not files:
        return None, 'no .rcm file next to the backend (copy your DART-Studio project .rcm here)'
    try:
        import rcm_reader
        wc = rcm_reader.workcell(files[0])
        wc['file'] = _os.path.basename(files[0])
        return wc, None
    except Exception as e:
        return None, f'{_os.path.basename(files[0])}: {e}'


PROGRAM_SETTINGS_FILE = 'program_settings.json'


def _program_settings():
    try:
        with open(PROGRAM_SETTINGS_FILE) as f:
            return _json.load(f)
    except Exception:
        return {}


def _program_tool(wc):
    """Tool chosen on the dashboard; else the one ticked in DART-Studio; else None
    (the controller keeps its current tool)."""
    names = [t['name'] for t in (wc or {}).get('tools', [])]
    choice = _program_settings().get('tool')
    if choice in names:
        return choice
    for t in (wc or {}).get('tools', []):
        if t.get('selected'):
            return t['name']
    return None


@app.route('/api/program/settings', methods=['POST'])
def program_settings_save():
    """{"tool": name or ""}: the tool (payload) selected when the program starts."""
    data = request.json or {}
    st = _program_settings()
    st['tool'] = (data.get('tool') or '').strip() or None
    try:
        with open(PROGRAM_SETTINGS_FILE, 'w') as f:
            _json.dump(st, f, indent=2)
    except Exception as e:
        return jsonify({'success': False, 'message': f'could not save {PROGRAM_SETTINGS_FILE}: {e}'}), 500
    print(f"🔧 Robot program: tool at start = {st['tool'] or 'keep the controller tool'}")
    return jsonify({'success': True, 'tool': st['tool']})


def _program_tcp(text):
    """The TCP the program selects first (set_tcp("...")), used as the starting TCP."""
    import re as _re
    m = _re.search(r'set_tcp\(\s*["\']([^"\']+)["\']\s*\)', text)
    return m.group(1) if m else None


def _program_file_info():
    if not _os.path.isfile(PROGRAM_FILE):
        return {'file': _os.path.basename(PROGRAM_FILE), 'file_exists': False}
    return {'file': _os.path.basename(PROGRAM_FILE), 'file_exists': True,
            'file_modified': time.strftime('%Y-%m-%d %H:%M', time.localtime(_os.path.getmtime(PROGRAM_FILE)))}


@app.route('/api/program/status', methods=['GET'])
def program_status():
    d = _drl_get()
    if d is None:
        out = {'available': False, 'load_error': f'drl_remote.py not loaded: {_drl_import_error}'}
    else:
        out = d.status()
    out.update(_program_file_info())
    out['default_ip'] = _program_ip()
    wc, why = _workcell()
    tcp = _program_tcp(open(PROGRAM_FILE, encoding='utf-8', errors='replace').read()) if _os.path.isfile(PROGRAM_FILE) else None
    out['workcell'] = ({'file': wc['file'], 'model': wc.get('model'),
                        'tools': [{'name': t['name'], 'weight_kg': t['weight_kg']} for t in wc['tools']],
                        'tcps': [t['name'] for t in wc['tcps']], 'tcp': tcp,
                        'tool': _program_tool(wc)} if wc else None)
    out['workcell_error'] = why
    return jsonify(out)


def _program_ready():
    d = _drl_get()
    if d is None:
        return None, (jsonify({'success': False, 'message': f'drl_remote.py not loaded: {_drl_import_error}'}), 400)
    if not d.available:
        return None, (jsonify({'success': False, 'message': d.load_error}), 400)
    return d, None


@app.route('/api/program/run', methods=['POST'])
def program_run():
    """Start modbus.drl on the robot. Body: {"force": bool (take control without the
    pendant's approval), "ip": optional}. Can take up to ~20 s while the pendant
    operator accepts the control request."""
    d, err = _program_ready()
    if err:
        return err
    data = request.json or {}
    ip = _program_ip(data)
    if not ip:
        return jsonify({'success': False, 'message': 'connect to the robot first (its IP is used for the program too)'}), 400
    if not _os.path.isfile(PROGRAM_FILE):
        return jsonify({'success': False, 'message': f'{_os.path.basename(PROGRAM_FILE)} not found next to the backend'}), 400
    text, info = _drl_mod.prepare_program(PROGRAM_FILE)
    wc, why = _workcell()
    tcp = _program_tcp(text)
    if wc and tcp and tcp not in [t['name'] for t in wc['tcps']]:
        return jsonify({'success': False, 'message': f"{PROGRAM_FILE and _os.path.basename(PROGRAM_FILE)} uses TCP '{tcp}', "
                                                     f"which is not in {wc['file']}"}), 400
    tool = _program_tool(wc)
    print(f"▶ Robot program: starting {info['file']} ({info['lines']} lines, modified {info['modified']}) on {ip}"
          + (f" with {wc['file']} (TCP {tcp}, tool {tool or 'unchanged'})" if wc else f' — {why}')
          + (' — taking control without the pendant' if data.get('force') else ''))
    res = d.run(text, ip, info, force=bool(data.get('force')), workcell=wc, tcp=tcp if wc else None,
                tool=tool if wc else None)
    print(('✓ ' if res['success'] else '✗ ') + res['message'])
    return jsonify(res), (200 if res['success'] else 409)


def _program_simple(fn):
    d, err = _program_ready()
    if err:
        return err
    res = getattr(d, fn)()
    print(('✓ ' if res['success'] else '✗ ') + res['message'])
    return jsonify(res), (200 if res['success'] else 409)


@app.route('/api/program/stop', methods=['POST'])
def program_stop():
    return _program_simple('stop')


@app.route('/api/program/pause', methods=['POST'])
def program_pause():
    return _program_simple('pause')


@app.route('/api/program/resume', methods=['POST'])
def program_resume():
    return _program_simple('resume')


@app.route('/api/program/release', methods=['POST'])
def program_release():
    return _program_simple('release')

if __name__=='__main__':
    import logging
    logging.getLogger('werkzeug').setLevel(logging.ERROR)   # stop logging every request

    print("="*70)
    print("🤖 BLADE GRINDER CONTROL SYSTEM")
    print("   REG 134-136: Detection X/Y/Status")
    print("   REG 137-140: START / GRINDER_READY / GRIND_START / E-STOP")
    print("   REG 141:     TEETH_INSPECT  (Robot→PC, 1=record ON, 0=record OFF)")
    print("   REG 142:     ROBOT_ANGLE    (Robot→PC, ×10 signed degrees)")
    print("   REG 160-165: SCAN enable/step/length/pre/ACK/RESULT (PC→Robot)")
    print("   REG 166-170: SCAN_STATE / POS_SEQ / POS_X / POS_Y / POS_Z (Robot→PC)")
    print("   REG 171:     AXIS_MAP (PC→Robot, bit0 swap X/Y, bit1 -along, bit2 -lateral)")
    print("   REG 172-174: POS_X_HI / POS_Y_HI / POS_FORMAT (Robot→PC, 32-bit X/Y when 174 = 2)")
    print("   REG 175-181: CUT_MODE / PLUNGE_VEL / DWELL / Z / SWEEP UP / DOWN / SPARK (PC→Robot, read every cut)")
    print("   REG 194/195: PASS_NUM (Robot→PC) / PASS_MORE (PC→Robot) — multiple passes per blade")
    print("   REG 182-185: speeds the last cut used: UP / DOWN / SPARK / FEED (Robot→PC)")
    print(f"   Scan: {'ENABLED' if scan_settings.get('enabled') else 'disabled'} | "
          f"calibration file: camera_calibration.json "
          f"({len(calib_store.as_dict())} grinder(s) set)")
    print("="*70)

    # Warm up Spinnaker at startup so the slow one-time discovery happens
    # BEFORE the operator starts working — camera start/switch is then fast.
    try:
        _get_pyspin_system()
    except Exception as e:
        print(f"⚠ Spinnaker warm-up failed (camera will retry on first start): {e}")

    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)