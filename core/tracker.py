"""
Phase 2 & 3: Core Tracking, Pose Estimation, and AR Visualization
Real-time ArUco detection → 3D pose estimation → distance/angle calculation
→ AR overlay with green/red deviation guidance + 3D scene PiP.

Run standalone for testing: python track_markers.py
(The main UI app in surgical_app.py also imports start_tracking() from here.)
"""

import cv2
import numpy as np
import os
import time
from typing import Optional, Tuple

# DepthEstimator disabled: PyTorch 3.14 thread incompatibility on macOS
_DEPTH_AVAILABLE = False

# 3D scene visualization (pure OpenCV, no extra deps)
try:
    from core.renderer_3d import render_3d_view, embed_pip   # when run via main.py
except ImportError:
    from renderer_3d import render_3d_view, embed_pip         # when run standalone

# ── Configuration ──────────────────────────────────────────────────────────────
ARUCO_DICT_TYPE = cv2.aruco.DICT_4X4_50
MARKER_SIZE_CM = 6.0          # Physical size of printed marker side (cm) — adjust after printing!
BONE_MARKER_IDS = [1, 4, 5]   # Markers attached to bone/target
DRILL_MARKER_IDS = [2, 3]     # Markers attached to drill/tool (Left / Right)
TARGET_DEPTH_CM = 3.0         # Default target drilling depth (cm) — overridable from UI
DEVIATION_THRESHOLD_DEG = 5.0 # Alert threshold (degrees)

# Physical offsets (X, Y, Z in cm) of the TRUE target/tip relative to the MARKER CENTER
# X = right, Y = up, Z = out of surface
BONE_TARGET_OFFSET = (0.0, 0.0, 0.0)      # Base offset for Bone
DRILL_TIP_OFFSET_LEFT  = (3.0, 0.0, 0.0)  # ID 2: drill is on the left
DRILL_TIP_OFFSET_RIGHT = (-3.0, 0.0, 0.0) # ID 3: drill is on the right
# Root dir = parent of core/
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CALIBRATION_FILE = os.path.join(_ROOT, "calibration_data.npz")

# Colors (BGR)
COLOR_GREEN  = (0,   230, 60)
COLOR_RED    = (0,   50,  255)
COLOR_YELLOW = (0,   220, 255)
COLOR_WHITE  = (255, 255, 255)
COLOR_DARK   = (20,  20,  20)
COLOR_CYAN   = (255, 220, 0)

# ── Load calibration data ──────────────────────────────────────────────────────

def load_calibration() -> Tuple[np.ndarray, np.ndarray]:
    """Load camera matrix and distortion coefficients from file.
    Falls back to a generic web-cam estimate if file not found."""
    if os.path.exists(CALIBRATION_FILE):
        data = np.load(CALIBRATION_FILE)
        print("[✓] Loaded calibration data.")
        return data["camera_matrix"], data["dist_coefficients"]
    else:
        print("[!] calibration_data.npz not found — using estimated parameters.")
        print("    Run calibrate_camera.py for accurate measurements!")
        # Reasonable estimate for a 1280×720 laptop webcam
        fx = fy = 800.0
        cx, cy = 640.0, 360.0
        camera_matrix = np.array([[fx, 0, cx],
                                   [0, fy, cy],
                                   [0,  0,  1]], dtype=np.float64)
        dist_coefficients = np.zeros((5, 1), dtype=np.float64)
        return camera_matrix, dist_coefficients


# ── Math utilities ─────────────────────────────────────────────────────────────

def rotation_vector_to_matrix(rvec: np.ndarray) -> np.ndarray:
    """Convert Rodrigues rotation vector to 3×3 rotation matrix."""
    mat, _ = cv2.Rodrigues(rvec)
    return mat


def compute_distance_cm(tvec1: np.ndarray, tvec2: np.ndarray) -> float:
    """Euclidean distance between two translation vectors (in cm)."""
    return float(np.linalg.norm(tvec1.ravel() - tvec2.ravel()))


def compute_angle_deg(rvec_bone: np.ndarray, rvec_drill: np.ndarray, drill_id: int = 2) -> float:
    """
    Computes angular deviation between drill pointer direction and bone normal (Z-axis).
    """
    R_bone, _ = cv2.Rodrigues(rvec_bone)
    R_drill, _ = cv2.Rodrigues(rvec_drill)

    # The bone's normal vector is Z-axis (R_bone[:, 2])
    z_bone = R_bone[:, 2]

    # The drill's shaft direction is now along the X-axis due to side-mounting
    # For Left marker (ID 2): Tip is +X, so shaft points -X
    # For Right marker (ID 3): Tip is -X, so shaft points +X
    if drill_id == 2:
        z_drill = -R_drill[:, 0]
    else:
        z_drill = R_drill[:, 0]
        
    # Angle between the two Z-axes
    cos_angle = np.clip(np.dot(z_bone, z_drill) /
                        (np.linalg.norm(z_bone) * np.linalg.norm(z_drill)), -1.0, 1.0)
    angle_rad = np.arccos(cos_angle)
    return float(np.degrees(angle_rad))


def project_target_line(img: np.ndarray,
                         tvec_bone: np.ndarray,
                         rvec_bone: np.ndarray,
                         tvec_drill: np.ndarray,
                         camera_matrix: np.ndarray,
                         dist_coefficients: np.ndarray,
                         target_depth_cm: float,
                         color: tuple):
    """
    Draw the ideal trajectory line from the bone marker origin
    along its Z-axis by target_depth_cm, then draw a line to the drill.
    """
    # Ideal target point = bone origin + depth along bone's Z-axis
    target_end_point_3d = np.array([[0, 0, target_depth_cm]], dtype=np.float32).reshape(1, 1, 3)

    # Project ideal line end to 2D
    bone_origin_2d, _ = cv2.projectPoints(
        np.array([[0, 0, 0]], dtype=np.float32),
        rvec_bone, tvec_bone, camera_matrix, dist_coefficients)
    target_end_2d, _ = cv2.projectPoints(
        target_end_point_3d,
        rvec_bone, tvec_bone, camera_matrix, dist_coefficients)

    # Project drill marker origin
    drill_origin_2d, _ = cv2.projectPoints(
        np.array([[0, 0, 0]], dtype=np.float32),
        rvec_bone,  # use bone's rotation as base reference
        tvec_bone, camera_matrix, dist_coefficients)

    p1 = tuple(bone_origin_2d.ravel().astype(int))
    p2 = tuple(target_end_2d.ravel().astype(int))

    # Draw ideal trajectory (dashed line effect)
    draw_dashed_line(img, p1, p2, color, thickness=3, gap=8)

    # Draw line from bone center to drill center
    drill_projected, _ = cv2.projectPoints(
        tvec_drill.reshape(1, 1, 3).astype(np.float32),
        np.zeros((3, 1)), np.zeros((3, 1)),
        camera_matrix, dist_coefficients)

    try:
        drill_2d = tuple(drill_projected.ravel().astype(int))
        cv2.line(img, p1, drill_2d, color, 2, cv2.LINE_AA)
        # Draw drill tip indicator
        cv2.circle(img, drill_2d, 8, color, -1)
        cv2.circle(img, drill_2d, 12, COLOR_WHITE, 2)
    except Exception:
        pass


def draw_dashed_line(img: np.ndarray, p1: tuple, p2: tuple, color: tuple,
                      thickness: int = 2, gap: int = 10):
    """Draw a dashed line between two points."""
    x1, y1 = p1
    x2, y2 = p2
    dist = max(int(np.hypot(x2 - x1, y2 - y1)), 1)
    dx, dy = (x2 - x1) / dist, (y2 - y1) / dist
    draw = True
    for i in range(0, dist, gap // 2):
        if draw:
            sx = int(x1 + i * dx)
            sy = int(y1 + i * dy)
            ex = int(x1 + min(i + gap // 2, dist) * dx)
            ey = int(y1 + min(i + gap // 2, dist) * dy)
            cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
        draw = not draw


# ── HUD / Overlay drawing ──────────────────────────────────────────────────────

def draw_hud(frame: np.ndarray,
             distance_cm: Optional[float],
             angle_deg: Optional[float],
             target_depth_cm: float,
             tracking_active: bool,
             fps: float,
             tracking_lost: bool):
    """Render the heads-up display on the frame."""
    h, w = frame.shape[:2]

    # Semi-transparent HUD background
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (360, 200), COLOR_DARK, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Title
    cv2.putText(frame, "AI SURGICAL TRACKER", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_CYAN, 2, cv2.LINE_AA)

    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (270, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WHITE, 1, cv2.LINE_AA)

    # TRACKING LOST
    if tracking_lost:
        # Flashing red overlay
        danger_overlay = frame.copy()
        cv2.rectangle(danger_overlay, (0, 0), (w, h), (0, 0, 200), -1)
        cv2.addWeighted(danger_overlay, 0.25, frame, 0.75, 0, frame)
        text = "⚠  TRACKING LOST — STOP"
        fs = 1.2
        thickness = 3
        ts = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, fs, thickness)[0]
        tx = (w - ts[0]) // 2
        ty = h // 2
        cv2.putText(frame, text, (tx + 2, ty + 2),
                    cv2.FONT_HERSHEY_DUPLEX, fs, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(frame, text, (tx, ty),
                    cv2.FONT_HERSHEY_DUPLEX, fs, COLOR_RED, thickness, cv2.LINE_AA)
        return

    if not tracking_active:
        cv2.putText(frame, "Tracking paused — press Start", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_YELLOW, 1, cv2.LINE_AA)
        return

    if distance_cm is None or angle_deg is None:
        cv2.putText(frame, "Looking for markers...", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_YELLOW, 1, cv2.LINE_AA)
        return

    # Distance
    cv2.putText(frame, f"Distance : {distance_cm:6.1f} cm", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_WHITE, 1, cv2.LINE_AA)
    # Target depth
    cv2.putText(frame, f"Target   : {target_depth_cm:6.1f} cm", (20, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_WHITE, 1, cv2.LINE_AA)
    # Remaining depth
    remaining = max(target_depth_cm - distance_cm, 0.0)
    cv2.putText(frame, f"Remaining: {remaining:6.1f} cm", (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLOR_YELLOW, 1, cv2.LINE_AA)

    # Deviation angle with color
    if angle_deg <= DEVIATION_THRESHOLD_DEG:
        angle_color = COLOR_GREEN
        status_text = "ON TARGET ✓"
    else:
        angle_color = COLOR_RED
        status_text = f"DEV > {DEVIATION_THRESHOLD_DEG:.0f}°  ⚠"

    cv2.putText(frame, f"Deviation: {angle_deg:6.1f}°", (20, 165),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, angle_color, 2, cv2.LINE_AA)
    cv2.putText(frame, status_text, (20, 195),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, angle_color, 2, cv2.LINE_AA)

    # Bottom bar
    cv2.putText(frame, "Q=Quit  S=Screenshot", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)


# ── Main tracking loop ─────────────────────────────────────────────────────────

class TrackerState:
    """Shared mutable state between the tracker and the UI thread."""
    def __init__(self):
        self.running = False
        self.tracking_active = False
        self.target_depth_cm = TARGET_DEPTH_CM
        self.distance_cm: Optional[float] = None
        self.angle_deg: Optional[float] = None
        self.tracking_lost = False
        self.latest_frame: Optional[np.ndarray] = None
        self.fps = 0.0
        self.depth_mode: bool = False
        self.depth_distance_cm: Optional[float] = None
        # Raw pose data for 3D view - now supports multiple bones
        self.bones = {}  # dict: marker_id -> {"tvec": np.ndarray, "rvec": np.ndarray, "heat": float}
        self.tvec_drill: Optional[np.ndarray] = None
        self.rvec_drill: Optional[np.ndarray] = None


def _get_marker_center_px(corners_i) -> tuple:
    """Return (cx, cy) pixel center of a detected marker corner array."""
    c = corners_i[0]
    return (int(c[:, 0].mean()), int(c[:, 1].mean()))


def _draw_depth_badge(frame: np.ndarray, depth_mode: bool, depth_dist: Optional[float]):
    """Small badge in top-right corner showing Depth Anything v2 status."""
    h, w = frame.shape[:2]
    if depth_mode and depth_dist is not None:
        badge_color = (50, 200, 80)
        label = f"DA-v2 {depth_dist:.1f}cm"
    elif depth_mode:
        badge_color = (0, 180, 255)
        label = "DA-v2 loading..."
    else:
        badge_color = (80, 80, 80)
        label = "DA-v2 OFF"
    fs = 0.45
    ts = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0]
    rx = w - ts[0] - 14
    ry = 12
    cv2.rectangle(frame, (rx - 4, ry - 2), (rx + ts[0] + 4, ry + ts[1] + 4), (20, 20, 20), -1)
    cv2.putText(frame, label, (rx, ry + ts[1]),
                cv2.FONT_HERSHEY_SIMPLEX, fs, badge_color, 1, cv2.LINE_AA)


def start_tracking(state: TrackerState, camera_index: int = 0):
    """
    Main vision loop. Runs in its own thread.
    Updates state.latest_frame with the annotated frame each tick.
    Uses Depth Anything v2 (async) to refine distance measurement.
    """
    camera_matrix, dist_coefficients = load_calibration()
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_TYPE)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[✗] Could not open camera.")
        return

    # ── Start Depth Anything v2 async estimator ─────────────────────────────
    depth_est: Optional[DepthEstimator] = None
    if _DEPTH_AVAILABLE:
        depth_est = DepthEstimator(process_every_n_frames=6)
        depth_est.start()
        state.depth_mode = True
        print("[✓] Depth Anything v2 estimator started (background thread).")
    else:
        print("[!] Depth Anything v2 not available — using ArUco-only distance.")

    print("[✓] Camera opened. Tracking loop started.")
    prev_time = time.time()

    state.running = True
    screenshots_dir = os.path.join(_ROOT, "data", "screenshots")
    os.makedirs(screenshots_dir, exist_ok=True)

    while state.running:
        ret, frame = cap.read()
        if not ret:
            continue

        # FPS calculation
        now = time.time()
        state.fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # Feed frame to depth estimator (non-blocking)
        if depth_est is not None:
            depth_est.update_frame(frame)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

        detected_bones = []
        drill_found = False
        rvec_drill = tvec_drill_raw = tvec_drill_tip = drill_px = None
        drill_id = 2

        if ids is not None and state.tracking_active:
            ids_flat = ids.flatten()

            for i, marker_id in enumerate(ids_flat):
                rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                    [corners[i]], MARKER_SIZE_CM / 100.0, camera_matrix, dist_coefficients
                )
                rvec = rvecs[0]
                tvec = tvecs[0] * 100  # convert to cm

                # Draw 3D axes
                cv2.drawFrameAxes(frame, camera_matrix, dist_coefficients,
                                  rvec, tvec / 100, MARKER_SIZE_CM / 100.0 * 0.5)
                cv2.aruco.drawDetectedMarkers(frame, [corners[i]], np.array([[marker_id]]))

                # Label
                corner = corners[i][0]
                px = _get_marker_center_px(corners)
                cx = int(corner[:, 0].mean())
                cy = int(corner[:, 1].mean()) - 15
                label = "BONE" if marker_id in BONE_MARKER_IDS else "DRILL" if marker_id in DRILL_MARKER_IDS else f"ID{marker_id}"
                cv2.putText(frame, label, (cx - 20, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CYAN, 2, cv2.LINE_AA)

                if marker_id in BONE_MARKER_IDS:
                    rvec_bone = rvec
                    R_bone, _ = cv2.Rodrigues(rvec_bone)
                    off_bone = np.array(BONE_TARGET_OFFSET, float).reshape(3, 1)
                    t_raw = tvec.copy()
                    t_target = tvec + (R_bone @ off_bone).T
                    detected_bones.append({
                        'id': marker_id,
                        'rvec': rvec_bone,
                        'R': R_bone,
                        'tvec_raw': t_raw,
                        'tvec_target': t_target,
                        'px': (int(corner[:, 0].mean()), int(corner[:, 1].mean()))
                    })
                    
                elif marker_id in DRILL_MARKER_IDS:
                    if not drill_found: # Only take the first drill marker found
                        rvec_drill = rvec
                        R_drill, _ = cv2.Rodrigues(rvec_drill)
                        off = DRILL_TIP_OFFSET_LEFT if marker_id == 2 else DRILL_TIP_OFFSET_RIGHT
                        off_vec = np.array(off, float).reshape(3, 1)
                        tvec_drill_raw = tvec.copy()
                        tvec_drill_tip = tvec + (R_drill @ off_vec).T
                        drill_found = True
                        drill_id = marker_id
                        drill_px = (int(corner[:, 0].mean()), int(corner[:, 1].mean()))

        # Update state.bones with detected bones
        for b in detected_bones:
            marker_id = b['id']
            if marker_id not in state.bones:
                state.bones[marker_id] = {"tvec": b['tvec_raw'], "rvec": b['rvec'], "heat": 0.0}
            else:
                state.bones[marker_id]["tvec"] = b['tvec_raw']
                state.bones[marker_id]["rvec"] = b['rvec']
                # Heat is updated externally

        # Remove bones that are no longer detected
        detected_ids = {b['id'] for b in detected_bones}
        to_remove = [mid for mid in state.bones if mid not in detected_ids]
        for mid in to_remove:
            del state.bones[mid]

        # Compute metrics when both markers visible
        if detected_bones and drill_found and state.tracking_active:
            closest_bone = None
            min_dist = float('inf')
            best_bone_target = None
            
            for b in detected_bones:
                # Map drill tip into this bone's local space to find the closest edge on the marker square.
                diff_local = b['R'].T @ (tvec_drill_tip.T - b['tvec_raw'].T) # 3x1
                hs = MARKER_SIZE_CM / 2.0
                
                # Closest point on the bone marker boundary plane
                closest_x = np.clip(diff_local[0, 0], -hs, hs)
                closest_y = np.clip(diff_local[1, 0], -hs, hs)
                closest_z = 0.0 # Surface plane
                
                closest_local = np.array([[closest_x], [closest_y], [closest_z]])
                t_target = b['tvec_raw'] + (b['R'] @ closest_local).T
                
                dist = float(np.linalg.norm(tvec_drill_tip.ravel() - t_target.ravel()))
                if dist < min_dist:
                    min_dist = dist
                    best_bone_target = t_target
                    closest_bone = b

            # Store raw pose array explicitly for the 3D pipeline
            state.all_bones = detected_bones
            # Store primary target pose in state for AR axes and legacy logic
            
            # Use the closest bone as our absolute reference
            rvec_bone = closest_bone['rvec']
            tvec_bone_raw = closest_bone['tvec_raw']
            tvec_bone_target = best_bone_target
            R_bone = closest_bone['R']
            bone_px = closest_bone['px']

            state.tvec_bone  = tvec_bone_raw.copy()
            state.rvec_bone  = rvec_bone.copy()
            state.tvec_drill = tvec_drill_raw.copy()
            state.rvec_drill = rvec_drill.copy()
            state.tvec_bone_target = tvec_bone_target.copy()
            state.tvec_drill_tip = tvec_drill_tip.copy()
            state.drill_id = drill_id

            # ArUco-based distance (distance between true tip and true target)
            aruco_dist = min_dist
            state.angle_deg = compute_angle_deg(rvec_bone, rvec_drill, getattr(state, 'drill_id', 2))
            state.tracking_lost = False

            # ── Depth Anything v2 fused distance ────────────────────────────
            # Use ArUco Z of bone as absolute scale anchor → get drill depth
            depth_fused: Optional[float] = None
            if depth_est is not None and depth_est.is_ready() and bone_px and drill_px:
                bone_z_cm = float(tvec_bone.ravel()[2])   # ArUco absolute Z of bone
                drill_depth = depth_est.sample_depth_cm(
                    query_px=drill_px,
                    ref_px=bone_px,
                    ref_depth_cm=bone_z_cm
                )
                if drill_depth is not None:
                    # Recompute 3D distance using depth-corrected Z values
                    bone_z   = bone_z_cm
                    drill_z  = drill_depth
                    # XY still from ArUco tvec (reliable)
                    dx = float(tvec_bone.ravel()[0] - tvec_drill.ravel()[0])
                    dy = float(tvec_bone.ravel()[1] - tvec_drill.ravel()[1])
                    dz = bone_z - drill_z
                    depth_fused = float(np.sqrt(dx**2 + dy**2 + dz**2))
                    state.depth_distance_cm = depth_fused

            # Use depth-fused distance when available, fall back to ArUco
            state.distance_cm = depth_fused if depth_fused is not None else aruco_dist

            # Trajectory color
            traj_color = COLOR_GREEN if state.angle_deg <= DEVIATION_THRESHOLD_DEG else COLOR_RED
            try:
                # Map virtual trajectory from the actual target to the actual tip
                project_target_line(frame, tvec_bone_target / 100, rvec_bone,
                                    tvec_drill_tip / 100,
                                    camera_matrix, dist_coefficients,
                                    state.target_depth_cm / 100, traj_color)
            except Exception:
                pass

        elif state.tracking_active and ids is not None:
            state.tracking_lost = True
            state.distance_cm = None
            state.angle_deg = None
            # Do NOT clear tvec_bone or tvec_drill, so 3D scene freezes at last known state
        elif state.tracking_active and ids is None:
            state.tracking_lost = True
            state.distance_cm = None
            state.angle_deg = None
            # Do NOT clear tvec_bone or tvec_drill!
        else:
            state.tracking_lost = False

        _draw_depth_badge(frame, state.depth_mode,
                          state.depth_distance_cm if state.depth_mode else None)
        draw_hud(frame,
                 state.distance_cm, state.angle_deg,
                 state.target_depth_cm,
                 state.tracking_active, state.fps,
                 state.tracking_lost)

        # ── 3D Scene PiP ──────────────────────────────────────────────────────
        pip_frame = render_3d_view(
            bones=state.bones,
            tvec_drill=getattr(state, 'tvec_drill_tip', state.tvec_drill),
            rvec_drill=state.rvec_drill,
            target_depth_cm=state.target_depth_cm,
            angle_deg=state.angle_deg,
            distance_cm=state.distance_cm,
            width=380, height=480,
            drill_id=getattr(state, 'drill_id', 2),
        )
        state.pip_frame = pip_frame.copy()
        # embed_pip(frame, pip_frame, margin=12)

        state.latest_frame = frame.copy()

    if depth_est is not None:
        depth_est.stop()
    cap.release()
    print("[✓] Tracking loop stopped.")


# ── Standalone mode ────────────────────────────────────────────────────────────

def run_standalone():
    """Run the tracker in a plain OpenCV window (no Tkinter UI)."""
    state = TrackerState()
    state.tracking_active = True

    camera_matrix, dist_coefficients = load_calibration()
    aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_TYPE)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not cap.isOpened():
        print("[✗] Cannot open camera.")
        return

    screenshots_dir = os.path.join(_ROOT, "data", "screenshots")
    os.makedirs(screenshots_dir, exist_ok=True)

    print("Standalone tracker running. Press Q to quit, S for screenshot.")
    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)

        bone_found = drill_found = False
        rvec_bone = tvec_bone = rvec_drill = tvec_drill = None
        distance_cm = angle_deg = None
        tracking_lost = False

        if ids is not None:
            ids_flat = ids.flatten()
            for i, marker_id in enumerate(ids_flat):
                rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                    [corners[i]], MARKER_SIZE_CM / 100.0,
                    camera_matrix, dist_coefficients)
                rvec = rvecs[0]
                tvec = tvecs[0] * 100  # cm

                cv2.drawFrameAxes(frame, camera_matrix, dist_coefficients,
                                  rvec, tvec / 100, MARKER_SIZE_CM / 100.0 * 0.5)
                cv2.aruco.drawDetectedMarkers(frame, [corners[i]], np.array([[marker_id]]))

                corner = corners[i][0]
                cx = int(corner[:, 0].mean())
                cy = int(corner[:, 1].mean()) - 15
                if marker_id == BONE_MARKER_ID:
                    label, rvec_bone, tvec_bone, bone_found = "BONE", rvec, tvec, True
                elif marker_id in DRILL_MARKER_IDS:
                    if not drill_found:
                        label, rvec_drill, tvec_drill, drill_found = "DRILL", rvec, tvec, True
                else:
                    label = f"ID{marker_id}"
                cv2.putText(frame, label, (cx - 20, cy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_CYAN, 2, cv2.LINE_AA)

        if bone_found and drill_found:
            distance_cm = compute_distance_cm(tvec_bone, tvec_drill)
            angle_deg = compute_angle_deg(rvec_bone, rvec_drill)
            traj_color = COLOR_GREEN if angle_deg <= DEVIATION_THRESHOLD_DEG else COLOR_RED
            try:
                project_target_line(frame, tvec_bone / 100, rvec_bone,
                                    tvec_drill / 100,
                                    camera_matrix, dist_coefficients,
                                    state.target_depth_cm / 100, traj_color)
            except Exception:
                pass
        elif ids is None or (ids is not None and not (bone_found and drill_found)):
            tracking_lost = ids is not None or (ids is None)

        draw_hud(frame, distance_cm, angle_deg,
                 state.target_depth_cm, True, fps, tracking_lost)

        cv2.imshow("AI Surgical Tracker — Standalone", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('s'):
            ts = int(time.time())
            path = os.path.join(screenshots_dir, f"screenshot_{ts}.jpg")
            cv2.imwrite(path, frame)
            print(f"[✓] Screenshot saved: {path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_standalone()
