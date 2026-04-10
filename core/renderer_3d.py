"""
3D Scene Visualization — Pure OpenCV Orthographic Projection
Renders a live 3D view of the surgical scene (bone surface + drill + trajectory)
as a BGR numpy array. Embedded as picture-in-picture on the camera feed.

Key improvements:
  - Auto-scaling: drill always visible regardless of real-world distance
  - Auto-centering: view shifts to keep both objects in frame
  - Correct ArUco coordinate mapping → display frame
  - Clean minimal aesthetics
"""

import cv2
import numpy as np
from typing import Optional, Tuple

# ── View parameters ────────────────────────────────────────────────────────────
_ELEV_DEG = 30          # look down from this elevation
_AZIM_DEG = -40         # rotate around vertical axis

# ── Visual constants ───────────────────────────────────────────────────────────
_DEVIATION_THRESH = 5.0

def _heat_color(heat: float) -> tuple:
    """Interpolate color based on heat level: 0.0 brown, 0.5 yellow, 1.0 red."""
    heat = max(0.0, min(1.0, heat))
    if heat <= 0.5:
        t = heat / 0.5
        brown = np.array([22, 40, 65])
        yellow = np.array([0, 200, 255])
        color = brown + t * (yellow - brown)
    else:
        t = (heat - 0.5) / 0.5
        yellow = np.array([0, 200, 255])
        red = np.array([0, 0, 255])
        color = yellow + t * (red - yellow)
    return tuple(color.astype(int))

# Colors (BGR)
_BG        = (14, 18, 24)
_GRID      = (35, 45, 58)
_BONE_FILL = (22, 40, 65)
_BONE_EDGE = (130, 95, 45)
_IDEAL     = (0, 200, 90)
_ARROW     = (160, 170, 185)
_DOT_OK    = (0, 225, 80)
_DOT_BAD   = (35, 45, 255)
_CONNECT   = (45, 55, 72)
_AXIS_X    = (55,  55, 210)
_AXIS_Y    = (55, 190,  55)
_AXIS_Z    = (200, 70,  55)
_WHITE     = (220, 225, 230)
_MUTED     = (80, 92, 110)
_TITLE_BG  = (18, 24, 34)
_FOOTER_BG = (10, 14, 20)


import os

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS_DIR = os.path.join(_ROOT, "data", "models")

def _load_obj(filepath):
    verts, faces = [], []
    if not os.path.exists(filepath):
        return None, None
    with open(filepath, 'r') as f:
        for line in f:
            if line.startswith('v '):
                verts.append(list(map(float, line.split()[1:4])))
            elif line.startswith('f '):
                face = [int(v.split('/')[0]) - 1 for v in line.split()[1:]]
                faces.append(face)
    return np.array(verts), faces

_BONE_VERTS, _BONE_FACES = _load_obj(os.path.join(_MODELS_DIR, "bone.obj"))
_DRILL_VERTS, _DRILL_FACES = _load_obj(os.path.join(_MODELS_DIR, "drill.obj"))

_EMA_DRILL_DISP = None
_EMA_DRILL_ZAXIS = None

def _apply_ema(current, target, alpha=0.3):
    if target is None: return None
    if current is None: return target.copy()
    if np.linalg.norm(target - current) > 8.0:
        return target.copy() # snap on large jumps
    return current + (target - current) * alpha

def _rotation_between(v1, v2):
    v1 = np.asarray(v1, dtype=float).ravel()
    v2 = np.asarray(v2, dtype=float).ravel()
    v1 /= (np.linalg.norm(v1) + 1e-9)
    v2 /= (np.linalg.norm(v2) + 1e-9)
    axis = np.cross(v1, v2)
    s = np.linalg.norm(axis)
    c = np.dot(v1, v2)
    if s < 1e-6:
        return np.eye(3) if c > 0 else -np.eye(3)
    axis /= s
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + s * K + (1 - c) * (K @ K)

def _render_mesh(img, verts, faces, base_color, cx, cy, sc, V_local, tvec_disp, R_disp=None):
    if verts is None or faces is None: return
    verts_w = verts.copy()
    if R_disp is not None:
        verts_w = (R_disp @ verts_w.T).T
    verts_w = verts_w + np.asarray(tvec_disp)
    
    verts_cam = (V_local @ verts_w.T).T
    
    polys = []
    for face in faces:
        pts_cam = verts_cam[face]
        pts2d = []
        for c in pts_cam:
            pts2d.append([int(cx + c[0]*sc), int(cy - c[1]*sc)])
            
        z_depth = np.mean(pts_cam[:, 2])
        v0, v1, v2 = pts_cam[0], pts_cam[1], pts_cam[2]
        normal = np.cross(v1 - v0, v2 - v0)
        n_len = np.linalg.norm(normal)
        if n_len > 0: normal /= n_len
            
        polys.append({'depth': z_depth, 'pts2d': np.array(pts2d), 'normal': normal})
        
    # Sort faces by depth: larger Z drawn first (back to front depending on coord system)
    # We will try reverse=False (smaller Z drawn first? Let's check with standard OpenGL: -Z is into screen usually, but V @ points might be +Z into screen).
    # Since V applies math.cos(30) on Z, positive Z stays positive.
    # The viewer looks down the Z axis. Let's trace it.
    polys.sort(key=lambda x: x['depth'], reverse=False)

    light_dir = np.array([0.2, 0.8, -0.6])
    light_dir /= np.linalg.norm(light_dir)

    for p in polys:
        # Check if backface culling needed (normal dot camera < 0)
        # Since orthographic, camera vector is [0,0,1] or [0,0,-1]
        # We'll just draw everything sorted, but darken based on light.
        intensity = max(0.4, np.dot(p['normal'], light_dir))
        c_face = (int(base_color[0]*intensity), int(base_color[1]*intensity), int(base_color[2]*intensity))
        outline = (int(c_face[0]*0.5), int(c_face[1]*0.5), int(c_face[2]*0.5))
        cv2.fillPoly(img, [p['pts2d']], c_face)
        # cv2.polylines(img, [p['pts2d']], True, outline, 1, cv2.LINE_AA)

# ── View matrix & Projection ───────────────────────────────────────────────────

def _build_view_matrix(elev_deg: float, azim_deg: float) -> np.ndarray:
    e = np.radians(elev_deg)
    a = np.radians(azim_deg)
    Ry = np.array([[np.cos(a), 0, np.sin(a)],
                   [0,         1, 0         ],
                   [-np.sin(a),0, np.cos(a)]],  dtype=float)
    Rx = np.array([[1, 0,          0         ],
                   [0, np.cos(e), -np.sin(e) ],
                   [0, np.sin(e),  np.cos(e) ]], dtype=float)
    return Rx @ Ry


_CURRENT_AZIM = _AZIM_DEG


def _proj(p3, cx: float, cy: float, scale: float, V: np.ndarray) -> Tuple[int, int]:
    r = V @ np.asarray(p3, dtype=float)
    return (int(cx + r[0] * scale), int(cy - r[1] * scale))


def _dashed(img, p1, p2, color, thickness=1, gap=8):
    x1, y1 = p1; x2, y2 = p2
    d = max(int(np.hypot(x2-x1, y2-y1)), 1)
    dx, dy = (x2-x1)/d, (y2-y1)/d
    on = True
    for i in range(0, d, max(gap//2, 1)):
        if on:
            sx, sy = int(x1+i*dx), int(y1+i*dy)
            ex = int(x1 + min(i+gap//2, d)*dx)
            ey = int(y1 + min(i+gap//2, d)*dy)
            cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
        on = not on


def _rot_matrix(rvec: np.ndarray) -> np.ndarray:
    mat, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).ravel()[:3].reshape(3, 1))
    return mat


def _to_display(v: np.ndarray) -> np.ndarray:
    """
    Remap from bone-local ArUco frame to display frame.
    ArUco: X=right, Y=up along marker, Z=toward camera (above surface)
    Display: X=right, Y=up (= bone Z = above surface), Z=horizontal depth
    """
    v = np.asarray(v, dtype=float).ravel()
    return np.array([v[0], v[2], v[1]])


def _auto_scale(drill_display: Optional[np.ndarray],
                target_depth_cm: float,
                width: int, height: int, V: np.ndarray) -> float:
    """
    Fixed scale ensures the 3D model doesn't shrink into tiny dots 
    when the drill is moved far away. User requested zooming out slightly.
    """
    return 16.0


def render_3d_view(
    bones: dict,  # dict: marker_id -> {"tvec": np.ndarray, "rvec": np.ndarray, "heat": float}
    tvec_drill: Optional[np.ndarray],
    rvec_drill: Optional[np.ndarray],
    target_depth_cm: float,
    angle_deg: Optional[float],
    distance_cm: Optional[float],
    width: int = 380,
    height: int = 320,
    drill_id: int = 2
) -> np.ndarray:
    """
    Render an isometric orthographic 3D view of the surgical scene.
    Returns BGR image (height × width × 3).
    """
    img = np.full((height, width, 3), _BG, dtype=np.uint8)

    # ── Extract primary bone from dict ─────────────────────────────────────────
    tvec_bone = None
    rvec_bone = None
    if bones and len(bones) > 0:
        # Use the bone with the smallest ID as primary
        primary_id = min(bones.keys())
        tvec_bone = bones[primary_id].get('tvec')
        rvec_bone = bones[primary_id].get('rvec')

    # ── Title bar ─────────────────────────────────────────────────────────────
    title_h = 22
    cv2.rectangle(img, (0, 0), (width, title_h), _TITLE_BG, -1)
    cv2.rectangle(img, (0, 0), (width-1, height-1), (45, 57, 72), 1)
    cv2.putText(img, "3D SCENE", (8, 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 150, 210), 1, cv2.LINE_AA)

    # Footer height
    footer_h = 36
    footer_y = height - footer_h
    cv2.rectangle(img, (0, footer_y), (width, height), _FOOTER_BG, -1)
    cv2.line(img, (0, footer_y), (width, footer_y), (40, 52, 66), 1)

    # ── Compute drill position in bone-local display frame ─────────────────────
    drill_display: Optional[np.ndarray] = None
    drill_zaxis_display: Optional[np.ndarray] = None

    _V_local = _build_view_matrix(_ELEV_DEG, _AZIM_DEG)

    global _EMA_DRILL_DISP, _EMA_DRILL_ZAXIS

    if (tvec_bone is not None and rvec_bone is not None and
            tvec_drill is not None and rvec_drill is not None):
        R_bone = _rot_matrix(rvec_bone)
        diff_cam = np.asarray(tvec_drill, float).ravel() - np.asarray(tvec_bone, float).ravel()
        diff_bone = R_bone.T @ diff_cam
        target_disp = _to_display(diff_bone)
        
        R_drill = _rot_matrix(rvec_drill)
        
        # Drill shaft points along -X if ID 2, or +X if ID 3
        if drill_id == 2:
            drill_shaft_bone = R_bone.T @ (-R_drill[:, 0])
        else:
            drill_shaft_bone = R_bone.T @ (R_drill[:, 0])
            
        target_zaxis = _to_display(drill_shaft_bone)

        _EMA_DRILL_DISP = _apply_ema(_EMA_DRILL_DISP, target_disp)
        _EMA_DRILL_ZAXIS = _apply_ema(_EMA_DRILL_ZAXIS, target_zaxis)
        
        drill_display = _EMA_DRILL_DISP
        drill_zaxis_display = _EMA_DRILL_ZAXIS
    else:
        _EMA_DRILL_DISP = None
        _EMA_DRILL_ZAXIS = None

    # ── Auto-scale based on real drill distance ────────────────────────────────
    sc = _auto_scale(drill_display, target_depth_cm, width, height, _V_local)

    # ── Center: shift so bone sits slightly below center to give headroom ──────
    cx = width // 2
    cy = title_h + int((height - title_h - footer_h) * 0.55)

    # ── Ground grid (bone surface reference plane) ─────────────────────────────
    grid_step = 2  # cm per grid line
    grid_range = range(-8, 9, grid_step)
    for g in grid_range:
        p1 = _proj([g, 0, -8], cx, cy, sc, _V_local)
        p2 = _proj([g, 0,  8], cx, cy, sc, _V_local)
        cv2.line(img, p1, p2, _GRID, 1, cv2.LINE_AA)
        p1 = _proj([-8, 0, g], cx, cy, sc, _V_local)
        p2 = _proj([ 8, 0, g], cx, cy, sc, _V_local)
        cv2.line(img, p1, p2, _GRID, 1, cv2.LINE_AA)

    if tvec_bone is None or rvec_bone is None:
        cv2.putText(img, "Waiting for bone marker...", (width//2 - 80, (title_h + footer_y)//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, _MUTED, 1, cv2.LINE_AA)
        _draw_footer(img, width, footer_y, angle_deg, distance_cm, target_depth_cm)
        return img

    # ── Multiple Bone Meshes ──────────────────────────────────────────────────
    if _BONE_VERTS is not None and tvec_bone is not None and rvec_bone is not None and bones:
        R_bone = _rot_matrix(rvec_bone)
        
        for bone_id, bone in bones.items():
            diff_cam = np.asarray(bone['tvec'], float).ravel() - np.asarray(tvec_bone, float).ravel()
            diff_bone = R_bone.T @ diff_cam
            bone_disp = _to_display(diff_bone)
            
            fill_color = _heat_color(bone.get('heat', 0.0))
            _render_mesh(img, _BONE_VERTS, _BONE_FACES, fill_color, cx, cy, sc, _V_local, bone_disp)
            
            lbl = _proj(bone_disp + _to_display([0, -2.5 - 0.9, 0]), cx, cy, sc, _V_local)
            txt = f"BONE {bone_id}"
            cv2.putText(img, txt, lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.36, _BONE_EDGE, 1, cv2.LINE_AA)

    # ── Coordinate axes ────────────────────────────────────────────────────────
    orig = _proj([0, 0, 0], cx, cy, sc, _V_local)
    ax_len = max(1.5, 4.0 / sc * 28)  # scale axes with overall scale
    for axis, color, label in [
        ([ax_len, 0, 0], _AXIS_X, "X"),
        ([0, ax_len, 0], _AXIS_Y, "Y"),
        ([0, 0, ax_len], _AXIS_Z, "Z"),
    ]:
        ep = _proj(axis, cx, cy, sc, _V_local)
        cv2.arrowedLine(img, orig, ep, color, 1, cv2.LINE_AA, tipLength=0.35)
        cv2.putText(img, label, (ep[0]+2, ep[1]+3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_AA)

    # ── Ideal trajectory (along bone Z = display Y, into bone) ────────────────
    ideal_p = _to_display([0, 0, target_depth_cm])
    ideal_2d = _proj(ideal_p, cx, cy, sc, _V_local)
    _dashed(img, orig, ideal_2d, _IDEAL, 2, 12)
    cv2.circle(img, ideal_2d, 4, _IDEAL, -1)
    label_pt = (ideal_2d[0] + 5, ideal_2d[1] + 3)
    cv2.putText(img, f"{target_depth_cm:.1f}cm", label_pt,
                cv2.FONT_HERSHEY_SIMPLEX, 0.32, _IDEAL, 1, cv2.LINE_AA)

    # ── Drill marker ──────────────────────────────────────────────────────────
    if drill_display is None:
        cv2.putText(img, "Drill not found", (8, footer_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, _MUTED, 1, cv2.LINE_AA)
        _draw_footer(img, width, footer_y, angle_deg, distance_cm, target_depth_cm)
        return img

    drill_2d = _proj(drill_display, cx, cy, sc, _V_local)
    dot_color = _DOT_OK if (angle_deg is not None and angle_deg <= _DEVIATION_THRESH) else _DOT_BAD

    # Connecting line bone→drill (thin, faint)
    cv2.line(img, orig, drill_2d, _CONNECT, 1, cv2.LINE_AA)

    # Drill Mesh
    if _DRILL_VERTS is not None and drill_zaxis_display is not None:
        R_mesh = _rotation_between([0, 1, 0], drill_zaxis_display)
        _render_mesh(img, _DRILL_VERTS, _DRILL_FACES, (190, 200, 210), cx, cy, sc, _V_local, drill_display, R_mesh)

    # We also draw the basic arrow/shaft direction for perfect clarity
    if drill_zaxis_display is not None:
        arrow_cm = 8.0
        dz_norm = drill_zaxis_display / (np.linalg.norm(drill_zaxis_display) + 1e-9)
        arrow_end = _proj(drill_display + dz_norm * arrow_cm, cx, cy, sc, _V_local)
        cv2.arrowedLine(img, drill_2d, arrow_end, (140, 150, 160), 2, cv2.LINE_AA, tipLength=0.1)

    # Drill dot
    cv2.circle(img, drill_2d, 7, dot_color, -1)
    cv2.circle(img, drill_2d, 10, _WHITE, 1)
    # Label above dot
    cv2.putText(img, "DRILL", (drill_2d[0] + 10, drill_2d[1] - 3),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, _WHITE, 1, cv2.LINE_AA)

    # Distance line with measurement
    mid = ((orig[0] + drill_2d[0])//2 + 6, (orig[1] + drill_2d[1])//2)
    if distance_cm is not None:
        cv2.putText(img, f"{distance_cm:.1f}cm", mid,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (140, 160, 180), 1, cv2.LINE_AA)

    _draw_footer(img, width, footer_y, angle_deg, distance_cm, target_depth_cm)
    return img


def _draw_footer(img, width: int, y: int,
                 angle_deg: Optional[float],
                 distance_cm: Optional[float],
                 target_depth_cm: float):
    col1_x = 8
    col2_x = width // 2 + 4

    if angle_deg is not None:
        color = _DOT_OK if angle_deg <= _DEVIATION_THRESH else _DOT_BAD
        cv2.putText(img, f"Dev: {angle_deg:.1f}deg", (col1_x, y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    else:
        cv2.putText(img, "Dev: --", (col1_x, y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, _MUTED, 1, cv2.LINE_AA)

    if distance_cm is not None:
        remaining = max(target_depth_cm - distance_cm, 0.0)
        cv2.putText(img, f"Dist: {distance_cm:.1f}", (col1_x, y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, _WHITE, 1, cv2.LINE_AA)
        rem_color = _IDEAL if remaining <= 0.5 else _WHITE
        cv2.putText(img, f"Rem: {remaining:.1f}cm", (col2_x, y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, rem_color, 1, cv2.LINE_AA)

        # Progress bar
        bar_x, bar_y = col2_x, y + 14
        bar_w = width - col2_x - 8
        progress = min(distance_cm / max(target_depth_cm, 0.01), 1.0)
        cv2.rectangle(img, (bar_x, bar_y), (bar_x + bar_w, bar_y + 6),
                      (35, 45, 55), -1)
        fill_w = int(bar_w * progress)
        bar_color = _DOT_OK if progress >= 0.9 else (0, 180, 255)
        if fill_w > 0:
            cv2.rectangle(img, (bar_x, bar_y), (bar_x + fill_w, bar_y + 6),
                          bar_color, -1)


def embed_pip(main_frame: np.ndarray, pip_frame: np.ndarray,
              margin: int = 12) -> np.ndarray:
    """Embed pip_frame in the bottom-right corner of main_frame (in-place)."""
    h, w = main_frame.shape[:2]
    ph, pw = pip_frame.shape[:2]
    x1, y1 = w - pw - margin, h - ph - margin
    x2, y2 = x1 + pw, y1 + ph
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        return main_frame
    cv2.rectangle(main_frame, (x1-2, y1-2), (x2+2, y2+2), (55, 72, 90), 2)
    main_frame[y1:y2, x1:x2] = pip_frame
    return main_frame
