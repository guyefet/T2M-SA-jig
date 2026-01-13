import cv2
import numpy as np



# annotate.py
import numpy as np

def compute_angle_deg_between_line_and_horizontal(mid_z1: np.ndarray, mid_z2: np.ndarray) -> float:
    vec_z = np.array(mid_z2, dtype=float) - np.array(mid_z1, dtype=float)
    norm_vec = np.linalg.norm(vec_z)
    if norm_vec <= 1e-6:
        return float('nan')

    # To keep previous behavior (0..90), flip to ensure dx >= 0
    if vec_z[0] < 0:
        vec_z = -vec_z

    dx, dy = float(vec_z[0]), float(vec_z[1])
    angle_deg = abs(np.degrees(np.arctan2(dy, dx)))
    if angle_deg > 90.0:
        angle_deg = 180.0 - angle_deg
    return angle_deg


def compute_signed_angle_and_direction(mid_z1: np.ndarray, mid_z2: np.ndarray):
    """
    Returns (angle_deg_abs, direction_str).
    angle_deg_abs: same absolute angle as compute_angle_deg_between_line_and_horizontal (0..90).
    direction_str: 'CW' if dy > 0 (down), 'CCW' if dy < 0 (up), else '' when dy == 0 or undefined.
    """
    v = np.array(mid_z2, dtype=float) - np.array(mid_z1, dtype=float)
    norm_v = np.linalg.norm(v)
    if norm_v <= 1e-6:
        return float('nan'), ''

    # Keep the same absolute angle definition (0..90) as your current function
    angle_abs = compute_angle_deg_between_line_and_horizontal(mid_z1, mid_z2)

    # Direction in image coordinates: y increases downward
    dy = float(v[1])
    if dy > 0:
        direction = 'CW'
    elif dy < 0:
        direction = 'CCW'
    else:
        direction = ''  # perfectly horizontal

    return angle_abs, direction




def draw_reference_lines(img_bgr, mid_x1, mid_x2, mid_z1, mid_z2, cx: int, cy: int):
    """Draw green crosshair at the *image center* (cx, cy)."""
    h, w = img_bgr.shape[:2]
    # horizontal through cy, vertical through cx
    cv2.line(img_bgr, (0,  cy), (w - 1, cy), (0, 200, 0), 1)
    cv2.line(img_bgr, (cx, 0), (cx,  h - 1), (0, 200, 0), 1)

