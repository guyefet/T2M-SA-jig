import cv2
import numpy as np
from .fitting import to_int_tuple
from .config import Config
from pathlib import Path


def draw_dashed_line(img, pt1, pt2, color, dash_length=10, thickness=2):
    pt1 = np.array(pt1, dtype=float)
    pt2 = np.array(pt2, dtype=float)
    line_vec = pt2 - pt1
    length_vec = np.linalg.norm(line_vec)
    if length_vec == 0:
        return
    line_dir = line_vec / length_vec
    num_dashes = int(length_vec // dash_length)
    for i in range(0, num_dashes, 2):
        start = pt1 + (i * dash_length) * line_dir
        end   = pt1 + ((i + 1) * dash_length) * line_dir
        cv2.line(img, (int(round(start[0])), int(round(start[1]))),
                      (int(round(end[0])),   int(round(end[1]))), color, thickness)


def put_text_with_degree(img, angle_deg, org=(10, 25), color=(0, 200, 0)):
    text_unicode = f"2DAS angle = {angle_deg:.4f}°"
    try:
        ft = cv2.freetype.createFreeType2()
        ft.loadFontData(fontFileName="Arial.ttf", id=0)
        ft.putText(img, text_unicode, (org[0], org[1] + 5), fontHeight=14,
                   color=color, thickness=-1, line_type=cv2.LINE_AA, bottomLeftOrigin=False)
    except Exception:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        text_ascii = f"2DAS angle = {angle_deg:.4f}"
        cv2.putText(img, text_ascii, org, font, font_scale, color, thickness, cv2.LINE_AA)
        (text_size, baseline) = cv2.getTextSize(text_ascii, font, font_scale, thickness)
        x_deg = org[0] + text_size[0] + 4
        y_deg = org[1] - int(text_size[1] * 0.65)
        cv2.circle(img, (x_deg, y_deg), 4, color, thickness=2)




def draw_global_axes_indicator_intersection(
    img,
    margin: int = 0,         # set to 0 to be flush with the corner
    size: int = 22,
    color=(0, 200, 0),
    thickness: int = 1
):
    """
    Draw a coordinate indicator in the TOP-LEFT corner.
    - Origin is exactly at (margin, margin). Use margin=0 to stick to the corner.
    - Z axis -> RIGHT, X axis -> DOWN.
    """
    import cv2

    h, w = img.shape[:2]

    # Origin/intersection — put it exactly at the corner if margin=0
    inter = (margin, margin)

    # Arrow tips (length 'size')
    z_tip = (inter[0] + size, inter[1])        # Z to the right
    x_tip = (inter[0], inter[1] + size)        # X down

    # Draw arrows
    cv2.arrowedLine(img, inter, z_tip, color, thickness, tipLength=0.35)
    cv2.arrowedLine(img, inter, x_tip, color, thickness, tipLength=0.35)

    # Labels (nudged inside so they aren’t clipped by the frame border)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.4, size / 55.0)
    txt_th = max(1, thickness)

    # 'Z' label slightly right and just below the Z arrow tip
    cv2.putText(
        img, "Z",
        (z_tip[0] + 2, max(0, z_tip[1] + 12)),
        font, font_scale, color, txt_th, cv2.LINE_AA
    )

    # 'X' label slightly below and a tad left of the X arrow tip
    cv2.putText(
        img, "X",
        (max(0, x_tip[0] - 10), x_tip[1] + 14),
        font, font_scale, color, txt_th, cv2.LINE_AA
    )




def draw_sides(debug_thresh, pt1_x_left, pt2_x_left, pt1_x_right, pt2_x_right,
               pt1_z_top, pt2_z_top, pt1_z_bottom, pt2_z_bottom, cfg: Config):
    cv2.line(debug_thresh, to_int_tuple(pt1_x_left),   to_int_tuple(pt2_x_left),   (255, 0, 0), cfg.line_thickness_sides)
    cv2.line(debug_thresh, to_int_tuple(pt1_x_right),  to_int_tuple(pt2_x_right),  (0, 0, 255), cfg.line_thickness_sides)
    cv2.line(debug_thresh, to_int_tuple(pt1_z_top),    to_int_tuple(pt2_z_top),    (255, 0, 0), cfg.line_thickness_sides)
    cv2.line(debug_thresh, to_int_tuple(pt1_z_bottom), to_int_tuple(pt2_z_bottom), (0, 0, 255), cfg.line_thickness_sides)



def draw_all_midlines(canvas, mid_x1, mid_x2, mid_z1, mid_z2, cfg: Config):
    # Use dashed lines for midlines (yellow)
    draw_dashed_line(
        canvas,
        to_int_tuple(mid_x1),
        to_int_tuple(mid_x2),
        (0, 255, 255),
        dash_length=cfg.dash_length,
        thickness=cfg.line_thickness_mid,
    )
    draw_dashed_line(
        canvas,
        to_int_tuple(mid_z1),
        to_int_tuple(mid_z2),
        (0, 255, 255),
        dash_length=cfg.dash_length,
        thickness=cfg.line_thickness_mid,
    )





def draw_central_band_with_legend(img_or_path, output_path: Path, center_band_width: int):
    """
    Draw Gate 1 regions (vertical X gate, horizontal Z gate) and legend.
    Accepts either:
      - a NumPy BGR image (camera frame), or
      - a filesystem path to an image file.

    Saves: <output_path>/central_band_overlay.png
    """
    # Load if a path was provided; otherwise use as-is
    if isinstance(img_or_path, (str, Path)):
        img = cv2.imread(str(img_or_path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_or_path}")
    elif isinstance(img_or_path, np.ndarray):
        img = img_or_path
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Expected a BGR color image (H x W x 3).")
    else:
        raise TypeError("img_or_path must be a numpy.ndarray, str, or pathlib.Path.")

    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    half = center_band_width // 2

    # Band coordinates
    x_left, x_right = cx - half, cx + half
    y_top, y_bottom = cy - half, cy + half

    canvas = img.copy()

    # Vertical band (X gate) - Orange
    cv2.rectangle(canvas, (x_left, 0), (x_right, h - 1), (0, 120, 255), 2)
    cv2.putText(canvas, "X gate: cx", (x_left + 5, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 120, 255), 2)

    # Horizontal band (Z gate) - Green
    cv2.rectangle(canvas, (0, y_top), (w - 1, y_bottom), (0, 200, 0), 2)
    cv2.putText(canvas, "Z gate: cy", (10, y_top - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

    # Legend box
    legend_x, legend_y = 12, 14
    legend_w, legend_h = 280, 80
    overlay = canvas.copy()
    cv2.rectangle(overlay, (legend_x, legend_y),
                  (legend_x + legend_w, legend_y + legend_h), (30, 30, 30), -1)
    alpha = 0.35
    cv2.addWeighted(overlay, alpha, canvas, 1 - alpha, 0, canvas)
    cv2.putText(canvas, "Gate 1 Regions:", (legend_x + 10, legend_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(canvas, "Orange = X gate (vertical strip)", (legend_x + 10, legend_y + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 120, 255), 1)
    cv2.putText(canvas, "Green = Z gate (horizontal strip)", (legend_x + 10, legend_y + 64),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

    out_file = output_path / "central_band_overlay.png"
    cv2.imwrite(str(out_file), canvas)
    return out_file
