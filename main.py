
import cv2
import numpy as np
import csv
import time
from datetime import datetime
from pathlib import Path

# ---- Imports from your package ----
try:
    from .logger import get_logger
    from .config import Config
    from .io_utils import load_image_bgr, to_gray, capture_frame_from_camera
    from .preprocess import compute_thresholds
    from .detection import detect_x_walls, detect_z_walls
    from .drawing import (
        draw_sides,
        draw_all_midlines,
        put_text_with_degree,
        draw_global_axes_indicator_intersection,
        draw_central_band_with_legend,
    )
    from .annotate import (
        compute_angle_deg_between_line_and_horizontal,
        draw_reference_lines,
    )
except ImportError:
    from logger import get_logger
    from config import Config
    from io_utils import load_image_bgr, to_gray, capture_frame_from_camera
    from preprocess import compute_thresholds
    from detection import detect_x_walls, detect_z_walls
    from drawing import (
        draw_sides,
        draw_all_midlines,
        put_text_with_degree,
        draw_global_axes_indicator_intersection,
        draw_central_band_with_legend,
    )
    from annotate import (
        compute_angle_deg_between_line_and_horizontal,
        draw_reference_lines,
    )


try:
    from .validation import validate_config_prerun, validate_config_postload
except ImportError:
    from validation import validate_config_prerun, validate_config_postloa

try:
    from .annotate import compute_signed_angle_and_direction
except ImportError:
    from annotate import compute_signed_angle_and_direction


# ---- Matplotlib for scatter plots ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- Helper: scatter plot ----



import matplotlib.pyplot as plt
from pathlib import Path



def _plot_diagnostic_comparison(
    w, h,
    # ---- Stage 1 (raw transitions inside Gate 1) ----
    raw_x_left, raw_x_right, raw_z_top, raw_z_bottom,
    # ---- Stage 2 (after run-length gate) ----
    filt_x_left, filt_x_right, filt_z_top, filt_z_bottom,
    # ---- Optional Stage 3 (midpoints used for midline fits) ----
    mid_pts_x=None, mid_pts_z=None,
    # ---- Optional fitted midlines (overlays) ----
    mid_x1=None, mid_x2=None, mid_z1=None, mid_z2=None,
    out_path: Path = None,
    title: str = "Diagnostic: Stage 1, Stage 2, and Stage 3",
    show_midlines: bool = True
):
    """
    Plot Stage 1 (raw), Stage 2 (filtered), and Stage 3 (midpoints) in one 1x3 figure.
    - Stage 1: X-left, X-right, Z-top, Z-bottom raw points.
    - Stage 2: X-left, X-right, Z-top, Z-bottom filtered points.
    - Stage 3: midpoints used to fit midlines (X midpoints, Z midpoints).
    - Uses image coordinates (Y inverted), same limits/aspect across panes.
    - Subplot titles include total counts, X/Z split, and retention metrics.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    def _count(pts):
        return 0 if pts is None else len(pts)

    # ---------- Counts per-axis ----------
    # Stage 1 (raw)
    s1_x = _count(raw_x_left) + _count(raw_x_right)
    s1_z = _count(raw_z_top) + _count(raw_z_bottom)
    c1 = s1_x + s1_z

    # Stage 2 (filtered)
    s2_x = _count(filt_x_left) + _count(filt_x_right)
    s2_z = _count(filt_z_top) + _count(filt_z_bottom)
    c2 = s2_x + s2_z

    # Stage 3 (midpoints)
    s3_x = _count(mid_pts_x)
    s3_z = _count(mid_pts_z)
    c3 = s3_x + s3_z if (mid_pts_x is not None or mid_pts_z is not None) else 0

    # Retention %
    ret_21 = (c2 / c1 * 100.0) if c1 > 0 else 0.0
    ret_32 = (c3 / c2 * 100.0) if (c2 > 0 and c3 > 0) else 0.0

    # ---------- Figure ----------
    show_stage3 = (mid_pts_x is not None or mid_pts_z is not None)
    if show_stage3:
        fig, axes = plt.subplots(1, 3, figsize=(24, 7), sharex=True, sharey=True)
        ax1, ax2, ax3 = axes
    else:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharex=True, sharey=True)
        ax1, ax2 = axes
        ax3 = None

    def _scatter(ax, pts, color, label):
        if pts is not None and len(pts) > 0:
            arr = np.array(pts)
            ax.scatter(arr[:, 0], arr[:, 1], s=12, c=color, alpha=0.85, label=label)

    # ---------- Stage 1 ----------
    _scatter(ax1, raw_x_left,  'tab:blue', 'X-left (raw)')
    _scatter(ax1, raw_x_right, 'tab:red',  'X-right (raw)')
    _scatter(ax1, raw_z_top,   'tab:cyan', 'Z-top (raw)')
    _scatter(ax1, raw_z_bottom,'orange',   'Z-bottom (raw)')

    if show_midlines and mid_x1 is not None and mid_x2 is not None:
        ax1.plot([mid_x1[0], mid_x2[0]], [mid_x1[1], mid_x2[1]], '--', color='gold', linewidth=2, label='X midline')
    if show_midlines and mid_z1 is not None and mid_z2 is not None:
        ax1.plot([mid_z1[0], mid_z2[0]], [mid_z1[1], mid_z2[1]], '--', color='gold', linewidth=2, label='Z midline')

    ax1.set_title(f"Stage 1 (raw): {c1} pts  |  X={s1_x}, Z={s1_z}")
    ax1.set_xlim(0, w - 1); ax1.set_ylim(h - 1, 0)  # invert Y
    ax1.set_aspect('equal', adjustable='box')
    ax1.set_xlabel("Z (image x)"); ax1.set_ylabel("X (image y)")
    ax1.grid(True, linestyle='--', alpha=0.25)
    ax1.legend(loc='upper right', framealpha=0.9)

    # ---------- Stage 2 ----------
    _scatter(ax2, filt_x_left,  'tab:blue', 'X-left (filtered)')
    _scatter(ax2, filt_x_right, 'tab:red',  'X-right (filtered)')
    _scatter(ax2, filt_z_top,   'tab:cyan', 'Z-top (filtered)')
    _scatter(ax2, filt_z_bottom,'orange',   'Z-bottom (filtered)')

    if show_midlines and mid_x1 is not None and mid_x2 is not None:
        ax2.plot([mid_x1[0], mid_x2[0]], [mid_x1[1], mid_x2[1]], '--', color='gold', linewidth=2, label='X midline')
    if show_midlines and mid_z1 is not None and mid_z2 is not None:
        ax2.plot([mid_z1[0], mid_z2[0]], [mid_z1[1], mid_z2[1]], '--', color='gold', linewidth=2, label='Z midline')

    ax2.set_title(f"Stage 2 (filtered): {c2} pts (retention vs S1: {ret_21:.1f}%)  |  X={s2_x}, Z={s2_z}")
    ax2.set_xlim(0, w - 1); ax2.set_ylim(h - 1, 0)
    ax2.set_aspect('equal', adjustable='box')
    ax2.set_xlabel("Z (image x)")
    ax2.grid(True, linestyle='--', alpha=0.25)
    ax2.legend(loc='upper right', framealpha=0.9)

    # ---------- Stage 3 ----------
    if show_stage3 and ax3 is not None:
        _scatter(ax3, mid_pts_x, 'tab:blue', 'X midpoints')
        _scatter(ax3, mid_pts_z, 'tab:cyan', 'Z midpoints')

        if show_midlines and mid_x1 is not None and mid_x2 is not None:
            ax3.plot([mid_x1[0], mid_x2[0]], [mid_x1[1], mid_x2[1]], '--', color='gold', linewidth=2, label='X midline')
        if show_midlines and mid_z1 is not None and mid_z2 is not None:
            ax3.plot([mid_z1[0], mid_z2[0]], [mid_z1[1], mid_z2[1]], '--', color='gold', linewidth=2, label='Z midline')

        ax3.set_title(f"Stage 3 (midpoints): {c3} pts (retention vs S2: {ret_32:.1f}%)  |  X={s3_x}, Z={s3_z}")
        ax3.set_xlim(0, w - 1); ax3.set_ylim(h - 1, 0)
        ax3.set_aspect('equal', adjustable='box')
        ax3.set_xlabel("Z (image x)")
        ax3.grid(True, linestyle='--', alpha=0.25)
        ax3.legend(loc='upper right', framealpha=0.9)

    # ---------- Layout & Save ----------
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=120)
    plt.close(fig)

    return {
        "stage1_count_total": c1,
        "stage1_count_x": s1_x,
        "stage1_count_z": s1_z,
        "stage2_count_total": c2,
        "stage2_count_x": s2_x,
        "stage2_count_z": s2_z,
        "stage3_count_total": c3 if show_stage3 else None,
        "stage3_count_x": s3_x if show_stage3 else None,
        "stage3_count_z": s3_z if show_stage3 else None,
        "retention_21_pct": ret_21,
        "retention_32_pct": ret_32 if show_stage3 else None,
    }

def _plot_support_points(w, h,
                         pts_x_left, pts_x_right,
                         pts_z_top, pts_z_bottom,
                         mid_x1, mid_x2, mid_z1, mid_z2,
                         out_path: Path,
                         label_x_left: str = 'X-left',
                         label_x_right: str = 'X-right',
                         label_z_top: str = 'Z-top',
                         label_z_bottom: str = 'Z-bottom',
                         title: str = "Support Points"):
    """
    Draw a scatter plot of support points and midlines.
    - Skips any series whose data is None or label is empty.
    - De-duplicates legend entries so identical labels appear only once.
    """

    fig, ax = plt.subplots(figsize=(10, 7))

    def _scatter(pts, color, label):
        # Only plot if we have points AND a non-empty label
        if pts is not None and len(pts) > 0 and label:
            arr = np.array(pts)
            ax.scatter(arr[:, 0], arr[:, 1], s=12, c=color, alpha=0.8, label=label)

    # Scatter series with custom labels
    _scatter(pts_x_left,  'tab:blue',  label_x_left)
    _scatter(pts_x_right, 'tab:red',   label_x_right)
    _scatter(pts_z_top,   'tab:cyan',  label_z_top)
    _scatter(pts_z_bottom,'orange',    label_z_bottom)

    # Midlines (labels are fixed; we will deduplicate legend below)
    if mid_x1 is not None and mid_x2 is not None:
        ax.plot([mid_x1[0], mid_x2[0]], [mid_x1[1], mid_x2[1]],
                '--', color='gold', linewidth=2, label='X midline')
    if mid_z1 is not None and mid_z2 is not None:
        ax.plot([mid_z1[0], mid_z2[0]], [mid_z1[1], mid_z2[1]],
                '--', color='gold', linewidth=2, label='Z midline')

    # Axes & layout
    ax.set_xlim(0, w - 1)
    ax.set_ylim(h - 1, 0)  # invert Y to match image coordinates
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel("Z (image x)")
    ax.set_ylabel("X (image y)")
    ax.set_title(title)
    ax.grid(True, linestyle='--', alpha=0.25)

    # ---- Deduplicate legend entries ----
    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    # Preserve order: first occurrence wins; later duplicates ignored
    for h, l in zip(handles, labels):
        if l and l not in unique:
            unique[l] = h
    if unique:
        ax.legend(list(unique.values()), list(unique.keys()), loc='upper right', framealpha=0.9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

# ---- CSV helper ----
def _write_csv_summary(summary_path: Path, data: dict):
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not summary_path.exists()
    with summary_path.open('a', newline='') as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(list(data.keys()))
        w.writerow(list(data.values()))

# ---- Main pipeline ----
def main():
    log = get_logger()
    cfg = Config()

    # >>> PRE-RUN CONFIG VALIDATION <<<
    try:
        validate_config_prerun(cfg)
        log.info("Config (pre-run) validated.")
    except ValueError as e:
        log.error(str(e))
        # Early exit: You can choose to raise or return.
        return

    # ---- Input ----
    t0 = time.perf_counter()
    if cfg.use_camera:
        log.info(f"Using camera at index {cfg.camera_index}.")
        img = capture_frame_from_camera(cfg.camera_index)
        log.info("Captured a frame from camera.")
    else:
        log.info(f"Loading image: {cfg.image_path}")
        img = load_image_bgr(cfg.image_path)
        log.info("Image loaded successfully.")
    t_load = (time.perf_counter() - t0) * 1000.0


    # Get raw image size for post-load validation
    h_img, w_img = img.shape[:2]

    # >>> POST-LOAD CONFIG VALIDATION (needs image size) <<<
    try:
        validate_config_postload(cfg, w_img, h_img)
        log.info("Config (post-load) validated for this image.")
    except ValueError as e:
        log.error(str(e))
        # Optionally annotate and save the raw input for debugging
        out_root = Path('output')
        out_root.mkdir(exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        run_dir = out_root / timestamp
        run_dir.mkdir(parents=True, exist_ok=True)

        # Save raw input so you can inspect the image causing the issue
        cv2.imwrite(str(run_dir / "raw_input.png"), img)

        # Also write a minimal CSV entry explaining the failure
        summary_path = out_root / 'run_summary.csv'
        summary_data = {
            'timestamp': timestamp,
            'image_or_camera': (f'camera_{cfg.camera_index}' if cfg.use_camera else cfg.image_path),
            'image_width(pixels)': w_img,
            'image_height(pixels)': h_img,
            'status': 'Config validation failed (post-load)',
            'error': str(e).replace('\n', ' | '),  # keep CSV single-line
        }
        _write_csv_summary(summary_path, summary_data)
        log.info(f"Summary appended to: {summary_path}")

        # Early exit to avoid downstream errors
        return


    # ---- Preprocessing ----
    t1 = time.perf_counter()
    gray = to_gray(img)
    thresh_base, thresh_for_X, thresh_for_Z = compute_thresholds(gray, cfg)
    t_pre = (time.perf_counter() - t1) * 1000.0
    h, w = thresh_base.shape
    cx, cy = w // 2, h // 2
    length = float(max(h, w))
    log.info(f"Image size: {w}x{h}, center=({cx},{cy}), fit length={length:.0f}")

    # ---- Output folder ----
    out_root = Path('output')
    out_root.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = out_root / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(run_dir / "raw_input.png"), img)

    # ---- Draw first gate overlay ----
    draw_central_band_with_legend(img, run_dir, cfg.center_band_width)

    # ---- Debug canvases ----
    debug_thresh = cv2.cvtColor(thresh_base, cv2.COLOR_GRAY2BGR)
    debug_midline_thresh = cv2.cvtColor(thresh_base, cv2.COLOR_GRAY2BGR)
    debug_real = img.copy()

    # ---- Detect X walls ----
    t2 = time.perf_counter()
    (pts_x_left, pts_x_right), (pt1_x_left, pt2_x_left), (pt1_x_right, pt2_x_right), (mid_x1, mid_x2), \
    counts_x, raw_x_left, raw_x_right, mid_pts_x = detect_x_walls(
        thresh_for_X, cx, cfg.center_band_width, cfg.scan_margin, cfg.min_black_run, length, cfg.max_dev_ratio
    )
    t_x = (time.perf_counter() - t2) * 1000.0

    # ---- Detect Z walls ----
    t3 = time.perf_counter()
    (pts_z_top, pts_z_bottom), (pt1_z_top, pt2_z_top), (pt1_z_bottom, pt2_z_bottom), (mid_z1, mid_z2), \
    counts_z, raw_z_top, raw_z_bottom, mid_pts_z = detect_z_walls(
        thresh_for_Z, cy, cfg.center_band_width, cfg.scan_margin, cfg.min_black_run, length, cfg.max_dev_ratio
    )
    t_z = (time.perf_counter() - t3) * 1000.0

    # ---- Robustness: validate midlines before downstream use ----
    midlines_ok = (mid_x1 is not None and mid_x2 is not None and
                   mid_z1 is not None and mid_z2 is not None)

    if not midlines_ok:
        log.warning(
            "Midline detection failed for one or more axes (X or Z). Skipping angle computation and using N/A for centers.")
        angle_deg = float('nan')
        x_ref = None  # actual center Z (image x) unavailable
        y_ref = None  # actual center X (image y) unavailable
    else:
        # Compute actual centers from fitted midlines (same math as before)
        x_ref = int(round((float(mid_x1[0]) + float(mid_x2[0])) / 2.0))  # center of Z (image x)
        y_ref = int(round((float(mid_z1[1]) + float(mid_z2[1])) / 2.0))  # center of X (image y)
        angle_deg, angle_dir = compute_signed_angle_and_direction(mid_z1, mid_z2)


    # --- Diagnostic: Stage 1 vs Stage 2 vs Stage 3 ---

    diag = _plot_diagnostic_comparison(
        w, h,
        # Stage 1 (raw transitions inside Gate 1)
        raw_x_left=raw_x_left, raw_x_right=raw_x_right,
        raw_z_top=raw_z_top, raw_z_bottom=raw_z_bottom,
        # Stage 2 (after run-length gate)
        filt_x_left=pts_x_left, filt_x_right=pts_x_right,
        filt_z_top=pts_z_top, filt_z_bottom=pts_z_bottom,
        # Stage 3 (midpoints used for midline fits)
        mid_pts_x=mid_pts_x, mid_pts_z=mid_pts_z,
        # Optional midlines (overlays)
        mid_x1=mid_x1, mid_x2=mid_x2, mid_z1=mid_z1, mid_z2=mid_z2,
        out_path=run_dir / 'diagnostic_stage1_2_3.png',
        title='Diagnostic: Stage 1, Stage 2, and Stage 3',
        show_midlines=True,
    )

    # ---- Check Stage 1 point count ----
    if diag['stage1_count_total'] < cfg.min_stage1_points:
        log.warning(f"Insufficient points detected in Stage 1: {diag['stage1_count_total']} pts "
                    f"(minimum required: {cfg.min_stage1_points}). Skipping calculations.")

        # Annotate image to indicate failure
        cv2.putText(
            debug_real,
            f"Too few points detected ({diag['stage1_count_total']} pts).",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA
        )

        # Save raw and diagnostic images for reference
        cv2.imwrite(str(run_dir / "real_with_midlines.png"), debug_real)
        cv2.imwrite(str(run_dir / "threshold_sides_midlines.png"), debug_thresh)
        cv2.imwrite(str(run_dir / "threshold_midlines_only.png"), debug_midline_thresh)

        # Write minimal CSV summary
        summary_path = out_root / 'run_summary.csv'
        summary_data = {
            'timestamp': timestamp,
            'image_or_camera': (f'camera_{cfg.camera_index}' if cfg.use_camera else cfg.image_path),
            'image_width(pixels)': w,
            'image_height(pixels)': h,
            'image_center_z(pixels)': cx,
            'image_center_x(pixels)': cy,
            # Empty values for 2DAS center and angle
            '2DAS_actual_center_x(pixels)': '',
            '2DAS_actual_center_z(pixels)': '',
            '2DAS_angle(deg)': '',
             # Status field for clarity
             'status': f'Skipped - insufficient points (<{cfg.min_stage1_points})',

             # Stage 1 count for reference
              'stage1_points_total': diag['stage1_count_total']
        }

        _write_csv_summary(summary_path, summary_data)
        log.info(f"Summary appended to: {summary_path}")

        # Exit early
        return

    # ---- Gate counts ----
    count_first_gate = counts_x["first"] + counts_z["first"]
    count_second_gate = counts_x["second"] + counts_z["second"]
    count_third_gate = counts_x["third"] + counts_z["third"]
    log.info(f"Gate counts -> First: {count_first_gate}, Second: {count_second_gate}, Third: {count_third_gate}")

    # ---- Stage plots ----

    # Stage 1: raw transitions inside Gate 1 strips
    _plot_support_points(
        w, h,
        pts_x_left=raw_x_left, pts_x_right=raw_x_right,
        pts_z_top=raw_z_top, pts_z_bottom=raw_z_bottom,
        mid_x1=None, mid_x2=None, mid_z1=None, mid_z2=None,
        out_path=run_dir / 'support_points_stage1.png',
        # Use defaults for labels; set a clear title
        title='Stage 1: Raw transitions inside Gate 1 (X/Z strips)'
    )

    # Stage 2: support points after run-length gate
    _plot_support_points(
        w, h,
        pts_x_left=pts_x_left, pts_x_right=pts_x_right,
        pts_z_top=pts_z_top, pts_z_bottom=pts_z_bottom,
        mid_x1=None, mid_x2=None, mid_z1=None, mid_z2=None,
        out_path=run_dir / 'support_points_stage2.png',
        title='Stage 2: Support points after run-length gate'
    )

    # Stage 3: midpoints used for midline fit (only midpoint series + midlines)
    _plot_support_points(
        w, h,
        pts_x_left=mid_pts_x, pts_x_right=None,  # <- no X-right
        pts_z_top=mid_pts_z, pts_z_bottom=None,  # <- no Z-bottom
        mid_x1=mid_x1, mid_x2=mid_x2, mid_z1=mid_z1, mid_z2=mid_z2,
        out_path=run_dir / 'support_points_stage3.png',
        label_x_left='X midpoints',
        label_x_right='',  # <- skip
        label_z_top='Z midpoints',
        label_z_bottom='',  # <- skip
        title='Stage 3: Midpoints after thickness filtering'
    )

    # ---- Draw sides & midlines ----
    draw_sides(debug_thresh, pt1_x_left, pt2_x_left, pt1_x_right, pt2_x_right,
               pt1_z_top, pt2_z_top, pt1_z_bottom, pt2_z_bottom, cfg)

    # Draw midlines only if available
    if midlines_ok:
        draw_all_midlines(debug_thresh, mid_x1, mid_x2, mid_z1, mid_z2, cfg)
        draw_all_midlines(debug_midline_thresh, mid_x1, mid_x2, mid_z1, mid_z2, cfg)
        draw_all_midlines(debug_real, mid_x1, mid_x2, mid_z1, mid_z2, cfg)
    else:
        log.info("Skipping midline overlays because at least one axis midline is missing.")

    # ---- Angle & reference lines ----
    if midlines_ok:
        # Draw green crosshair at image center (cx, cy)
        draw_reference_lines(debug_real, mid_x1, mid_x2, mid_z1, mid_z2, cx, cy)

        # Show the IMAGE (geometric) center
        cv2.putText(
            debug_real,
            f"Image Center: X={cy}px, Z={cx}px",  # X ↔ image y (rows), Z ↔ image x (cols)
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1, cv2.LINE_AA
        )
        cv2.putText(
            debug_real,
            "Note: Pixels origin is at top-left corner (0,0)",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 200, 0), 1, cv2.LINE_AA
        )

        # Actual centers from fitted midlines (same math used earlier)
        cv2.putText(
            debug_real,
            f"2DAS center: X={y_ref}px, Z={x_ref}px",
            (330, 30),  # placed near the angle annotation
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
        )

        # Angle annotation (uses FreeType if available inside put_text_with_degree)
        if np.isnan(angle_deg):
            log.warning("Angle not available (mid-Z vector too small).")
            cv2.putText(
                debug_real, "2DAS angle = N/A",
                (330, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA
            )
        else:
            log.info(f"2DAS angle: {angle_deg:.4f}°")
            put_text_with_degree(debug_real, angle_deg, org=(330, 50), color=(0, 255, 255))

            # Show direction (CW/CCW) under the angle value
            if not np.isnan(angle_deg) and angle_dir:
                cv2.putText(
                    debug_real,
                    f"Direction: {angle_dir}",
                    (330, 70),  # a bit below the angle text
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
                )
            elif not np.isnan(angle_deg):
                cv2.putText(
                    debug_real,
                    "Direction: horizontal",
                    (330, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
                )

            cv2.putText(
                debug_real,
                "Note: Angle is measured between Z midline and horizontal axis:",
                (330, 80),  # below the angle text
                cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 255, 255), 1, cv2.LINE_AA
            )


    else:
        # Minimal info when at least one axis midline is missing
        cv2.putText(
            debug_real, "Midline detection failed (X/Z)",
            (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2, cv2.LINE_AA
        )

    # Global axes indicator (independent of midlines; keep it)
    draw_global_axes_indicator_intersection(debug_real, margin=4, size=22)

    # ---- Save images ----
    cv2.imwrite(str(run_dir / "real_with_midlines.png"), debug_real)
    cv2.imwrite(str(run_dir / "threshold_sides_midlines.png"), debug_thresh)
    cv2.imwrite(str(run_dir / "threshold_midlines_only.png"), debug_midline_thresh)

        # ---- CSV summary ----
    summary_path = out_root / 'run_summary.csv'
    summary_data = {
        'timestamp': timestamp,
        'image_or_camera': (f'camera_{cfg.camera_index}' if cfg.use_camera else cfg.image_path),
        'image_width(pixels)': w,
        'image_height(pixels)': h,
        'image_center_z(pixels)': cx,
        'image_center_x(pixels)': cy,

        # SAFE: actual centers from fitted midlines; empty if midlines missing
        '2DAS_actual_center_x(pixels)': ('' if y_ref is None else y_ref),  # image y
        '2DAS_actual_center_z(pixels)': ('' if x_ref is None else x_ref),  # image x

        # SAFE: angle empty if NaN
        '2DAS_angle(deg)': ('' if np.isnan(angle_deg) else round(float(angle_deg), 4)),

        'points_after_first_gate': count_first_gate,
        'points_after_second_gate': count_second_gate,
        'points_after_third_gate': count_third_gate
    }

    summary_data.update({
        'stage1_points_total': diag['stage1_count_total'],
        'stage1_points_x': diag['stage1_count_x'],
        'stage1_points_z': diag['stage1_count_z'],

        'stage2_points_total': diag['stage2_count_total'],
        'stage2_points_x': diag['stage2_count_x'],
        'stage2_points_z': diag['stage2_count_z'],

        # SAFE: Stage 3 may be None → convert to 0 for CSV
        'stage3_points_total': (diag['stage3_count_total'] or 0) if diag.get('stage3_count_total') is not None else 0,
        'stage3_points_x': (diag['stage3_count_x'] or 0) if diag.get('stage3_count_x') is not None else 0,
        'stage3_points_z': (diag['stage3_count_z'] or 0) if diag.get('stage3_count_z') is not None else 0,
    })

    # When midlines_ok is True
    summary_data.update({
        '2DAS_angle_direction': (angle_dir if angle_dir else ''),
    })

    _write_csv_summary(summary_path, summary_data)
    log.info(f"Summary appended to: {summary_path}")

    # ---- Display windows ----
    cv2.imshow("Threshold + All X/Z Sides + Midlines", debug_thresh)
    cv2.imshow("Threshold + Midlines Only", debug_midline_thresh)
    cv2.imshow("Real Image + Midlines Only", debug_real)
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
