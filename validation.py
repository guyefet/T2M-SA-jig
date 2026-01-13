
# validation.py
from dataclasses import asdict

def validate_config_prerun(cfg) -> None:
    """
    Validate configuration values that are independent of image dimensions.
    Raises ValueError with a descriptive message if invalid.
    """
    errors = []

    # Input source check
    if not isinstance(cfg.use_camera, bool):
        errors.append("use_camera must be a boolean (True/False).")
    if cfg.use_camera:
        if not isinstance(cfg.camera_index, int) or cfg.camera_index < 0:
            errors.append("camera_index must be a non-negative integer.")
    else:
        if not isinstance(cfg.image_path, str) or not cfg.image_path.strip():
            errors.append("image_path must be a non-empty string when use_camera=False.")

    # Detection gates & scanning
    if not isinstance(cfg.center_band_width, int) or cfg.center_band_width <= 0:
        errors.append("center_band_width must be a positive integer (> 0).")
    if not isinstance(cfg.scan_margin, int) or cfg.scan_margin < 0:
        errors.append("scan_margin must be a non-negative integer (>= 0).")
    if not isinstance(cfg.min_black_run, int) or cfg.min_black_run <= 0:
        errors.append("min_black_run must be a positive integer (> 0).")

    # Drawing parameters
    if not isinstance(cfg.dash_length, int) or cfg.dash_length <= 0:
        errors.append("dash_length must be a positive integer (> 0).")
    if not isinstance(cfg.line_thickness_sides, int) or cfg.line_thickness_sides <= 0:
        errors.append("line_thickness_sides must be a positive integer (> 0).")
    if not isinstance(cfg.line_thickness_mid, int) or cfg.line_thickness_mid <= 0:
        errors.append("line_thickness_mid must be a positive integer (> 0).")

    # Threshold / CLAHE settings
    if not (isinstance(cfg.clahe_clip, (int, float)) and cfg.clahe_clip > 0):
        errors.append("clahe_clip must be a positive number (> 0).")
    if (not isinstance(cfg.clahe_tile, tuple) or len(cfg.clahe_tile) != 2 or
        not all(isinstance(t, int) and t > 0 for t in cfg.clahe_tile)):
        errors.append("clahe_tile must be a tuple of two positive integers, e.g., (8, 8).")
    if not isinstance(cfg.use_invert, bool):
        errors.append("use_invert must be a boolean (True/False).")
    if not isinstance(cfg.horiz_kernel_len, int) or cfg.horiz_kernel_len <= 0:
        errors.append("horiz_kernel_len must be a positive integer (> 0).")
    if not isinstance(cfg.vert_kernel_len, int) or cfg.vert_kernel_len <= 0:
        errors.append("vert_kernel_len must be a positive integer (> 0).")

    # Midline pair filtering
    if not (isinstance(cfg.max_dev_ratio, (int, float)) and 0.0 <= cfg.max_dev_ratio < 1.0):
        errors.append("max_dev_ratio must be a number in [0.0, 1.0).")

    # Detection quality limit (you added this in config.py)
    # Feel free to tune the 10 lower bound as you wish.
    if not isinstance(cfg.min_stage1_points, int) or cfg.min_stage1_points < 10:
        errors.append("min_stage1_points must be an integer >= 10.")

    if errors:
        # Optional: include current config snapshot to ease debugging
        snapshot = asdict(cfg) if hasattr(cfg, "__dataclass_fields__") else None
        msg = "Invalid configuration:\n- " + "\n- ".join(errors)
        if snapshot:
            msg += f"\n\nCurrent config: {snapshot}"
        raise ValueError(msg)


def validate_config_postload(cfg, w: int, h: int) -> None:
    """
    Validate configuration values that depend on the image dimensions.
    Call this after loading the image (we know w,h).
    """
    errors = []

    # Ensure scanning margins make sense relative to image size
    if cfg.scan_margin * 2 >= min(w, h):
        errors.append(
            f"scan_margin ({cfg.scan_margin}) is too large for image size {w}x{h}; "
            f"2*scan_margin must be < min(width, height)."
        )

    # Ensure center band fits inside the image both horizontally and vertically
    if cfg.center_band_width >= w:
        errors.append(
            f"center_band_width ({cfg.center_band_width}) must be < image width ({w})."
        )
    if cfg.center_band_width >= h:
        errors.append(
            f"center_band_width ({cfg.center_band_width}) must be < image height ({h})."
        )

    # Morph kernels should not exceed image dimensions along their axis
    if cfg.horiz_kernel_len > w:
        errors.append(
            f"horiz_kernel_len ({cfg.horiz_kernel_len}) must be <= image width ({w})."
        )
    if cfg.vert_kernel_len > h:
        errors.append(
            f"vert_kernel_len ({cfg.vert_kernel_len}) must be <= image height ({h})."
        )

    # Dash length reasonable relative to image size (not strict, just sanity)
    if cfg.dash_length > max(w, h):
        errors.append(
            f"dash_length ({cfg.dash_length}) is larger than the image extent ({max(w, h)})."
        )

    # CLAHE tile size should be <= image dims (sanity)
    tx, ty = cfg.clahe_tile
    if tx > w or ty > h:
        errors.append(
            f"clahe_tile {cfg.clahe_tile} should be <= image size ({w}x{h})."
        )

    if errors:
        msg = "Invalid configuration for this image:\n- " + "\n- ".join(errors)
        raise ValueError(msg)
