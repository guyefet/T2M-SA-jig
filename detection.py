
import numpy as np
from typing import Dict, Tuple, Optional, List
from .fitting import robust_fitline, filter_pairs_by_thickness

def _pair_by_axis(points: Optional[np.ndarray], axis_index: int) -> Dict[int, float]:
    d = {}
    if points is None or len(points) == 0:
        return d
    for p in points:
        key = int(round(float(p[axis_index])))
        minor = float(p[1 - axis_index])
        d[key] = minor
    return d

def detect_x_walls(thresh_for_X: np.ndarray,
                   cx: int, band_width: int, scan_margin: int, min_black_run: int,
                   length: float, max_dev_ratio: float):
    h, w = thresh_for_X.shape
    x_left = max(0, cx - band_width // 2)
    x_right = min(w, cx + band_width // 2)

    # Stage 1: raw transitions inside band
    raw_x_left_points = []
    raw_x_right_points = []

    # Stage 2: support points after run-length
    x_left_points = []
    for y in range(scan_margin, h - scan_margin):
        row = thresh_for_X[y, x_left:x_right]
        logged_raw = False
        for i in range(1, len(row)):
            if row[i - 1] == 255 and row[i] == 0:
                if not logged_raw:
                    raw_x_left_points.append((x_left + i, y))
                    logged_raw = True
                run = sum(1 for k in range(i, min(i + 20, len(row))) if row[k] == 0)
                if run >= min_black_run:
                    x_left_points.append((x_left + i, y))
                    break

    pts_x_left = np.array(x_left_points, dtype=np.float32) if x_left_points else None
    pt1_x_left, pt2_x_left = robust_fitline(pts_x_left, length, center_weight_axis='y')

    x_right_points = []
    for y in range(scan_margin, h - scan_margin):
        row = thresh_for_X[y, x_left:x_right]
        logged_raw = False
        for i in range(1, len(row)):
            if row[i - 1] == 0 and row[i] == 255:
                if not logged_raw:
                    raw_x_right_points.append((x_left + i, y))
                    logged_raw = True
                run = sum(1 for k in range(i, min(i + 20, len(row))) if row[k] == 255)
                if run >= min_black_run:
                    x_right_points.append((x_left + i, y))
                    break

    pts_x_right = np.array(x_right_points, dtype=np.float32) if x_right_points else None
    pt1_x_right, pt2_x_right = robust_fitline(pts_x_right, length, center_weight_axis='y')

    # Stage 3: thickness filtering
    left_by_y = _pair_by_axis(pts_x_left, axis_index=1)
    right_by_y = _pair_by_axis(pts_x_right, axis_index=1)
    pairs_vertical = [(float(y), left_by_y[y], right_by_y[y])
                      for y in range(scan_margin, h - scan_margin)
                      if y in left_by_y and y in right_by_y]

    filtered_vertical = filter_pairs_by_thickness(pairs_vertical, max_dev_ratio=max_dev_ratio)
    mid_pts_x = np.array([(x_mid, y) for (y, x_mid) in filtered_vertical], dtype=np.float32) if filtered_vertical else None

    if mid_pts_x is not None and len(mid_pts_x) >= 2:
        mid_x1, mid_x2 = robust_fitline(mid_pts_x, length, center_weight_axis='y')
    else:

        # Fallback only if both X-left and X-right have at least 2 points each
        if (pts_x_left is not None and len(pts_x_left) >= 2 and
                pts_x_right is not None and len(pts_x_right) >= 2):
            mid_x1 = ((pt1_x_left + pt1_x_right) / 2.0).ravel()
            mid_x2 = ((pt2_x_left + pt2_x_right) / 2.0).ravel()
        else:
            # Explicitly mark midline as missing
            mid_x1 = None
            mid_x2 = None

    counts_x = {
        "first": len(raw_x_left_points) + len(raw_x_right_points),
        "second": (len(pts_x_left) if pts_x_left is not None else 0) +
                  (len(pts_x_right) if pts_x_right is not None else 0),
        "third": len(mid_pts_x) if mid_pts_x is not None else 0
    }

    return ((pts_x_left, pts_x_right),
            (pt1_x_left, pt2_x_left),
            (pt1_x_right, pt2_x_right),
            (mid_x1, mid_x2),
            counts_x,
            raw_x_left_points, raw_x_right_points, mid_pts_x)

def detect_z_walls(thresh_for_Z: np.ndarray,
                   cy: int, band_width: int, scan_margin: int, min_black_run: int,
                   length: float, max_dev_ratio: float):
    h, w = thresh_for_Z.shape
    y_top = max(0, cy - band_width // 2)
    y_bottom = min(h, cy + band_width // 2)

    raw_z_top_points = []
    raw_z_bottom_points = []

    z_top_points = []
    for x in range(scan_margin, w - scan_margin):
        col = thresh_for_Z[y_top:y_bottom, x]
        logged_raw = False
        for i in range(1, len(col)):
            if col[i - 1] == 255 and col[i] == 0:
                if not logged_raw:
                    raw_z_top_points.append((x, y_top + i))
                    logged_raw = True
                run = sum(1 for k in range(i, min(i + 20, len(col))) if col[k] == 0)
                if run >= min_black_run:
                    z_top_points.append((x, y_top + i))
                    break

    pts_z_top = np.array(z_top_points, dtype=np.float32) if z_top_points else None
    pt1_z_top, pt2_z_top = robust_fitline(pts_z_top, length, center_weight_axis='x')

    z_bottom_points = []
    for x in range(scan_margin, w - scan_margin):
        col = thresh_for_Z[y_top:y_bottom, x]
        logged_raw = False
        for i in range(1, len(col)):
            if col[i - 1] == 0 and col[i] == 255:
                if not logged_raw:
                    raw_z_bottom_points.append((x, y_top + i))
                    logged_raw = True
                run = sum(1 for k in range(i, min(i + 20, len(col))) if col[k] == 255)
                if run >= min_black_run:
                    z_bottom_points.append((x, y_top + i))
                    break

    pts_z_bottom = np.array(z_bottom_points, dtype=np.float32) if z_bottom_points else None
    pt1_z_bottom, pt2_z_bottom = robust_fitline(pts_z_bottom, length, center_weight_axis='x')

    top_by_x = {int(round(float(p[0]))): float(p[1]) for p in pts_z_top} if pts_z_top is not None else {}
    bottom_by_x = {int(round(float(p[0]))): float(p[1]) for p in pts_z_bottom} if pts_z_bottom is not None else {}

    pairs_horizontal = [(float(x), top_by_x[x], bottom_by_x[x])
                        for x in range(scan_margin, w - scan_margin)
                        if x in top_by_x and x in bottom_by_x]

    filtered_horizontal = filter_pairs_by_thickness(pairs_horizontal, max_dev_ratio=max_dev_ratio)
    mid_pts_z = np.array([(x, y_mid) for (x, y_mid) in filtered_horizontal], dtype=np.float32) if filtered_horizontal else None

    if mid_pts_z is not None and len(mid_pts_z) >= 2:
        mid_z1, mid_z2 = robust_fitline(mid_pts_z, length, center_weight_axis='x')
    else:

        # Fallback only if both Z-top and Z-bottom have at least 2 points each
        if (pts_z_top is not None and len(pts_z_top) >= 2 and
                pts_z_bottom is not None and len(pts_z_bottom) >= 2):
            mid_z1 = ((pt1_z_top + pt1_z_bottom) / 2.0).ravel()
            mid_z2 = ((pt2_z_top + pt2_z_bottom) / 2.0).ravel()
        else:
            # Explicitly mark midline as missing
            mid_z1 = None
            mid_z2 = None

    counts_z = {
        "first": len(raw_z_top_points) + len(raw_z_bottom_points),
        "second": (len(pts_z_top) if pts_z_top is not None else 0) +
                  (len(pts_z_bottom) if pts_z_bottom is not None else 0),
        "third": len(mid_pts_z) if mid_pts_z is not None else 0
    }

    return ((pts_z_top, pts_z_bottom),
            (pt1_z_top, pt2_z_top),
            (pt1_z_bottom, pt2_z_bottom),
            (mid_z1, mid_z2),
            counts_z,
            raw_z_top_points, raw_z_bottom_points, mid_pts_z)
