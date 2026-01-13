import cv2
import numpy as np
from typing import List, Tuple


def robust_fitline(points, length: float, center_weight_axis: str = 'y'):
    """
    Robust fit with outlier pruning and simple weighting toward band center.
    Returns two endpoints (pt1, pt2) as float arrays of shape (2,).
    """
    if points is None or len(points) < 2:
        return np.array([0.0, 0.0]), np.array([0.0, 0.0])

    pts = np.array(points, dtype=np.float32)
    [vx, vy, x0, y0] = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)

    V = np.array([vx, vy]).reshape(2)
    P0 = np.array([x0, y0]).reshape(2)
    diffs = pts - P0
    res = np.abs(diffs[:, 0] * (-vy) + diffs[:, 1] * (vx))

    med = np.median(res)
    thr = med * 2.5 if med > 0 else 2.5
    inliers = pts[res <= thr]
    if len(inliers) >= 2:
        if center_weight_axis == 'y':
            ys = inliers[:, 1]
            y_center = (ys.min() + ys.max()) / 2.0
            w = 1.0 / (1e-6 + np.abs(ys - y_center))
        else:
            xs = inliers[:, 0]
            x_center = (xs.min() + xs.max()) / 2.0
            w = 1.0 / (1e-6 + np.abs(xs - x_center))
        w = w.astype(np.float32)
        reps = np.clip((w / w.max()) * 5, 1, 5).astype(int)
        weighted_pts = np.repeat(inliers, reps, axis=0)
        [vx, vy, x0, y0] = cv2.fitLine(weighted_pts, cv2.DIST_L2, 0, 0.01, 0.01)

    pt1 = np.array([x0 - vx * length, y0 - vy * length]).ravel()
    pt2 = np.array([x0 + vx * length, y0 + vy * length]).ravel()
    return pt1, pt2


def filter_pairs_by_thickness(pairs: List[Tuple[float, float, float]], max_dev_ratio: float = 0.45):
    if not pairs:
        return []
    thicknesses = np.array([abs(p[2] - p[1]) for p in pairs], dtype=float)
    med_t = np.median(thicknesses)
    if med_t <= 0:
        med_t = thicknesses.mean() if thicknesses.size else 1.0
    lo = med_t * (1.0 - max_dev_ratio)
    hi = med_t * (1.0 + max_dev_ratio)
    filtered = []
    for (c, a, b), t in zip(pairs, thicknesses):
        if lo <= t <= hi:
            filtered.append((c, (a + b) / 2.0))
    return filtered


def to_int_tuple(pt):
    return (int(round(float(pt[0]))), int(round(float(pt[1]))))
