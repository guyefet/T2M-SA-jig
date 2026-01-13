import cv2
import numpy as np
from .config import Config


def compute_thresholds(gray: np.ndarray, cfg: Config):
    """
    Blur (Gaussian) → CLAHE → Otsu threshold (optionally inverted) → orientation-specific morphology (open).
    Returns:
        thresh_base (uint8),
        thresh_for_X (uint8) : vertical-edge emphasis (X-wall),
        thresh_for_Z (uint8) : horizontal-edge emphasis (Z-wall)
    """
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=cfg.clahe_tile)
    gray_eq = clahe.apply(gray_blur)

    th_type = cv2.THRESH_BINARY_INV if cfg.use_invert else cv2.THRESH_BINARY
    _, thresh_base = cv2.threshold(gray_eq, 0, 255, th_type + cv2.THRESH_OTSU)

    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.horiz_kernel_len, 1))
    vert_kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (1, cfg.vert_kernel_len))
    thresh_horiz = cv2.morphologyEx(thresh_base, cv2.MORPH_OPEN, horiz_kernel)  # Z
    thresh_vert  = cv2.morphologyEx(thresh_base, cv2.MORPH_OPEN, vert_kernel)   # X

    return thresh_base, thresh_vert, thresh_horiz
