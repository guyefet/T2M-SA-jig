from dataclasses import dataclass
from typing import Tuple

@dataclass
class Config:
    # --- INPUT SOURCE ---
    use_camera: bool = False         # True -> use camera; False -> use image_path
    camera_index: int = 1            # try 0 or 1 depending on Dino‑Lite device
    image_path: str = "dino3.jpg"    # used when use_camera=False

    # --- DETECTION BANDS & VALIDATION ---
    center_band_width: int = 80
    scan_margin: int = 20
    min_black_run: int = 6

    # --- DRAWING ---
    dash_length: int = 10
    line_thickness_sides: int = 1
    line_thickness_mid: int = 1

    # --- THRESH CONFIG (Concept 3) ---
    clahe_clip: float = 2.0
    clahe_tile: Tuple[int, int] = (8, 8)
    use_invert: bool = True
    horiz_kernel_len: int = 25
    vert_kernel_len: int = 25

    # --- MIDLINE PAIR FILTERING ---
    max_dev_ratio: float = 0.45

    # ---- DETECTION QUALITY LIMIT ----
    min_stage1_points: int = 1000  # Minimum points required in Stage 1 to proceed

