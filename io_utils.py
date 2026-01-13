import cv2
import numpy as np


def load_image_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise IOError(f"Image not found: {path}")
    return img


def to_gray(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def capture_frame_from_camera(index: int) -> np.ndarray:
    """Open video feed, show live frames, and capture one on 'p' or quit on 'q'."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise IOError(f"Cannot open camera at index {index}")

    window_name = "Live Camera - Press 'p' to capture, 'q' to quit"
    print("Press 'p' to capture an image for processing, or 'q' to quit.")
    captured = None
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera.")
            break
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('p'):
            captured = frame.copy()
            print("Image captured for processing.")
            break
        elif key == ord('q'):
            print("Quit without capturing.")
            break

    cap.release()
    cv2.destroyWindow(window_name)
    if captured is None:
        cv2.destroyAllWindows()
        raise SystemExit(0)
    return captured
