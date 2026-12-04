from os import path

import cv2
import numpy as np

MIN_NOISE_AREA = 15


def load_gray(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise(gray, kernel_size=5):
    return cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)


def normalize_illumination(gray):
    h, w = gray.shape[:2]
    k = max(31, (min(h, w) // 15) | 1)
    k = min(k, 101, (min(h, w) // 2) * 2 - 1)
    k = max(3, k)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cv2.divide(gray, background, scale=255)


def binarize(gray):
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    if (binary == 255).mean() > 0.5:
        binary = cv2.bitwise_not(binary)
    return binary


def remove_small_noise(binary, min_area=MIN_NOISE_AREA):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean = np.zeros_like(binary)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            clean[labels == i] = 255
    return clean


def prepare_ink(gray, low=10):
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    norm = normalize_illumination(gray)
    ink = cv2.subtract(255, norm)
    ink[ink < low] = 0
    return ink


def pad_to_square(binary, ref=None, margin=0.2):
    pts = cv2.findNonZero((binary > 0).astype(np.uint8))
    if pts is None:
        return np.zeros((28, 28), dtype=np.uint8)

    x, y, w, h = cv2.boundingRect(pts)
    digit = binary[y:y + h, x:x + w]

    side = max(h, w, 1)
    canvas = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = digit

    m = int(round(side * margin))
    return cv2.copyMakeBorder(canvas, m, m, m, m, cv2.BORDER_CONSTANT, value=0)


def resize_normalize(img, size=28):
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def normalize_digit(crop, size=28, margin=0.15, rescale=False):
    """Tight-crop one digit, center it, and resize it like the training data.

    ``rescale`` is off by default: the training images keep their original
    ink brightness, and forcing every crop to 255 makes thin pen strokes look
    much heavier than anything the model saw during training.  This matters
    for phone photos, where Otsu + rescaling previously destroyed accuracy.
    """
    crop = np.asarray(crop)
    if crop.size == 0:
        return None

    mask = (crop > 10).astype(np.uint8)
    pts = cv2.findNonZero(mask)
    if pts is None:
        return None

    x, y, w, h = cv2.boundingRect(pts)
    digit = crop[y:y + h, x:x + w].astype(np.float32)

    side = max(h, w, 1)
    pad = int(round(side * margin))
    canvas = np.zeros((side + 2 * pad, side + 2 * pad), dtype=np.float32)
    y0 = (canvas.shape[0] - h) // 2
    x0 = (canvas.shape[1] - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = digit

    if rescale:
        values = canvas[canvas > 0]
        if values.size:
            hi = float(np.percentile(values, 99))
            if hi > 1:
                canvas = np.clip(canvas * (255.0 / hi), 0, 255)

    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA) / 255.0


def preprocess_digit(binary, ref=None, size=28):
    clean = remove_small_noise(binary)
    return normalize_digit(clean, size=size)
