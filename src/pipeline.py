import time

import cv2
import numpy as np

from preprocessing import load_gray
from segmentation import segment_number

ROTATION_CODES = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def _run_once(gray, model):
    digits, boxes, vis = segment_number(gray)

    if len(digits) == 0:
        return {
            "number": "", "digits": [], "boxes": [],
            "crops": [], "debug_image": vis, "inference_ms": 0.0,
            "probs": None,
        }

    batch = np.stack(digits).astype(np.float32)

    t0 = time.perf_counter()
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(batch)
        preds = probs.argmax(axis=1).tolist()
    else:
        probs = None
        preds = [int(p) for p in model(batch)]
    ms = (time.perf_counter() - t0) * 1000

    return {
        "number": "".join(str(p) for p in preds),
        "digits": preds,
        "boxes": boxes,
        "crops": digits,
        "debug_image": vis,
        "inference_ms": ms,
        "probs": probs,
    }


def _total_confidence(result):
    """Sum of log-probabilities for the chosen classes.

    Summing (instead of averaging) makes the score stricter for longer
    numbers, which is exactly what we want: an upside-down four-digit number
    needs much stronger evidence than a single ambiguous digit.
    """
    probs = result.get("probs")
    if probs is None or len(probs) == 0:
        return -1e9
    top = np.clip(probs.max(axis=1), 1e-9, 1.0)
    return float(np.log(top).sum())


def _median_aspect(result):
    """Median height/width of the detected boxes."""
    boxes = result.get("boxes") or []
    if not boxes:
        return 0.0
    return float(np.median([h / max(w, 1) for _, _, w, h in boxes]))


def _layout_axis(result):
    """Return "horizontal", "vertical", or "unknown" for the digit layout.

    The box aspect alone is not enough: some writers draw wide digits, and an
    upright "2574" can have a median aspect below 1.  What actually changes
    under a 90-degree rotation is the arrangement of the boxes.  A normal
    number reads left-to-right (large x spread, small y spread); a sideways
    photo becomes a vertical stack (large y spread, small x spread).
    """
    boxes = result.get("boxes") or []
    if len(boxes) < 2:
        return "unknown"
    centers_x = [x + w / 2 for x, _, w, _ in boxes]
    centers_y = [y + h / 2 for _, y, _, h in boxes]
    spread_x = max(centers_x) - min(centers_x)
    spread_y = max(centers_y) - min(centers_y)
    if spread_x > 1.25 * spread_y:
        return "horizontal"
    if spread_y > 1.25 * spread_x:
        return "vertical"
    return "unknown"


def _rotate(gray, angle):
    code = ROTATION_CODES[int(angle) % 360]
    return gray if code is None else cv2.rotate(gray, code)


def _detect_orientation(gray, model):
    """Return the best 0/90/180/270 rotation for a multi-digit photo."""
    result = _run_once(gray, model)
    if len(result["digits"]) < 2:
        return 0

    count = len(result["digits"])
    score = _total_confidence(result)
    axis = _layout_axis(result)

    # A horizontal number can only be upright or upside down.  A clear
    # upside-down page produces a much less likely digit sequence, so the
    # confidence gap is large.  Ambiguous cases stay upright and can be
    # corrected with the manual orientation control.
    if axis == "horizontal":
        flipped = _run_once(cv2.rotate(gray, cv2.ROTATE_180), model)
        if (
            len(flipped["digits"]) >= 2
            and _total_confidence(flipped) > score + 0.20 * count
        ):
            return 180
        return 0

    # A vertical stack means the photo is sideways.  Try both 90-degree
    # rotations; a correct rotation must arrange the digits horizontally
    # again, otherwise it is rejected.  The confidence gain can be small for
    # unusual handwriting, so any improvement is accepted here.
    if axis == "vertical":
        best_angle, best_score = 0, score
        for angle in (90, 270):
            candidate = _run_once(_rotate(gray, angle), model)
            if (
                len(candidate["digits"]) >= 2
                and _layout_axis(candidate) == "horizontal"
                and _total_confidence(candidate) > best_score
            ):
                best_angle, best_score = angle, _total_confidence(candidate)
        return best_angle

    # Ambiguous layout (very short numbers or a tilted baseline).  Only use
    # the box shape as a weak hint, and otherwise leave the image alone.
    if _median_aspect(result) < 0.9:
        best_angle, best_score = 0, score
        for angle in (90, 270):
            candidate = _run_once(_rotate(gray, angle), model)
            if (
                len(candidate["digits"]) >= 2
                and _layout_axis(candidate) == "horizontal"
                and _total_confidence(candidate) > best_score + 0.20 * count
            ):
                best_angle, best_score = angle, _total_confidence(candidate)
        return best_angle

    return 0


def recognize_number(
    gray,
    model,
    auto_orient=True,
    orientation=None,
    orientation_model=None,
):
    """Recognize a number, optionally correcting a rotated photo.

    ``orientation`` forces a specific rotation (0/90/180/270) before
    recognition.  When it is ``None`` and ``auto_orient`` is true, a
    multi-digit image is checked for 180-degree and sideways rotations.
    Single digits are deliberately left alone: a lone 6 and 9 are genuinely
    ambiguous under a 180-degree flip, so guessing would do more harm than
    good.  The UI exposes a manual orientation control for those cases.

    ``orientation_model`` can be a stronger detector (for example the Auto
    ensemble) while ``model`` remains the classifier chosen in the UI.
    """
    if orientation is not None:
        angle = int(orientation) % 360
        result = _run_once(_rotate(gray, angle), model)
        result["orientation"] = angle
        result["auto_rotated"] = False
        return result

    if not auto_orient or min(gray.shape[:2]) < 120:
        result = _run_once(gray, model)
        result["orientation"] = 0
        result["auto_rotated"] = False
        return result

    detector = orientation_model if orientation_model is not None else model
    angle = _detect_orientation(gray, detector)
    result = _run_once(_rotate(gray, angle), model)
    result["orientation"] = angle
    result["auto_rotated"] = angle != 0
    return result


def recognize_from_path(path, model):
    return recognize_number(load_gray(path), model)
