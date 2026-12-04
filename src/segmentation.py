import cv2
import numpy as np

from preprocessing import prepare_ink, remove_small_noise, normalize_digit

MIN_BOX_AREA = 25


def prepare_number_image(gray, min_area=10):
    """Binary mask used only to locate digits (the model sees the soft ink map)."""
    ink = prepare_ink(gray)
    mask = (ink > 22).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return remove_small_noise(mask, min_area=min_area)


def find_boxes(binary):
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in contours]


def _main_cluster(boxes):
    """Keep the group of boxes that most likely belongs to the number.

    Phone photos often contain extra high-contrast marks far away from the
    digits (paper edges, table texture, a finger).  Those marks used to slip
    through as extra "digits".  Digits of one number are close to each other,
    so we keep the largest connected cluster of boxes and discard isolated
    blobs.  The gap is measured edge-to-edge and scaled by the smaller box,
    which works for both horizontal and vertical (rotated) layouts.
    """
    if len(boxes) <= 1:
        return list(boxes)

    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(len(boxes)):
        ax, ay, aw, ah = boxes[i]
        for j in range(i + 1, len(boxes)):
            bx, by, bw, bh = boxes[j]
            dx = max(0, bx - (ax + aw), ax - (bx + bw))
            dy = max(0, by - (ay + ah), ay - (by + bh))
            scale = max(min(ah, bh), min(aw, bw), 1)
            reach = 1.0 * scale
            if dx <= reach and dy <= reach:
                union(i, j)

    groups = {}
    for i in range(len(boxes)):
        groups.setdefault(find(i), []).append(boxes[i])

    def score(group):
        area = sum(w * h for _, _, w, h in group)
        return (len(group), area)

    best = max(groups.values(), key=score)
    return list(best)


def filter_boxes(boxes, img_shape, min_ratio=0.08):
    H, W = img_shape[:2]
    border = max(2, int(round(0.01 * min(H, W))))
    keep = []
    for x, y, w, h in boxes:
        if w < 3 or h < 3:
            continue
        # Long paper borders / photo edges are not digits.
        if w > 0.95 * W and h < 0.04 * H:
            continue
        if h > 0.95 * H and w < 0.04 * W:
            continue
        keep.append((int(x), int(y), int(w), int(h)))
    if not keep:
        return []

    # Group nearby boxes first, so a digit that is slightly cropped by the
    # photo edge can still be rescued when it sits next to the number.
    keep = _main_cluster(keep)
    max_size = max(max(w, h) for _, _, w, h in keep)
    sizes = sorted(max(w, h) for _, _, w, h in keep)
    median_size = sizes[len(sizes) // 2]

    result = []
    for x, y, w, h in keep:
        if max(w, h) < min_ratio * max_size:
            continue
        touches_border = (
            x <= border or y <= border or x + w >= W - border or y + h >= H - border
        )
        # A huge blob touching the frame is background (a finger, a table
        # edge, a shadow), not a digit.  Small, digit-sized boxes that only
        # graze the frame are usually real digits the photo cropped a little.
        if touches_border and max(w, h) > 2.2 * median_size:
            continue
        result.append((x, y, w, h))
    return result


def _union(a, b):
    x0 = min(a[0], b[0])
    y0 = min(a[1], b[1])
    x1 = max(a[0] + a[2], b[0] + b[2])
    y1 = max(a[1] + a[3], b[1] + b[3])
    return [x0, y0, x1 - x0, y1 - y0]


def merge_boxes(boxes, x_gap=0.08, y_gap=0.35):
    """Join fragments that belong to the same digit (broken strokes, dots).

    Only a clearly smaller fragment (a dot, a detached stroke) may be merged
    into a larger box.  Two boxes of similar size are separate digits even
    when they are written close together, so a tightly spaced number is not
    glued into one wide blob.
    """
    boxes = [list(map(int, b)) for b in boxes]
    changed = True
    while changed:
        changed = False
        merged = []
        for box in boxes:
            for i, other in enumerate(merged):
                ox = min(box[0] + box[2], other[0] + other[2]) - max(box[0], other[0])
                oy = min(box[1] + box[3], other[1] + other[3]) - max(box[1], other[1])
                area_box = box[2] * box[3]
                area_other = other[2] * other[3]
                small_area = min(area_box, area_other)
                large_area = max(area_box, area_other)
                size_ratio = small_area / max(large_area, 1)
                same_row = oy > 0.25 * min(box[3], other[3])
                same_col = ox > 0.25 * min(box[2], other[2])
                close_x = ox > -x_gap * min(box[2], other[2])
                close_y = oy > -y_gap * min(box[3], other[3])
                if size_ratio < 0.35 and ((same_row and close_x) or (same_col and close_y)):
                    merged[i] = _union(box, other)
                    changed = True
                    break
            else:
                merged.append(box)
        boxes = merged
    return [tuple(b) for b in boxes]


def sort_boxes(boxes):
    return sorted(boxes, key=lambda b: b[0])


def draw_boxes(gray, boxes):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(vis, str(i), (x, max(y - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return vis


def crop_digits(binary, boxes):
    return [binary[y:y + h, x:x + w] for (x, y, w, h) in boxes]


def segment_number(gray):
    ink = prepare_ink(gray)
    H, W = ink.shape
    mask = (ink > 22).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = max(MIN_BOX_AREA, int(H * W * 0.0002))
    boxes = []
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area < min_area or w < 3 or h < 3:
            continue
        boxes.append((int(x), int(y), int(w), int(h)))

    boxes = filter_boxes(boxes, gray.shape)
    boxes = merge_boxes(boxes)
    boxes = filter_boxes(boxes, gray.shape)
    boxes = sort_boxes(boxes)

    digits = []
    kept = []
    for x, y, w, h in boxes:
        mx = max(2, int(round(w * 0.12)))
        my = max(2, int(round(h * 0.12)))
        x0, y0 = max(0, x - mx), max(0, y - my)
        x1, y1 = min(W, x + w + mx), min(H, y + h + my)
        digit = normalize_digit(ink[y0:y1, x0:x1])
        if digit is None or float(digit.max()) < 0.12:
            continue
        digits.append(digit)
        kept.append((x, y, w, h))

    return digits, kept, draw_boxes(gray, kept)
