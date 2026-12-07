"""Canonical AU regions for the Grounding diagnosis.

Each AU's region is the tight bounding rectangle of a fixed set of MediaPipe
face-mesh landmarks, expanded by an AU-specific padding and clipped to the image.
The landmark sets and paddings below are the ones behind the released
data/benchmark/landmark_boxes.json.
"""

# ── AU landmark indices (MediaPipe 468-point canonical model) ─────────────────
AU_LANDMARKS: dict[str, list[int]] = {
    "AU1":  [107, 105, 66,  336, 334, 296],            # medial (inner) brow only
    "AU2":  [46, 53, 52, 65, 55, 70,  276, 283, 282, 295, 285, 300],
    "AU4":  [107, 55, 336, 285,  70, 300, 63, 105, 296, 334,  9, 168, 6],
    "AU5":  [159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7, 33,
             386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382, 362],
    "AU6":  [117, 118, 119, 120, 121, 47, 126, 142, 36, 205, 206, 207, 187,
             346, 347, 348, 349, 350, 277, 355, 371, 266, 425, 426, 427, 411],
    "AU9":  [98, 99, 97,  5, 6, 197, 195, 19,  327, 326, 354,  126, 355],
    "AU10": [0, 37, 39, 40, 185, 61, 91, 181, 84, 17,
             314, 405, 321, 375, 291, 409, 270, 269, 267],
    "AU12": [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
             62, 76, 77, 90, 180, 85, 86, 87, 88, 89, 96,
             292, 306, 307, 320, 404, 315, 316, 317, 318, 319, 325],
    "AU14": [50, 205, 101, 36, 204, 194, 135, 214, 207, 187,
             280, 425, 330, 266, 424, 418, 364, 434, 427, 411],
    "AU15": [61, 146, 91, 181, 84,  291, 375, 321, 405, 314,
             58, 172, 136, 150, 149, 176, 148, 152,  288, 397, 365, 379, 378, 400, 377],
    "AU17": [175, 199, 200, 152, 18, 83, 84, 194, 32, 140,
             313, 421, 423, 262, 369, 395, 431],
    "AU20": [61, 76, 77, 90, 180, 85, 86, 87, 88, 89, 96,
             291, 306, 307, 320, 404, 315, 316, 317, 318, 319, 325,  61, 291],
    "AU25": [0, 37, 39, 40, 185, 61, 146, 91, 181, 84, 17,
             314, 405, 321, 375, 291, 409, 270, 269, 267,
             13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14,  87, 178, 88, 95, 78],
    "AU26": [152, 175, 199, 200,  148, 176, 149, 150, 136, 172, 58,
             288, 397, 365, 379, 378, 400, 377],
}

# Padding (h, t, b): horizontal on both sides, top, bottom — fractions of image width / height.
AU_PADDING: dict[str, tuple[float, float, float]] = {
    "AU1":  (0.03, 0.03, 0.02),
    "AU2":  (0.03, 0.10, 0.02),
    "AU4":  (0.04, 0.08, 0.02),
    "AU5":  (0.02, 0.03, 0.02),
    "AU6":  (0.02, 0.03, 0.02),
    "AU9":  (0.04, 0.16, 0.01),
    "AU10": (0.03, 0.02, 0.03),
    "AU12": (0.08, 0.04, 0.04),
    "AU14": (0.04, 0.02, 0.03),
    "AU15": (0.04, 0.02, 0.03),
    "AU17": (0.04, 0.02, 0.03),
    "AU20": (0.10, 0.04, 0.04),
    "AU25": (0.05, 0.02, 0.03),
    "AU26": (0.04, 0.03, 0.04),
}


def landmark_bbox(lms, indices: list[int], xp: float, ytp: float, ybp: float) -> list[float] | None:
    pts = [(lms[i].x, lms[i].y) for i in indices if i < len(lms)]
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1 = max(0.0, min(xs) - xp)
    y1 = max(0.0, min(ys) - ytp)
    x2 = min(1.0, max(xs) + xp)
    y2 = min(1.0, max(ys) + ybp)
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
