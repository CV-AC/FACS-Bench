"""Face alignment for FACS-Bench: RetinaFace 5-point landmarks → similarity
transform → 224 x 224 crop.

The template below is the mean position of the RetinaFace landmarks on the face
crops used for the paper (120 frames over DISFA / BP4D / BP4D+, symmetrised), so
crops produced with it have the same geometry as those the models were evaluated
on. Coordinates are in pixels of a 224 x 224 crop:
left eye, right eye, nose tip, left mouth corner, right mouth corner
(left / right as they appear in the image).
"""

import numpy as np
from PIL import Image

CROP_SIZE = 224
TEMPLATE_224 = np.array([
    [75.7, 105.8],     # left eye
    [148.3, 105.8],    # right eye
    [112.0, 146.7],    # nose tip
    [81.2, 180.75],    # left mouth corner
    [142.8, 180.75],   # right mouth corner
], dtype=np.float64)


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity (rotation, uniform scale, translation) mapping
    src points onto dst points (Umeyama, 1991). Returns a 2x3 matrix."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    cov = d.T @ s / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / s.var(0).sum()
    t = mu_d - scale * R @ mu_s
    return np.hstack([scale * R, t[:, None]])


def align_face(img: Image.Image, landmarks, size: int = CROP_SIZE) -> Image.Image:
    """Warp `img` so that its five landmarks land on the template."""
    template = TEMPLATE_224 * (size / CROP_SIZE)
    M = similarity_transform(np.asarray(landmarks), template)       # image -> crop
    Minv = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]             # crop -> image (PIL convention)
    return img.transform((size, size), Image.AFFINE, tuple(Minv.flatten()),
                         resample=Image.BICUBIC)


class RetinaFaceDetector:
    """RetinaFace (ResNet-50) face detector with 5-point landmarks.

    Uses the `retinaface-pytorch` package (pip install retinaface-pytorch); the
    weights are downloaded on first use.
    """

    def __init__(self, device: str = "cuda", max_size: int = 1024,
                 confidence_threshold: float = 0.7):
        from retinaface.pre_trained_models import get_model

        self.model = get_model("resnet50_2020-07-20", max_size=max_size, device=device)
        self.model.eval()
        self.confidence_threshold = confidence_threshold

    def detect(self, img: Image.Image) -> "np.ndarray | None":
        """Landmarks (5, 2) of the most prominent face, or None if no face is found."""
        faces = self.model.predict_jsons(np.asarray(img.convert("RGB")),
                                         confidence_threshold=self.confidence_threshold)
        faces = [f for f in faces if f.get("score", -1) > 0 and f.get("landmarks")]
        if not faces:
            return None
        area = lambda f: (f["bbox"][2] - f["bbox"][0]) * (f["bbox"][3] - f["bbox"][1])
        return np.asarray(max(faces, key=area)["landmarks"], dtype=np.float64)
