"""
Dataset loading and shared landmark feature extraction for SignBridge.

Supports both:
  - "base": 42 normalized (x, y) landmark coordinates (legacy HGRS compatibility)
  - "extended": 42 base coordinates + 24 engineered geometric features
                (10 finger joint angles, 5 finger extension ratios, 9 key distances/orientations)
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.p"

BASE_FEATURE_COUNT = 42
EXTENDED_FEATURE_COUNT = 70


def extract_base_features(hand_landmarks: Any) -> List[float]:
    """
    Extract the original 42 normalized (x, y) landmark coordinates from MediaPipe hand_landmarks.
    Uses uniform bounding-box scaling to preserve aspect ratio.
    """
    x_list = [lm.x for lm in hand_landmarks.landmark]
    y_list = [lm.y for lm in hand_landmarks.landmark]

    min_x, max_x = min(x_list), max(x_list)
    min_y, max_y = min(y_list), max(y_list)

    scale_factor = max(max_x - min_x, max_y - min_y)
    if scale_factor <= 1e-9:
        scale_factor = 1.0

    features: List[float] = []
    for lm in hand_landmarks.landmark:
        features.append((lm.x - min_x) / scale_factor)
        features.append((lm.y - min_y) / scale_factor)
    return features


def _angle_between(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Compute the normalized interior angle at p2 formed by (p1-p2) and (p3-p2) in [0, 1]."""
    v1 = p1 - p2
    v2 = p3 - p2
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 <= 1e-9 or n2 <= 1e-9:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos_theta) / np.pi)


def compute_extended_features_from_base42(base_42: Sequence[float]) -> np.ndarray:
    """
    Given 42 normalized (x, y) coordinates, return the 70-element extended feature vector:
      - 42 base normalized coordinates
      - 10 finger joint angles (2 per finger)
      - 5 bounded finger extension ratios: tip / (tip + mcp) in [0, 1]
      - 7 direct inter-landmark distances in the normalized [0, 1] bounding box
      - 6 orientation & finger-straightness cues (separates pointing vs thumbs-up)
    """
    base = np.asarray(base_42, dtype=np.float64)
    if base.shape != (BASE_FEATURE_COUNT,):
        raise ValueError(f"Expected 42 base features, got shape {base.shape}")

    pts = base.reshape(21, 2)
    wrist = pts[0]

    # 1. Finger joint angles (10 angles)
    angle_triplets = [
        (1, 2, 3), (2, 3, 4),       # Thumb
        (5, 6, 7), (6, 7, 8),       # Index
        (9, 10, 11), (10, 11, 12),  # Middle
        (13, 14, 15), (14, 15, 16), # Ring
        (17, 18, 19), (18, 19, 20), # Pinky
    ]
    angles = [_angle_between(pts[a], pts[b], pts[c]) for a, b, c in angle_triplets]

    # 2. Bounded finger extension ratios in [0, 1] (avoids division blowup on foreshortened hands)
    extension_pairs = [(4, 2), (8, 5), (12, 9), (16, 13), (20, 17)]
    extensions = []
    for tip_idx, base_idx in extension_pairs:
        tip_dist = float(np.linalg.norm(pts[tip_idx] - wrist))
        base_dist = float(np.linalg.norm(pts[base_idx] - wrist))
        extensions.append(tip_dist / (tip_dist + base_dist + 1e-6))

    # 3. Direct normalized distances in [0, sqrt(2)] (no unstable palm_size division)
    dist_pairs = [
        (4, 8), (4, 12), (4, 16), (4, 20),  # Thumb-to-fingertip pinch distances
        (8, 12), (12, 16), (16, 20),        # Adjacent fingertip spread distances
    ]
    distances = [float(np.linalg.norm(pts[i] - pts[j])) for i, j in dist_pairs]

    # 4. Orientation & finger-straightness cues (distinguishes Good Job vs You vs Rock)
    idx_seg = (
        float(np.linalg.norm(pts[6] - pts[5]))
        + float(np.linalg.norm(pts[7] - pts[6]))
        + float(np.linalg.norm(pts[8] - pts[7]))
        + 1e-6
    )
    thm_seg = float(np.linalg.norm(pts[3] - pts[2])) + float(np.linalg.norm(pts[4] - pts[3])) + 1e-6
    cues = [
        float(pts[4, 1] - pts[0, 1]),                                   # Thumb tip vs wrist Y
        float(pts[8, 1] - pts[5, 1]),                                   # Index tip vs index MCP Y
        float(pts[8, 1] - pts[4, 1]),                                   # Index tip vs thumb tip Y
        float(np.linalg.norm(pts[8] - pts[5]) / idx_seg),               # Index straightness [0, 1]
        float(np.linalg.norm(pts[4] - pts[2]) / thm_seg),               # Thumb straightness [0, 1]
        float(np.linalg.norm(pts[4] - wrist) - np.linalg.norm(pts[8] - wrist)),  # Thumb vs index reach
    ]

    engineered = np.asarray(angles + extensions + distances + cues, dtype=np.float64)
    return np.concatenate([base, engineered])


def mirror_base_features(base_42: Sequence[float]) -> np.ndarray:
    """
    Horizontally mirror 42 normalized (x, y) coordinates so Left/Right hands
    produce matching feature representations without altering dataset files.
    """
    mirrored = np.asarray(base_42, dtype=np.float64).copy()
    xs = mirrored[0::2]
    mirrored[0::2] = xs.max() - xs
    return mirrored


def extract_features(hand_landmarks: Any, feature_mode: str = "base") -> np.ndarray:
    """
    Shared feature extractor used by data collection, training, and live inference.
    """
    base = extract_base_features(hand_landmarks)
    if feature_mode == "base":
        return np.asarray(base, dtype=np.float64)
    if feature_mode == "extended":
        return compute_extended_features_from_base42(base)
    raise ValueError(f"Unknown feature_mode: {feature_mode!r}. Expected 'base' or 'extended'.")


def extract_features_pair(hand_landmarks: Any, feature_mode: str = "base") -> Tuple[np.ndarray, np.ndarray]:
    """Return `(original_features, horizontally_mirrored_features)` for handedness invariance."""
    base = extract_base_features(hand_landmarks)
    mirrored_base = mirror_base_features(base)
    if feature_mode == "base":
        return np.asarray(base, dtype=np.float64), mirrored_base
    if feature_mode == "extended":
        return (
            compute_extended_features_from_base42(base),
            compute_extended_features_from_base42(mirrored_base),
        )
    raise ValueError(f"Unknown feature_mode: {feature_mode!r}. Expected 'base' or 'extended'.")


def load_data(
    data_dir: str | os.PathLike[str] = DEFAULT_DATA_DIR,
    feature_mode: str = "base",
    return_groups: bool = False,
) -> Tuple[np.ndarray, np.ndarray] | Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load all *.pickle class datasets from `data_dir`.

    Parameters
    ----------
    data_dir:
        Directory containing `<label>.pickle` files (each a list of 42-float samples).
    feature_mode:
        "base" (42 features) or "extended" (66 features).
    return_groups:
        If True, also return a 1D integer array of contiguous recording block IDs
        suitable for GroupKFold / block-wise temporal evaluation.
    """
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    data: List[np.ndarray] = []
    labels: List[str] = []
    groups: List[int] = []

    pickle_files = sorted(f for f in data_path.iterdir() if f.is_file() and f.suffix == ".pickle")
    if not pickle_files:
        empty_x = np.empty((0, BASE_FEATURE_COUNT if feature_mode == "base" else EXTENDED_FEATURE_COUNT), dtype=np.float64)
        empty_y = np.empty((0,), dtype=str)
        return (empty_x, empty_y, np.empty((0,), dtype=int)) if return_groups else (empty_x, empty_y)

    for class_idx, filepath in enumerate(pickle_files):
        with open(filepath, "rb") as f:
            file_data = pickle.load(f)

        label = filepath.stem
        n_samples = len(file_data)
        if n_samples == 0:
            continue

        # Assign contiguous within-class block IDs (4 contiguous blocks per class) so
        # temporal/session evaluation avoids leaking nearly identical adjacent frames.
        num_blocks = 4 if n_samples >= 40 else 2
        block_size = int(np.ceil(n_samples / num_blocks))

        for idx, sample in enumerate(file_data):
            if len(sample) != BASE_FEATURE_COUNT:
                raise ValueError(
                    f"Sample {idx} in {filepath.name} has {len(sample)} features; expected {BASE_FEATURE_COUNT}."
                )
            if feature_mode == "base":
                feat = np.asarray(sample, dtype=np.float64)
            elif feature_mode == "extended":
                feat = compute_extended_features_from_base42(sample)
            else:
                raise ValueError(f"Unknown feature_mode: {feature_mode!r}")

            data.append(feat)
            labels.append(label)
            groups.append(class_idx * 100 + (idx // block_size))

    x_arr = np.asarray(data, dtype=np.float64)
    y_arr = np.asarray(labels)
    if return_groups:
        return x_arr, y_arr, np.asarray(groups, dtype=np.int64)
    return x_arr, y_arr
