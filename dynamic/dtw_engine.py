"""
Memory-conscious Dynamic Time Warping (DTW) engine for isolated ISL gestures.

Features:
  - Supports variable-length feature sequences (T1 x D vs T2 x D)
  - Vectorized frame-to-frame Euclidean distance computation
  - O(M) two-row dynamic programming with optional Sakoe-Chiba band
  - Length-normalized DTW distance: DTW(A, B) / (len(A) + len(B))
  - Validation-based threshold calibration (Leave-One-Out intra vs inter distances)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from dynamic.landmark_features import DYNAMIC_FEATURE_DIM, extract_sequence_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DYNAMIC_DATA_DIR = PROJECT_ROOT / "data" / "dynamic"
DEFAULT_DTW_CONFIG_PATH = PROJECT_ROOT / "models" / "dtw_config.json"


@dataclass(frozen=True)
class DynamicTemplate:
    """Single stored dynamic gesture recording."""

    label: str
    filepath: Path
    features: np.ndarray  # shape (T, D), float32


@dataclass(frozen=True)
class DTWMatchResult:
    """Structured result from matching an input sequence against stored templates."""

    matched_label: str  # Best label or "UNKNOWN" when rejected by threshold
    best_label: Optional[str]
    best_distance: float
    second_best_label: Optional[str]
    second_best_distance: float
    margin: float
    threshold: float
    per_class_distances: Dict[str, float]


def compute_dtw_distance(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    band_ratio: Optional[float] = 0.35,
) -> float:
    """
    Compute symmetric length-normalized Dynamic Time Warping distance between
    two 2D feature sequences `seq_a` (N, D) and `seq_b` (M, D).

    Uses a memory-conscious O(M) two-row DP buffer and an optional Sakoe-Chiba
    diagonal constraint (`band_ratio`) for fast CPU execution.
    """
    a = np.asarray(seq_a, dtype=np.float32)
    b = np.asarray(seq_b, dtype=np.float32)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("Input sequences must be 2D arrays of shape (T, D).")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"Feature dimension mismatch: {a.shape[1]} vs {b.shape[1]}.")

    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return float("inf")

    # Vectorized pairwise Euclidean distance matrix (N x M)
    a_sq = np.sum(a * a, axis=1, keepdims=True)
    b_sq = np.sum(b * b, axis=1, keepdims=True).T
    sq_dists = np.maximum(a_sq + b_sq - 2.0 * (a @ b.T), 0.0)
    frame_dists = np.sqrt(sq_dists, dtype=np.float32)

    if band_ratio is not None:
        window = max(int(np.ceil(max(n, m) * band_ratio)), abs(n - m) + 2)
    else:
        window = max(n, m)

    inf = np.float32(1e18)
    prev = np.full(m + 1, inf, dtype=np.float32)
    curr = np.full(m + 1, inf, dtype=np.float32)
    prev[0] = 0.0

    for i in range(1, n + 1):
        curr.fill(inf)
        # Center j proportionally along the diagonal so different lengths warp cleanly
        center = int(round((i / float(n)) * m))
        j_start = max(1, center - window)
        j_end = min(m, center + window)
        row_dists = frame_dists[i - 1]

        for j in range(j_start, j_end + 1):
            best_prev = prev[j]
            if curr[j - 1] < best_prev:
                best_prev = curr[j - 1]
            if prev[j - 1] < best_prev:
                best_prev = prev[j - 1]
            # Symmetric slope weighting: diagonal step costs 2*d or 1*d; standard (1,1,1) normalized by (n+m)
            curr[j] = row_dists[j - 1] + best_prev

        prev, curr = curr, prev

    raw_cost = float(prev[m])
    if raw_cost >= float(inf) * 0.5:
        return float("inf")
    return raw_cost / float(n + m)


class DTWMatcher:
    """Loads dynamic ISL templates, calibrates thresholds, and performs DTW matching."""

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DYNAMIC_DATA_DIR,
        config_path: str | Path = DEFAULT_DTW_CONFIG_PATH,
        rejection_threshold: Optional[float] = None,
        band_ratio: Optional[float] = 0.35,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.config_path = Path(config_path)
        self.band_ratio = band_ratio
        self.templates: List[DynamicTemplate] = []
        self.default_threshold = 2.8
        self._explicit_threshold = rejection_threshold is not None
        self.rejection_threshold = self._load_threshold(rejection_threshold)
        self.load_templates()
        if not self._explicit_threshold and not self.config_path.exists() and len(self.templates) >= 2:
            self.calibrate_threshold(save_config=False)

    def _load_threshold(self, explicit_threshold: Optional[float]) -> float:
        if explicit_threshold is not None:
            return float(explicit_threshold)
        if self.config_path.exists():
            try:
                cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
                if "rejection_threshold" in cfg:
                    return float(cfg["rejection_threshold"])
            except Exception:
                pass
        return self.default_threshold

    def load_templates(self) -> int:
        """Load all valid `.npz` gesture templates from `data_dir/<label>/*.npz`."""
        self.templates.clear()
        if not self.data_dir.exists():
            return 0

        for label_dir in sorted(p for p in self.data_dir.iterdir() if p.is_dir()):
            label = label_dir.name
            for npz_path in sorted(label_dir.glob("*.npz")):
                try:
                    with np.load(npz_path, allow_pickle=False) as z:
                        feats = np.asarray(z["features"], dtype=np.float32) if "features" in z else None
                        # Automatically upgrade legacy 1-hand 84D templates to unified 172D space
                        if (feats is None or feats.ndim != 2 or feats.shape[1] != DYNAMIC_FEATURE_DIM) and "landmarks" in z:
                            v_mask = z["valid_mask"] if "valid_mask" in z else None
                            feats, _ = extract_sequence_features(z["landmarks"], v_mask)
                        if feats is None or feats.ndim != 2 or len(feats) < 2:
                            continue
                        self.templates.append(DynamicTemplate(label=label, filepath=npz_path, features=feats))
                except Exception:
                    continue
        return len(self.templates)

    @property
    def labels(self) -> List[str]:
        return sorted({t.label for t in self.templates})

    def template_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for t in self.templates:
            counts[t.label] = counts.get(t.label, 0) + 1
        return dict(sorted(counts.items()))

    def match(
        self,
        sequence_features: np.ndarray,
        exclude_filepath: Optional[Path] = None,
    ) -> DTWMatchResult:
        """
        Compare `sequence_features` against loaded templates and return the best match,
        second-best match, separation margin, and thresholded decision (`UNKNOWN` if far).
        """
        if not self.templates:
            return DTWMatchResult(
                matched_label="UNKNOWN",
                best_label=None,
                best_distance=float("inf"),
                second_best_label=None,
                second_best_distance=float("inf"),
                margin=0.0,
                threshold=self.rejection_threshold,
                per_class_distances={},
            )

        per_class: Dict[str, float] = {}
        for tmpl in self.templates:
            if exclude_filepath is not None and tmpl.filepath == exclude_filepath:
                continue
            dist = compute_dtw_distance(sequence_features, tmpl.features, band_ratio=self.band_ratio)
            prev = per_class.get(tmpl.label)
            if prev is None or dist < prev:
                per_class[tmpl.label] = dist

        if not per_class:
            return DTWMatchResult(
                matched_label="UNKNOWN",
                best_label=None,
                best_distance=float("inf"),
                second_best_label=None,
                second_best_distance=float("inf"),
                margin=0.0,
                threshold=self.rejection_threshold,
                per_class_distances={},
            )

        ranked = sorted(per_class.items(), key=lambda kv: kv[1])
        best_label, best_dist = ranked[0]
        if len(ranked) > 1:
            second_label, second_dist = ranked[1]
            margin = float(second_dist - best_dist)
        else:
            second_label, second_dist = None, float("inf")
            margin = float(best_dist * 0.5)

        matched = best_label if best_dist <= self.rejection_threshold else "UNKNOWN"
        return DTWMatchResult(
            matched_label=matched,
            best_label=best_label,
            best_distance=float(best_dist),
            second_best_label=second_label,
            second_best_distance=float(second_dist),
            margin=float(margin),
            threshold=self.rejection_threshold,
            per_class_distances=per_class,
        )

    def calibrate_threshold(self, save_config: bool = True) -> Dict[str, float | int | str]:
        """
        Calibrate rejection threshold using Leave-One-Out validation across recorded
        templates (requires >= 2 samples in at least one class).
        """
        counts = self.template_counts()
        intra_dists: List[float] = []
        inter_dists: List[float] = []

        for tmpl in self.templates:
            same_best = float("inf")
            diff_best = float("inf")
            for other in self.templates:
                if other.filepath == tmpl.filepath:
                    continue
                d = compute_dtw_distance(tmpl.features, other.features, band_ratio=self.band_ratio)
                if other.label == tmpl.label:
                    if d < same_best:
                        same_best = d
                else:
                    if d < diff_best:
                        diff_best = d
            if np.isfinite(same_best):
                intra_dists.append(same_best)
            if np.isfinite(diff_best):
                inter_dists.append(diff_best)

        if not intra_dists:
            return {
                "status": "insufficient_data",
                "rejection_threshold": self.rejection_threshold,
                "templates_total": len(self.templates),
            }

        intra_p90 = float(np.percentile(intra_dists, 90))
        intra_max = float(np.max(intra_dists))
        if inter_dists:
            inter_p10 = float(np.percentile(inter_dists, 10))
            if inter_p10 > intra_p90:
                calibrated = 0.5 * (intra_p90 + inter_p10)
            else:
                # Overlapping distributions: favor tight acceptance around 95th intra percentile
                calibrated = float(np.percentile(intra_dists, 95))
        else:
            # With only 1 class recorded (no negative inter-class samples yet),
            # allow sufficient headroom above intra_max so genuine repeats aren't stuck in RETRY.
            calibrated = max(intra_max * 1.65, intra_p90 * 1.85)

        calibrated = round(max(0.25, calibrated), 4)
        self.rejection_threshold = calibrated

        result: Dict[str, float | int | str] = {
            "status": "calibrated",
            "rejection_threshold": calibrated,
            "intra_mean": round(float(np.mean(intra_dists)), 4),
            "intra_p90": round(intra_p90, 4),
            "inter_mean": round(float(np.mean(inter_dists)), 4) if inter_dists else 0.0,
            "inter_p10": round(float(np.percentile(inter_dists, 10)), 4) if inter_dists else 0.0,
            "templates_total": len(self.templates),
            "num_classes": len(counts),
        }

        if save_config:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

        return result
