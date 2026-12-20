"""
SignBridge Fuzzy Inference Engine (Mamdani-type).

Evaluates the reliability of a hand gesture prediction by combining:
  1. Random Forest prediction probability (confidence in [0.0, 1.0])
  2. Temporal prediction stability across consecutive frames (stability in [0.0, 1.0])

Produces:
  - Crisp reliability score in [0.0, 100.0] via Centroid defuzzification
  - Actionable decision:
      * "Reject gesture"
      * "Wait for stable prediction"
      * "Accept gesture"
  - Full fuzzification and rule-firing diagnostics for transparency
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np


DECISION_REJECT = "Reject gesture"
DECISION_WAIT = "Wait for stable prediction"
DECISION_ACCEPT = "Accept gesture"


def trimf(x: np.ndarray | float, params: Tuple[float, float, float]) -> np.ndarray | float:
    """Triangular membership function defined by (a, b, c) with a <= b <= c."""
    a, b, c = params
    x_arr = np.asarray(x, dtype=np.float64)
    y = np.zeros_like(x_arr, dtype=np.float64)

    if b > a:
        left = (x_arr >= a) & (x_arr <= b)
        y[left] = (x_arr[left] - a) / (b - a)
    if c > b:
        right = (x_arr >= b) & (x_arr <= c)
        y[right] = (c - x_arr[right]) / (c - b)
    y[x_arr == b] = 1.0
    y = np.clip(y, 0.0, 1.0)
    return float(y) if np.ndim(x) == 0 else y


def trapmf(x: np.ndarray | float, params: Tuple[float, float, float, float]) -> np.ndarray | float:
    """Trapezoidal membership function defined by (a, b, c, d) with a <= b <= c <= d."""
    a, b, c, d = params
    x_arr = np.asarray(x, dtype=np.float64)
    y = np.zeros_like(x_arr, dtype=np.float64)

    if b > a:
        rising = (x_arr > a) & (x_arr < b)
        y[rising] = (x_arr[rising] - a) / (b - a)
    y[(x_arr >= b) & (x_arr <= c)] = 1.0
    if d > c:
        falling = (x_arr > c) & (x_arr < d)
        y[falling] = (d - x_arr[falling]) / (d - c)
    y = np.clip(y, 0.0, 1.0)
    return float(y) if np.ndim(x) == 0 else y


@dataclass(frozen=True)
class FuzzyEvaluation:
    """Structured result returned by the Mamdani fuzzy inference engine."""

    confidence: float
    stability: float
    reliability_score: float
    decision: str
    confidence_memberships: Dict[str, float]
    stability_memberships: Dict[str, float]
    output_strengths: Dict[str, float]


class StabilityTracker:
    """
    Computes temporal prediction stability across a sliding window of frames.

    Dividing by the full configured window size prevents the first 1-2 frames
    from falsely reporting 100% stability before enough temporal evidence exists.
    """

    def __init__(self, window_size: int = 8) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = window_size
        self._history: Deque[Optional[str]] = deque(maxlen=window_size)

    def reset(self) -> None:
        """Clear frame history (e.g., when hand leaves the frame)."""
        self._history.clear()

    def update(self, label: Optional[str]) -> float:
        """
        Record the current frame's predicted label (or None if no hand detected)
        and return the updated temporal stability in [0.0, 1.0].
        """
        self._history.append(label)
        if label is None:
            return 0.0
        counts = Counter(item for item in self._history if item is not None)
        return float(counts[label] / self.window_size)

    @property
    def history(self) -> List[Optional[str]]:
        return list(self._history)


class FuzzyGestureEngine:
    """
    Mamdani Fuzzy Inference System (FIS) for gesture recognition reliability.

    Inputs:
        - confidence in [0.0, 1.0]: max class probability from Random Forest
        - stability  in [0.0, 1.0]: temporal consistency across consecutive frames

    Fuzzy Sets (Inputs):
        Confidence:
            Low:    trapmf(0.00, 0.00, 0.35, 0.55)
            Medium: trimf (0.40, 0.62, 0.80)
            High:   trapmf(0.68, 0.85, 1.00, 1.00)
        Stability:
            Low:    trapmf(0.00, 0.00, 0.25, 0.50)
            Medium: trimf (0.35, 0.58, 0.80)
            High:   trapmf(0.65, 0.82, 1.00, 1.00)

    Output Universe U = [0, 100] (Reliability Score):
        Reject: trapmf(0.0, 0.0, 20.0, 42.0)
        Wait:   trimf (30.0, 50.0, 70.0)
        Accept: trapmf(58.0, 78.0, 100.0, 100.0)

    9-Rule Complete Fuzzy Rule Base:
        1. IF conf is Low    AND stab is Low    THEN decision is Reject
        2. IF conf is Low    AND stab is Medium THEN decision is Reject
        3. IF conf is Low    AND stab is High   THEN decision is Reject
        4. IF conf is Medium AND stab is Low    THEN decision is Reject
        5. IF conf is Medium AND stab is Medium THEN decision is Wait
        6. IF conf is Medium AND stab is High   THEN decision is Accept
        7. IF conf is High   AND stab is Low    THEN decision is Wait
        8. IF conf is High   AND stab is Medium THEN decision is Wait
        9. IF conf is High   AND stab is High   THEN decision is Accept
    """

    # Complete 3x3 Mamdani rule matrix: (confidence_term, stability_term) -> output_term
    RULES: Dict[Tuple[str, str], str] = {
        ("Low", "Low"): "Reject",
        ("Low", "Medium"): "Reject",
        ("Low", "High"): "Reject",
        ("Medium", "Low"): "Reject",
        ("Medium", "Medium"): "Wait",
        ("Medium", "High"): "Accept",
        ("High", "Low"): "Wait",
        ("High", "Medium"): "Wait",
        ("High", "High"): "Accept",
    }

    def __init__(
        self,
        reject_threshold: float = 40.0,
        accept_threshold: float = 65.0,
    ) -> None:
        if not (0.0 <= reject_threshold < accept_threshold <= 100.0):
            raise ValueError("Thresholds must satisfy 0 <= reject_threshold < accept_threshold <= 100")
        self.reject_threshold = reject_threshold
        self.accept_threshold = accept_threshold

        # Precompute discrete universe and output membership arrays for fast inference
        self.universe = np.linspace(0.0, 100.0, 201)
        self._output_mfs = {
            "Reject": trapmf(self.universe, (0.0, 0.0, 20.0, 42.0)),
            "Wait": trimf(self.universe, (30.0, 50.0, 70.0)),
            "Accept": trapmf(self.universe, (58.0, 78.0, 100.0, 100.0)),
        }

    @staticmethod
    def fuzzify_confidence(confidence: float) -> Dict[str, float]:
        c = float(np.clip(confidence, 0.0, 1.0))
        return {
            "Low": float(trapmf(c, (0.0, 0.0, 0.30, 0.48))),
            "Medium": float(trimf(c, (0.36, 0.58, 0.78))),
            "High": float(trapmf(c, (0.66, 0.83, 1.0, 1.0))),
        }

    @staticmethod
    def fuzzify_stability(stability: float) -> Dict[str, float]:
        s = float(np.clip(stability, 0.0, 1.0))
        return {
            "Low": float(trapmf(s, (0.0, 0.0, 0.25, 0.50))),
            "Medium": float(trimf(s, (0.35, 0.58, 0.80))),
            "High": float(trapmf(s, (0.65, 0.82, 1.0, 1.0))),
        }

    def evaluate(self, confidence: float, stability: float) -> FuzzyEvaluation:
        """Run fuzzification, rule firing (MIN), aggregation (MAX), and centroid defuzzification."""
        conf_clipped = float(np.clip(confidence, 0.0, 1.0))
        stab_clipped = float(np.clip(stability, 0.0, 1.0))

        conf_mu = self.fuzzify_confidence(conf_clipped)
        stab_mu = self.fuzzify_stability(stab_clipped)

        # Aggregate firing strengths per consequent linguistic term (MAX across matching rules)
        output_strengths: Dict[str, float] = {"Reject": 0.0, "Wait": 0.0, "Accept": 0.0}
        for (conf_term, stab_term), out_term in self.RULES.items():
            # Mamdani MIN T-norm for AND antecedent
            firing_strength = min(conf_mu[conf_term], stab_mu[stab_term])
            if firing_strength > output_strengths[out_term]:
                output_strengths[out_term] = firing_strength

        # Implication (MIN clipping) and aggregation (MAX union)
        aggregated = np.zeros_like(self.universe)
        for out_term, strength in output_strengths.items():
            if strength > 0.0:
                clipped = np.minimum(strength, self._output_mfs[out_term])
                aggregated = np.maximum(aggregated, clipped)

        # Centroid defuzzification
        area = float(np.sum(aggregated))
        if area <= 1e-9:
            score = 0.0
        else:
            score = float(np.sum(self.universe * aggregated) / area)

        if score >= self.accept_threshold:
            decision = DECISION_ACCEPT
        elif score >= self.reject_threshold:
            decision = DECISION_WAIT
        else:
            decision = DECISION_REJECT

        return FuzzyEvaluation(
            confidence=conf_clipped,
            stability=stab_clipped,
            reliability_score=score,
            decision=decision,
            confidence_memberships=conf_mu,
            stability_memberships=stab_mu,
            output_strengths=output_strengths,
        )


# ==============================================================================
# Dynamic ISL Gesture Fuzzy Decision Layer (DTW + Margin + Sequence Quality)
# ==============================================================================

DYNAMIC_ACCEPT = "ACCEPT"
DYNAMIC_RETRY = "RETRY"
DYNAMIC_REJECT = "REJECT"


@dataclass(frozen=True)
class DynamicFuzzyEvaluation:
    """Structured result from the Dynamic ISL Mamdani fuzzy decision engine."""

    distance_ratio: float
    relative_margin: float
    sequence_quality: float
    decision_score: float
    decision: str
    distance_memberships: Dict[str, float]
    margin_memberships: Dict[str, float]
    quality_memberships: Dict[str, float]
    output_strengths: Dict[str, float]


class DynamicFuzzyEngine:
    """
    Mamdani Fuzzy Inference System for Dynamic ISL DTW Matching.

    Inputs (no probabilistic assumptions):
      1. distance_ratio = best_dtw_distance / threshold
           - Close:      trapmf(0.00, 0.00, 0.55, 0.88)
           - Borderline: trimf (0.68, 0.95, 1.22)
           - Far:        trapmf(1.05, 1.30, 5.00, 5.00)
      2. relative_margin = (second_best - best) / max(best, 1e-4)
           - Ambiguous:  trapmf(0.00, 0.00, 0.06, 0.16)
           - Moderate:   trimf (0.10, 0.24, 0.42)
           - Clear:      trapmf(0.30, 0.50, 10.0, 10.0)
      3. sequence_quality in [0.0, 1.0]
           - Poor:       trapmf(0.00, 0.00, 0.38, 0.62)
           - Fair:       trimf (0.48, 0.70, 0.86)
           - Good:       trapmf(0.75, 0.88, 1.00, 1.00)

    Output Universe U = [0, 100]:
      - REJECT: trapmf(0, 0, 20, 42)     -> score < 38.0
      - RETRY:  trimf (30, 50, 70)       -> 38.0 <= score < 65.0
      - ACCEPT: trapmf(58, 78, 100, 100) -> score >= 65.0
    """

    @staticmethod
    def _build_rules() -> Dict[Tuple[str, str, str], str]:
        rules: Dict[Tuple[str, str, str], str] = {}
        for dist_term in ("Close", "Borderline", "Far"):
            for margin_term in ("Ambiguous", "Moderate", "Clear"):
                for qual_term in ("Poor", "Fair", "Good"):
                    # Rule group 1: Clearly unmatched DTW distance -> REJECT
                    if dist_term == "Far":
                        out = DYNAMIC_REJECT
                    # Rule group 2: Poor recording quality -> REJECT
                    elif qual_term == "Poor":
                        out = DYNAMIC_REJECT
                    # Rule group 3: Close match with adequate quality
                    elif dist_term == "Close":
                        if margin_term in ("Clear", "Moderate"):
                            out = DYNAMIC_ACCEPT
                        else:
                            # Close distance, but second-best class is nearly tied -> RETRY
                            out = DYNAMIC_RETRY
                    # Rule group 4: Borderline distance (near threshold)
                    else:
                        if margin_term == "Ambiguous":
                            out = DYNAMIC_REJECT
                        else:
                            out = DYNAMIC_RETRY
                    rules[(dist_term, margin_term, qual_term)] = out
        return rules

    RULES: Dict[Tuple[str, str, str], str] = _build_rules.__func__()

    def __init__(
        self,
        retry_threshold: float = 38.0,
        accept_threshold: float = 65.0,
    ) -> None:
        if not (0.0 <= retry_threshold < accept_threshold <= 100.0):
            raise ValueError("Thresholds must satisfy 0 <= retry_threshold < accept_threshold <= 100")
        self.retry_threshold = retry_threshold
        self.accept_threshold = accept_threshold

        self.universe = np.linspace(0.0, 100.0, 201)
        self._output_mfs = {
            DYNAMIC_REJECT: trapmf(self.universe, (0.0, 0.0, 20.0, 42.0)),
            DYNAMIC_RETRY: trimf(self.universe, (30.0, 50.0, 70.0)),
            DYNAMIC_ACCEPT: trapmf(self.universe, (58.0, 78.0, 100.0, 100.0)),
        }

    @staticmethod
    def fuzzify_distance_ratio(ratio: float) -> Dict[str, float]:
        r = float(np.clip(ratio, 0.0, 5.0))
        return {
            "Close": float(trapmf(r, (0.0, 0.0, 0.55, 0.88))),
            "Borderline": float(trimf(r, (0.68, 0.95, 1.22))),
            "Far": float(trapmf(r, (1.05, 1.30, 5.0, 5.0))),
        }

    @staticmethod
    def fuzzify_margin(relative_margin: float) -> Dict[str, float]:
        m = float(np.clip(relative_margin, 0.0, 10.0))
        return {
            "Ambiguous": float(trapmf(m, (0.0, 0.0, 0.06, 0.16))),
            "Moderate": float(trimf(m, (0.10, 0.24, 0.42))),
            "Clear": float(trapmf(m, (0.30, 0.50, 10.0, 10.0))),
        }

    @staticmethod
    def fuzzify_quality(quality: float) -> Dict[str, float]:
        q = float(np.clip(quality, 0.0, 1.0))
        return {
            "Poor": float(trapmf(q, (0.0, 0.0, 0.38, 0.62))),
            "Fair": float(trimf(q, (0.48, 0.70, 0.86))),
            "Good": float(trapmf(q, (0.75, 0.88, 1.0, 1.0))),
        }

    def evaluate(
        self,
        dtw_distance: float,
        threshold: float,
        margin: float,
        sequence_quality: float,
        has_runner_up: bool = True,
    ) -> DynamicFuzzyEvaluation:
        """Evaluate DTW distance, inter-class margin, and sequence quality via Mamdani FIS."""
        if not np.isfinite(dtw_distance):
            ratio = 5.0
        else:
            ratio = float(dtw_distance / max(threshold, 1e-6))

        if not has_runner_up or not np.isfinite(margin):
            rel_margin = 0.50
        else:
            rel_margin = float(max(0.0, margin) / max(dtw_distance, 1e-4))

        qual = float(np.clip(sequence_quality, 0.0, 1.0))

        dist_mu = self.fuzzify_distance_ratio(ratio)
        margin_mu = self.fuzzify_margin(rel_margin)
        qual_mu = self.fuzzify_quality(qual)

        output_strengths = {DYNAMIC_REJECT: 0.0, DYNAMIC_RETRY: 0.0, DYNAMIC_ACCEPT: 0.0}
        for (d_term, m_term, q_term), out_term in self.RULES.items():
            strength = min(dist_mu[d_term], margin_mu[m_term], qual_mu[q_term])
            if strength > output_strengths[out_term]:
                output_strengths[out_term] = strength

        aggregated = np.zeros_like(self.universe)
        for out_term, strength in output_strengths.items():
            if strength > 0.0:
                clipped = np.minimum(strength, self._output_mfs[out_term])
                aggregated = np.maximum(aggregated, clipped)

        area = float(np.sum(aggregated))
        score = 0.0 if area <= 1e-9 else float(np.sum(self.universe * aggregated) / area)

        if score >= self.accept_threshold:
            decision = DYNAMIC_ACCEPT
        elif score >= self.retry_threshold:
            decision = DYNAMIC_RETRY
        else:
            decision = DYNAMIC_REJECT

        return DynamicFuzzyEvaluation(
            distance_ratio=ratio,
            relative_margin=rel_margin,
            sequence_quality=qual,
            decision_score=score,
            decision=decision,
            distance_memberships=dist_mu,
            margin_memberships=margin_mu,
            quality_memberships=qual_mu,
            output_strengths=output_strengths,
        )
