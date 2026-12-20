"""
SignBridge Real-Time Inference Engine (Random Forest + Mamdani Fuzzy Logic).

Integrates:
  - MediaPipe Hands landmark detection (CPU-friendly tracking mode)
  - Shared feature extraction (compatible with both 42-feature legacy and 66-feature extended models)
  - Scikit-learn Random Forest probability estimation
  - Mamdani Fuzzy Inference Engine + temporal stability tracking + duplicate-word cooldown

Can be imported as a modular `GestureRecognizer` class by the GUI (`ui/app.py`)
or run directly as a standalone OpenCV webcam preview (`python src/inference.py`).
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import mediapipe as mp
import numpy as np

try:
    from src.dataset import (
        BASE_FEATURE_COUNT,
        DEFAULT_MODEL_PATH,
        EXTENDED_FEATURE_COUNT,
        compute_extended_features_from_base42,
        extract_features_pair,
        mirror_base_features,
    )
    from src.fuzzy_engine import (
        DECISION_ACCEPT,
        DECISION_REJECT,
        DECISION_WAIT,
        FuzzyEvaluation,
        FuzzyGestureEngine,
        StabilityTracker,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset import (
        BASE_FEATURE_COUNT,
        DEFAULT_MODEL_PATH,
        EXTENDED_FEATURE_COUNT,
        compute_extended_features_from_base42,
        extract_features_pair,
        mirror_base_features,
    )
    from fuzzy_engine import (
        DECISION_ACCEPT,
        DECISION_REJECT,
        DECISION_WAIT,
        FuzzyEvaluation,
        FuzzyGestureEngine,
        StabilityTracker,
    )


@dataclass
class RecognitionFrameResult:
    """Per-frame recognition output consumed by CLI and GUI layers."""

    hand_detected: bool
    raw_label: Optional[str]
    display_label: str
    confidence: float
    stability: float
    reliability_score: float
    decision: str
    inference_ms: float
    word_committed: Optional[str] = None
    fuzzy_eval: Optional[FuzzyEvaluation] = None


class GestureRecognizer:
    """
    Stateful recognizer combining Random Forest predictions with Fuzzy Logic
    and temporal stabilization to avoid flickering and repeated word triggers.
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str] = DEFAULT_MODEL_PATH,
        stability_window: int = 8,
        cooldown_seconds: float = 1.6,
        min_detection_confidence: float = 0.65,
        min_tracking_confidence: float = 0.60,
        min_hand_size: float = 0.06,
    ) -> None:
        self.model_path = Path(model_path)
        self.model, self.feature_mode, self.mirror_trained = self._load_model(self.model_path)

        self.stability_tracker = StabilityTracker(window_size=stability_window)
        self.fuzzy_engine = FuzzyGestureEngine()
        self.cooldown_seconds = float(cooldown_seconds)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_hand_size = float(min_hand_size)

        self._last_committed_label: Optional[str] = None
        self._last_commit_time: float = 0.0
        self._hand_left_since_commit: bool = True

        self._mp_hands = mp.solutions.hands
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_drawing_styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        # Runtime statistics
        self.stats: Dict[str, int] = {
            "frames": 0,
            "hand_frames": 0,
            "accepted": 0,
            "waited": 0,
            "rejected": 0,
            "committed_words": 0,
        }

    @staticmethod
    def _load_model(model_path: Path) -> Tuple[Any, str, bool]:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at '{model_path}'. Run 'python src/train_model.py' first."
            )

        try:
            with open(model_path, "rb") as f:
                payload = pickle.load(f)
        except (pickle.UnpicklingError, EOFError, OSError) as exc:
            raise RuntimeError(f"Failed to load model from '{model_path}': {exc}") from exc

        if isinstance(payload, dict) and "model" in payload:
            model = payload["model"]
            feature_mode = payload.get("feature_mode")
            mirror_trained = bool(payload.get("mirror_trained", False))
        else:
            model = payload
            feature_mode = None
            mirror_trained = False

        if not hasattr(model, "predict_proba"):
            raise ValueError("Loaded model does not support predict_proba().")

        n_features = getattr(model, "n_features_in_", BASE_FEATURE_COUNT)
        if feature_mode is None:
            if n_features == BASE_FEATURE_COUNT:
                feature_mode = "base"
            elif n_features == EXTENDED_FEATURE_COUNT:
                feature_mode = "extended"
            else:
                raise ValueError(
                    f"Unsupported model feature count ({n_features}). "
                    f"Expected {BASE_FEATURE_COUNT} or {EXTENDED_FEATURE_COUNT}."
                )

        return model, feature_mode, mirror_trained

    @staticmethod
    def format_label(label: str) -> str:
        """Normalize dataset class names for readable text display."""
        cleaned = label.replace("_", " ").strip()
        if cleaned.islower():
            return cleaned.title()
        return cleaned

    def reset_temporal_state(self) -> None:
        self.stability_tracker.reset()
        self._hand_left_since_commit = True

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    TWO_HAND_PAIRS = (
        ("what", "hi"),
        ("name", "you"),
    )

    def _best_class_for_candidates(
        self,
        feature_rows: np.ndarray,
        num_hands: int = 1,
    ) -> Tuple[str, float]:
        """
        Score one or more candidate feature vectors and return `(best_label, max_prob)`.
        Disambiguates visually similar 2-hand vs 1-hand sign pairs (`What`/`Hi`,
        `Name`/`You`) using detected hand count: 2 hands -> 2-hand sign, 1 hand -> 1-hand sign.
        """
        probs = self.model.predict_proba(feature_rows)
        row_max = np.max(probs, axis=1)
        best_row = int(np.argmax(row_max))
        best_probs = probs[best_row]
        best_col = int(np.argmax(best_probs))
        best_label = str(self.model.classes_[best_col])
        best_conf = float(best_probs[best_col])

        class_map = {str(c).lower(): idx for idx, c in enumerate(self.model.classes_)}
        best_lower = best_label.lower()
        for two_hand_lbl, one_hand_lbl in self.TWO_HAND_PAIRS:
            if best_lower in {two_hand_lbl, one_hand_lbl} and two_hand_lbl in class_map and one_hand_lbl in class_map:
                two_idx = class_map[two_hand_lbl]
                one_idx = class_map[one_hand_lbl]
                combined_conf = float(min(1.0, best_probs[two_idx] + best_probs[one_idx]))
                target_idx = two_idx if num_hands >= 2 else one_idx
                return str(self.model.classes_[target_idx]), combined_conf

        return best_label, best_conf

    def _finalize_prediction(
        self,
        raw_label: str,
        confidence: float,
        start_time: float,
        now: Optional[float] = None,
    ) -> RecognitionFrameResult:
        stability = self.stability_tracker.update(raw_label)
        fuzzy_eval = self.fuzzy_engine.evaluate(confidence, stability)
        inference_ms = (time.perf_counter() - start_time) * 1000.0

        self.stats["frames"] += 1
        self.stats["hand_frames"] += 1
        if fuzzy_eval.decision == DECISION_ACCEPT:
            self.stats["accepted"] += 1
        elif fuzzy_eval.decision == DECISION_WAIT:
            self.stats["waited"] += 1
        else:
            self.stats["rejected"] += 1

        word_committed: Optional[str] = None
        current_time = time.monotonic() if now is None else now
        if fuzzy_eval.decision == DECISION_ACCEPT:
            same_as_last = raw_label == self._last_committed_label
            cooldown_elapsed = (current_time - self._last_commit_time) >= self.cooldown_seconds

            # Never commit the same gesture repeatedly while the hand stays in the same pose.
            # Re-committing the same label requires either a different gesture in between
            # or the hand leaving the frame plus cooldown elapsing.
            if not same_as_last or (self._hand_left_since_commit and cooldown_elapsed):
                word_committed = self.format_label(raw_label)
                self._last_committed_label = raw_label
                self._last_commit_time = current_time
                self._hand_left_since_commit = False
                self.stats["committed_words"] += 1

        if fuzzy_eval.decision != DECISION_REJECT:
            display_label = self.format_label(raw_label)
        elif confidence >= 0.25:
            display_label = f"{self.format_label(raw_label)} (Low Conf.)"
        else:
            display_label = "Uncertain Sign"
        return RecognitionFrameResult(
            hand_detected=True,
            raw_label=raw_label,
            display_label=display_label,
            confidence=confidence,
            stability=stability,
            reliability_score=fuzzy_eval.reliability_score,
            decision=fuzzy_eval.decision,
            inference_ms=inference_ms,
            word_committed=word_committed,
            fuzzy_eval=fuzzy_eval,
        )

    def predict_from_features(self, features: np.ndarray, now: Optional[float] = None) -> RecognitionFrameResult:
        """
        Run Random Forest + Fuzzy Inference on an already-extracted feature vector.
        If the loaded model was not mirror-trained, evaluates both original and
        horizontally mirrored orientations for Left/Right hand invariance.
        """
        t0 = time.perf_counter()
        if self.mirror_trained:
            batch = features.reshape(1, -1)
        else:
            mirrored_base = mirror_base_features(features[:BASE_FEATURE_COUNT])
            mirrored = (
                compute_extended_features_from_base42(mirrored_base)
                if self.feature_mode == "extended"
                else mirrored_base
            )
            batch = np.vstack([features.reshape(1, -1), mirrored.reshape(1, -1)])

        raw_label, confidence = self._best_class_for_candidates(batch)
        return self._finalize_prediction(raw_label, confidence, t0, now=now)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        draw_landmarks: bool = True,
        return_primary_landmarks: bool = False,
        return_all_landmarks: bool = False,
    ) -> (
        Tuple[np.ndarray, RecognitionFrameResult]
        | Tuple[np.ndarray, RecognitionFrameResult, Optional[Any]]
        | Tuple[np.ndarray, RecognitionFrameResult, list, list]
    ):
        """
        Process a BGR OpenCV frame: detect up to 2 hands, draw landmarks for all
        detected hands, and return `(annotated_frame, RecognitionFrameResult)`
        (or also landmarks/handedness when requested for Hybrid mode).
        """
        t0 = time.perf_counter()
        output_frame = frame_bgr.copy()
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._hands.process(frame_rgb)

        valid_hands = []
        valid_handedness = []
        handedness_list = results.multi_handedness or []
        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                if idx < len(handedness_list) and handedness_list[idx].classification:
                    hand_score = float(handedness_list[idx].classification[0].score)
                    if hand_score < self.min_detection_confidence:
                        continue

                xs = [lm.x for lm in hand_landmarks.landmark]
                ys = [lm.y for lm in hand_landmarks.landmark]
                if max(max(xs) - min(xs), max(ys) - min(ys)) < self.min_hand_size:
                    continue

                valid_hands.append(hand_landmarks)
                if idx < len(handedness_list):
                    valid_handedness.append(handedness_list[idx])

        if not valid_hands:
            self.stats["frames"] += 1
            self.stability_tracker.update(None)
            self._hand_left_since_commit = True
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            res_empty = RecognitionFrameResult(
                hand_detected=False,
                raw_label=None,
                display_label="No Hand",
                confidence=0.0,
                stability=0.0,
                reliability_score=0.0,
                decision=DECISION_REJECT,
                inference_ms=elapsed_ms,
            )
            if return_all_landmarks:
                return output_frame, res_empty, [], []
            return (output_frame, res_empty, None) if return_primary_landmarks else (output_frame, res_empty)

        candidate_rows = []
        for hand_landmarks in valid_hands:
            if draw_landmarks:
                self._mp_drawing.draw_landmarks(
                    output_frame,
                    hand_landmarks,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_drawing_styles.get_default_hand_landmarks_style(),
                    self._mp_drawing_styles.get_default_hand_connections_style(),
                )
            orig_feat, mir_feat = extract_features_pair(hand_landmarks, feature_mode=self.feature_mode)
            candidate_rows.append(orig_feat)
            if not self.mirror_trained:
                candidate_rows.append(mir_feat)

        batch = np.vstack(candidate_rows)
        raw_label, confidence = self._best_class_for_candidates(batch, num_hands=len(valid_hands))
        res = self._finalize_prediction(raw_label, confidence, t0)
        if return_all_landmarks:
            return output_frame, res, valid_hands, valid_handedness
        if return_primary_landmarks:
            return output_frame, res, valid_hands[0]
        return output_frame, res


def run_cli_inference(model_path: Path = DEFAULT_MODEL_PATH, camera_index: int = 0) -> None:
    """Standalone OpenCV window mode for quick CLI testing."""
    try:
        recognizer = GestureRecognizer(model_path=model_path)
    except Exception as exc:
        print(f"Initialization error: {exc}")
        sys.exit(1)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        recognizer.close()
        print(f"Error: Could not open webcam (camera index {camera_index}).")
        sys.exit(1)

    print("SignBridge CLI Inference started. Press 'Q' to quit.")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Warning: Webcam stream ended.")
                break

            frame = cv2.flip(frame, 1)
            annotated, res = recognizer.process_frame(frame, draw_landmarks=True)

            if res.decision == DECISION_ACCEPT:
                banner_color = (34, 139, 34)
            elif res.decision == DECISION_WAIT:
                banner_color = (0, 165, 255)
            else:
                banner_color = (40, 40, 180)

            cv2.rectangle(annotated, (0, 0), (430, 105), (20, 20, 20), -1)
            cv2.putText(
                annotated,
                f"Sign: {res.display_label}",
                (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"Decision: {res.decision}",
                (12, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                banner_color,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"Conf: {res.confidence:.2f} | Stab: {res.stability:.2f} | Rel: {res.reliability_score:.1f}%",
                (12, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow("SignBridge - Fuzzy Gesture Inference", annotated)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SignBridge real-time fuzzy gesture inference.")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Path to trained model.p")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index")
    args = parser.parse_args()
    run_cli_inference(model_path=args.model_path, camera_index=args.camera)


if __name__ == "__main__":
    main()
