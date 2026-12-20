"""
Dynamic Indian Sign Language (ISL) Gesture Inference Engine & CLI.

Pipeline:
  Webcam -> MediaPipe Hands (video tracking) -> 3D Wrist/Scale-Normalized
  Temporal Sequence -> DTW Template Matching -> Fuzzy Decision (ACCEPT/RETRY/REJECT)

Can be imported via `DynamicGestureRecognizer` by `ui/app.py` or run standalone:
  python dynamic/dynamic_inference.py
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import mediapipe as mp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynamic.dtw_engine import (
    DEFAULT_DTW_CONFIG_PATH,
    DEFAULT_DYNAMIC_DATA_DIR,
    DTWMatchResult,
    DTWMatcher,
)
from dynamic.landmark_features import (
    MAX_HANDS,
    NUM_LANDMARKS,
    SequenceQuality,
    extract_sequence_features,
    extract_two_hand_frame,
)
from src.fuzzy_engine import (
    DYNAMIC_ACCEPT,
    DYNAMIC_REJECT,
    DYNAMIC_RETRY,
    DynamicFuzzyEngine,
    DynamicFuzzyEvaluation,
)

MAX_RECORDING_FRAMES = 65
MIN_VALID_FRAMES = 10
AUTO_STOP_MISSING_FRAMES = 6
AUTO_STOP_STILL_FRAMES = 7
AUTO_STILL_MOTION_THRESHOLD = 0.018
AUTO_START_MOTION_THRESHOLD = 0.025
AUTO_COOLDOWN_SECONDS = 0.9


@dataclass
class DynamicRecognitionResult:
    """Result of classifying one isolated dynamic gesture sequence."""

    predicted_word: str  # Accepted ISL word or "UNKNOWN"
    best_candidate: Optional[str]
    dtw_distance: float
    second_best_distance: float
    margin: float
    threshold: float
    quality: SequenceQuality
    fuzzy_decision: str  # ACCEPT | RETRY | REJECT
    fuzzy_score: float
    recognition_ms: float
    status_message: str
    dtw_result: Optional[DTWMatchResult] = None
    fuzzy_eval: Optional[DynamicFuzzyEvaluation] = None


class DynamicGestureRecognizer:
    """
    Isolated dynamic ISL recognizer combining MediaPipe tracking, DTW matching,
    and Mamdani fuzzy decision-making.
    """

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DYNAMIC_DATA_DIR,
        config_path: str | Path = DEFAULT_DTW_CONFIG_PATH,
        rejection_threshold: Optional[float] = None,
        min_detection_confidence: float = 0.60,
        min_tracking_confidence: float = 0.55,
    ) -> None:
        self.matcher = DTWMatcher(
            data_dir=data_dir,
            config_path=config_path,
            rejection_threshold=rejection_threshold,
        )
        self.fuzzy_engine = DynamicFuzzyEngine()
        self.min_detection_confidence = float(min_detection_confidence)

        self._mp_hands = mp.solutions.hands
        self._mp_drawing = mp.solutions.drawing_utils
        self._mp_drawing_styles = mp.solutions.drawing_styles
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.recording: bool = False
        self._buffer: List[object] = []
        self._auto_missing_streak: int = 0
        self._auto_still_streak: int = 0
        self._auto_valid_count: int = 0
        self._prev_hand_frame: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._auto_cooldown_until: float = 0.0
        self._waiting_for_reset: bool = False

    def reload_templates(self) -> int:
        """Reload `.npz` templates from disk and calibrate threshold if no saved config exists."""
        count = self.matcher.load_templates()
        if not self.matcher._explicit_threshold and not self.matcher.config_path.exists() and count >= 2:
            self.matcher.calibrate_threshold(save_config=False)
        return count

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
            self._hands = None

    def start_recording(self) -> None:
        """Begin capturing a fresh isolated dynamic gesture sequence."""
        self._buffer.clear()
        self._auto_missing_streak = 0
        self._auto_still_streak = 0
        self._auto_valid_count = 0
        self._prev_hand_frame = None
        self.recording = True

    def cancel_recording(self) -> None:
        """Discard the active recording buffer without classifying."""
        self.recording = False
        self._buffer.clear()
        self._auto_missing_streak = 0
        self._auto_still_streak = 0
        self._auto_valid_count = 0
        self._prev_hand_frame = None
        self._waiting_for_reset = False

    @property
    def recorded_frame_count(self) -> int:
        return len(self._buffer)

    @staticmethod
    def _normalized_frame_motion(
        prev_frame: Optional[Tuple[np.ndarray, np.ndarray]],
        curr_frame: Optional[Tuple[np.ndarray, np.ndarray]],
    ) -> float:
        if prev_frame is None or curr_frame is None:
            return 0.0
        prev_pts, prev_mask = prev_frame
        curr_pts, curr_mask = curr_frame
        # Backward compatibility if single (21, 3) arrays are passed directly
        if not isinstance(prev_mask, np.ndarray) or prev_pts.ndim == 2:
            return 0.0
        motions = []
        for slot in range(MAX_HANDS):
            if prev_mask[slot] and curr_mask[slot]:
                p_h, c_h = prev_pts[slot], curr_pts[slot]
                rel = c_h - c_h[0:1]
                scale = max(float(np.linalg.norm(rel, axis=1).max()), 1e-4)
                wrist_step = float(np.linalg.norm(c_h[0] - p_h[0])) / scale
                tip_step = (
                    float(
                        np.linalg.norm(
                            (c_h[[4, 8, 12, 16, 20]] - c_h[0:1]) - (p_h[[4, 8, 12, 16, 20]] - p_h[0:1]),
                            axis=1,
                        ).mean()
                    )
                    / scale
                )
                motions.append(wrist_step + tip_step)
        return max(motions) if motions else 0.0

    def process_hand_array(
        self,
        hand_frame: Optional[Tuple[np.ndarray, np.ndarray]],
        auto_capture: bool = False,
    ) -> None:
        """
        Update dynamic sequence buffer & auto-capture state from a `(pts_2x21x3, mask_2)`
        tuple (or `None` if no hand). Allows Hybrid mode to share one MediaPipe pass.
        """
        self._last_auto_result = getattr(self, "_last_auto_result", None)
        has_hand = hand_frame is not None and bool(np.any(hand_frame[1]))
        curr_norm = hand_frame if has_hand else None
        motion = self._normalized_frame_motion(self._prev_hand_frame, curr_norm)
        now = time.monotonic()

        if auto_capture and not self.recording:
            if curr_norm is None:
                self._waiting_for_reset = False
            elif now >= self._auto_cooldown_until:
                if not self._waiting_for_reset or motion >= AUTO_START_MOTION_THRESHOLD:
                    if motion >= AUTO_START_MOTION_THRESHOLD or self._prev_hand_frame is None:
                        self._waiting_for_reset = False
                        self.start_recording()

        if self.recording:
            if len(self._buffer) < MAX_RECORDING_FRAMES:
                self._buffer.append(curr_norm)
                if curr_norm is not None:
                    self._auto_valid_count += 1
                    self._auto_missing_streak = 0
                    if motion < AUTO_STILL_MOTION_THRESHOLD:
                        self._auto_still_streak += 1
                    else:
                        self._auto_still_streak = 0
                else:
                    self._auto_missing_streak += 1
                    self._auto_still_streak = 0

            if auto_capture:
                hand_exited = self._auto_missing_streak >= AUTO_STOP_MISSING_FRAMES
                hand_paused = self._auto_valid_count >= 14 and self._auto_still_streak >= AUTO_STOP_STILL_FRAMES
                cap_reached = len(self._buffer) >= MAX_RECORDING_FRAMES

                if hand_exited or hand_paused or cap_reached:
                    if self._auto_valid_count >= MIN_VALID_FRAMES:
                        self._last_auto_result = self.stop_and_classify()
                        self._auto_cooldown_until = now + AUTO_COOLDOWN_SECONDS
                        self._waiting_for_reset = True
                    else:
                        self.cancel_recording()

        self._prev_hand_frame = curr_norm

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        draw_landmarks: bool = True,
        auto_capture: bool = False,
    ) -> Tuple[np.ndarray, bool]:
        """
        Track up to 2 hands in a live BGR frame.
        Returns `(annotated_frame, hand_detected)`.
        """
        output = frame_bgr.copy()
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._hands.process(frame_rgb)

        frame_pts, frame_mask = extract_two_hand_frame(
            results.multi_hand_landmarks,
            results.multi_handedness,
            min_confidence=self.min_detection_confidence,
        )
        has_hand = bool(np.any(frame_mask))

        if draw_landmarks and results.multi_hand_landmarks:
            handedness_list = results.multi_handedness or []
            for idx, hand_lm in enumerate(results.multi_hand_landmarks):
                if idx < len(handedness_list) and handedness_list[idx].classification:
                    if float(handedness_list[idx].classification[0].score) < self.min_detection_confidence:
                        continue
                self._mp_drawing.draw_landmarks(
                    output,
                    hand_lm,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_drawing_styles.get_default_hand_landmarks_style(),
                    self._mp_drawing_styles.get_default_hand_connections_style(),
                )

        self.process_hand_array((frame_pts, frame_mask) if has_hand else None, auto_capture=auto_capture)
        return output, has_hand

    def pop_auto_result(self) -> Optional[DynamicRecognitionResult]:
        """Return and clear the latest auto-captured classification result, if any."""
        res = getattr(self, "_last_auto_result", None)
        self._last_auto_result = None
        return res

    def stop_and_classify(self) -> DynamicRecognitionResult:
        """Stop recording and classify the captured landmark sequence via DTW + Fuzzy Logic."""
        self.recording = False
        captured = list(self._buffer)
        self._buffer.clear()
        return self.classify_landmarks_sequence(captured)

    def classify_landmarks_sequence(
        self,
        landmarks_list: List[Optional[np.ndarray]],
        exclude_filepath: Optional[Path] = None,
    ) -> DynamicRecognitionResult:
        """Classify a sequence of `(21, 3)` landmark arrays (with optional `None` frames)."""
        t0 = time.perf_counter()

        if not landmarks_list:
            q_empty = SequenceQuality(0, 0, 1.0, 0, 0.0, 0.0)
            return DynamicRecognitionResult(
                predicted_word="UNKNOWN",
                best_candidate=None,
                dtw_distance=float("inf"),
                second_best_distance=float("inf"),
                margin=0.0,
                threshold=self.matcher.rejection_threshold,
                quality=q_empty,
                fuzzy_decision=DYNAMIC_REJECT,
                fuzzy_score=0.0,
                recognition_ms=(time.perf_counter() - t0) * 1000.0,
                status_message="Empty recording. Hold hand in frame and try again.",
            )

        features, quality = extract_sequence_features(landmarks_list, min_valid_frames=MIN_VALID_FRAMES)
        if quality.valid_frames < MIN_VALID_FRAMES or len(features) < MIN_VALID_FRAMES:
            return DynamicRecognitionResult(
                predicted_word="UNKNOWN",
                best_candidate=None,
                dtw_distance=float("inf"),
                second_best_distance=float("inf"),
                margin=0.0,
                threshold=self.matcher.rejection_threshold,
                quality=quality,
                fuzzy_decision=DYNAMIC_REJECT,
                fuzzy_score=0.0,
                recognition_ms=(time.perf_counter() - t0) * 1000.0,
                status_message=f"Recording too short ({quality.valid_frames} valid frames). Please repeat.",
            )

        return self.classify_feature_sequence(features, quality, start_time=t0, exclude_filepath=exclude_filepath)

    def classify_feature_sequence(
        self,
        features: np.ndarray,
        quality: SequenceQuality,
        start_time: Optional[float] = None,
        exclude_filepath: Optional[Path] = None,
    ) -> DynamicRecognitionResult:
        """Classify an already-extracted `(T, 84)` dynamic feature matrix."""
        t0 = time.perf_counter() if start_time is None else start_time

        if not self.matcher.templates:
            return DynamicRecognitionResult(
                predicted_word="UNKNOWN",
                best_candidate=None,
                dtw_distance=float("inf"),
                second_best_distance=float("inf"),
                margin=0.0,
                threshold=self.matcher.rejection_threshold,
                quality=quality,
                fuzzy_decision=DYNAMIC_REJECT,
                fuzzy_score=0.0,
                recognition_ms=(time.perf_counter() - t0) * 1000.0,
                status_message="No dynamic ISL templates found in data/dynamic/. Collect sequences first.",
            )

        dtw_res = self.matcher.match(features, exclude_filepath=exclude_filepath)
        fuzzy_eval = self.fuzzy_engine.evaluate(
            dtw_distance=dtw_res.best_distance,
            threshold=dtw_res.threshold,
            margin=dtw_res.margin,
            sequence_quality=quality.quality_score,
            has_runner_up=(dtw_res.second_best_label is not None),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if fuzzy_eval.decision == DYNAMIC_ACCEPT and dtw_res.matched_label != "UNKNOWN":
            predicted = dtw_res.best_label or "UNKNOWN"
            msg = f"Accepted ISL sign '{predicted}' (DTW={dtw_res.best_distance:.3f})"
        elif fuzzy_eval.decision == DYNAMIC_RETRY:
            predicted = "UNKNOWN"
            cand = dtw_res.best_label or "-"
            msg = f"Uncertain match (closest: {cand}, DTW={dtw_res.best_distance:.3f}). Please repeat."
        else:
            predicted = "UNKNOWN"
            msg = f"Rejected / unmatched gesture (DTW={dtw_res.best_distance:.3f}, Q={quality.quality_score:.2f})."

        return DynamicRecognitionResult(
            predicted_word=predicted,
            best_candidate=dtw_res.best_label,
            dtw_distance=dtw_res.best_distance,
            second_best_distance=dtw_res.second_best_distance,
            margin=dtw_res.margin,
            threshold=dtw_res.threshold,
            quality=quality,
            fuzzy_decision=fuzzy_eval.decision,
            fuzzy_score=fuzzy_eval.decision_score,
            recognition_ms=elapsed_ms,
            status_message=msg,
            dtw_result=dtw_res,
            fuzzy_eval=fuzzy_eval,
        )


def _open_camera(camera_index: int) -> cv2.VideoCapture:
    if sys.platform == "win32":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    cap = cv2.VideoCapture(camera_index)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def run_cli_dynamic_inference(
    data_dir: Path = DEFAULT_DYNAMIC_DATA_DIR,
    config_path: Path = DEFAULT_DTW_CONFIG_PATH,
    camera_index: int = 0,
    threshold: Optional[float] = None,
    auto_capture: bool = True,
) -> None:
    """Standalone OpenCV webcam CLI for isolated dynamic ISL recognition."""
    recognizer = DynamicGestureRecognizer(
        data_dir=data_dir,
        config_path=config_path,
        rejection_threshold=threshold,
    )
    counts = recognizer.matcher.template_counts()
    if not counts:
        print(f"Warning: No dynamic templates found in '{data_dir}'.")
        print("Run 'python dynamic/collect_sequences.py' first to record ISL signs.")
    else:
        print(f"Loaded dynamic ISL templates: {counts} (threshold={recognizer.matcher.rejection_threshold:.3f})")

    cap = _open_camera(camera_index)
    if not cap.isOpened():
        recognizer.close()
        print(f"Error: Could not open webcam (index {camera_index}).")
        sys.exit(1)

    last_result: Optional[DynamicRecognitionResult] = None
    print("Controls: [A] Toggle Auto-capture | [R / SPACE] Manual Start/Stop | [S] Stop | [Q] Quit")

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Warning: Webcam stream ended.")
                break

            frame = cv2.flip(frame, 1)
            annotated, hand_ok = recognizer.process_frame(
                frame, draw_landmarks=True, auto_capture=auto_capture
            )
            auto_res = recognizer.pop_auto_result()
            if auto_res is not None:
                last_result = auto_res
                print(last_result.status_message)

            if not auto_capture and recognizer.recording and recognizer.recorded_frame_count >= MAX_RECORDING_FRAMES:
                last_result = recognizer.stop_and_classify()
                print(last_result.status_message)

            # Status overlay
            cv2.rectangle(annotated, (0, 0), (640, 118), (18, 24, 38), -1)
            mode_tag = "AUTO" if auto_capture else "MANUAL"
            if recognizer.recording:
                cv2.putText(
                    annotated,
                    f"[{mode_tag}] RECORDING ({recognizer.recorded_frame_count}/{MAX_RECORDING_FRAMES})",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 0, 255),
                    2,
                )
            else:
                cv2.putText(
                    annotated,
                    f"[{mode_tag}] Dynamic ISL (Hand: {'YES' if hand_ok else 'NO'}) - R:Rec A:Mode",
                    (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.54,
                    (100, 220, 140),
                    2,
                )

            if last_result is not None:
                dec_color = (
                    (40, 180, 70)
                    if last_result.fuzzy_decision == DYNAMIC_ACCEPT
                    else ((0, 165, 255) if last_result.fuzzy_decision == DYNAMIC_RETRY else (50, 50, 210))
                )
                cv2.putText(
                    annotated,
                    f"Word: {last_result.predicted_word}  [{last_result.fuzzy_decision}]",
                    (12, 66),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    dec_color,
                    2,
                )
                cv2.putText(
                    annotated,
                    f"DTW: {last_result.dtw_distance:.3f} | Margin: {last_result.margin:.3f} | Q: {last_result.quality.quality_score:.2f} | {last_result.recognition_ms:.1f}ms",
                    (12, 98),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    (210, 220, 235),
                    1,
                )

            cv2.imshow("SignBridge - Dynamic ISL Recognition (DTW + Fuzzy)", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("a"), ord("A")):
                auto_capture = not auto_capture
                recognizer.cancel_recording()
            elif key in (ord("r"), ord("R"), ord(" ")) and not recognizer.recording:
                recognizer.start_recording()
            elif key in (ord("s"), ord("S"), ord(" ")) and recognizer.recording:
                last_result = recognizer.stop_and_classify()
                print(last_result.status_message)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        recognizer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dynamic ISL Gesture Recognition (DTW + Fuzzy).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DYNAMIC_DATA_DIR)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_DTW_CONFIG_PATH)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=None, help="Override DTW rejection threshold")
    args = parser.parse_args()
    run_cli_dynamic_inference(
        data_dir=args.data_dir,
        config_path=args.config_path,
        camera_index=args.camera,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
