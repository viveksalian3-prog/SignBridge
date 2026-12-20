"""
Webcam sequence collection script for Dynamic Indian Sign Language (ISL) gestures.

Saves isolated variable-length hand landmark sequences as compressed `.npz` files under:
    data/dynamic/<label>/<label>_<timestamp>.npz

Important:
  Authentic Indian Sign Language (ISL) gestures differ from ASL/other sign languages.
  Always verify the correct ISL gesture with an ISLRTC reference or knowledgeable
  ISL signer before collecting training templates.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import mediapipe as mp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynamic.landmark_features import (
    MAX_HANDS,
    NUM_LANDMARKS,
    extract_sequence_features,
    extract_two_hand_frame,
)


DEFAULT_DYNAMIC_DATA_DIR = PROJECT_ROOT / "data" / "dynamic"
DEFAULT_ISL_VOCABULARY = ["eat", "milk", "more"]
MIN_VALID_FRAMES = 10
MAX_SEQUENCE_FRAMES = 150


def ensure_vocabulary_dirs(
    data_dir: Path = DEFAULT_DYNAMIC_DATA_DIR,
    vocabulary: List[str] = DEFAULT_ISL_VOCABULARY,
) -> None:
    data_dir = Path(data_dir)
    for word in vocabulary:
        (data_dir / word).mkdir(parents=True, exist_ok=True)


def save_sequence_npz(
    output_dir: Path,
    label: str,
    landmarks_list: List[object],
    fps: float = 30.0,
    min_valid_frames: int = MIN_VALID_FRAMES,
) -> tuple[bool, str, Optional[Path]]:
    """
    Validate and save a recorded 1-hand or 2-hand landmark sequence to `.npz`.
    Returns `(saved, message, filepath)`.
    """
    if not landmarks_list:
        return False, "Rejected: empty recording.", None

    n = len(landmarks_list)
    arr = np.zeros((n, MAX_HANDS, NUM_LANDMARKS, 3), dtype=np.float32)
    mask = np.zeros((n, MAX_HANDS), dtype=bool)
    for idx, item in enumerate(landmarks_list):
        if item is None:
            continue
        if isinstance(item, tuple) and len(item) == 2:
            pts, m = item
            arr[idx] = pts
            mask[idx] = m
        else:
            arr[idx, 0] = np.asarray(item, dtype=np.float32)
            mask[idx, 0] = True

    features, quality = extract_sequence_features(arr, mask, min_valid_frames=min_valid_frames)
    if quality.valid_frames < min_valid_frames or len(features) < min_valid_frames:
        return (
            False,
            f"Rejected: too short ({quality.valid_frames} valid frames; minimum {min_valid_frames} required).",
            None,
        )

    if quality.missing_ratio > 0.45:
        return (
            False,
            f"Rejected: too many missing-hand frames ({quality.missing_ratio * 100:.0f}% missing).",
            None,
        )

    label_dir = Path(output_dir) / label
    label_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = label_dir / f"{label}_{stamp}.npz"

    np.savez_compressed(
        out_path,
        landmarks=arr,
        valid_mask=mask,
        features=features,
        label=np.array(label),
        fps=np.array(float(fps), dtype=np.float32),
        quality_score=np.array(float(quality.quality_score), dtype=np.float32),
        created_at=np.array(datetime.now().isoformat()),
    )
    return (
        True,
        f"Saved {out_path.name} ({quality.valid_frames}/{quality.total_frames} valid frames, quality={quality.quality_score:.2f})",
        out_path,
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


def collect_sequences(
    data_dir: Path = DEFAULT_DYNAMIC_DATA_DIR,
    label: Optional[str] = None,
    target_samples: int = 5,
    camera_index: int = 0,
    vocabulary: Optional[List[str]] = None,
    skip_verify_prompt: bool = False,
) -> None:
    vocab = vocabulary or list(DEFAULT_ISL_VOCABULARY)
    data_dir = Path(data_dir)
    ensure_vocabulary_dirs(data_dir, vocab)

    print("============================================================")
    print("   SignBridge - Dynamic ISL Sequence Collection")
    print("============================================================")
    print("IMPORTANT ISL VERIFICATION:")
    print("  Use authentic Indian Sign Language (ISL) signs, NOT ASL.")
    print("  Verify gestures with an ISLRTC dictionary or knowledgeable")
    print("  ISL signer before collecting training templates.")
    print(f"  Configured vocabulary: {', '.join(vocab)}")
    print("------------------------------------------------------------")

    if label is None:
        entered = input(f"Enter ISL sign label ({'/'.join(vocab)} or custom): ").strip().lower()
        label = entered
    if not label:
        print("Error: Sign label cannot be empty.")
        return

    if not skip_verify_prompt:
        resp = input(f"Confirm you verified the authentic ISL gesture for '{label}' [Y/n]: ").strip().lower()
        if resp in {"n", "no"}:
            print("Collection cancelled. Please verify the ISL gesture first.")
            return

    cap = _open_camera(camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open webcam (index {camera_index}).")
        return

    label_dir = data_dir / label
    label_dir.mkdir(parents=True, exist_ok=True)
    existing_count = len(list(label_dir.glob("*.npz")))

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    recording = False
    buffer: List[object] = []
    recorded_session = 0
    status_msg = "Press R or SPACE to start recording"
    rec_start_time = time.perf_counter()

    print(f"\nCollecting for '{label}' (existing samples: {existing_count}, session target: {target_samples})")
    print("Controls: [R / Space] Start or Stop recording | [S] Stop & Save | [C] Discard | [Q] Quit\n")

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.60,
            min_tracking_confidence=0.55,
        ) as hands:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("Warning: Failed to read frame from webcam.")
                    break

                frame = cv2.flip(frame, 1)
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(frame_rgb)

                num_hands = 0
                if results.multi_hand_landmarks:
                    num_hands = len(results.multi_hand_landmarks)
                    for hand_lm in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_lm,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style(),
                        )
                frame_pts, frame_mask = extract_two_hand_frame(
                    results.multi_hand_landmarks,
                    results.multi_handedness,
                )

                if recording:
                    buffer.append((frame_pts, frame_mask))
                    if len(buffer) >= MAX_SEQUENCE_FRAMES:
                        elapsed = max(time.perf_counter() - rec_start_time, 1e-3)
                        fps_est = len(buffer) / elapsed
                        saved, msg, _ = save_sequence_npz(data_dir, label, buffer, fps=fps_est)
                        status_msg = msg
                        print(msg)
                        if saved:
                            recorded_session += 1
                        recording = False
                        buffer = []

                # HUD overlay
                cv2.rectangle(frame, (0, 0), (640, 108), (18, 24, 38), -1)
                total_now = existing_count + recorded_session
                cv2.putText(
                    frame,
                    f"ISL Sign: {label} | Hands: {num_hands} | Session: {recorded_session}/{target_samples} (Total: {total_now})",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.56,
                    (255, 255, 255),
                    2,
                )
                state_text = f"RECORDING ({len(buffer)} frames) - Press S/SPACE to stop" if recording else "READY - Press R/SPACE to record"
                state_color = (0, 0, 255) if recording else (60, 220, 100)
                cv2.putText(frame, state_text, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.62, state_color, 2)
                cv2.putText(frame, status_msg[:68], (12, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 220, 240), 1)

                cv2.imshow("SignBridge - Collect Dynamic ISL Sequence", frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("c"), ord("C")) and recording:
                    recording = False
                    buffer = []
                    status_msg = "Recording discarded. Press R/SPACE to retry."
                elif (key in (ord("r"), ord("R"), ord(" ")) and not recording):
                    recording = True
                    buffer = []
                    rec_start_time = time.perf_counter()
                    status_msg = "Recording in progress..."
                elif (key in (ord("s"), ord("S"), ord(" ")) and recording):
                    elapsed = max(time.perf_counter() - rec_start_time, 1e-3)
                    fps_est = len(buffer) / elapsed
                    saved, msg, _ = save_sequence_npz(data_dir, label, buffer, fps=fps_est)
                    status_msg = msg
                    print(msg)
                    if saved:
                        recorded_session += 1
                    recording = False
                    buffer = []
                    if recorded_session >= target_samples:
                        print(f"Target {target_samples} sequences collected for '{label}'!")
                        break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect isolated dynamic ISL gesture sequences.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DYNAMIC_DATA_DIR)
    parser.add_argument("--label", type=str, default=None, help="ISL gesture label (e.g. eat, milk, more)")
    parser.add_argument("--samples", type=int, default=5, help="Number of sequences to collect in this session")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index")
    parser.add_argument("--vocab", nargs="+", default=DEFAULT_ISL_VOCABULARY, help="Configured ISL vocabulary")
    parser.add_argument("--skip-verify-prompt", action="store_true", help="Skip ISL verification prompt")
    args = parser.parse_args()

    collect_sequences(
        data_dir=args.data_dir,
        label=args.label,
        target_samples=args.samples,
        camera_index=args.camera,
        vocabulary=args.vocab,
        skip_verify_prompt=args.skip_verify_prompt,
    )


if __name__ == "__main__":
    main()
