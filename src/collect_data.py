"""
Webcam hand gesture data collection script for SignBridge.
Saves 42 normalized (x, y) MediaPipe hand landmarks per sample to <data_dir>/<label>.pickle.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2
import mediapipe as mp

try:
    from src.dataset import DEFAULT_DATA_DIR, extract_base_features
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset import DEFAULT_DATA_DIR, extract_base_features


def collect_data(
    data_dir: Path = DEFAULT_DATA_DIR,
    camera_index: int = 0,
    class_name: str | None = None,
    num_samples: int | None = None,
) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    print("---------------------------------------")
    print("       DATA COLLECTION STEP")
    print("---------------------------------------")

    if class_name is None:
        class_name = input("Enter the name of the sign you want to collect (e.g., 'Hi', 'Hello'): ").strip()
    if not class_name:
        print("Error: Sign name cannot be empty.")
        return

    if num_samples is None:
        try:
            num_samples = int(input("How many samples do you want to collect? (Recommended: 100): "))
        except ValueError:
            num_samples = 100
            print("Invalid input. Defaulting to 100 samples.")

    if sys.platform == "win32":
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Error: Could not open webcam (camera index {camera_index}).")
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    data = []
    collecting = False
    counter = 0

    print(f"\nPress 'S' to start collecting data for '{class_name}'.")
    print("Press 'Q' to quit at any time.\n")

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as hands:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Warning: Failed to read frame from webcam.")
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(frame_rgb)

                num_hands = len(results.multi_hand_landmarks) if results.multi_hand_landmarks else 0
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                            mp_drawing_styles.get_default_hand_landmarks_style(),
                            mp_drawing_styles.get_default_hand_connections_style(),
                        )

                        if collecting and counter < num_samples:
                            data.append(extract_base_features(hand_landmarks))
                            counter += 1

                cv2.putText(
                    frame,
                    f"Class: {class_name} | Hands: {num_hands}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 255),
                    2,
                )
                if collecting:
                    cv2.putText(
                        frame,
                        f"Collected: {counter}/{num_samples}",
                        (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
                else:
                    cv2.putText(frame, "Press 'S' to Start", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                cv2.imshow("Collect Data", frame)

                key = cv2.waitKey(25) & 0xFF
                if key in (ord("s"), ord("S")) and not collecting:
                    collecting = True
                elif key in (ord("q"), ord("Q")):
                    break

                if counter >= num_samples:
                    print("Data collection completed!")
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if data:
        save_path = data_dir / f"{class_name}.pickle"
        if save_path.exists():
            try:
                with open(save_path, "rb") as f:
                    existing_data = pickle.load(f)
                data = existing_data + data
                print(f"Appended to existing {len(existing_data)} samples.")
            except Exception as exc:
                print(f"Could not load existing data, creating new file: {exc}")

        with open(save_path, "wb") as f:
            pickle.dump(data, f)
        print(f"Data saved to {save_path} (Total samples: {len(data)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect hand sign landmark samples via webcam.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory for dataset pickle files.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index.")
    parser.add_argument("--label", type=str, default=None, help="Sign class name.")
    parser.add_argument("--samples", type=int, default=None, help="Number of samples to collect.")
    args = parser.parse_args()
    collect_data(data_dir=args.data_dir, camera_index=args.camera, class_name=args.label, num_samples=args.samples)


if __name__ == "__main__":
    main()
