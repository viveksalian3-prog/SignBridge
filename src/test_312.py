import mediapipe as mp
print(f"MediaPipe Version: {mp.__version__}")
try:
    print(f"Hands Solution: {mp.solutions.hands}")
    print("SUCCESS: mp.solutions.hands is available")
except AttributeError:
    print("FAILURE: mp.solutions.hands is MISSING")
