import mediapipe as mp
print(f"MediaPipe Version: {mp.__version__}")
print(f"MediaPipe File: {mp.__file__}")
print(f"Dir(mp): {dir(mp)}")

try:
    from mediapipe import solutions
    print("Imported solutions successfully")
except ImportError as e:
    print(f"Failed to import solutions: {e}")
