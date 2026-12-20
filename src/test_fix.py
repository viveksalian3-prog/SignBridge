try:
    import mediapipe as mp
    try:
        mp_hands = mp.solutions.hands
        print("Standard import successful")
    except AttributeError:
        from mediapipe.python.solutions import hands as mp_hands
        print("Fallback import successful")
    
    print("MediaPipe Hands loaded successfully")
except Exception as e:
    print(f"Import failed: {e}")
