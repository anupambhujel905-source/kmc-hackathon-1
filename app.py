
import cv2
import numpy as np
import joblib
import time
import pyttsx3
import os
from pathlib import Path
import mediapipe as mp

# MediaPipe Tasks imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_FILE = "knn_model.joblib"


def find_hand_landmarker_model():
    """Return the path to hand_landmarker.task model file in models/ subdirectory."""
    model_path = Path("models") / "hand_landmarker.task"
    
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            f"Please ensure hand_landmarker.task is in the models/ directory."
        )
    
    return str(model_path)


def create_hand_landmarker():
    """Create and return a HandLandmarker instance configured for video input."""
    model_path = find_hand_landmarker_model()
    
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5
    )
    
    return vision.HandLandmarker.create_from_options(options)


def landmarks_to_feature(hand_landmarks):
    """
    Convert MediaPipe hand landmarks to a feature vector.
    hand_landmarks: list of 21 NormalizedLandmark objects with x, y, z
    Returns: numpy array of shape (1, 63) flattened from 21x3
    """
    lm_array = []
    for lm in hand_landmarks:
        lm_array.append([lm.x, lm.y, lm.z])
    
    # Flatten 21x3 to 63 features
    feature = np.array(lm_array, dtype=np.float32).flatten()
    return feature.reshape(1, -1)


def speak_text(engine, text):
    """Speak text using pyttsx3 engine."""
    engine.say(text)
    engine.runAndWait()


def main():
    print("Starting Sign Language → Speech (Micro) - Real-time App")
    print("=" * 60)
    
    # Load trained model
    if not os.path.exists(MODEL_FILE):
        print(f"Model file {MODEL_FILE} not found. Run train_model.py first.")
        return
    
    print(f"Loading model from {MODEL_FILE}...")
    data = joblib.load(MODEL_FILE)
    scaler = data['scaler']
    model = data['model']
    le = data['le']
    
    print(f"Model trained for labels: {list(le.classes_)}")
    
    # Initialize TTS (offline, pyttsx3)
    print("Initializing text-to-speech...")
    tts = pyttsx3.init()
    tts.setProperty('rate', 150)
    
    # Create HandLandmarker
    print("Loading MediaPipe HandLandmarker...")
    hand_landmarker = create_hand_landmarker()
    
    # Open webcam
    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Ensure camera is connected.")
        return
    
    print("=" * 60)
    print("App running. Press 'q' to quit.")
    print("=" * 60)
    
    last_spoken = None
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame from webcam.")
                break
            
            frame = cv2.flip(frame, 1)  # Mirror for intuitive interaction
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert frame to MediaPipe Image
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )
            
            # Detect hand landmarks
            frame_count += 1
            detection_result = hand_landmarker.detect_for_video(
                mp_image,
                frame_count
            )
            
            display_text = "No hand"
            
            if detection_result.hand_landmarks:
                hand_landmarks = detection_result.hand_landmarks[0]
                
                # Draw landmarks on frame
                for lm in hand_landmarks:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    x = max(0, min(w - 1, x))
                    y = max(0, min(h - 1, y))
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
                
                # Convert landmarks to feature vector (21 landmarks, x/y/z each = 63 features)
                feature = landmarks_to_feature(hand_landmarks)
                
                # Scale and predict
                feature_scaled = scaler.transform(feature)
                pred_idx = model.predict(feature_scaled)[0]
                pred_label = le.inverse_transform([pred_idx])[0]
                
                display_text = pred_label
                
                # Speak only when label changes
                if pred_label != last_spoken:
                    print(f"Detected: {pred_label}")
                    speak_text(tts, pred_label)
                    last_spoken = pred_label
            
            # Display detected word in large text
            cv2.putText(
                frame, display_text,
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.0,
                (0, 255, 255),
                4
            )
            
            # Display app status
            cv2.putText(
                frame, "Press 'q' to quit",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                1
            )
            
            cv2.imshow('Sign → Speech (Micro)', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Quitting.")
                break
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("App closed.")


if __name__ == '__main__':
    main()
