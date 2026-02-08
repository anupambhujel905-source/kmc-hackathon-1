
import cv2
import numpy as np
import os
import time
from pathlib import Path
import mediapipe as mp

# MediaPipe Tasks imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
# from mediapipe.framework.formats import landmark_pb2


# Configuration
DATA_DIR = "data"  # Directory where landmark data is stored
AUTO_RECORD_SAMPLES = 50

# Fixed labels mapping (must match training and app)
LABELS = {
    '1': 'Hello',
    '2': 'Thank you',
    '3': 'Yes',
    '4': 'No',
    '5': 'Help',
    '6': 'Water',
    '7': 'Food',
    '8': 'Bathroom',
    '9': 'Please',
    '0': 'Sorry'
}


def find_hand_landmarker_model():
    """
    Return the path to hand_landmarker.task model file.
    Expects the model to be in models/ subdirectory.
    """
    model_path = Path("models") / "hand_landmarker.task"
    
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. "
            f"Please ensure hand_landmarker.task is in the models/ directory."
        )
    
    return str(model_path)


def create_hand_landmarker():
    """
    Create and return a HandLandmarker instance configured for video input.
    """
    model_path = find_hand_landmarker_model()
    print(f"Using model: {model_path}")
    
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5
    )
    
    return vision.HandLandmarker.create_from_options(options)


def landmarks_to_array(hand_landmarks):
    """
    Convert mediapipe hand landmarks to a numpy array.
    hand_landmarks: list of 21 NormalizedLandmark objects with x, y, z
    Returns: np.array of shape (21, 3) with columns [x, y, z]
    """
    lm_array = []
    for lm in hand_landmarks:
        lm_array.append([lm.x, lm.y, lm.z])
    return np.array(lm_array, dtype=np.float32)


def save_sample(label, landmarks):
    """
    Save one landmark sample as a .npy file in data/<label>/
    """
    label_dir = Path(DATA_DIR) / label
    label_dir.mkdir(parents=True, exist_ok=True)
    
    # Find next sample number
    existing = list(label_dir.glob('*.npy'))
    sample_num = len(existing)
    
    filename = label_dir / f"sample_{sample_num:03d}.npy"
    np.save(filename, landmarks)
    return str(filename)


def draw_landmarks_on_frame(frame, hand_landmarks, h, w):
    """
    Draw hand landmarks (circles) on the frame.
    """
    for lm in hand_landmarks:
        x = int(lm.x * w)
        y = int(lm.y * h)
        # Clamp to frame bounds
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
    return frame


def count_saved_samples():
    """
    Count existing samples for each label.
    """
    counts = {v: 0 for v in LABELS.values()}
    if os.path.exists(DATA_DIR):
        for label in LABELS.values():
            label_dir = Path(DATA_DIR) / label
            if label_dir.exists():
                counts[label] = len(list(label_dir.glob('*.npy')))
    return counts


def main():
    print("MediaPipe Hand Landmark Data Collector (Tasks API)")
    print("=" * 50)
    print("Label mapping:")
    for k, v in LABELS.items():
        print(f"  {k} -> {v}")
    print()
    print("Controls:")
    print("  Press number key: select label")
    print("  Press 'c': capture one sample")
    print("  Press 'r': record ~50 samples automatically")
    print("  Press 'q': quit")
    print("=" * 50)
    
    # Create HandLandmarker
    print("Loading MediaPipe HandLandmarker...")
    hand_landmarker = create_hand_landmarker()
    
    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Ensure camera is connected.")
        return
    
    current_label = None
    label_counts = count_saved_samples()
    frame_count = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame from webcam.")
                break
            
            frame = cv2.flip(frame, 1)  # Mirror for easier interaction
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Convert frame to mediapipe Image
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
            
            hand_landmarks = None
            if detection_result.hand_landmarks:
                hand_landmarks = detection_result.hand_landmarks[0]
                # Draw landmarks on frame
                for lm in hand_landmarks:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    x = max(0, min(w - 1, x))
                    y = max(0, min(h - 1, y))
                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
            
            # UI text on frame
            y_pos = 30
            cv2.putText(frame, f"Label: {current_label}", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            y_pos += 30
            cv2.putText(frame, "1-9,0: label | c: capture | r: record 50 | q: quit", (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_pos += 25
            
            # Show sample counts per label
            counts_str = " | ".join([f"{k}:{label_counts[LABELS[k]]}" for k in '1234567890'])
            cv2.putText(frame, counts_str, (10, y_pos),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            cv2.imshow('Collect Hand Landmarks', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                kch = chr(key)
                
                # Select label by pressing 1-9, 0
                if kch in LABELS:
                    current_label = LABELS[kch]
                    print(f"Selected label: {current_label}")
                
                # Capture single sample
                elif kch == 'c':
                    if hand_landmarks and current_label:
                        lm_array = landmarks_to_array(hand_landmarks)
                        filename = save_sample(current_label, lm_array)
                        label_counts[current_label] += 1
                        print(f"Saved: {filename}")
                    else:
                        if not current_label:
                            print("Pick a label first (press 1-9 or 0).")
                        else:
                            print("No hand detected; sample not saved.")
                
                # Record 50 samples automatically
                elif kch == 'r':
                    if not current_label:
                        print("Pick a label first (press 1-9 or 0).")
                    else:
                        print(f"Recording {AUTO_RECORD_SAMPLES} samples for '{current_label}' in 2 seconds...")
                        time.sleep(2)
                        recorded = 0
                        
                        while recorded < AUTO_RECORD_SAMPLES:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            
                            frame = cv2.flip(frame, 1)
                            h, w, _ = frame.shape
                            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            
                            mp_image = mp.Image(
                                image_format=mp.ImageFormat.SRGB,
                                data=rgb
                            )
                            frame_count += 1
                            detection_result = hand_landmarker.detect_for_video(
                                mp_image,
                                frame_count
                            )
                            
                            if detection_result.hand_landmarks:
                                hand_landmarks = detection_result.hand_landmarks[0]
                                lm_array = landmarks_to_array(hand_landmarks)
                                save_sample(current_label, lm_array)
                                recorded += 1
                                label_counts[current_label] += 1
                                
                                # Draw landmarks for visual feedback
                                for lm in hand_landmarks:
                                    x = int(lm.x * w)
                                    y = int(lm.y * h)
                                    x = max(0, min(w - 1, x))
                                    y = max(0, min(h - 1, y))
                                    cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
                            
                            # Show progress
                            progress_text = f"Recording: {recorded}/{AUTO_RECORD_SAMPLES}"
                            cv2.putText(frame, progress_text, (10, 40),
                                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                            cv2.imshow('Recording...', frame)
                            
                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                break
                        
                        print(f"Recorded {recorded} samples for '{current_label}'")
                        cv2.destroyWindow('Recording...')
                
                # Quit
                elif kch == 'q':
                    print("Quitting.")
                    break
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Data collection complete.")
        print(f"Samples saved in '{DATA_DIR}/' directory:")
        for label in sorted(LABELS.values()):
            print(f"  {label}: {label_counts[label]} samples")


if __name__ == '__main__':
    main()
