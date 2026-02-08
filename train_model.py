"""
train_model.py

Purpose:
- Load hand landmark data from NumPy .npy files (created by collect_data.py)
- Train a KNN classifier on the landmarks
- Save trained model, scaler, and label encoder to disk

Notes for beginners:
- KNN is simple and works well with small datasets.
- We flatten each 21x3 landmark array and scale features so KNN distance is meaningful.
"""

import os
import numpy as np
from pathlib import Path
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

DATA_DIR = "data"
MODEL_FILE = "knn_model.joblib"


def load_data_from_npy():
    """
    Load landmark data from data/<label>/*.npy files.
    Returns X (n_samples, 63) and y (labels).
    Each .npy file contains a 21x3 array of landmarks, flattened to 63 features.
    """
    X = []
    y = []
    
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(
            f"Data directory '{DATA_DIR}' not found. "
            f"Please run collect_data.py first to collect hand landmark samples."
        )
    
    # Iterate over each label directory
    for label_dir in Path(DATA_DIR).iterdir():
        if not label_dir.is_dir():
            continue
        
        label_name = label_dir.name
        
        # Load all .npy files in this label's directory
        for npy_file in label_dir.glob('*.npy'):
            landmarks = np.load(npy_file)
            # Flatten 21x3 to 63 features
            flattened = landmarks.flatten()
            X.append(flattened)
            y.append(label_name)
    
    if len(X) == 0:
        raise ValueError(
            f"No data files found in '{DATA_DIR}'. "
            f"Please run collect_data.py and collect samples."
        )
    
    return np.array(X, dtype=np.float32), np.array(y)


def main():
    print("Training KNN model from hand landmark data")
    print("=" * 50)
    
    # Load data from .npy files
    print("Loading data from data/<label>/*.npy files...")
    X, y = load_data_from_npy()
    print(f"Loaded {len(X)} samples across {len(np.unique(y))} labels")
    
    # Show sample counts per label
    unique_labels, counts = np.unique(y, return_counts=True)
    print("\nSamples per label:")
    for label, count in zip(unique_labels, counts):
        print(f"  {label}: {count}")
    
    # Encode labels as integers
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    
    # Split into train/test for evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )
    
    # Scale features (important for KNN)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train KNN classifier
    print("\nTraining KNN classifier (k=5)...")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)
    
    # Evaluate on test set
    preds = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    
    print(f"\nTest accuracy: {acc*100:.2f}%")
    print("\nClassification report:")
    print(classification_report(y_test, preds, target_names=le.classes_))
    
    # Save model, scaler, and label encoder
    model_data = {
        'scaler': scaler,
        'model': knn,
        'le': le,
        'feature_dim': X.shape[1]  # 63 (21 landmarks * 3 coordinates)
    }
    joblib.dump(model_data, MODEL_FILE)
    print(f"\nSaved model to {MODEL_FILE}")


if __name__ == '__main__':
    main()
