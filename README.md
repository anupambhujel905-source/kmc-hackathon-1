# Sign Language → Speech (Micro Version)


Files included
- `collect_data.py` - capture hand landmark samples (CSV) using MediaPipe and your webcam.
- `train_model.py` - train a small KNN classifier on the saved CSV and save `knn_model.joblib`.
- `app.py` - real-time app: webcam → MediaPipe → predict → show word → speak using `pyttsx3`.


Step 1 — Collect data (very important)
1. Run:
```powershell
python collect_data.py
```
2. Controls while the webcam window is open:
- Press number keys to select a label:
  - `1` Hello
  - `2` Thank you
  - `3` Yes
  - `4` No
  - `5` Help
  - `6` Water
  - `7` Food
  - `8` Bathroom
  - `9` Please
  - `0` Sorry
- After selecting a label:
  - Press `c` to capture one sample (one frame).
  - Press `r` to automatically record ~50 samples for that label.
  - Press `q` to quit and save.

Tips for good data:
- Keep the hand fully visible and roughly centered in view.
- Use consistent poses for each sign (static — no motion).
- Try a few different lighting conditions and backgrounds for robustness.
- Aim for ~40–60 samples per sign for a simple demo.

Output:
- `data.csv` with rows of the form: `label, f0, f1, ..., f41` (42 features: x/y relative to wrist)

Step 2 — Train the model
1. Run:
```powershell
python train_model.py
```
2. What it does:
- Loads `data.csv`.
- Encodes labels, scales features, trains KNN, prints test accuracy.
- Saves `knn_model.joblib` (contains scaler, model, and label encoder).

Step 3 — Run the real-time app
1. Run:
```powershell
python app.py
```
2. Controls and behavior:
- Show a static sign in front of the webcam; the app displays the recognized word and speaks it once (offline TTS).
- Press `q` to quit.

activate virtual environment-.\\venv\\Scripts\\Activate.ps1