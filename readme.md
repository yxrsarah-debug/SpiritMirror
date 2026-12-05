# SpiritMirror: Facial-Geometry Feature Engineering & Gradient-Boosted Classifiers

## Demo: iOS app (TestFlight beta), full walkthrough



https://github.com/user-attachments/assets/cd314822-1b3f-415b-9d0e-d5bf761f5325



An end-to-end machine-learning project:
1. Take a face image.
2. Extract landmark-based geometric features.
3. Predict 11 binary personality-trait labels with tuned XGBoost and LightGBM classifiers.
4. Show the results in a desktop app.

This repository is the Python research prototype. The same idea later shipped as an iOS app (TestFlight beta), which runs the face analysis on the device with Apple Vision and Core ML.

> Results are for exploration and entertainment, not real prediction. See [Limitations](#limitations).

---

## ML pipeline

```
face image
   │  MediaPipe Face Mesh (refined landmarks)
   ▼
landmarks ──► face_analyzer.py + eye_feature_extractor.py
   │            13 geometric features (scale-invariant ratios + jaw angle)
   ▼
feature vector ──► destiny_predictor.py  (loads destiny_brain.pkl)
   │                 LightGBM  │ specialized XGBoost │ multi-output XGBoost
   ▼
11 binary trait labels + text descriptions ──► Kivy UI (screens.py)
```

### 1. Feature engineering (`face_analyzer.py`, `eye_feature_extractor.py`)
MediaPipe Face Mesh landmarks are normalized and turned into 13 features. Most are ratios, so they don't depend on image size or how far the face is from the camera:

| Group | Features |
|---|---|
| Face shape | `face_lw_ratio`, `forehead_ratio`, `midface_ratio`, `lowerface_ratio`, `jaw_angle` |
| Nose / mouth | `nose_ratio`, `mouth_chin_ratio`, `upper_lip_ratio`, `lower_lip_ratio` |
| Eyes | `eye_distance_ratio`, `eye_aspect_ratio`, `eye_curvature_ratio`, `eye_symmetry` |

`face_visualizer.py` draws the mesh and the measured points over the image, to debug the features.

### 2. Dataset (`batch_process_faces.py`, `merge.py`)
A batch job extracts features from a set of about 100 public-figure face images. `merge.py` joins them with a binary label file (`celebrity_labels.csv`) to make `merged_celebrity_data.csv`.

There are 11 targets: Career, Love, Love2, Wealth, Health, Children, Social, Social2, Authority, Authority2 and Later-life. `destiny_labels.csv` maps each 0/1 value to a readable description.

### 3. Modeling (`love_model.py`, `othermodels.py`, `train_and_save.py`)
Each target group gets its own model, so feature selection and hyperparameters can differ:

- **Love:** LightGBM on a selected 5-feature subset (lip ratios, eye distance, eye symmetry, eye curvature).
- **Wealth, Health, Later-life:** a separate XGBoost classifier for each.
- **All other labels:** one `MultiOutputClassifier(XGBClassifier)`.

Every model is a scikit-learn `Pipeline` (StandardScaler, then the classifier), tuned with `RandomizedSearchCV` using 3-fold cross-validation. Each is scored on an **80/20 held-out test split** (random, not stratified), with accuracy reported per label.

`train_and_save.py` packages all trained models and the label descriptions into one artifact, `destiny_brain.pkl`. At runtime the app needs only this file, not the training CSVs.

### 4. Inference & app (`destiny_predictor.py`, `screens.py`, `destinyMirror.py`)
`DestinyPredictor` loads the artifact once and maps a feature dictionary to label predictions and their descriptions. The Kivy app captures a webcam frame, runs the pipeline and shows the results as cards.

### 5. Tests
`test_face_analyzer.py`, `test_destiny_predictor.py` and `test_screens.py` contain 10 unit tests. They cover feature extraction, model loading and prediction, and the UI screens.

---

## Run it

```bash
pip install mediapipe opencv-python numpy pandas scikit-learn xgboost lightgbm kivy
# macOS, if LightGBM needs OpenMP:  brew install libomp

python destinyMirror.py          # launch the app (uses the trained destiny_brain.pkl)
```

To retrain from scratch:

```bash
python batch_process_faces.py    # images  -> celebrity_face_features.csv
python merge.py                  # features + labels -> merged_celebrity_data.csv
python train_and_save.py         # train all models -> destiny_brain.pkl
pytest                           # run the unit tests
```

---

## Limitations
- **Small dataset:** about 100 labeled faces with 13 features. Held-out accuracy on a 20-sample split is noisy, so read it as a sanity check, not a benchmark.
- **The labels are interpretive:** they describe personality traits, not measured outcomes. The link from facial geometry to traits comes from a traditional face-reading framework and is not scientifically validated.
- **Next steps:** a larger and more diverse dataset; stratified, repeated cross-validation; calibrated probabilities; and per-feature explanations.

---

## Tech stack
Python · MediaPipe Face Mesh · OpenCV · NumPy · pandas · scikit-learn · XGBoost · LightGBM · joblib · Kivy · pytest
