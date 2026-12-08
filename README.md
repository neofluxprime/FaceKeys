# FaceKeys

A hands-free virtual keyboard controlled by facial gestures using computer vision.

## About the Project

FaceKeys is an accessibility-inspired computer vision project that explores how facial gestures can be used to interact with a virtual keyboard without using physical hands. It is an undergraduate proof of concept, not a clinically validated assistive technology.

The goal is to recognize gestures such as head tilts, a small nod down, and leaning in toward the camera to navigate and select characters. The gestures were chosen to be subtle, comfortable to repeat many times, and discreet enough for public use with no sustained eye closure.

**Current stage:** A trained gesture-recognition model (Random Forest) running live from a webcam, integrated with a system-wide floating keyboard — gestures type real keystrokes into other applications. The keyboard window's transparency is adjustable with `--alpha` (0.2 = very see-through, 1.0 = solid, default 0.75), e.g. `python facekeys_app.py --preview --alpha 0.6`.

## Technologies

- **Python** — Main programming language
- **OpenCV** — Webcam capture and video processing
- **MediaPipe Face Landmarker** — Facial landmark detection
- **NumPy** — Numerical calculations
- **scikit-learn** — Random Forest gesture classifier
- **Tkinter** — Floating keyboard interface
- **pynput** — Sends keystrokes to the focused application

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/neofluxprime/FaceKeys.git
cd FaceKeys
```

### 2. Create a virtual environment

This project was initially developed using Python 3.13.

On Windows:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Download the MediaPipe model

Download the pretrained Face Landmarker model: [MediaPipe Face Landmarker Model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)

Save it inside the `models` folder:

```text
models/face_landmarker.task
```

The model file is not included in the GitHub repository.

### 5. Run the webcam demo

```bash
python demo_webcam.py
```

A window will display the webcam feed.

Press **Q** to quit.

### 6. Run the facial landmarks demo

```bash
python demo_landmarks.py
```

MediaPipe will detect facial landmarks and display them as green dots on the webcam feed.

Press **Q** to quit.

### 7. Run the live gesture demo

```bash
python facekeys_live.py
```

Sit still and face the camera for the 3-second calibration — the system measures your resting face geometry, and gestures are recognized relative to it. Then:

- **Tilt head left** — Row 1
- **Tilt head right** — Row 2
- **Nod down** — Row 3
- **Lean in** — Select

Press **Q** to quit, **C** to recalibrate. Tip: calibrate at your natural sitting distance — if you sit closer than your calibration posture, the lean-in gesture has less room to register.

### 8. Run the keyboard app

```bash
python facekeys_app.py --preview
```

The app starts paused. Sit still for the 3-second calibration, click into the application you want to type in (e.g. Notepad), press Resume on the FaceKeys window, and type with gestures:

- Tilt to choose a row; the letters in the row highlight one by one.
- **Lean in** to type the highlighted letter — the primary select gesture.
- Alternate select: hold your mouth open for ~0.4 s. Enable with `--select mouth`, allow either method with `--select both` (the default), or restrict selection to the lean with `--select lean`.
- DONE sends Enter. The keyboard window never takes focus, so keystrokes go to the application you clicked into.
- `--alpha 0.2–1.0` adjusts the window transparency (default 0.75); `--no-preview` hides the camera window.

## Models

`facekeys_rf_startup3.joblib` is the deployable model, and `facekeys_live.py` loads it by default. It is a Random Forest trained on the UPNA Head Pose Database (Ariz et al., 2016; CC BY-NC-SA 4.0, non-commercial scientific use). Each frame is converted to facial-geometry measurements expressed as ratios to a 3-second personal calibration, so the same model adapts to a new user without retraining.

Results (leave-one-subject-out — each test person was entirely unseen during training):

- Accuracy **0.957**, macro-F1 **0.896**
- SELECT F1 **0.860**, ROW_3 F1 **0.667**

Full details in `training_report_startup3.txt`.

## Project Roadmap

- [x] Set up GitHub repository and Python environment
- [x] Implement webcam capture
- [x] Implement facial landmark detection
- [x] Extract facial features
- [x] Recognize facial gestures (trained model, verified live)
- [x] Build virtual keyboard interface
- [x] Integrate gestures with keyboard controls
- [ ] Test and improve reliability