# FaceKeys
A hands-free virtual keyboard controlled by facial gestures using computer vision.

## About the Project

FaceKeys is an accessibility-inspired computer vision project that explores how facial gestures can be used to interact with a virtual keyboard without using physical hands. It is an undergraduate proof of concept, not a clinically validated assistive technology.

The goal is to recognize gestures such as head tilts, a small nod down, and leaning in toward the camera to navigate and select characters. The gestures were chosen to be subtle, comfortable to repeat many times, and discreet enough for public use with no sustained eye closure. 

**Current stage:** A trained gesture-recognition model (Random Forest) running live from a webcam. Virtual keyboard integration is the next step. Moreover, users also have an option to adjust the transparency of the keyboard with the command: 
.venv/bin/python facekeys_app.py --preview --alpha 0.6 
# Values are kept between 0.2 and 1.0, with 0.9 being more solid than 0.6. 

## Technologies

* **Python** — Main programming language
* **OpenCV** — Webcam capture and video processing
* **MediaPipe Face Landmarker** — Facial landmark detection
* **NumPy** — Numerical calculations
* **scikit-learn** — Random Forest gesture classifier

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

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Download the MediaPipe model

Download the pretrained Face Landmarker model:

[MediaPipe Face Landmarker Model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task)

Save it inside the `models` folder:

```text
models/face_landmarker.task
```

The model file is not included in the GitHub repository.

### 5. Run the webcam demo

```powershell
python demo_webcam.py
```

A window will display the webcam feed.

Press **Q** to quit.

### 6. Run the facial landmarks demo

```powershell
python demo_landmarks.py
```

MediaPipe will detect facial landmarks and display them as green dots on the webcam feed.

Press **Q** to quit.

### 7. Run the live gesture demo

```powershell
python facekeys_live.py
```

Sit still and face the camera for the 3-second calibration — the system measures your resting face geometry, and gestures are recognized relative to it. Then:

* **Tilt head left** — Row 1
* **Tilt head right** — Row 2
* **Nod down** — Row 3
* **Lean in or Mouth Open** — Select

Press **Q** to quit, **C** to recalibrate. Tip: calibrate at your natural sitting distance — if you sit closer than your calibration posture, the lean-in gesture has less room to register.

## Models

`facekeys_rf_startup3.joblib` is the deployable model, and `facekeys_live.py` loads it by default. It is a Random Forest trained on the UPNA Head Pose Database (Ariz et al., 2016; CC BY-NC-SA 4.0, non-commercial scientific use). Each frame is converted to facial-geometry measurements expressed as ratios to a 3-second personal calibration, so the same model adapts to a new user without retraining.

Results (leave-one-subject-out — each test person was entirely unseen during training):

* Accuracy **0.957**, macro-F1 **0.896**
* SELECT F1 **0.860**, ROW_3 F1 **0.667**

Full details in `training_report_startup3.txt`.

## Project Roadmap

* [x] Set up GitHub repository and Python environment
* [x] Implement webcam capture
* [x] Implement facial landmark detection
* [x] Extract facial features
* [x] Recognize facial gestures (trained model, verified live)
* [ ] Build virtual keyboard interface
* [ ] Integrate gestures with keyboard controls
* [ ] Test and improve reliability
