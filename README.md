# FaceKeys
A hands-free virtual keyboard controlled by facial gestures using computer vision.

## About the Project

FaceKeys is an accessibility-inspired computer vision project that explores how facial gestures can be used to interact with a virtual keyboard without using physical hands.

The goal is to recognize gestures such as head tilts, eyebrow raises, and deliberate eye closure to navigate and select characters.

**Current stage:** Webcam capture and facial landmark detection.

## Technologies

* **Python** — Main programming language
* **OpenCV** — Webcam capture and video processing
* **MediaPipe Face Landmarker** — Facial landmark detection
* **NumPy** — Numerical calculations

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

## Project Roadmap

* [x] Set up GitHub repository and Python environment
* [x] Implement webcam capture
* [x] Implement facial landmark detection
* [ ] Extract facial features
* [ ] Recognize facial gestures
* [ ] Build virtual keyboard interface
* [ ] Integrate gestures with keyboard controls
* [ ] Test and improve reliability



