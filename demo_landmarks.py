# OpenCV and MediaPipe.
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load our pretrained face landmark model
model_path = "models/face_landmarker.task" # relative path 

# Detector settings: video stream mode, track one face.
options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

# Create the face landmark detector
detector = vision.FaceLandmarker.create_from_options(options)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    detector.close()
    raise SystemExit

# Timing, for MediaPipe timestamps.
import time

# Reference time for MediaPipe timestamps.
start_time = time.monotonic()

# Main loop: one iteration per webcam frame.
while True:
    # Grab a frame from the webcam.
    success, frame = cap.read()

    if not success:
        print("Could not read frame.")
        break

    # OpenCV uses BGR; MediaPipe expects RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Convert the frame into a MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Timestamp in milliseconds (must increase for VIDEO mode)
    timestamp_ms = int((time.monotonic() - start_time) * 1000)

    # Detect facial landmarks
    result = detector.detect_for_video(mp_image, timestamp_ms)

    # If a face was found, draw its landmarks.
    if result.face_landmarks:
        # Landmarks of the first (only) face.
        landmarks = result.face_landmarks[0]

        # Frame size in pixels, to convert normalised coordinates.
        height, width = frame.shape[:2]

        # Draw a dot for every facial landmark
        for landmark in landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

    # Show the frame in a window.
    cv2.imshow("FaceKeys - Facial Landmarks", frame)

    # Press q to quit.
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release the webcam, detector and windows.
cap.release()
detector.close()
cv2.destroyAllWindows()