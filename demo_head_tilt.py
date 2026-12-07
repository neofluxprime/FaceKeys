# Timing, angle maths, OpenCV and MediaPipe.
import time
import math
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load our pretrained face landmark model
model_path = "models/face_landmarker.task"  # relative path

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


# Reference time for MediaPipe timestamps.
start_time = time.monotonic()

# Current gesture state; changes only when a threshold is crossed.
gesture = "NEUTRAL"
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

    # If a face was found, measure the head tilt.
    if result.face_landmarks:
        # Landmarks of the first (only) face.
        landmarks = result.face_landmarks[0]

        # Frame size in pixels, to convert normalised coordinates.
        height, width = frame.shape[:2]

        left_eye = landmarks[33]  # left eye outer corner
        right_eye = landmarks[263]  # right eye outer corner

        # Horizontal and vertical distance between the eye corners, in pixels.
        dx = (right_eye.x - left_eye.x) * width
        dy = (right_eye.y - left_eye.y) * height

        # Angle of the eye line = head tilt (roll) in degrees.
        angle_radians = math.atan2(dy, dx)
        angle_degrees = math.degrees(angle_radians)

        # Tilt angle measured with the head upright (hard-coded calibration).
        neutral_angle = -3.2

        # Tilt relative to that upright position.
        adjusted_angle = angle_degrees - neutral_angle

        # Enter a tilt above 15 degrees; leave it only below 10 (prevents flicker).
        if gesture == "NEUTRAL":
            if adjusted_angle > 15:
                gesture = "LEFT TILT"
            elif adjusted_angle < -15:
                gesture = "RIGHT TILT"

        elif gesture == "LEFT TILT":
            if adjusted_angle < 10:
                gesture = "NEUTRAL"

        elif gesture == "RIGHT TILT":
            if adjusted_angle > -10:
                gesture = "NEUTRAL"

        # Draw a dot for every facial landmark (only when a face was
        # found — otherwise `landmarks` would be missing or stale).
        for landmark in landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)

            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

    # Write the tilt angle on the frame, or say no face is visible.
    # (Before this fix, a first frame with no face crashed here with a
    # NameError, because angle_degrees was never set.)
    tilt_text = (f"Head Tilt: {angle_degrees:.1f} degrees"
                 if result.face_landmarks else "No face detected")
    cv2.putText(
        frame,
        tilt_text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    # Write the current gesture on the frame.
    cv2.putText(
        frame,
        f"Gesture: {gesture}",
        (30, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Show the frame in a window.
    cv2.imshow("FaceKeys - Facial Landmarks", frame)

    # Press q to quit.
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release the webcam, detector and windows.
cap.release()
detector.close()
cv2.destroyAllWindows()
