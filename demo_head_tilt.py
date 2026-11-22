import time
import math
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Load our pretrained face landmark model
model_path = "models/face_landmarker.task"  # relative path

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


start_time = time.monotonic()

gesture = "NEUTRAL"
while True:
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

    if result.face_landmarks:
        landmarks = result.face_landmarks[0]

        height, width = frame.shape[:2]

        left_eye = landmarks[33]  # left eye outer corner
        right_eye = landmarks[263]  # right eye outer corner

        dx = (right_eye.x - left_eye.x) * width
        dy = (right_eye.y - left_eye.y) * height

        angle_radians = math.atan2(dy, dx)
        angle_degrees = math.degrees(angle_radians)

        neutral_angle = -3.2

        adjusted_angle = angle_degrees - neutral_angle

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

    cv2.putText(
        frame,
        f"Head Tilt: {angle_degrees:.1f} degrees",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Gesture: {gesture}",
        (30, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Draw a dot for every facial landmark
    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

    cv2.imshow("FaceKeys - Facial Landmarks", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
detector.close()
cv2.destroyAllWindows()
