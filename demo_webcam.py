# OpenCV, for webcam capture and display.
import cv2


# Open the default webcam
cap = cv2.VideoCapture(0)

# Check whether the camera opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Main loop: show frames until q is pressed or the camera fails.
while True:
    # Capture one frame from the webcam
    success, frame = cap.read()

    # Stop if the camera stops delivering frames.
    if not success:
        print("Error: Could not read frame.")
        break

    # Display the frame in a window
    cv2.imshow("FaceKeys - Webcam Test", frame)

    # Press Q to close the window
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release the webcam and close the window
cap.release()
cv2.destroyAllWindows()