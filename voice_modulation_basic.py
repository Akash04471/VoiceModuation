import cv2
import numpy as np
import os
import threading
import queue

# Speech Queue (Prevents overlapping speech)
speech_queue = queue.Queue()
def speech_worker():
    while True:
        text = speech_queue.get()
        if text is None:
            break
        os.system(f'espeak "{text}"')  # Using espeak for speech output
speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

def detect_hand_gesture(frame):
    if frame is None or len(frame.shape) != 3:
        return None, "Invalid Frame"

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 30, 60], dtype=np.uint8)
    upper_skin = np.array([20, 150, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)

    mask = cv2.medianBlur(mask, 5)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return frame, "No Hand Detected"

    hand_contour = max(contours, key=cv2.contourArea)
    cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)

    hull = cv2.convexHull(hand_contour, returnPoints=False)
    defects = cv2.convexityDefects(hand_contour, hull)
    finger_count = 0
    if defects is not None:
        for i in range(defects.shape[0]):
            _, _, farthest, d = defects[i, 0]
            if d > 10000:
                finger_count += 1

    gestures = {
        0: "Fist",
        1: "Thumbs Up",
        2: "Peace Sign",
        3: "OK Sign",
        4: "Open Hand",
        5: "Stop"
    }
    gesture_name = gestures.get(finger_count, "Unknown Gesture")

    cv2.putText(frame, f"Gesture: {gesture_name}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    return frame, gesture_name

last_spoken = None
def speak(gesture_name):
    global last_spoken
    if last_spoken != gesture_name:
        last_spoken = gesture_name
        speech_queue.put(gesture_name)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Camera not found or cannot be accessed.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 15)

while cap.isOpened():
    success, frame = cap.read()
    if not success or frame is None:
        print("Error: Couldn't read frame.")
        break

    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    frame = cv2.flip(frame, 1)
    processed_frame, gesture_name = detect_hand_gesture(frame)

    if processed_frame is not None:
        speak(gesture_name)
        cv2.imshow('Hand Gesture Recognition', processed_frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
speech_queue.put(None)
speech_thread.join()
