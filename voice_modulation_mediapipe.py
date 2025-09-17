import cv2
import mediapipe as mp
import threading
import queue
import os

speech_queue = queue.Queue()
def speech_worker():
    while True:
        text = speech_queue.get()
        if text is None:
            break
        os.system(f'espeak "{text}"')
speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6
)

def classify_gesture(landmarks):
    finger_states = []
    finger_states.append(1 if landmarks[4].x < landmarks[3].x else 0)
    finger_states.append(1 if landmarks[8].y < landmarks[6].y else 0)
    finger_states.append(1 if landmarks[12].y < landmarks[10].y else 0)
    finger_states.append(1 if landmarks[16].y < landmarks[14].y else 0)
    finger_states.append(1 if landmarks[20].y < landmarks[18].y else 0)
    fs = finger_states

    gestures = {
        (0, 0, 0, 0, 0): "Hello",
        (1, 0, 0, 0, 0): "Yes",
        (0, 1, 0, 0, 0): "No",
        (0, 0, 1, 0, 0): "Thank You",
        (0, 0, 0, 1, 0): "Sorry",
        (0, 0, 0, 0, 1): "Please",
        (1, 1, 0, 0, 0): "Help Me",
        (1, 0, 1, 0, 0): "I need water",
        (1, 0, 0, 1, 0): "I need food",
        (1, 0, 0, 0, 1): "I need rest",
        (0, 1, 1, 0, 0): "Call Doctor",
        (0, 1, 0, 1, 0): "I'm in pain",
        (0, 1, 0, 0, 1): "Washroom",
        (0, 0, 1, 1, 0): "Turn on light",
        (0, 0, 1, 0, 1): "Turn off light",
        (0, 0, 0, 1, 1): "Turn on fan",
        (1, 1, 1, 0, 0): "Turn off fan",
        (1, 1, 0, 1, 0): "Call Family",
        (1, 1, 0, 0, 1): "I'm tired",
        (0, 1, 1, 1, 0): "Bring food",
        (0, 1, 1, 0, 1): "Bring medicine",
        (0, 1, 0, 1, 1): "Give water",
        (0, 0, 1, 1, 1): "I want to walk",
        (1, 1, 1, 1, 0): "I'm happy",
        (1, 1, 1, 0, 1): "I'm sad",
        (1, 1, 0, 1, 1): "Good Morning",
        (1, 0, 1, 1, 1): "Good Night",
        (0, 1, 1, 1, 1): "I love you",
        (1, 1, 1, 1, 1): "I need attention",
        (0, 1, 1, 0, 0): "I'm cold",
        (0, 1, 0, 1, 1): "I'm hot",
        (1, 0, 1, 1, 0): "Come here",
        (1, 0, 0, 1, 1): "Go there",
        (1, 0, 1, 0, 1): "I'm okay",
        (1, 1, 0, 0, 0): "I'm not okay",
        (1, 0, 1, 1, 1): "Open window",
        (0, 1, 0, 0, 1): "Close window",
        (0, 0, 1, 1, 0): "Talk to me",
        (0, 1, 1, 1, 0): "I miss you"
    }
    return gestures.get(tuple(fs), "Gesture not recognized")

last_spoken = None
def speak(gesture_name):
    global last_spoken
    if last_spoken != gesture_name:
        last_spoken = gesture_name
        speech_queue.put(gesture_name)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera Error")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 15)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            gesture_name = classify_gesture(hand_landmarks.landmark)
            cv2.putText(frame, f"{gesture_name}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 255), 2)
            speak(gesture_name)
    else:
        cv2.putText(frame, "No Hand Detected", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Mute Communication via Hand Gestures", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
speech_queue.put(None)
speech_thread.join()
