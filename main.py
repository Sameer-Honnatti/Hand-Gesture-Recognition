import cv2
import mediapipe as mp
import pyautogui
import time
import subprocess

# -----------------------------
# INITIALIZATION
# -----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

tip_ids = [4, 8, 12, 16, 20]

# Timing
last_action_time = 0
ACTION_DELAY = 0.25

last_app_time = 0
APP_DELAY = 1.2

# Gesture stability
prev_gesture = None
gesture_frames = 0

# -----------------------------
# MAIN LOOP
# -----------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Blur to reduce noise
    frame = cv2.GaussianBlur(frame, (5,5), 0)

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    # 🔥 RESET app state every frame (fix reopen issue)
    app_open = False

    current_gesture = "None"

    if result.multi_hand_landmarks:
        for idx, hand_landmarks in enumerate(result.multi_hand_landmarks):

            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                h, w, _ = frame.shape
                lm_list.append((int(lm.x * w), int(lm.y * h)))

            # Ignore far/unclear hand
            if abs(lm_list[0][1] - lm_list[9][1]) < 50:
                continue

            fingers = []

            hand_label = result.multi_handedness[idx].classification[0].label

            # -----------------------------
            # THUMB
            # -----------------------------
            if hand_label == "Right":
                fingers.append(1 if lm_list[4][0] > lm_list[3][0] else 0)
            else:
                fingers.append(1 if lm_list[4][0] < lm_list[3][0] else 0)

            # Improved finger detection
            for i in range(1, 5):
                fingers.append(
                    1 if lm_list[tip_ids[i]][1] < lm_list[tip_ids[i] - 2][1] - 10 else 0
                )

            # -----------------------------
            # FLEXIBLE GESTURE DETECTION
            # -----------------------------
            total = fingers.count(1)

            # 👍 Volume Up
            if fingers[0] == 1 and total == 1:
                current_gesture = "VOLUME UP"

            # 🔻 Volume Down (FIXED)
            elif total <= 1 and fingers[0] == 0:
                current_gesture = "VOLUME DOWN"

            # ✌️ Next Song
            elif fingers[1] == 1 and fingers[2] == 1 and total <= 3:
                current_gesture = "NEXT SONG"

            # ☝️ Play/Pause
            elif fingers[1] == 1 and total <= 2:
                current_gesture = "PLAY/PAUSE"

            # ✋ Open App
            elif total >= 4:
                current_gesture = "OPEN APP"

            # -----------------------------
            # STABILITY
            # -----------------------------
            if current_gesture == prev_gesture:
                gesture_frames += 1
            else:
                gesture_frames = 0

            prev_gesture = current_gesture

            current_time = time.time()

            # -----------------------------
            # ACTIONS
            # -----------------------------
            if gesture_frames > 8 and (current_time - last_action_time > ACTION_DELAY):

                if current_gesture == "VOLUME UP":
                    pyautogui.press("volumeup")

                elif current_gesture == "VOLUME DOWN":
                    pyautogui.press("volumedown")

                elif current_gesture == "NEXT SONG":
                    pyautogui.press("nexttrack")

                elif current_gesture == "PLAY/PAUSE":
                    pyautogui.press("playpause")

                elif current_gesture == "OPEN APP":
                    if current_time - last_app_time > APP_DELAY:
                        subprocess.Popen("notepad.exe")
                        last_app_time = current_time

                last_action_time = current_time
                gesture_frames = 0

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # -----------------------------
    # UI DISPLAY
    # -----------------------------
    cv2.rectangle(frame, (0, 0), (640, 80), (0, 0, 0), -1)

    cv2.putText(frame, "HAND GESTURE CONTROL",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2)

    cv2.putText(frame, f"Gesture: {current_gesture}",
                (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 255, 0), 2)

    # Debug
    cv2.putText(frame, f"Fingers: {fingers if 'fingers' in locals() else []}",
                (10, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255,255,255), 2)

    cv2.imshow("Hand Gesture System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()