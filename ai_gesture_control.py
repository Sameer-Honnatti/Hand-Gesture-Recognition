import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pyautogui
import time

# -----------------------------
# LOAD MODEL
# -----------------------------
model = load_model("gesture_model.h5")

classes = ['fist', 'open_palm', 'thumbs_up', 'two_fingers']

cap = cv2.VideoCapture(0)

last_action_time = 0
ACTION_DELAY = 0.4

# Stability buffer
prev_gesture = None
gesture_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # ROI
    roi = frame[100:400, 100:400]
    cv2.rectangle(frame, (100,100), (400,400), (0,255,0), 2)

    # Preprocess
    img = cv2.resize(roi, (64,64))
    img = img / 255.0
    img = np.reshape(img, (1,64,64,3))

    # Prediction
    prediction = model.predict(img, verbose=0)
    class_id = np.argmax(prediction)
    gesture = classes[class_id]
    confidence = np.max(prediction)

    # Display
    cv2.putText(frame, f'{gesture} ({confidence:.2f})',
                (50,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,0), 2)

    # -----------------------------
    # STABILITY FIX
    # -----------------------------
    if gesture == prev_gesture:
        gesture_count += 1
    else:
        gesture_count = 0

    prev_gesture = gesture

    current_time = time.time()

    # -----------------------------
    # ACTIONS (IMPROVED)
    # -----------------------------
    if gesture_count > 5 and confidence > 0.6 and (current_time - last_action_time > ACTION_DELAY):

        if gesture == "thumbs_up":
            pyautogui.press("volumeup")
            print("Volume Up")

        elif gesture == "fist":
            pyautogui.press("volumedown")
            print("Volume Down")

        elif gesture == "open_palm":
            pyautogui.press("playpause")
            print("Play/Pause")

        elif gesture == "two_fingers":
            pyautogui.press("nexttrack")
            print("Next Track")

        last_action_time = current_time
        gesture_count = 0

    cv2.imshow("AI Gesture Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()