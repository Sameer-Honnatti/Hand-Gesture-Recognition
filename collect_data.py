import cv2
import os

# Change this for each gesture
gesture = "two_fingers"

# Folder path
save_path = f"dataset/{gesture}"

# Create folder if not exists
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Flip for natural view
    frame = cv2.flip(frame, 1)

    # Region of Interest (box)
    roi = frame[100:400, 100:400]

    # Draw rectangle
    cv2.rectangle(frame, (100,100), (400,400), (0,255,0), 2)

    # Show windows
    cv2.imshow("Frame", frame)
    cv2.imshow("ROI", roi)

    key = cv2.waitKey(1)

    # Press 'c' to capture image
    if key == ord('c'):
        cv2.imwrite(f"{save_path}/{count}.jpg", roi)
        count += 1
        print("Captured:", count)

    # Press 'q' to quit
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()