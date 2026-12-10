import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # -----------------------------
    # 🔥 HYBRID SKIN DETECTION
    # -----------------------------

    # Convert to HSV
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Convert to YCrCb
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)

    # HSV range
    lower_hsv = np.array([0, 30, 60], dtype=np.uint8)
    upper_hsv = np.array([20, 150, 255], dtype=np.uint8)

    # YCrCb range (VERY IMPORTANT)
    lower_ycrcb = np.array([0, 135, 85], dtype=np.uint8)
    upper_ycrcb = np.array([255, 180, 135], dtype=np.uint8)

    # Create masks
    mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)
    mask_ycrcb = cv2.inRange(ycrcb, lower_ycrcb, upper_ycrcb)

    # Combine masks
    mask = cv2.bitwise_and(mask_hsv, mask_ycrcb)

    # -----------------------------
    # 🔥 NOISE REMOVAL (STRONG)
    # -----------------------------
    kernel = np.ones((5,5), np.uint8)

    mask = cv2.erode(mask, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=3)

    mask = cv2.GaussianBlur(mask, (5,5), 0)
    mask = cv2.medianBlur(mask, 5)

    # -----------------------------
    # 🔥 CONTOUR DETECTION
    # -----------------------------
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:

        # Get largest contour (your hand)
        cnt = max(contours, key=lambda x: cv2.contourArea(x))
        area = cv2.contourArea(cnt)

        # Filter noise and full-frame detection
        if 5000 < area < 200000:

            # Draw contour (GREEN)
            cv2.drawContours(frame, [cnt], -1, (0,255,0), 2)

            # -----------------------------
            # 🔥 CONVEX HULL (CLEAN)
            # -----------------------------
            hull = cv2.convexHull(cnt)
            cv2.drawContours(frame, [hull], -1, (255,0,0), 2)

    # -----------------------------
    # DISPLAY
    # -----------------------------
    cv2.putText(frame, "DIP + CV (Skin + Contour + Hull)",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (0,255,0), 2)

    cv2.imshow("Original", frame)
    cv2.imshow("Skin Mask", mask)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()