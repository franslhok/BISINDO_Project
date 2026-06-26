import cv2
import mediapipe as mp
import os
import time

# ==========================
# INPUT
# ==========================
dataset_type = input("Jenis dataset (huruf/angka): ").lower()
label = input("Label: ")

SAVE_DIR = f"dataset/{dataset_type}_raw/{label}"
os.makedirs(SAVE_DIR, exist_ok=True)

count = len([
    f for f in os.listdir(SAVE_DIR)
    if f.endswith(".jpg")
])

# ==========================
# MEDIAPIPE
# ==========================
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ==========================
# CAMERA
# ==========================
cap = cv2.VideoCapture(0)

auto_capture = False
capture_interval = 0.2  # detik
last_capture = 0

print("\n========== CONTROL ==========")
print("C = Auto Capture")
print("S = Simpan 1 gambar")
print("Q = Keluar")
print("=============================\n")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    h, w, _ = frame.shape

    crop_img = None

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            xs = []
            ys = []

            for lm in hand_landmarks.landmark:
                xs.append(int(lm.x * w))
                ys.append(int(lm.y * h))

            x_min = max(min(xs) - 30, 0)
            y_min = max(min(ys) - 30, 0)

            x_max = min(max(xs) + 30, w)
            y_max = min(max(ys) + 30, h)

            crop_img = frame[y_min:y_max, x_min:x_max]

            cv2.rectangle(
                frame,
                (x_min, y_min),
                (x_max, y_max),
                (0, 255, 0),
                2
            )

    # Auto Capture
    if auto_capture and crop_img is not None:

        now = time.time()

        if now - last_capture >= capture_interval:

            crop = cv2.resize(crop_img, (224, 224))

            filename = os.path.join(
                SAVE_DIR,
                f"{count}.jpg"
            )

            cv2.imwrite(filename, crop)

            count += 1
            last_capture = now

    cv2.putText(
        frame,
        f"Label : {label}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Jumlah : {count}",
        (10, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    status = "AUTO" if auto_capture else "MANUAL"

    cv2.putText(
        frame,
        f"Mode : {status}",
        (10, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imshow("BISINDO Dataset Collector", frame)

    key = cv2.waitKey(1) & 0xFF

    # Auto Capture ON/OFF
    if key == ord("c"):
        auto_capture = not auto_capture

    # Simpan Manual
    elif key == ord("s"):

        if crop_img is not None:

            crop = cv2.resize(crop_img, (224, 224))

            filename = os.path.join(
                SAVE_DIR,
                f"{count}.jpg"
            )

            cv2.imwrite(filename, crop)

            count += 1

    # Quit
    elif key == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()