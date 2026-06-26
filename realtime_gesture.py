import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

# ==========================
# LOAD MODEL
# ==========================
model = load_model("models/model_gesture.h5")

labels = np.load(
    "models/gesture_labels.npy",
    allow_pickle=True
)

# ==========================
# MEDIAPIPE
# ==========================
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ==========================
# PARAMETER
# ==========================
SEQUENCE_LENGTH = 30
sequence = []

prediction = "..."
confidence = 0.0

# ==========================
# EXTRACT KEYPOINTS
# ==========================
def extract_keypoints(results):

    keypoints = np.zeros(126)

    if results.multi_hand_landmarks:

        for hand_idx, hand_landmarks in enumerate(
            results.multi_hand_landmarks[:2]
        ):

            start = hand_idx * 63

            for i, lm in enumerate(hand_landmarks.landmark):

                keypoints[start + i * 3] = lm.x
                keypoints[start + i * 3 + 1] = lm.y
                keypoints[start + i * 3 + 2] = lm.z

    return keypoints

# ==========================
# CAMERA
# ==========================
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb)

    # gambar landmark
    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

    # ambil keypoint
    keypoints = extract_keypoints(results)

    sequence.append(keypoints)

    # simpan 30 frame terakhir
    sequence = sequence[-SEQUENCE_LENGTH:]

    # ==========================
    # PREDIKSI
    # ==========================
    if len(sequence) == SEQUENCE_LENGTH:

        input_data = np.expand_dims(
            np.array(sequence),
            axis=0
        )

        res = model.predict(
            input_data,
            verbose=0
        )[0]

        class_idx = np.argmax(res)

        prediction = labels[class_idx]
        confidence = float(res[class_idx])

        print("\n===================")

        for i, label in enumerate(labels):
            print(
                f"{label}: {res[i] * 100:.2f}%"
            )

    # ==========================
    # TAMPILKAN HASIL
    # ==========================
    cv2.putText(
        frame,
        f"Gesture : {prediction}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence : {confidence * 100:.2f}%",
        (10, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.imshow(
        "Realtime Gesture BISINDO",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()