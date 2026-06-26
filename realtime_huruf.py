import cv2
import mediapipe as mp
import numpy as np
import joblib

# ==========================
# LOAD MODEL
# ==========================
model = joblib.load(
    "models/model_huruf.pkl"
)

scaler = joblib.load(
    "models/scaler_huruf.pkl"
)

labels = np.load(
    "models/label_huruf.npy",
    allow_pickle=True
)

# ==========================
# MEDIAPIPE
# ==========================
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils

# ==========================
# EXTRACT LANDMARK
# ==========================
def extract_keypoints(results):

    keypoints = np.zeros(126)

    if results.multi_hand_landmarks:

        for hand_idx, hand_landmarks in enumerate(
            results.multi_hand_landmarks[:2]
        ):

            start = hand_idx * 63

            for i, lm in enumerate(
                hand_landmarks.landmark
            ):

                keypoints[start + i * 3] = lm.x
                keypoints[start + i * 3 + 1] = lm.y
                keypoints[start + i * 3 + 2] = lm.z

    return keypoints

# ==========================
# CAMERA
# ==========================
cap = cv2.VideoCapture(0)

prediction = "-"
confidence = 0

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

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

        keypoints = extract_keypoints(
            results
        )

        keypoints = keypoints.reshape(1, -1)

        keypoints = scaler.transform(
            keypoints
        )

        probs = model.predict_proba(
            keypoints
        )[0]

        idx = np.argmax(probs)

        prediction = labels[idx]

        confidence = probs[idx] * 100

    cv2.putText(
        frame,
        f"Huruf : {prediction}",
        (10,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Conf : {confidence:.2f}%",
        (10,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.imshow(
        "Realtime Huruf BISINDO",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()