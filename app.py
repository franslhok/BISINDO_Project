from flask import Flask, render_template, Response, request, jsonify
import cv2
import mediapipe as mp
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ==========================
# LOAD MODELS
# ==========================
huruf_model = joblib.load("models/model_huruf.pkl")
huruf_scaler = joblib.load("models/scaler_huruf.pkl")
huruf_labels = np.load("models/label_huruf.npy", allow_pickle=True)

angka_model = joblib.load("models/model_angka.pkl")
angka_scaler = joblib.load("models/scaler_angka.pkl")
angka_labels = np.load("models/label_angka.npy", allow_pickle=True)

gesture_model = load_model("models/model_gesture.h5")
gesture_labels = np.load("models/gesture_labels.npy", allow_pickle=True)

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
# STATE
# ==========================
sequence = []
SEQUENCE_LENGTH = 30
latest = {"prediction": "-", "confidence": 0}

camera = cv2.VideoCapture(0)


# ==========================
# HELPERS
# ==========================
def extract_keypoints(results):
    keypoints = np.zeros(126)
    if results.multi_hand_landmarks:
        for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks[:2]):
            start = hand_idx * 63
            for i, lm in enumerate(hand_landmarks.landmark):
                keypoints[start + i * 3]     = lm.x
                keypoints[start + i * 3 + 1] = lm.y
                keypoints[start + i * 3 + 2] = lm.z
    return keypoints


def generate_frames(mode):
    global sequence, latest

    while True:
        success, frame = camera.read()
        frame = cv2.flip(frame, 1)
        if not success:
            break

        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        prediction = "-"
        confidence = 0

        if results.multi_hand_landmarks:
            for hand in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            keypoints = extract_keypoints(results)

            if mode == "huruf":
                data  = huruf_scaler.transform(keypoints.reshape(1, -1))
                probs = huruf_model.predict_proba(data)[0]
                idx   = np.argmax(probs)
                prediction = huruf_labels[idx]
                confidence = probs[idx] * 100

            elif mode == "angka":
                data  = angka_scaler.transform(keypoints.reshape(1, -1))
                probs = angka_model.predict_proba(data)[0]
                idx   = np.argmax(probs)
                prediction = angka_labels[idx]
                confidence = probs[idx] * 100

            elif mode == "gesture":
                sequence.append(keypoints)
                sequence = sequence[-SEQUENCE_LENGTH:]
                if len(sequence) == SEQUENCE_LENGTH:
                    input_data = np.expand_dims(np.array(sequence), axis=0)
                    res        = gesture_model.predict(input_data, verbose=0)[0]
                    idx        = np.argmax(res)
                    prediction = gesture_labels[idx]
                    confidence = res[idx] * 100

            latest = {
                "prediction": str(prediction),
                "confidence": float(confidence)
            }

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame +
            b'\r\n'
        )


# ==========================
# ROUTES
# ==========================
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    mode = request.args.get("mode", "huruf")
    return Response(
        generate_frames(mode),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/prediction")
def get_prediction():
    return jsonify(latest)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)