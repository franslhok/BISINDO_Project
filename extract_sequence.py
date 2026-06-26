import cv2
import mediapipe as mp
import numpy as np
import os

# ==========================
# KONFIGURASI
# ==========================
DATASET_DIR = "dataset/gesture_raw"
OUTPUT_DIR = "sequence"

SEQUENCE_LENGTH = 30

CLASSES = [
    "menyetir",
    "memancing",
    "dingin",
    "foto",
    "gerah",
    "jam"
]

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

# ==========================
# FUNGSI LANDMARK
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
# PROSES
# ==========================
for label in CLASSES:

    input_dir = os.path.join(DATASET_DIR, label)

    output_dir = os.path.join(
        OUTPUT_DIR,
        label
    )

    os.makedirs(output_dir, exist_ok=True)

    videos = [
        f for f in os.listdir(input_dir)
        if f.endswith(".mp4")
    ]

    print(f"\n=== {label} ===")
    print(f"Video ditemukan: {len(videos)}")

    for idx, video_file in enumerate(videos):

        video_path = os.path.join(
            input_dir,
            video_file
        )

        cap = cv2.VideoCapture(video_path)

        frames = []

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            results = hands.process(rgb)

            keypoints = extract_keypoints(
                results
            )

            frames.append(keypoints)

        cap.release()

        if len(frames) == 0:
            continue

        frames = np.array(frames)

        # ==========================
        # SAMPLING KE 30 FRAME
        # ==========================
        indices = np.linspace(
            0,
            len(frames) - 1,
            SEQUENCE_LENGTH
        ).astype(int)

        sequence = frames[indices]

        save_path = os.path.join(
            output_dir,
            f"{idx:03d}.npy"
        )

        np.save(
            save_path,
            sequence
        )

        print(
            f"[{idx+1}/{len(videos)}] "
            f"{save_path}"
        )

hands.close()

print("\nSelesai!")