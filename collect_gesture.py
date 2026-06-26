import cv2
import os
import time

# ==========================
# INPUT
# ==========================
label = input(
    "Label (memancing/menyetir/dingin/foto/gerah/jam): "
).lower()

target_videos = int(
    input("Jumlah video: ")
)

duration = int(
    input("Durasi tiap video (detik): ")
)

save_dir = f"dataset/gesture_raw/{label}"
os.makedirs(save_dir, exist_ok=True)

video_count = len([
    f for f in os.listdir(save_dir)
    if f.endswith(".mp4")
])

# ==========================
# CAMERA
# ==========================
cap = cv2.VideoCapture(0)

fps = 20

print("\nTekan SPACE untuk mulai")
print("Q untuk keluar\n")

started = False

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    cv2.putText(
        frame,
        f"Label : {label}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.putText(
        frame,
        f"Video : {video_count}/{target_videos}",
        (10,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,0,0),
        2
    )

    cv2.imshow(
        "Collect Gesture BISINDO",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == 32:  # SPACE
        started = True
        break

if started:

    while video_count < target_videos:

        # countdown
        for sec in range(3,0,-1):

            start = time.time()

            while time.time() - start < 1:

                ret, frame = cap.read()

                if not ret:
                    break

                frame = cv2.flip(frame,1)

                cv2.putText(
                    frame,
                    f"Mulai dalam {sec}",
                    (150,200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    (0,0,255),
                    4
                )

                cv2.imshow(
                    "Collect Gesture BISINDO",
                    frame
                )

                cv2.waitKey(1)

        filename = os.path.join(
            save_dir,
            f"{label}_{video_count:03d}.mp4"
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            filename,
            fourcc,
            fps,
            (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            )
        )

        print(f"Rekam -> {filename}")

        start_time = time.time()

        while time.time() - start_time < duration:

            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame,1)

            writer.write(frame)

            cv2.putText(
                frame,
                "RECORDING",
                (10,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                2
            )

            cv2.imshow(
                "Collect Gesture BISINDO",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                writer.release()
                cap.release()
                cv2.destroyAllWindows()
                exit()

        writer.release()

        video_count += 1

        print(
            f"Selesai {video_count}/{target_videos}"
        )

cap.release()
cv2.destroyAllWindows()