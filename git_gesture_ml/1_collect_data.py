# 1_collect_data.py
import csv
import os
import cv2
from hand_utils import create_landmarker, extract_features, draw_landmarks
import mediapipe as mp

CSV_PATH = "dataset/gestures.csv"
GESTURE_NAMES = {
    0: "lock_toggle (Open Palm)",
    1: "git_add (Horns / Koza)",
    2: "git_commit (Peace)",
    3: "git_push (Thumb Left)",
    4: "neutral (Fist / Idle)",
}


def main():
    os.makedirs("dataset", exist_ok=True)
    file_exists = os.path.exists(CSV_PATH)
    counts = {k: 0 for k in GESTURE_NAMES}

    if file_exists:
        with open(CSV_PATH, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if row:
                    counts[int(row[0])] += 1

    landmarker = create_landmarker()
    cap = cv2.VideoCapture(0)

    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            header = ["label"] + [f"f{i}" for i in range(63)]
            writer.writerow(header)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            features = None
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                draw_landmarks(frame, hand)
                features = extract_features(hand)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if features is not None and ord("0") <= key <= ord("4"):
                label = key - ord("0")
                writer.writerow([label] + features.tolist())
                counts[label] += 1

            y_offset = 30
            cv2.putText(frame, "Hold keys 0-4 to record | Q to quit", (10, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            for k, name in GESTURE_NAMES.items():
                y_offset += 28
                cv2.putText(frame, f"[{k}] {name}: {counts[k]}", (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            cv2.imshow("Dataset Collector", frame)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()