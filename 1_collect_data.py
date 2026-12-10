# 1_collect_data.py
import os
import time
import cv2
from model import CLASS_NAMES, compute_sobel_channel, get_roi_box, preprocess_frame

DATASET_DIR = "dataset"
RECORD_INTERVAL = 0.20  # 5 кадров/сек, чтобы соседние снимки не дублировались
UNDO_BATCH = 10         # Сколько последних кадров удаляет Backspace


def get_class_dir(idx: int) -> str:
    return os.path.join(DATASET_DIR, f"{idx}_{CLASS_NAMES[idx]}")


def count_images() -> dict[int, int]:
    counts = {}
    for idx in range(len(CLASS_NAMES)):
        folder = get_class_dir(idx)
        os.makedirs(folder, exist_ok=True)
        counts[idx] = len([f for f in os.listdir(folder) if f.endswith(".png")])
    return counts


def main():
    counts = count_images()
    saved_history: list[tuple[int, str]] = []
    last_save_time = 0.0
    status_msg = ""
    status_until = 0.0

    cap = cv2.VideoCapture(0)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            processed = preprocess_frame(frame)
            sobel_vis = compute_sobel_channel(processed)
            x1, y1, x2, y2 = get_roi_box(frame.shape)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            # Отмена последних UNDO_BATCH кадров по Backspace (8) или Z
            if key in (8, ord("z"), ord("Z")) and saved_history:
                removed = 0
                for _ in range(min(UNDO_BATCH, len(saved_history))):
                    cls_idx, fpath = saved_history.pop()
                    if os.path.exists(fpath):
                        os.remove(fpath)
                    counts[cls_idx] = max(0, counts[cls_idx] - 1)
                    removed += 1
                status_msg = f"Undo: deleted last {removed} frames"
                status_until = time.time() + 2.0

            # Запись кадра при удержании клавиш 0..5
            elif ord("0") <= key <= ord("5"):
                now = time.time()
                if now - last_save_time >= RECORD_INTERVAL:
                    cls_idx = key - ord("0")
                    fname = f"{int(now * 1000)}_{counts[cls_idx]:04d}.png"
                    fpath = os.path.join(get_class_dir(cls_idx), fname)
                    cv2.imwrite(fpath, processed)
                    saved_history.append((cls_idx, fpath))
                    counts[cls_idx] += 1
                    last_save_time = now

            # Рамка рабочей области
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)

            # Предпросмотр 2 каналов (Grayscale и Sobel) в правом верхнем углу
            h, w = frame.shape[:2]
            prev_gray = cv2.resize(cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR), (110, 110), interpolation=cv2.INTER_NEAREST)
            prev_sobel = cv2.resize(cv2.cvtColor(sobel_vis, cv2.COLOR_GRAY2BGR), (110, 110), interpolation=cv2.INTER_NEAREST)

            frame[10:120, w - 230:w - 120] = prev_gray
            frame[10:120, w - 115:w - 5] = prev_sobel
            cv2.rectangle(frame, (w - 230, 10), (w - 120, 120), (255, 255, 255), 1)
            cv2.rectangle(frame, (w - 115, 10), (w - 5, 120), (0, 255, 255), 1)
            cv2.putText(frame, "GRAY", (w - 225, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(frame, "SOBEL", (w - 110, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

            # Текстовый HUD
            cv2.putText(frame, "Hold 0-5: record (5 FPS) | Backspace: undo | Q: quit",
                        (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
            y_pos = 54
            for idx, name in enumerate(CLASS_NAMES):
                cv2.putText(frame, f"[{idx}] {name}: {counts[idx]}",
                            (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                y_pos += 25

            if time.time() < status_until:
                cv2.putText(frame, status_msg, (10, y_pos + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 140, 255), 2)

            cv2.imshow("Crane Dataset Collector", frame)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()