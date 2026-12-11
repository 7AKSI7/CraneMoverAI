# 1_collect_data.py
import math
import os
import time
import cv2
import numpy as np
from model import CLASS_NAMES, compute_sobel_channel, get_roi_box, preprocess_frame

DATASET_DIR = "dataset"
PREP_DELAY = 5.0        # Таймер подготовки перед съёмкой (секунд)
BURST_COUNT = 30        # Количество кадров в одной серии
RECORD_INTERVAL = 0.20  # Интервал между кадрами в серии (секунд)
UNDO_BATCH = 30         # Сколько последних кадров удаляет Backspace (вся серия)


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

    state = "IDLE"  # "IDLE" | "COUNTDOWN" | "RECORDING"
    target_cls = 0
    countdown_end = 0.0
    frames_left = 0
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
            h, w = frame.shape[:2]
            processed = preprocess_frame(frame)
            sobel_vis = compute_sobel_channel(processed)
            x1, y1, x2, y2 = get_roi_box(frame.shape)

            now = time.time()
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            # Отмена активного таймера или записи по Space / Esc
            if key in (27, ord(" ")) and state != "IDLE":
                state = "IDLE"
                status_msg = "Cancelled"
                status_until = now + 2.0

            # Управление в режиме ожидания (IDLE)
            elif state == "IDLE":
                if key in (8, ord("z"), ord("Z")) and saved_history:
                    removed = 0
                    for _ in range(min(UNDO_BATCH, len(saved_history))):
                        cls_idx, fpath = saved_history.pop()
                        if os.path.exists(fpath):
                            os.remove(fpath)
                        counts[cls_idx] = max(0, counts[cls_idx] - 1)
                        removed += 1
                    status_msg = f"Undo: deleted {removed} frames"
                    status_until = now + 2.5

                elif ord("0") <= key <= ord("5"):
                    target_cls = key - ord("0")
                    state = "COUNTDOWN"
                    countdown_end = now + PREP_DELAY
                    frames_left = BURST_COUNT

            # Обработка состояний COUNTDOWN и RECORDING
            roi_color = (0, 220, 0)
            roi_thick = 2

            if state == "COUNTDOWN":
                rem = countdown_end - now
                if rem <= 0:
                    state = "RECORDING"
                    last_save_time = 0.0  # Первый кадр пишем сразу без паузы
                else:
                    roi_color = (0, 200, 255)
                    roi_thick = 3
                    sec_left = max(1, math.ceil(rem))

                    # Полупрозрачная плашка снизу для хорошей читаемости с расстояния 1.5 м
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, h - 95), (w, h), (20, 25, 30), -1)
                    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

                    cv2.putText(
                        frame,
                        f"GET READY [{target_cls}] {CLASS_NAMES[target_cls].upper()}: {sec_left}s",
                        (20, h - 42),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.05,
                        (0, 215, 255),
                        3,
                    )
                    cv2.putText(
                        frame,
                        "Space/Esc: cancel",
                        (20, h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (210, 210, 210),
                        1,
                    )

            if state == "RECORDING":
                roi_color = (0, 0, 255)
                roi_thick = 4

                if now - last_save_time >= RECORD_INTERVAL and frames_left > 0:
                    fname = f"{int(now * 1000)}_{counts[target_cls]:04d}.png"
                    fpath = os.path.join(get_class_dir(target_cls), fname)
                    cv2.imwrite(fpath, processed)
                    saved_history.append((target_cls, fpath))
                    counts[target_cls] += 1
                    frames_left -= 1
                    last_save_time = now

                done = BURST_COUNT - frames_left
                if frames_left <= 0:
                    state = "IDLE"
                    status_msg = f"Done: +{BURST_COUNT} frames for [{target_cls}] {CLASS_NAMES[target_cls]}"
                    status_until = now + 2.5
                else:
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (0, h - 95), (w, h), (20, 20, 35), -1)
                    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

                    cv2.putText(
                        frame,
                        f"REC [{target_cls}] {CLASS_NAMES[target_cls].upper()}: {done}/{BURST_COUNT}",
                        (20, h - 48),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.05,
                        (60, 60, 255),
                        3,
                    )
                    # Шкала прогресса серии
                    bar_x1, bar_y1, bar_x2, bar_y2 = 20, h - 32, w - 20, h - 14
                    cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x2, bar_y2), (160, 160, 160), 1)
                    fill_w = int((bar_x2 - bar_x1) * (done / BURST_COUNT))
                    if fill_w > 0:
                        cv2.rectangle(frame, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), (60, 60, 255), -1)

            # Отрисовка рамки ROI
            cv2.rectangle(frame, (x1, y1), (x2, y2), roi_color, roi_thick)

            # Предпросмотр 2 каналов (Grayscale и Sobel) в правом верхнем углу
            prev_gray = cv2.resize(cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR), (110, 110), interpolation=cv2.INTER_NEAREST)
            prev_sobel = cv2.resize(cv2.cvtColor(sobel_vis, cv2.COLOR_GRAY2BGR), (110, 110), interpolation=cv2.INTER_NEAREST)

            frame[10:120, w - 230:w - 120] = prev_gray
            frame[10:120, w - 115:w - 5] = prev_sobel
            cv2.rectangle(frame, (w - 230, 10), (w - 120, 120), (255, 255, 255), 1)
            cv2.rectangle(frame, (w - 115, 10), (w - 5, 120), (0, 255, 255), 1)
            cv2.putText(frame, "GRAY", (w - 225, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(frame, "SOBEL", (w - 110, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

            # Текстовый HUD
            cv2.putText(
                frame,
                "Press 0-5: 5s timer + 30 shots | Backspace: undo 30 | Q: quit",
                (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2,
            )
            y_pos = 54
            for idx, name in enumerate(CLASS_NAMES):
                col = (0, 215, 255) if (state != "IDLE" and idx == target_cls) else (0, 255, 255)
                cv2.putText(
                    frame,
                    f"[{idx}] {name}: {counts[idx]}",
                    (10, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    col,
                    2,
                )
                y_pos += 25

            if state == "IDLE" and now < status_until:
                cv2.putText(
                    frame,
                    status_msg,
                    (10, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (60, 230, 90),
                    2,
                )

            cv2.imshow("Crane Dataset Collector", frame)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()