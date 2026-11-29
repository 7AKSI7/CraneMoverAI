# 3_crane_control.py
from collections import deque
import cv2
import numpy as np
import torch
from model import (
    CLASS_LABELS_RU,
    CLASS_NAMES,
    CraneGestureCNN,
    get_roi_box,
    image_to_tensor,
    preprocess_frame,
)

MODEL_PATH = "models/crane_cnn.pth"
CONF_THRESHOLD = 0.70
SMOOTH_WINDOW = 5  # Усреднение вероятностей по 5 последним кадрам


class TowerCraneSimulator:
    """2D-симулятор башенного крана с тележкой и грузовым крюком."""

    def __init__(self, width: int = 640, height: int = 540):
        self.w = width
        self.h = height
        # Границы движения тележки по стреле (в пикселях)
        self.jib_left = 185
        self.jib_right = 575
        self.jib_y = 145

        # Границы длины троса (в пикселях)
        self.min_cable = 45
        self.max_cable = 275

        # Текущее состояние приводов
        self.trolley_x = 360.0
        self.cable_len = 140.0
        self.speed_x = 3.2
        self.speed_y = 3.0

    def update(self, command: str):
        if command == "stop" or command == "neutral":
            return
        if command == "left":
            self.trolley_x = max(self.jib_left, self.trolley_x - self.speed_x)
        elif command == "right":
            self.trolley_x = min(self.jib_right, self.trolley_x + self.speed_x)
        elif command == "up":
            self.cable_len = max(self.min_cable, self.cable_len - self.speed_y)
        elif command == "down":
            self.cable_len = min(self.max_cable, self.cable_len + self.speed_y)

    def render(self, command: str, confidence: float) -> np.ndarray:
        canvas = np.full((self.h, self.w, 3), (242, 245, 248), dtype=np.uint8)

        # Земля / строительная площадка
        ground_y = 485
        cv2.rectangle(canvas, (0, ground_y), (self.w, self.h), (90, 95, 100), -1)
        cv2.line(canvas, (0, ground_y), (self.w, ground_y), (50, 55, 60), 3)

        # Вертикальная башня крана (ферма)
        tower_x1, tower_x2 = 115, 155
        tower_top = 85
        cv2.rectangle(canvas, (tower_x1 - 18, ground_y - 16), (tower_x2 + 18, ground_y), (55, 65, 75), -1)
        cv2.rectangle(canvas, (tower_x1, tower_top), (tower_x2, ground_y - 16), (25, 145, 235), 2)
        for y in range(tower_top, ground_y - 25, 35):
            cv2.line(canvas, (tower_x1, y), (tower_x2, y + 35), (25, 145, 235), 2)
            cv2.line(canvas, (tower_x2, y), (tower_x1, y + 35), (25, 145, 235), 2)

        # Оголовок и стрела крана
        peak = (135, 55)
        jib_end = (605, self.jib_y)
        counter_end = (35, self.jib_y)
        cv2.line(canvas, (tower_x1, tower_top), peak, (25, 145, 235), 3)
        cv2.line(canvas, (tower_x2, tower_top), peak, (25, 145, 235), 3)
        cv2.line(canvas, counter_end, jib_end, (25, 145, 235), 4)
        cv2.line(canvas, counter_end, (605, self.jib_y - 18), (25, 145, 235), 2)

        # Вантовые оттяжки от оголовка к стреле
        cv2.line(canvas, peak, (460, self.jib_y - 18), (80, 90, 100), 2)
        cv2.line(canvas, peak, (55, self.jib_y - 18), (80, 90, 100), 2)

        # Противовес
        cv2.rectangle(canvas, (40, self.jib_y + 4), (92, self.jib_y + 38), (70, 75, 85), -1)

        # Сигнальный маячок на оголовке
        if command == "stop":
            beacon_color = (0, 0, 230)      # Красный — СТОП
        elif command == "neutral":
            beacon_color = (0, 190, 240)    # Жёлтый — ожидание
        else:
            beacon_color = (0, 195, 60)     # Зелёный — движение
        cv2.circle(canvas, (135, 42), 10, beacon_color, -1)
        cv2.circle(canvas, (135, 42), 10, (40, 40, 40), 2)

        # Грузовая тележка
        tx = int(self.trolley_x)
        ty = self.jib_y + 4
        cv2.rectangle(canvas, (tx - 20, ty), (tx + 20, ty + 14), (45, 55, 70), -1)
        cv2.circle(canvas, (tx - 12, ty + 2), 4, (200, 200, 200), -1)
        cv2.circle(canvas, (tx + 12, ty + 2), 4, (200, 200, 200), -1)

        # Трос, крюк и груз (контейнер)
        hook_y = int(ty + 14 + self.cable_len)
        cv2.line(canvas, (tx, ty + 14), (tx, hook_y), (40, 40, 40), 2)
        cv2.rectangle(canvas, (tx - 10, hook_y), (tx + 10, hook_y + 12), (50, 50, 50), -1)
        cv2.rectangle(canvas, (tx - 34, hook_y + 12), (tx + 34, hook_y + 52), (35, 110, 190), -1)
        cv2.rectangle(canvas, (tx - 34, hook_y + 12), (tx + 34, hook_y + 52), (20, 60, 110), 2)

        # Телеметрия крана
        reach_m = 5.0 + (self.trolley_x - self.jib_left) / (self.jib_right - self.jib_left) * 45.0
        height_m = (1.0 - (self.cable_len - self.min_cable) / (self.max_cable - self.min_cable)) * 30.0

        cv2.putText(canvas, "2D TOWER CRANE SIMULATOR", (180, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 40, 55), 2)
        cv2.putText(canvas, f"Command: {command.upper()} ({confidence * 100:.1f}%)", (180, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, beacon_color if command != "neutral" else (60, 60, 60), 2)
        cv2.putText(canvas, f"Reach: {reach_m:4.1f} m | Hook Height: {height_m:4.1f} m", (180, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 70, 80), 1)
        return canvas


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CraneGestureCNN(num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    crane = TowerCraneSimulator(width=640, height=540)
    prob_buffer = deque(maxlen=SMOOTH_WINDOW)
    cap = cv2.VideoCapture(0)

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            processed = preprocess_frame(frame)
            tensor = image_to_tensor(processed).to(device)

            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

            prob_buffer.append(probs)
            avg_probs = np.mean(prob_buffer, axis=0)
            pred_idx = int(np.argmax(avg_probs))
            confidence = float(avg_probs[pred_idx])

            active_cmd = CLASS_NAMES[pred_idx] if confidence >= CONF_THRESHOLD else "neutral"
            crane.update(active_cmd)

            # Отрисовка левой панели (камера)
            x1, y1, x2, y2 = get_roi_box(frame.shape)
            box_color = (0, 0, 255) if active_cmd == "stop" else (0, 220, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            cam_panel = cv2.resize(frame, (640, 540))
            label_text = CLASS_LABELS_RU[active_cmd]
            cv2.putText(cam_panel, f"Gesture: {label_text}", (15, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, box_color, 2)
            cv2.putText(cam_panel, f"Confidence: {confidence * 100:.1f}% | Q: Quit", (15, 64),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            crane_panel = crane.render(active_cmd, confidence)
            combined = np.hstack([cam_panel, crane_panel])
            cv2.imshow("PyTorch CNN Crane Gesture Control", combined)

            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()