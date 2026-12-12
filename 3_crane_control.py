# 3_crane_control.py
from collections import deque
import time
import cv2
import numpy as np
import torch
from model import (
    CLASS_NAMES,
    CraneGestureCNN,
    get_roi_box,
    image_to_tensor,
    preprocess_frame,
)

MODEL_PATH = "models/crane_cnn.pth"
SMOOTH_WINDOW = 5        # Сглаживание вероятностей по последним 5 кадрам
CONF_THRESHOLD = 0.72    # Минимальная вероятность лидирующего класса
MARGIN_THRESHOLD = 0.35  # Минимальный отрыв лидера от второго класса
START_LOCKED = True      # Начинать работу с заблокированным управлением

# Подписи для отображения на панели вероятностей (класс 1 используется как тумблер блокировки)
DISPLAY_NAMES = ["neutral", "lock/unlock", "left", "right", "up", "down"]

# Время удержания позы (в секундах) до срабатывания
HOLD_DELAYS = {
    "neutral": 0.0,
    "stop": 0.50,   # Удержание 0.50 с для переключения LOCKED <-> UNLOCKED
    "left": 0.35,
    "right": 0.35,
    "up": 0.35,
    "down": 0.35,
}


class TowerCraneSimulator:
    """2D-симулятор башенного крана с тележкой и грузовым крюком."""

    def __init__(self, width: int = 640, height: int = 540):
        self.w = width
        self.h = height
        self.jib_left = 185
        self.jib_right = 575
        self.jib_y = 145
        self.min_cable = 45
        self.max_cable = 275

        self.trolley_x = 360.0
        self.cable_len = 140.0
        self.speed_x = 3.2
        self.speed_y = 3.0

    def update(self, command: str, is_locked: bool):
        if is_locked or command in ("stop", "neutral"):
            return
        if command == "left":
            self.trolley_x = max(self.jib_left, self.trolley_x - self.speed_x)
        elif command == "right":
            self.trolley_x = min(self.jib_right, self.trolley_x + self.speed_x)
        elif command == "up":
            self.cable_len = max(self.min_cable, self.cable_len - self.speed_y)
        elif command == "down":
            self.cable_len = min(self.max_cable, self.cable_len + self.speed_y)

    def render(self, command: str, confidence: float, is_locked: bool) -> np.ndarray:
        canvas = np.full((self.h, self.w, 3), (242, 245, 248), dtype=np.uint8)

        # Строительная площадка
        ground_y = 485
        cv2.rectangle(canvas, (0, ground_y), (self.w, self.h), (90, 95, 100), -1)
        cv2.line(canvas, (0, ground_y), (self.w, ground_y), (50, 55, 60), 3)

        # Башня крана (ферма)
        tower_x1, tower_x2 = 115, 155
        tower_top = 85
        cv2.rectangle(canvas, (tower_x1 - 18, ground_y - 16), (tower_x2 + 18, ground_y), (55, 65, 75), -1)
        cv2.rectangle(canvas, (tower_x1, tower_top), (tower_x2, ground_y - 16), (25, 145, 235), 2)
        for y in range(tower_top, ground_y - 25, 35):
            cv2.line(canvas, (tower_x1, y), (tower_x2, y + 35), (25, 145, 235), 2)
            cv2.line(canvas, (tower_x2, y), (tower_x1, y + 35), (25, 145, 235), 2)

        # Оголовок, стрела и ванты
        peak = (135, 55)
        jib_end = (605, self.jib_y)
        counter_end = (35, self.jib_y)
        cv2.line(canvas, (tower_x1, tower_top), peak, (25, 145, 235), 3)
        cv2.line(canvas, (tower_x2, tower_top), peak, (25, 145, 235), 3)
        cv2.line(canvas, counter_end, jib_end, (25, 145, 235), 4)
        cv2.line(canvas, counter_end, (605, self.jib_y - 18), (25, 145, 235), 2)
        cv2.line(canvas, peak, (460, self.jib_y - 18), (80, 90, 100), 2)
        cv2.line(canvas, peak, (55, self.jib_y - 18), (80, 90, 100), 2)

        # Противовес
        cv2.rectangle(canvas, (40, self.jib_y + 4), (92, self.jib_y + 38), (70, 75, 85), -1)

        # Сигнальный маячок состояния пульта
        if is_locked:
            beacon_color = (0, 0, 230)       # Красный — управление заблокировано
        elif command == "neutral":
            beacon_color = (0, 190, 240)     # Жёлтый — разблокирован, ожидание команды
        else:
            beacon_color = (0, 195, 60)      # Зелёный — выполняется движение

        cv2.circle(canvas, (135, 42), 10, beacon_color, -1)
        cv2.circle(canvas, (135, 42), 10, (40, 40, 40), 2)

        # Грузовая тележка
        tx = int(self.trolley_x)
        ty = self.jib_y + 4
        cv2.rectangle(canvas, (tx - 20, ty), (tx + 20, ty + 14), (45, 55, 70), -1)
        cv2.circle(canvas, (tx - 12, ty + 2), 4, (200, 200, 200), -1)
        cv2.circle(canvas, (tx + 12, ty + 2), 4, (200, 200, 200), -1)

        # Трос, крюк и груз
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

        if is_locked:
            status_text = "LOCKED (Raise right hand to unlock)"
            status_col = (0, 0, 210)
        else:
            status_text = f"UNLOCKED | Cmd: {command.upper()} ({confidence * 100:.1f}%)"
            status_col = beacon_color if command != "neutral" else (50, 60, 70)

        cv2.putText(canvas, status_text, (180, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.54, status_col, 2)
        cv2.putText(canvas, f"Reach: {reach_m:4.1f} m | Hook Height: {height_m:4.1f} m", (180, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (60, 70, 80), 1)
        return canvas


def draw_camera_hud(
    cam_panel: np.ndarray,
    avg_probs: np.ndarray,
    candidate_cmd: str,
    active_cmd: str,
    is_locked: bool,
    top1_prob: float,
    margin: float,
    hold_progress: float,
    state_label: str,
):
    """Отрисовывает верхний статус-бар с режимом блокировки и панель вероятностей всех поз."""
    # 1. Полупрозрачная верхняя панель статуса
    top_roi = cam_panel[0:88, 0:640]
    dark_top = np.full_like(top_roi, (20, 24, 30))
    cv2.addWeighted(dark_top, 0.72, top_roi, 0.28, 0, top_roi)

    if is_locked:
        lock_text = "MODE: LOCKED"
        status_color = (70, 70, 255)
    elif active_cmd != "neutral":
        lock_text = f"MODE: UNLOCKED | MOVE: {active_cmd.upper()}"
        status_color = (60, 230, 90)
    else:
        lock_text = "MODE: UNLOCKED | READY"
        status_color = (0, 215, 255)

    cv2.putText(
        cam_panel,
        lock_text,
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        status_color,
        2,
    )
    cv2.putText(
        cam_panel,
        f"Conf: {top1_prob * 100:.1f}% (min 72%) | Margin: {margin * 100:.1f}% | L: Lock | Q: Quit",
        (14, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (215, 220, 225),
        1,
    )

    # Полоса прогресса удержания жеста
    bar_x1, bar_y1, bar_x2, bar_y2 = 14, 60, 314, 76
    cv2.rectangle(cam_panel, (bar_x1, bar_y1), (bar_x2, bar_y2), (120, 125, 130), 1)

    if hold_progress > 0.0:
        fill_w = int((bar_x2 - bar_x1) * min(1.0, hold_progress))
        if candidate_cmd == "stop":
            bar_col = (0, 215, 255)
        else:
            bar_col = (60, 230, 90) if hold_progress >= 1.0 else (0, 200, 255)
        if fill_w > 0:
            cv2.rectangle(cam_panel, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y2), bar_col, -1)
        label_col = bar_col
    else:
        label_col = (90, 110, 255) if is_locked else (175, 180, 185)

    cv2.putText(cam_panel, state_label, (bar_x2 + 12, 73),
                cv2.FONT_HERSHEY_SIMPLEX, 0.47, label_col, 1)

    # 2. Полупрозрачная панель вероятностей всех 6 поз в левом нижнем углу
    px1, py1, px2, py2 = 10, 330, 305, 530
    prob_roi = cam_panel[py1:py2, px1:px2]
    dark_prob = np.full_like(prob_roi, (20, 24, 30))
    cv2.addWeighted(dark_prob, 0.74, prob_roi, 0.26, 0, prob_roi)
    cv2.rectangle(cam_panel, (px1, py1), (px2, py2), (110, 115, 125), 1)

    cv2.putText(cam_panel, "ALL POSES PROBABILITIES:", (px1 + 10, py1 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1)

    for idx, cls_name in enumerate(CLASS_NAMES):
        prob = float(avg_probs[idx])
        disp_name = DISPLAY_NAMES[idx]
        row_y = py1 + 46 + idx * 26

        if cls_name == "stop" and candidate_cmd == "stop":
            row_color = (0, 215, 255)
        elif not is_locked and cls_name == active_cmd and active_cmd != "neutral":
            row_color = (60, 230, 90)
        elif not is_locked and cls_name == candidate_cmd and candidate_cmd != "neutral":
            row_color = (0, 210, 255)
        else:
            row_color = (185, 190, 195)

        cv2.putText(cam_panel, f"[{idx}] {disp_name}", (px1 + 10, row_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, row_color, 1)

        # Мини-шкала вероятности
        bx1, bx2 = px1 + 132, px1 + 222
        by1, by2 = row_y - 10, row_y + 2
        cv2.rectangle(cam_panel, (bx1, by1), (bx2, by2), (80, 85, 95), 1)
        bw = int((bx2 - bx1) * prob)
        if bw > 0:
            cv2.rectangle(cam_panel, (bx1, by1), (bx1 + bw, by2), row_color, -1)

        cv2.putText(cam_panel, f"{prob * 100:5.1f}%", (bx2 + 8, row_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, row_color, 1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CraneGestureCNN(num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    crane = TowerCraneSimulator(width=640, height=540)
    prob_buffer = deque(maxlen=SMOOTH_WINDOW)

    is_locked = START_LOCKED
    pending_cmd = "neutral"
    pending_since = time.time()
    toggle_consumed = False  # Предотвращает повторное переключение, пока рука не опущена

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

            # Определяем топ-1 и топ-2 классы для проверки порога и отрыва
            sorted_idx = np.argsort(avg_probs)[::-1]
            top1_idx = int(sorted_idx[0])
            top2_idx = int(sorted_idx[1])
            top1_prob = float(avg_probs[top1_idx])
            margin = top1_prob - float(avg_probs[top2_idx])

            if top1_prob >= CONF_THRESHOLD and margin >= MARGIN_THRESHOLD:
                candidate_cmd = CLASS_NAMES[top1_idx]
            else:
                candidate_cmd = "neutral"

            now = time.time()
            if candidate_cmd != pending_cmd:
                pending_cmd = candidate_cmd
                pending_since = now
                if candidate_cmd != "stop":
                    toggle_consumed = False

            required_delay = HOLD_DELAYS[candidate_cmd]
            held_time = now - pending_since

            # Логика тумблера блокировки/разблокировки и команд движения
            if candidate_cmd == "stop":
                active_cmd = "neutral"
                if toggle_consumed:
                    hold_progress = 1.0
                    state_label = "RELEASE HAND"
                else:
                    hold_progress = min(1.0, held_time / required_delay)
                    if held_time >= required_delay:
                        is_locked = not is_locked
                        toggle_consumed = True
                        state_label = "LOCKED!" if is_locked else "UNLOCKED!"
                    else:
                        action_word = "UNLOCKING" if is_locked else "LOCKING"
                        state_label = f"{action_word} ({int(hold_progress * 100)}%)"
            elif is_locked:
                active_cmd = "neutral"
                hold_progress = 0.0
                state_label = "LOCKED (RAISE HAND [1])"
            elif candidate_cmd == "neutral":
                active_cmd = "neutral"
                hold_progress = 0.0
                state_label = "IDLE / READY"
            elif held_time >= required_delay:
                active_cmd = candidate_cmd
                hold_progress = 1.0
                state_label = f"CONFIRMED: {active_cmd.upper()}"
            else:
                active_cmd = "neutral"
                hold_progress = min(1.0, held_time / required_delay)
                state_label = f"HOLDING ({int(hold_progress * 100)}%)"

            crane.update(active_cmd, is_locked=is_locked)

            # Рамка ROI на кадре с камеры
            x1, y1, x2, y2 = get_roi_box(frame.shape)
            if candidate_cmd == "stop":
                roi_color = (0, 215, 255)
            elif is_locked:
                roi_color = (0, 60, 255)
            else:
                roi_color = (0, 220, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), roi_color, 2)

            cam_panel = cv2.resize(frame, (640, 540))
            draw_camera_hud(
                cam_panel=cam_panel,
                avg_probs=avg_probs,
                candidate_cmd=candidate_cmd,
                active_cmd=active_cmd,
                is_locked=is_locked,
                top1_prob=top1_prob,
                margin=margin,
                hold_progress=hold_progress,
                state_label=state_label,
            )

            crane_panel = crane.render(active_cmd, top1_prob, is_locked=is_locked)
            combined = np.hstack([cam_panel, crane_panel])
            cv2.imshow("PyTorch CNN Crane Gesture Control", combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("l"):
                is_locked = not is_locked
                toggle_consumed = False
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()