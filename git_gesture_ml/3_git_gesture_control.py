# 3_git_gesture_control.py
from datetime import datetime
import os
import subprocess
import time
import cv2
import joblib
import mediapipe as mp
import numpy as np
from hand_utils import create_landmarker, extract_features, draw_landmarks

MODEL_PATH = "models/gesture_model.pkl"
REPO_PATH = r"C:\Users\AKSI\Desktop\TestRepoGit"  # Укажите путь к вашему репозиторию
GIT_BRANCH = "main"

HOLD_SECONDS = 1.5      # Сколько секунд держать жест для срабатывания
COOLDOWN_SECONDS = 3.0  # Пауза после выполнения команды
CONF_THRESHOLD = 0.75   # Минимальная уверенность классификатора

LABELS = {
    0: "lock_toggle",
    1: "git_add",
    2: "git_commit",
    3: "git_push",
    4: "neutral",
}


def run_git_command(args: list[str]) -> tuple[bool, str]:
    if not os.path.isdir(os.path.join(REPO_PATH, ".git")):
        return False, "Error: REPO_PATH is not a git repo"
    try:
        res = subprocess.run(
            ["git"] + args,
            cwd=REPO_PATH,
            capture_output=True,
            text=True,
            check=False,
        )
        output = (res.stdout or res.stderr).strip()
        short_msg = output.splitlines()[0][:65] if output else "OK"
        return res.returncode == 0, short_msg
    except Exception as exc:
        return False, str(exc)[:65]


def execute_gesture_action(gesture: str, is_locked: bool) -> tuple[bool, str]:
    if gesture == "lock_toggle":
        new_state = not is_locked
        state_text = "LOCKED" if new_state else "UNLOCKED"
        return new_state, f"System {state_text}"

    if is_locked:
        return is_locked, "Blocked: System is LOCKED"

    if gesture == "git_add":
        ok, msg = run_git_command(["add", "-A"])
        return is_locked, f"git add -A -> {'OK' if ok else msg}"

    if gesture == "git_commit":
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ok, msg = run_git_command(["commit", "-m", f"Auto commit ({stamp})"])
        return is_locked, f"git commit -> {msg}"

    if gesture == "git_push":
        ok, msg = run_git_command(["push", "origin", GIT_BRANCH])
        return is_locked, f"git push origin {GIT_BRANCH} -> {'OK' if ok else msg}"

    return is_locked, "Idle"


def main():
    clf = joblib.load(MODEL_PATH)
    landmarker = create_landmarker()
    cap = cv2.VideoCapture(0)

    is_locked = True
    current_gesture = "neutral"
    hold_start = None
    last_trigger_time = 0.0
    status_banner = "System LOCKED. Show Open Palm to unlock."

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        now = time.time()
        in_cooldown = (now - last_trigger_time) < COOLDOWN_SECONDS
        detected_gesture = "neutral"
        confidence = 0.0

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]
            draw_landmarks(frame, hand)
            features = extract_features(hand).reshape(1, -1)
            probs = clf.predict_proba(features)[0]
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])
            if confidence >= CONF_THRESHOLD:
                detected_gesture = LABELS[pred_idx]

        # Игнорируем git-жесты в режиме блокировки, но разрешаем lock_toggle
        actionable = (
            detected_gesture != "neutral"
            and not in_cooldown
            and (not is_locked or detected_gesture == "lock_toggle")
        )

        progress = 0.0
        if actionable:
            if detected_gesture == current_gesture and hold_start is not None:
                elapsed = now - hold_start
                progress = min(elapsed / HOLD_SECONDS, 1.0)
                if progress >= 1.0:
                    is_locked, status_banner = execute_gesture_action(
                        detected_gesture, is_locked
                    )
                    last_trigger_time = now
                    hold_start = None
                    progress = 0.0
            else:
                current_gesture = detected_gesture
                hold_start = now
        else:
            current_gesture = "neutral"
            hold_start = None

        # Отрисовка интерфейса (HUD)
        lock_color = (0, 0, 255) if is_locked else (0, 220, 0)
        lock_text = "LOCKED" if is_locked else "UNLOCKED"
        cv2.putText(frame, f"STATE: {lock_text}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, lock_color, 2)
        cv2.putText(frame, f"Gesture: {detected_gesture} ({confidence:.2f})", (15, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(frame, status_banner, (15, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if progress > 0:
            bar_w = int(300 * progress)
            cv2.rectangle(frame, (15, 125), (315, 145), (100, 100, 100), 2)
            cv2.rectangle(frame, (15, 125), (15 + bar_w, 145), (0, 255, 0), -1)

        cv2.imshow("Git Gesture Controller", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()