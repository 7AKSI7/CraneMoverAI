# 2_train_cnn.py
import os
import random
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from model import CLASS_NAMES, CraneGestureCNN, IMG_SIZE, gray_to_2ch_tensor

DATASET_DIR = "dataset"
MODEL_OUT = "models/crane_cnn.pth"
REPORTS_DIR = "reports"

EPOCHS = 35
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
SEED = 42

# Настройки честного посерийного разбиения
BURST_SIZE = 30
VAL_PER_BURST = 5
VAL_SPLIT_MODE = "slice_each_burst"  # "slice_each_burst" или "whole_last_burst"


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset():
    images, labels = [], []
    for idx, name in enumerate(CLASS_NAMES):
        folder = os.path.join(DATASET_DIR, f"{idx}_{name}")
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if fname.endswith(".png"):
                img = cv2.imread(os.path.join(folder, fname), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
                    images.append(img)
                    labels.append(idx)
    return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int64)


def split_by_bursts(
    X: np.ndarray,
    y: np.ndarray,
    burst_size: int = BURST_SIZE,
    val_per_burst: int = VAL_PER_BURST,
    mode: str = VAL_SPLIT_MODE,
):
    """
    Идёт по каждому классу с шагом burst_size (30 кадров) и отделяет валидационные кадры,
    удаляя их из обучающей выборки.
    """
    train_idx, val_idx = [], []

    for cls_id in np.unique(y):
        cls_indices = np.where(y == cls_id)[0]
        n = len(cls_indices)

        if mode == "whole_last_burst" and n >= burst_size * 2:
            val_idx.extend(cls_indices[-burst_size:].tolist())
            train_idx.extend(cls_indices[:-burst_size].tolist())
        else:
            for start in range(0, n, burst_size):
                chunk = cls_indices[start:start + burst_size]
                if len(chunk) <= val_per_burst:
                    train_idx.extend(chunk.tolist())
                else:
                    # Забираем непрерывный отрезок из конца каждой серии
                    val_idx.extend(chunk[-val_per_burst:].tolist())
                    train_idx.extend(chunk[:-val_per_burst].tolist())

    return X[train_idx], X[val_idx], y[train_idx], y[val_idx]


class GestureImageDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.images = images
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def _augment_gray(self, img: np.ndarray) -> np.ndarray:
        # 1. Усиленная аффинная геометрия (поворот ±12°, сдвиг ±10 px, масштаб 0.85..1.15)
        # Горизонтальный flip запрещён, чтобы не путать left и right!
        angle = random.uniform(-12.0, 12.0)
        tx = random.uniform(-10.0, 10.0)
        ty = random.uniform(-10.0, 10.0)
        scale = random.uniform(0.85, 1.15)

        M = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        img = cv2.warpAffine(img, M, (IMG_SIZE, IMG_SIZE), borderMode=cv2.BORDER_REFLECT_101)

        # 2. Усиленные колебания контраста и яркости
        alpha = random.uniform(0.80, 1.20)
        beta = random.uniform(-18.0, 18.0)
        img_f = img.astype(np.float32) * alpha + beta

        # 3. Лёгкий шум матрицы веб-камеры (с вероятностью 50%)
        if random.random() < 0.5:
            sigma = random.uniform(1.5, 4.5)
            noise = np.random.normal(0.0, sigma, img_f.shape).astype(np.float32)
            img_f += noise

        return np.clip(img_f, 0, 255).astype(np.uint8)

    def __getitem__(self, idx: int):
        img = self.images[idx].copy()
        if self.augment:
            img = self._augment_gray(img)
        tensor = gray_to_2ch_tensor(img)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor, label


def save_plots(history: dict, y_true: np.ndarray, y_pred: np.ndarray):
    os.makedirs(REPORTS_DIR, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    epochs_range = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs_range, history["train_loss"], label="Train Loss", lw=2)
    ax1.plot(epochs_range, history["val_loss"], label="Val Loss", lw=2)
    ax1.set_title("Функция потерь (Cross-Entropy Loss)")
    ax1.set_xlabel("Эпоха")
    ax1.set_ylabel("Loss")
    ax1.grid(True, linestyle=":")
    ax1.legend()

    ax2.plot(epochs_range, history["train_acc"], label="Train Accuracy", lw=2)
    ax2.plot(epochs_range, history["val_acc"], label="Val Accuracy", lw=2)
    ax2.set_title("Точность классификации (Accuracy)")
    ax2.set_xlabel("Эпоха")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, linestyle=":")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "training_curves.png"))
    plt.close()

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=200)
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="Истинный класс",
        xlabel="Предсказанный класс",
        title="Матрица ошибок на валидационной выборке",
    )
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontweight="bold",
            )
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "confusion_matrix.png"))
    plt.close()


def main():
    set_seed()
    os.makedirs("models", exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    X, y = load_dataset()
    if len(y) < 60:
        print("Ошибка: слишком мало изображений в dataset/. Сначала запустите 1_collect_data.py")
        return

    print(f"Всего загружено изображений: {len(y)} (по классам: {np.bincount(y).tolist()})")

    X_train, X_val, y_train, y_val = split_by_bursts(
        X, y, burst_size=BURST_SIZE, val_per_burst=VAL_PER_BURST, mode=VAL_SPLIT_MODE
    )
    print(f"Режим разбиения: {VAL_SPLIT_MODE} | Train: {len(y_train)} | Val: {len(y_val)}")

    train_loader = DataLoader(
        GestureImageDataset(X_train, y_train, augment=True),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        GestureImageDataset(X_val, y_val, augment=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Обучение на устройстве: {device}")

    model = CraneGestureCNN(num_classes=len(CLASS_NAMES)).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Количество обучаемых параметров CNN: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * by.size(0)
            tr_correct += (logits.argmax(dim=1) == by).sum().item()
            tr_total += by.size(0)

        model.eval()
        va_loss, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                logits = model(bx)
                loss = criterion(logits, by)
                va_loss += loss.item() * by.size(0)
                va_correct += (logits.argmax(dim=1) == by).sum().item()
                va_total += by.size(0)

        t_loss = tr_loss / tr_total
        t_acc = tr_correct / tr_total
        v_loss = va_loss / va_total
        v_acc = va_correct / va_total

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)
        scheduler.step(v_acc)

        # Сохраняем лучшую модель по точности, а при равной точности — по минимальному Val Loss
        if (v_acc > best_val_acc) or (np.isclose(v_acc, best_val_acc) and v_loss <= best_val_loss):
            best_val_acc = v_acc
            best_val_loss = v_loss
            torch.save(model.state_dict(), MODEL_OUT)

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] | "
            f"Train Loss: {t_loss:.4f}, Acc: {t_acc:.3f} | "
            f"Val Loss: {v_loss:.4f}, Acc: {v_acc:.3f}"
        )

    model.load_state_dict(torch.load(MODEL_OUT, map_location=device))
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for bx, by in val_loader:
            logits = model(bx.to(device))
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_targets.extend(by.numpy())

    report_text = classification_report(all_targets, all_preds, target_names=CLASS_NAMES, digits=4)
    print("\n=== Итоговый отчёт по метрикам (Validation) ===")
    print(report_text)

    with open(os.path.join(REPORTS_DIR, "metrics_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_text)

    save_plots(history, np.array(all_targets), np.array(all_preds))
    print(f"Модель сохранена: {MODEL_OUT}")
    print(f"Графики и метрики сохранены в папку: {REPORTS_DIR}/")


if __name__ == "__main__":
    main()