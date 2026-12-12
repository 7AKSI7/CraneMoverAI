# model.py
import cv2
import numpy as np
import torch
import torch.nn as nn

CLASS_NAMES = ["neutral", "stop", "left", "right", "up", "down"]
IMG_SIZE = 96


def get_roi_box(frame_shape):
    """Вычисляет координаты центрального квадрата ROI (88% от меньшей стороны кадра)."""
    h, w = frame_shape[:2]
    side = int(min(h, w) * 0.88)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    return x1, y1, x1 + side, y1 + side


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Вырезает ROI, переводит в оттенки серого и масштабирует до 96x96."""
    x1, y1, x2, y2 = get_roi_box(frame.shape)
    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)


def compute_sobel_channel(gray_img: np.ndarray) -> np.ndarray:
    """Вычисляет карту контуров (Gaussian Blur 5x5 + модуль градиента Собеля) в диапазоне [0, 255]."""
    blurred = cv2.GaussianBlur(gray_img, (5, 5), 1.2)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    max_val = float(mag.max())
    if max_val > 1e-6:
        return np.clip((mag / max_val) * 255.0, 0, 255).astype(np.uint8)
    return np.zeros_like(gray_img, dtype=np.uint8)


def gray_to_2ch_tensor(gray_img: np.ndarray) -> torch.Tensor:
    """Формирует 2-канальный тензор [CLAHE, Gauss+Sobel] размером (2, 96, 96) в диапазоне [-1, 1]."""
    if gray_img.shape != (IMG_SIZE, IMG_SIZE):
        gray_img = cv2.resize(gray_img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # Канал 0: адаптивное выравнивание контраста CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    ch0 = clahe.apply(gray_img)

    # Канал 1: гауссово сглаживание + модуль градиента Собеля
    ch1 = compute_sobel_channel(gray_img)

    stacked = np.stack([ch0, ch1], axis=0).astype(np.float32)
    stacked = (stacked / 255.0 - 0.5) / 0.5
    return torch.from_numpy(stacked)


def image_to_tensor(gray_img: np.ndarray) -> torch.Tensor:
    """Добавляет размерность батча: (1, 2, 96, 96)."""
    return gray_to_2ch_tensor(gray_img).unsqueeze(0)


class CraneGestureCNN(nn.Module):
    """Усиленная свёрточная нейросеть с двойными свёртками и пространственной сеткой 3x3."""

    def __init__(self, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            # Блок 1: 2x96x96 -> 16x48x48
            nn.Conv2d(2, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Блок 2: 16x48x48 -> 32x24x24
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Блок 3: 32x24x24 -> 64x12x12
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Блок 4: 64x12x12 -> 128x3x3 (сохраняет зонирование верх/центр/низ и лево/центр/право)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.40),
            nn.Linear(128 * 3 * 3, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)