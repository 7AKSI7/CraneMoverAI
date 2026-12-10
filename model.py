# model.py
import cv2
import numpy as np
import torch
import torch.nn as nn

IMG_SIZE = 96

CLASS_NAMES = [
    "neutral",  # 0: руки опущены / посторонние позы
    "stop",     # 1: одна рука вверх
    "left",     # 2: левая рука в сторону
    "right",    # 3: правая рука в сторону
    "up",       # 4: обе руки вверх
    "down",     # 5: обе руки вниз под углом
]

CLASS_LABELS_RU = {
    "neutral": "NEUTRAL (Ожидание)",
    "stop": "STOP (Аварийный стоп)",
    "left": "LEFT (Тележка влево)",
    "right": "RIGHT (Тележка вправо)",
    "up": "UP (Подъем груза)",
    "down": "DOWN (Опускание груза)",
}

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def get_roi_box(frame_shape) -> tuple[int, int, int, int]:
    """Возвращает квадратную рабочую область (x1, y1, x2, y2) по центру кадра."""
    h, w = frame_shape[:2]
    side = int(min(h, w) * 0.88)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    return x1, y1, x1 + side, y1 + side


def preprocess_frame(frame_bgr: np.ndarray) -> np.ndarray:
    """
    Обрезает центральный квадрат, переводит в оттенки серого,
    выравнивает контраст (CLAHE) и сжимает до 96x96.
    """
    x1, y1, x2, y2 = get_roi_box(frame_bgr.shape)
    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = _clahe.apply(gray)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return resized


def compute_sobel_channel(gray_96: np.ndarray) -> np.ndarray:
    """
    Сглаживает мелкие детали фона размытием по Гауссу и выделяет
    крупные контуры силуэта оператором Собеля (uint8 [0..255]).
    """
    blurred = cv2.GaussianBlur(gray_96, (5, 5), 1.2)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    sobel_u8 = np.clip(mag * (255.0 / 320.0), 0, 255).astype(np.uint8)
    return sobel_u8


def gray_to_2ch_tensor(gray_96: np.ndarray) -> torch.Tensor:
    """Формирует 2-канальный тензор (2, 96, 96) в диапазоне [-1..1]: [CLAHE, Sobel]."""
    sobel_96 = compute_sobel_channel(gray_96)
    ch0 = (gray_96.astype(np.float32) / 255.0 - 0.5) / 0.5
    ch1 = (sobel_96.astype(np.float32) / 255.0 - 0.5) / 0.5
    stacked = np.stack([ch0, ch1], axis=0)
    return torch.from_numpy(stacked)


def image_to_tensor(gray_96: np.ndarray) -> torch.Tensor:
    """Добавляет батч-размерность для инференса: (1, 2, 96, 96)."""
    return gray_to_2ch_tensor(gray_96).unsqueeze(0)


class CraneGestureCNN(nn.Module):
    """
    Свёрточная нейросеть (CNN) с нуля для распознавания 6 жестов регулировщика.
    Вход: (B, 2, 96, 96) [Grayscale + Sobel] -> Выход: логиты для 6 классов.
    """

    def __init__(self, num_classes: int = len(CLASS_NAMES)):
        super().__init__()
        self.features = nn.Sequential(
            # Блок 1: 96x96 -> 48x48 (2 входных канала: полутон + контуры Собеля)
            nn.Conv2d(2, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Блок 2: 48x48 -> 24x24
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Блок 3: 24x24 -> 12x12
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Блок 4: 12x12 -> 1x1 (глобальное усреднение)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.35),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.20),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)