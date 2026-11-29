# model.py
import cv2
import numpy as np
import torch
import torch.nn as nn

IMG_SIZE = 96

CLASS_NAMES = [
    "neutral",  # 0: руки опущены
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
    выравнивает освещение (CLAHE) и сжимает до 96x96.
    """
    x1, y1, x2, y2 = get_roi_box(frame_bgr.shape)
    roi = frame_bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = _clahe.apply(gray)
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return resized


def image_to_tensor(gray_96: np.ndarray) -> torch.Tensor:
    """Нормализует uint8 [0..255] в тензор float32 [-1..1] формы (1, 1, 96, 96)."""
    arr = (gray_96.astype(np.float32) / 255.0 - 0.5) / 0.5
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


class CraneGestureCNN(nn.Module):
    """
    Свёрточная нейросеть (CNN) с нуля для распознавания 6 жестов регулировщика.
    Вход: (B, 1, 96, 96) -> Выход: логиты для 6 классов.
    """

    def __init__(self, num_classes: int = len(CLASS_NAMES)):
        super().__init__()
        self.features = nn.Sequential(
            # Блок 1: 96x96 -> 48x48
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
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