"""Small CNN that classifies a traffic-light crop as red / yellow / green (P17).

Shared by the app (inference) and training/train_light_classifier.py.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

CLASSES = ("red", "yellow", "green")
INPUT_SIZE = 32  # (spec P17) 32 x 32 crops
MODEL_PATH = Path(__file__).resolve().parent / "models" / "light_cnn.pt"


class LightCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        def block(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64))  # 32 -> 4 px
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 4 * 4, len(CLASSES)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def to_tensor(crops_bgr: list[np.ndarray]) -> torch.Tensor:
    """BGR crops of any size -> normalised N x 3 x 32 x 32 RGB tensor."""
    batch = np.stack([cv2.resize(c, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA) for c in crops_bgr])
    return torch.from_numpy(batch[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0


def load(path: Path = MODEL_PATH) -> LightCNN | None:
    if not path.exists():
        return None
    model = LightCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def predict(model: LightCNN, crop_bgr: np.ndarray) -> tuple[str, float]:
    """Most likely colour and its softmax probability."""
    probabilities = model(to_tensor([crop_bgr])).softmax(dim=1)[0]
    best = int(probabilities.argmax())
    return CLASSES[best], float(probabilities[best])
