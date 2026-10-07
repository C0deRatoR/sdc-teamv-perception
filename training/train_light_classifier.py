"""Trains the P17 traffic-light classifier and compares it on held-out video clips with
two baselines: the hand-tuned hue rule the app used first, and the spec's colour features + SVM.

    uv run python training/prepare_data.py                       # build data/lights first
    uv run --group train python -m training.train_light_classifier

Writes models/light_cnn.pt and models/light_classifier_report.md.
"""

import random
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch import nn

from light_cnn import CLASSES, INPUT_SIZE, MODEL_PATH, LightCNN, to_tensor
from traffic_light import classify_by_hue

DATA = Path(__file__).resolve().parent.parent / "data" / "lights"
REPORT_PATH = MODEL_PATH.with_name("light_classifier_report.md")
SEED = 0
EPOCHS = 40
BATCH_SIZE = 128
LEARNING_RATE = 2e-3
SPEC_ACCURACY = 0.97  # (spec P17) >= 97 % on the held-out set


def load_split(split: str) -> tuple[list[np.ndarray], np.ndarray, list[str]]:
    crops, labels, sources = [], [], []
    for label, colour in enumerate(CLASSES):
        for path in sorted((DATA / split / colour).glob("*.png")):
            image = cv2.imread(str(path))
            if image is not None and image.size:
                crops.append(image)
                labels.append(label)
                sources.append(path.name.split("_", 1)[0])
    if not crops:
        raise SystemExit(f"No images in {DATA / split}; run training/prepare_data.py first")
    return crops, np.array(labels), sources


# ---------------- Baseline: colour features + linear SVM (spec P17) ----------------


def colour_features(crop_bgr: np.ndarray) -> np.ndarray:
    """15 numbers: hue histogram of the brightest pixels (12) + brightness of top/middle/bottom thirds (3)."""
    hsv = cv2.cvtColor(cv2.resize(crop_bgr, (INPUT_SIZE, INPUT_SIZE)), cv2.COLOR_BGR2HSV).astype(np.float32)
    hue, sat, val = hsv[..., 0], hsv[..., 1] / 255, hsv[..., 2] / 255
    bright = val >= np.quantile(val, 0.85)
    weights = (sat * val)[bright]
    histogram, _ = np.histogram(hue[bright], bins=12, range=(0, 180), weights=weights)
    histogram = histogram / max(histogram.sum(), 1e-6)
    thirds = [val[i * INPUT_SIZE // 3 : (i + 1) * INPUT_SIZE // 3].mean() for i in range(3)]
    return np.concatenate([histogram, thirds])


# ---------------- CNN ----------------


def augment(x: torch.Tensor) -> torch.Tensor:
    """Lighting and framing changes only. Hue is left alone: it is the signal."""
    n = x.shape[0]
    gain = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.6, 1.4)
    contrast = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    x = ((x - 0.5) * contrast + 0.5) * gain
    x = nn.functional.pad(x, (3, 3, 3, 3), mode="replicate")
    dx, dy = random.randint(0, 6), random.randint(0, 6)
    x = x[..., dy : dy + INPUT_SIZE, dx : dx + INPUT_SIZE]
    if random.random() < 0.5:
        x = x.flip(-1)
    return x.clamp(0, 1)


@torch.no_grad()
def cnn_predict(model: LightCNN, x: torch.Tensor) -> np.ndarray:
    model.eval()
    return torch.cat([model(chunk).argmax(1) for chunk in x.split(512)]).cpu().numpy()


def train_cnn(x_train, y_train, x_val, y_val, device) -> tuple[LightCNN, float]:
    model = LightCNN().to(device)
    counts = torch.bincount(y_train, minlength=len(CLASSES)).float()
    loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (len(CLASSES) * counts)).to(device))
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=EPOCHS)
    best_accuracy, best_state = -1.0, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = torch.randperm(len(x_train), device=device)
        for batch in order.split(BATCH_SIZE):
            loss = loss_fn(model(augment(x_train[batch])), y_train[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        schedule.step()
        accuracy = float((cnn_predict(model, x_val) == y_val.cpu().numpy()).mean())
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0:
            print(f"  epoch {epoch:2d}  loss {loss.item():.3f}  val accuracy {accuracy:.3f}")
    model.load_state_dict(best_state)
    return model.cpu().eval(), best_accuracy


# ---------------- Evaluation ----------------


def evaluate(name: str, predicted: np.ndarray, truth: np.ndarray, sources: list[str]) -> tuple[float, str]:
    accuracy = float((predicted == truth).mean())
    lines = [f"### {name}: {accuracy:.1%}", ""]
    recalls = [float((predicted[truth == i] == i).mean()) for i in range(len(CLASSES))]
    lines.append("Per-colour recall: " + ", ".join(f"{c} {r:.1%}" for c, r in zip(CLASSES, recalls)))
    by_source = {s: float((predicted[np.array(sources) == s] == truth[np.array(sources) == s]).mean()) for s in sorted(set(sources))}
    lines.append("Per-source accuracy: " + ", ".join(f"{s} {a:.1%}" for s, a in by_source.items()))
    matrix = confusion_matrix(truth, predicted, labels=range(len(CLASSES)))
    lines += ["", "| true \\ predicted | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    lines += [f"| {c} | " + " | ".join(str(v) for v in row) + " |" for c, row in zip(CLASSES, matrix)]
    return accuracy, "\n".join(lines)


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, val, test = load_split("train"), load_split("val"), load_split("test")
    for name, (_, labels, sources) in (("train", train), ("val", val), ("test", test)):
        print(f"{name:5} {len(labels)} crops  {dict(Counter(CLASSES[i] for i in labels))}  {dict(Counter(sources))}")
    test_crops, test_labels, test_sources = test

    # Baseline 1: the hand-tuned hue rule (UNKNOWN counts as wrong).
    hue_index = {c: i for i, c in enumerate(CLASSES)}
    hue_predicted = np.array([hue_index.get(classify_by_hue(c)[0].value.lower(), -1) for c in test_crops])

    # Baseline 2: colour features + linear SVM.
    svm = make_pipeline(StandardScaler(), LinearSVC(class_weight="balanced", C=1.0, max_iter=20000))
    svm.fit(np.stack([colour_features(c) for c in train[0] + val[0]]), np.concatenate([train[1], val[1]]))
    svm_predicted = svm.predict(np.stack([colour_features(c) for c in test_crops]))

    # CNN.
    print(f"Training CNN on {device} for {EPOCHS} epochs")
    started = time.monotonic()
    model, val_accuracy = train_cnn(
        to_tensor(train[0]).to(device),
        torch.from_numpy(train[1]).to(device),
        to_tensor(val[0]).to(device),
        torch.from_numpy(val[1]).to(device),
        device,
    )
    train_seconds = time.monotonic() - started
    cnn_predicted = cnn_predict(model, to_tensor(test_crops))

    results = [
        evaluate("Hue rule (hand-tuned, used before training)", hue_predicted, test_labels, test_sources),
        evaluate("Colour features + linear SVM (spec baseline)", svm_predicted, test_labels, test_sources),
        evaluate("CNN (32 x 32 crops)", cnn_predicted, test_labels, test_sources),
    ]
    cnn_accuracy, svm_accuracy = results[2][0], results[1][0]

    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    report = "\n".join(
        [
            "# P17 traffic-light classifier: results",
            "",
            f"Test set: {len(test_labels)} crops from video clips never seen in training "
            f"({dict(Counter(test_sources))}). Train {len(train[1])}, validation {len(val[1])} crops.",
            f"CNN trained {EPOCHS} epochs in {train_seconds:.0f} s on {device}; best validation accuracy {val_accuracy:.1%}.",
            "",
            f"Spec P17: >= {SPEC_ACCURACY:.0%} held-out accuracy and beats or ties the SVM baseline -> "
            f"accuracy {'MET' if cnn_accuracy >= SPEC_ACCURACY else 'NOT MET'} ({cnn_accuracy:.1%}), "
            f"baseline {'MET' if cnn_accuracy >= svm_accuracy else 'NOT MET'} (SVM {svm_accuracy:.1%}).",
            "",
            *[text + "\n" for _, text in results],
        ]
    )
    REPORT_PATH.write_text(report)
    print(report)
    print(f"Saved {MODEL_PATH} and {REPORT_PATH}")


if __name__ == "__main__":
    main()
