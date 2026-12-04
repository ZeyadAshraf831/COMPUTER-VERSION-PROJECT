from pathlib import Path
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import DigitNpyDataset
from models.custom_cnn import CNN
from models.resnet_wrapper import ResNet18Digits

ROOT = Path(__file__).resolve().parent.parent

MODEL = "resnet18"

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 128 if MODEL == "cnn" else 32

train_dl = DataLoader(DigitNpyDataset(ROOT / "data/processed/train", augment=True),batch_size=batch_size,shuffle=True)
val_dl = DataLoader(DigitNpyDataset(ROOT / "data/processed/val"), batch_size=batch_size, shuffle=False)

loss_fn = nn.CrossEntropyLoss()
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_acc = 0.0


def train(model, epochs, lr, save_path):
    global best_val_acc
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )

    for epoch in range(epochs):
        model.train()
        loss_sum, correct, total = 0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)

            out = model(x)
            loss = loss_fn(out, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        train_loss, train_acc = loss_sum / total, correct / total

        model.eval()
        loss_sum, correct, total = 0, 0, 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss_sum += loss_fn(out, y).item() * len(y)
                correct += (out.argmax(1) == y).sum().item()
                total += len(y)
        val_loss, val_acc = loss_sum / total, correct / total

        for k, v in zip(history, [train_loss, train_acc, val_loss, val_acc]):
            history[k].append(v)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), save_path)
        print(
            f"epoch {epoch + 1}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} "
            f"| val loss {val_loss:.4f} acc {val_acc:.4f}"
        )


(ROOT / "saved_models").mkdir(parents=True, exist_ok=True)
(ROOT / "reports").mkdir(parents=True, exist_ok=True)

start = time.time()

if MODEL == "cnn":
    model = CNN().to(device)
    train(
        model,
        epochs=15,
        lr=1e-3,
        save_path=ROOT / "saved_models/custom_cnn.pt",
    )
elif MODEL == "resnet18":
    model = ResNet18Digits().to(device)
    model.set_stage(1)
    train(
        model,
        epochs=4,
        lr=1e-3,
        save_path=ROOT / "saved_models/resnet18.pt",
    )
    model.set_stage(2)
    train(
        model,
        epochs=8,
        lr=1e-4,
        save_path=ROOT / "saved_models/resnet18.pt",
    )
else:
    raise ValueError(f"Unsupported MODEL: {MODEL}")

train_time = time.time() - start
print(f"best val acc: {best_val_acc:.4f} | training time: {train_time:.1f}s")

history["train_time_sec"] = train_time
with open(ROOT / f"reports/history_{MODEL}.json", "w") as f:
    json.dump(history, f, indent=2)