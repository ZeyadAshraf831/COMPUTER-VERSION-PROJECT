import json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from dataset import DigitNpyDataset
from models.custom_cnn import CustomCNNWrapper
from models.resnet_wrapper import ResNetWrapper

ROOT = Path(__file__).resolve().parent.parent
SAVED = ROOT / "saved_models"
REPORTS = ROOT / "reports"
RESNET_SIZE = 224         

test = DigitNpyDataset(ROOT / "data/processed/test")
print("test images:", len(test))

models = {}
if (SAVED / "custom_cnn.pt").exists():
    models["custom_cnn"] = (CustomCNNWrapper(SAVED / "custom_cnn.pt"), SAVED / "custom_cnn.pt")
if (SAVED / "resnet18.pt").exists():
    models["resnet18"] = (ResNetWrapper(SAVED / "resnet18.pt", size=RESNET_SIZE), SAVED / "resnet18.pt")


def get_logits(wrapper):
    outs = []
    with torch.no_grad():
        for i in range(0, len(test), 256):
            x = test.x[i:i + 256].to(wrapper.device)
            outs.append(wrapper.model(x).cpu())
    return torch.cat(outs)


def time_ms(wrapper, batch, runs=50):
    wrapper(batch)                                   
    t0 = time.perf_counter()
    for _ in range(runs):
        wrapper(batch)
    return (time.perf_counter() - t0) / runs * 1000


results = {}
for name, (wrapper, path) in models.items():
    logits = get_logits(wrapper)
    pred, y = logits.argmax(1).numpy(), test.y.numpy()


    acc = float((pred == y).mean())
    loss = F.cross_entropy(logits, test.y).item()


    cm = np.zeros((10, 10), dtype=int)
    np.add.at(cm, (y, pred), 1)
    per_class = (cm.diagonal() / cm.sum(1).clip(min=1)).tolist()

    by_source = {}
    if test.source is not None:
        for s in np.unique(test.source):
            m = test.source == s
            by_source[str(s)] = float((pred[m] == y[m]).mean())

    size_mb = path.stat().st_size / 1e6
    digit = test.x[:1, 0].numpy()                 
    number = test.x[:5, 0].numpy()                   
    t_digit, t_number = time_ms(wrapper, digit), time_ms(wrapper, number)

    results[name] = {"test_acc": acc, "test_loss": loss, "per_class_acc": per_class,
                     "acc_by_source": by_source, "model_size_mb": size_mb,
                     "inference_ms_digit": t_digit, "inference_ms_5digits": t_number}

    print(f"\n=== {name} ===")
    print(f"accuracy: {acc:.4f} | loss: {loss:.4f} | size: {size_mb:.2f} MB")
    print(f"inference: {t_digit:.2f} ms (1 digit) | {t_number:.2f} ms (5 digits)")
    print("per-class acc:", [round(a, 3) for a in per_class])
    print("acc by source:", by_source)

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title(f"{name} - confusion matrix")
    plt.xlabel("predicted"); plt.ylabel("true")
    plt.xticks(range(10)); plt.yticks(range(10))
    for i in range(10):
        for j in range(10):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    plt.colorbar(); plt.tight_layout()
    plt.savefig(REPORTS / f"confusion_{name}.png", dpi=150)
    plt.close()

with open(REPORTS / "eval_results.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nsaved results to reports/eval_results.json")