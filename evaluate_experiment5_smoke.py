import json
import pandas as pd
import torch

from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score
from backend.ml.dataset_exp2 import MaskedCheXpertDataset
from backend.ml.labels import CHEXPERT_LABELS
from backend.ml.train_model_comparison_exp1 import create_efficientnet_b0

ROOT = Path(__file__).resolve().parent

with open(ROOT / "models/experiment5_thresholds.json", encoding="utf-8") as f:
    config = json.load(f)

checkpoint = torch.load(
    ROOT / "models/efficientnet_b0_exp5.pth",
    map_location="cpu",
    weights_only=False,
)

model = create_efficientnet_b0()
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

dataset = MaskedCheXpertDataset(split="valid", max_samples=None)
dataset.dataframe = pd.read_csv(
    ROOT / "data/experiment5/calibration.csv"
).reset_index(drop=True)

loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)

all_scores = []
all_targets = []
all_masks = []

print("Running evaluation-script smoke test on calibration data...")

with torch.inference_mode():
    for images, targets, masks, paths in loader:
        scores = torch.sigmoid(model(images))
        all_scores.append(scores.cpu())
        all_targets.append(targets.cpu())
        all_masks.append(masks.cpu())

scores = torch.cat(all_scores).numpy()
targets = torch.cat(all_targets).numpy()
masks = torch.cat(all_masks).numpy()

assert scores.shape == (2000, 14)
assert targets.shape == masks.shape == scores.shape

print("\nDisease                       Pos   Neg   AUROC     AP")
print("-" * 62)

for index, label in enumerate(CHEXPERT_LABELS[1:], start=1):
    known = masks[:, index] > 0
    y = targets[known, index]
    p = scores[known, index]

    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())

    if positives and negatives:
        auc = roc_auc_score(y, p)
        ap = average_precision_score(y, p)
        print(
            f"{label:30} {positives:4} {negatives:5} "
            f"{auc:7.3f} {ap:7.3f}"
        )
    else:
        print(f"{label:30} Insufficient labeled examples")

print("\nSMOKE TEST PASSED")
print("Reserved test set: NOT ACCESSED")
