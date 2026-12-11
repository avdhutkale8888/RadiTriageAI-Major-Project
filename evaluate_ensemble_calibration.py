import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

from backend.ml.dataset_exp2 import MaskedCheXpertDataset
from backend.ml.labels import CHEXPERT_LABELS
from backend.ml.train_model_comparison_exp1 import (
    create_resnet50,
    create_densenet121,
    create_efficientnet_b0,
)

torch.set_num_threads(4)

OUTPUT = Path("outputs/ensemble_calibration")
OUTPUT.mkdir(parents=True, exist_ok=True)

CALIBRATION = Path("data/experiment5/calibration.csv")

if not CALIBRATION.exists():
    raise FileNotFoundError(CALIBRATION)

print("Loading calibration dataset...", flush=True)

dataset = MaskedCheXpertDataset(
    split="valid",
    max_samples=None,
)
dataset.dataframe = pd.read_csv(
    CALIBRATION
).reset_index(drop=True)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0,
)

print("Actual calibration images:", len(dataset), flush=True)

if len(dataset) != 2000:
    raise RuntimeError(
        "Expected exactly 2000 calibration images."
    )

specifications = [
    (
        "ResNet50",
        create_resnet50,
        "models/resnet50_exp1.pth",
    ),
    (
        "DenseNet121",
        create_densenet121,
        "models/densenet121_exp1.pth",
    ),
    (
        "EfficientNet-B0",
        create_efficientnet_b0,
        "models/efficientnet_b0_exp5.pth",
    ),
]

predictions = {}
reference_targets = None
reference_masks = None

for name, constructor, checkpoint_path in specifications:
    print("\n" + "=" * 55, flush=True)
    print("Evaluating:", name, flush=True)

    model = constructor()
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model.eval()

    all_scores = []
    all_targets = []
    all_masks = []

    with torch.inference_mode():
        for batch_number, batch in enumerate(loader, 1):
            images, targets, masks, paths = batch

            scores = torch.sigmoid(model(images))

            if scores.shape[1] != 14:
                raise RuntimeError(
                    f"{name} returned {scores.shape[1]} outputs."
                )

            all_scores.append(scores.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
            all_masks.append(masks.cpu().numpy())

            if batch_number % 50 == 0:
                processed = min(batch_number * 8, len(dataset))
                print(
                    f"  {processed}/{len(dataset)} images",
                    flush=True,
                )

    scores = np.concatenate(all_scores)
    targets = np.concatenate(all_targets)
    masks = np.concatenate(all_masks).astype(bool)

    if reference_targets is None:
        reference_targets = targets
        reference_masks = masks
    else:
        if not np.array_equal(reference_targets, targets):
            raise RuntimeError(
                "Target order differs between model runs."
            )
        if not np.array_equal(reference_masks, masks):
            raise RuntimeError(
                "Known-label masks differ between model runs."
            )

    predictions[name] = scores

    del model
    print(f"{name}: inference completed", flush=True)

predictions["Equal-weight ensemble"] = np.mean(
    [
        predictions["ResNet50"],
        predictions["DenseNet121"],
        predictions["EfficientNet-B0"],
    ],
    axis=0,
)

rows = []

for model_name, scores in predictions.items():
    for class_index in range(1, 14):
        known = reference_masks[:, class_index]
        actual = reference_targets[known, class_index]
        predicted = scores[known, class_index]

        positives = int((actual == 1).sum())
        negatives = int((actual == 0).sum())

        auc = (
            float(roc_auc_score(actual, predicted))
            if positives > 0 and negatives > 0
            else float("nan")
        )

        ap = (
            float(average_precision_score(actual, predicted))
            if positives > 0
            else float("nan")
        )

        rows.append({
            "model": model_name,
            "disease": CHEXPERT_LABELS[class_index],
            "positive": positives,
            "negative": negatives,
            "auroc": auc,
            "average_precision": ap,
        })

results = pd.DataFrame(rows)

summary = (
    results.groupby("model")[
        ["auroc", "average_precision"]
    ]
    .mean()
    .reset_index()
)

results.to_csv(
    OUTPUT / "per_disease_comparison.csv",
    index=False,
)

summary.to_csv(
    OUTPUT / "model_comparison.csv",
    index=False,
)

np.savez_compressed(
    OUTPUT / "calibration_predictions.npz",
    targets=reference_targets,
    masks=reference_masks,
    resnet50=predictions["ResNet50"],
    densenet121=predictions["DenseNet121"],
    efficientnet_b0=predictions["EfficientNet-B0"],
    equal_ensemble=predictions["Equal-weight ensemble"],
)

print("\n" + "=" * 55)
print("CALIBRATION MODEL COMPARISON")
print("=" * 55)
print(summary.to_string(index=False))
print("\nFiles saved to:", OUTPUT.resolve())
print("DONE")
