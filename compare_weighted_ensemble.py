from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

folder = Path("outputs/ensemble_calibration")
file = folder / "calibration_predictions.npz"

if not file.exists():
    raise FileNotFoundError(
        f"Saved predictions not found: {file}"
    )

data = np.load(file)

targets = data["targets"]
masks = data["masks"].astype(bool)

resnet = data["resnet50"]
densenet = data["densenet121"]
efficientnet = data["efficientnet_b0"]

# Existing EfficientNet-B0 experimental thresholds.
# These have NOT been calibrated for the ensembles.
thresholds = {
    1: 0.45,
    2: 0.35,
    3: 0.50,
    5: 0.40,
    6: 0.60,
    7: 0.60,
    9: 0.50,
    10: 0.55,
}

candidates = {
    "EfficientNet-B0": efficientnet,
    "Equal ensemble": (
        resnet + densenet + efficientnet
    ) / 3,
    "Weighted 15/15/70": (
        0.15 * resnet
        + 0.15 * densenet
        + 0.70 * efficientnet
    ),
    "Weighted 10/10/80": (
        0.10 * resnet
        + 0.10 * densenet
        + 0.80 * efficientnet
    ),
}

rows = []

for name, scores in candidates.items():
    auc_values = []
    ap_values = []
    all_actual = []
    all_predicted = []

    for index in range(1, 14):
        known = masks[:, index]
        actual = targets[known, index].astype(int)
        probability = scores[known, index]

        if len(np.unique(actual)) == 2:
            auc_values.append(
                roc_auc_score(actual, probability)
            )
            ap_values.append(
                average_precision_score(
                    actual, probability
                )
            )

        if index in thresholds:
            predicted = (
                probability >= thresholds[index]
            ).astype(int)

            all_actual.extend(actual.tolist())
            all_predicted.extend(predicted.tolist())

    all_actual = np.asarray(all_actual)
    all_predicted = np.asarray(all_predicted)

    tn, fp, fn, tp = confusion_matrix(
        all_actual,
        all_predicted,
        labels=[0, 1],
    ).ravel()

    rows.append({
        "model": name,
        "macro_auroc": np.mean(auc_values),
        "macro_ap": np.mean(ap_values),
        "accuracy": accuracy_score(
            all_actual, all_predicted
        ),
        "precision": precision_score(
            all_actual, all_predicted,
            zero_division=0
        ),
        "recall": recall_score(
            all_actual, all_predicted,
            zero_division=0
        ),
        "f1": f1_score(
            all_actual, all_predicted,
            zero_division=0
        ),
        "specificity": tn / (tn + fp),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    })

results = pd.DataFrame(rows)

results.to_csv(
    folder / "weighted_ensemble_comparison.csv",
    index=False
)

display = results.copy()

for column in [
    "macro_auroc",
    "macro_ap",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
]:
    display[column] = (
        display[column] * 100
    ).round(2)

print("\n" + "=" * 90)
print("WEIGHTED ENSEMBLE COMPARISON")
print("=" * 90)
print(display.to_string(index=False))

print(
    "\nSaved:",
    folder / "weighted_ensemble_comparison.csv"
)
print(
    "\nIMPORTANT: These are calibration results,"
    " not independent test results."
)
