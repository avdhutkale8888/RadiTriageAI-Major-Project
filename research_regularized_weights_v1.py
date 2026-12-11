from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

SOURCE = Path("outputs/ensemble_calibration/calibration_predictions.npz")
CALIBRATION = Path("data/experiment5/calibration.csv")
PREVIOUS = Path("outputs/research_disease_weights_v1")
OUT = Path("outputs/research_regularized_weights_v1")

FIXED = np.array([0.15, 0.15, 0.70])
PENALTY = 0.02
SHRINKAGE = 0.25
MIN_CLASS = 30

LABELS = [
    "No Finding", "Enlarged Cardiomediastinum",
    "Cardiomegaly", "Lung Opacity", "Lung Lesion",
    "Edema", "Consolidation", "Pneumonia",
    "Atelectasis", "Pneumothorax",
    "Pleural Effusion", "Pleural Other",
    "Fracture", "Support Devices"
]

GRID = np.array([
    [a / 10, b / 10, (10 - a - b) / 10]
    for a in range(11)
    for b in range(11 - a)
], dtype=float)

if OUT.exists():
    raise SystemExit("STOP: Output folder already exists.")

frame = pd.read_csv(CALIBRATION)
fold_frame = pd.read_csv(PREVIOUS / "fold_assignments.csv")
previous = pd.read_csv(PREVIOUS / "per_disease_oof.csv")

if not frame["Path"].equals(fold_frame["Path"]):
    raise SystemExit("STOP: Fold assignments do not match CSV order.")

with np.load(SOURCE, allow_pickle=False) as data:
    targets = data["targets"].copy()
    masks = data["masks"].astype(bool).copy()
    scores = np.stack([
        data["resnet50"],
        data["densenet121"],
        data["efficientnet_b0"]
    ], axis=2)

if scores.shape != (len(frame), 14, 3):
    raise SystemExit("STOP: Unexpected prediction shape.")

# Reconfirm target and mask alignment.
for j, label in enumerate(LABELS):
    raw = pd.to_numeric(frame[label], errors="coerce").to_numpy()
    known = np.isin(raw, [0, 1])

    if not np.array_equal(known, masks[:, j]):
        raise SystemExit(f"STOP: Mask mismatch for {label}.")

    if not np.array_equal(
        raw[known], targets[known, j]
    ):
        raise SystemExit(f"STOP: Target mismatch for {label}.")

fold_ids = fold_frame["fold"].to_numpy()

if set(fold_ids) != {1, 2, 3, 4, 5}:
    raise SystemExit("STOP: Expected five existing folds.")

def select_weights(y, x):
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))

    if min(positives, negatives) < MIN_CLASS:
        return FIXED.copy(), "insufficient_labels"

    best_value = -np.inf
    best = FIXED.copy()

    for candidate in GRID:
        probabilities = x @ candidate
        auc = roc_auc_score(y, probabilities)

        distance = np.sum((candidate - FIXED) ** 2)
        objective = auc - PENALTY * distance

        if objective > best_value:
            best_value = objective
            best = candidate.copy()

    final = FIXED + SHRINKAGE * (best - FIXED)
    return final, "regularized_shrunk"

def evaluate(y, p):
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")

    return (
        float(roc_auc_score(y, p)),
        float(average_precision_score(y, p))
    )

oof = np.full((len(frame), 14), np.nan)
weight_rows = []

print("\n=== REGULARIZED ENSEMBLE EXPERIMENT ===")

for fold in range(1, 6):
    train_rows = np.flatnonzero(fold_ids != fold)
    test_rows = np.flatnonzero(fold_ids == fold)

    for j in range(1, 14):
        known_train = train_rows[masks[train_rows, j]]

        y = targets[known_train, j].astype(int)
        x = scores[known_train, j, :]

        weights, method = select_weights(y, x)

        oof[test_rows, j] = (
            scores[test_rows, j, :] @ weights
        )

        weight_rows.append({
            "fold": fold,
            "disease": LABELS[j],
            "positive": int(np.sum(y == 1)),
            "negative": int(np.sum(y == 0)),
            "resnet50": weights[0],
            "densenet121": weights[1],
            "efficientnet_b0": weights[2],
            "method": method
        })

    print(f"Fold {fold}/5 completed.")

results = []

for j in range(1, 14):
    known = masks[:, j]
    y = targets[known, j].astype(int)

    fixed_scores = scores[known, j, :] @ FIXED
    regularized_scores = oof[known, j]

    fixed_auc, fixed_ap = evaluate(y, fixed_scores)
    regularized_auc, regularized_ap = evaluate(
        y, regularized_scores
    )

    results.append({
        "disease": LABELS[j],
        "positive": int(np.sum(y == 1)),
        "negative": int(np.sum(y == 0)),
        "fixed_auroc": fixed_auc,
        "regularized_auroc": regularized_auc,
        "fixed_ap": fixed_ap,
        "regularized_ap": regularized_ap,
        "auroc_difference": regularized_auc - fixed_auc,
        "ap_difference": regularized_ap - fixed_ap
    })

result_df = pd.DataFrame(results)
weight_df = pd.DataFrame(weight_rows)

# Fit candidate deployment weights on all calibration data.
# These are NOT independently validated final weights.
proposed = []

for j in range(1, 14):
    known = masks[:, j]

    weights, method = select_weights(
        targets[known, j].astype(int),
        scores[known, j, :]
    )

    proposed.append({
        "disease": LABELS[j],
        "class_index": j,
        "resnet50": weights[0],
        "densenet121": weights[1],
        "efficientnet_b0": weights[2],
        "method": method
    })

summary = {
    "experiment": "regularized_disease_specific_weights",
    "status": "exploratory",
    "folds": 5,
    "minimum_positive_and_negative": MIN_CLASS,
    "auroc_penalty": PENALTY,
    "shrinkage": SHRINKAGE,
    "fixed_weights": FIXED.tolist(),
    "fixed_macro_auroc": float(
        result_df["fixed_auroc"].mean()
    ),
    "regularized_macro_auroc": float(
        result_df["regularized_auroc"].mean()
    ),
    "fixed_macro_ap": float(
        result_df["fixed_ap"].mean()
    ),
    "regularized_macro_ap": float(
        result_df["regularized_ap"].mean()
    ),
    "candidate_final_test_accessed": False,
    "note": (
        "Exploratory calibration comparison. Existing fixed "
        "weights were previously chosen on this dataset."
    )
}

OUT.mkdir(parents=True, exist_ok=False)

result_df.to_csv(OUT / "per_disease.csv", index=False)
weight_df.to_csv(OUT / "fold_weights.csv", index=False)

pd.DataFrame(proposed).to_csv(
    OUT / "proposed_weights.csv", index=False
)

np.savez_compressed(
    OUT / "oof_predictions.npz",
    regularized=oof,
    targets=targets,
    masks=masks,
    fold=fold_ids
)

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n=== MACRO RESULTS ===")
print(
    f"Fixed AUROC:       {summary['fixed_macro_auroc']:.4f}"
)
print(
    f"Regularized AUROC: {summary['regularized_macro_auroc']:.4f}"
)
print(
    f"Fixed AP:          {summary['fixed_macro_ap']:.4f}"
)
print(
    f"Regularized AP:    {summary['regularized_macro_ap']:.4f}"
)

print("\n=== PER-DISEASE RESULTS ===")
print(
    result_df[
        [
            "disease",
            "positive",
            "negative",
            "fixed_auroc",
            "regularized_auroc",
            "auroc_difference"
        ]
    ].round(4).to_string(index=False)
)

print("\n=== PROPOSED REGULARIZED WEIGHTS ===")
print(pd.DataFrame(proposed).to_string(index=False))

print("\nSaved to:", OUT.resolve())
print("Candidate final test was NOT accessed.")
