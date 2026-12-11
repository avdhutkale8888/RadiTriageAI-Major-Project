from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, average_precision_score

SOURCE = Path("outputs/ensemble_calibration/calibration_predictions.npz")
CALIBRATION = Path("data/experiment5/calibration.csv")
OUTPUT = Path("outputs/research_disease_weights_v1")
SEED = 20260929

LABELS = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]

MODEL_NAMES = [
    "ResNet50",
    "DenseNet121",
    "EfficientNet-B0",
]

FIXED = np.array([0.15, 0.15, 0.70])

# Every nonnegative three-model combination in 10% increments.
GRID = np.array([
    [a / 10, b / 10, (10 - a - b) / 10]
    for a in range(11)
    for b in range(11 - a)
], dtype=float)

def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def metrics(y, scores):
    positive = int(np.sum(y == 1))
    negative = int(np.sum(y == 0))

    if positive == 0 or negative == 0:
        return float("nan"), float("nan")

    return (
        float(roc_auc_score(y, scores)),
        float(average_precision_score(y, scores)),
    )

def choose_weights(y, model_scores):
    positive = int(np.sum(y == 1))
    negative = int(np.sum(y == 0))

    # Avoid fitting weights when either class is very scarce.
    if positive < 10 or negative < 10:
        return FIXED.copy(), "fixed_fallback"

    best_score = -1.0
    best_weights = FIXED.copy()

    for weights in GRID:
        combined = model_scores @ weights
        score = roc_auc_score(y, combined)

        # A tiny tie-breaker favors weights near the fixed model.
        tie_breaker = 1e-8 * np.sum(
            (weights - FIXED) ** 2
        )
        objective = score - tie_breaker

        if objective > best_score:
            best_score = objective
            best_weights = weights.copy()

    return best_weights, "auroc_grid_search"

if OUTPUT.exists():
    raise SystemExit(
        f"STOP: {OUTPUT} already exists. "
        "No existing research results were overwritten."
    )

if not SOURCE.exists() or not CALIBRATION.exists():
    raise SystemExit("STOP: Missing prediction archive or calibration CSV.")

frame = pd.read_csv(CALIBRATION)

with np.load(SOURCE, allow_pickle=False) as archive:
    targets = archive["targets"].copy()
    masks = archive["masks"].astype(bool).copy()
    scores = np.stack(
        [
            archive["resnet50"],
            archive["densenet121"],
            archive["efficientnet_b0"],
        ],
        axis=2,
    )

if targets.shape != (len(frame), 14):
    raise SystemExit("STOP: Target shape does not match calibration CSV.")

if masks.shape != targets.shape or scores.shape != (
    len(frame), 14, 3
):
    raise SystemExit("STOP: Inconsistent prediction-array shapes.")

if not np.isfinite(scores).all():
    raise SystemExit("STOP: Model predictions contain NaN or infinity.")

# Confirm the label values AND known-label masks.
for index, label in enumerate(LABELS):
    values = pd.to_numeric(
        frame[label], errors="coerce"
    ).to_numpy()

    expected_mask = np.isin(values, [0, 1])

    if not np.array_equal(expected_mask, masks[:, index]):
        raise SystemExit(
            f"STOP: Known-label mask mismatch for {label}."
        )

    if not np.array_equal(
        values[expected_mask],
        targets[expected_mask, index],
    ):
        raise SystemExit(
            f"STOP: Target mismatch for {label}."
        )

patients = frame["Path"].str.extract(
    r"(patient\d+)", expand=False
)

if patients.isna().any():
    raise SystemExit("STOP: Missing patient identifiers.")

if patients.nunique() != len(frame):
    raise SystemExit(
        "STOP: Multiple images per patient detected. "
        "This script expects the current one-image-per-patient "
        "calibration manifest."
    )

folds = KFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED,
)

fold_assignments = np.full(len(frame), -1, dtype=int)
oof_fixed = np.full((len(frame), 14), np.nan)
oof_disease = np.full((len(frame), 14), np.nan)

fold_rows = []

print("\n=== DISEASE-SPECIFIC ENSEMBLE EXPERIMENT ===")
print("Calibration images:", len(frame))
print("Patients:", patients.nunique())
print("Candidate weight combinations:", len(GRID))
print("Cross-validation folds: 5")

for fold_number, (train_idx, test_idx) in enumerate(
    folds.split(frame), start=1
):
    fold_assignments[test_idx] = fold_number

    print(f"\nFold {fold_number}/5", flush=True)

    for class_index in range(1, 14):
        label = LABELS[class_index]

        train_known = train_idx[
            masks[train_idx, class_index]
        ]

        test_known = test_idx[
            masks[test_idx, class_index]
        ]

        y_train = targets[
            train_known, class_index
        ].astype(int)

        train_scores = scores[
            train_known, class_index, :
        ]

        weights, method = choose_weights(
            y_train, train_scores
        )

        # Predict EVERY held-out row. Metrics use known labels only.
        held_out_scores = scores[
            test_idx, class_index, :
        ]

        oof_fixed[test_idx, class_index] = (
            held_out_scores @ FIXED
        )

        oof_disease[test_idx, class_index] = (
            held_out_scores @ weights
        )

        y_test = targets[
            test_known, class_index
        ].astype(int)

        fixed_auc, fixed_ap = metrics(
            y_test,
            oof_fixed[test_known, class_index],
        )

        disease_auc, disease_ap = metrics(
            y_test,
            oof_disease[test_known, class_index],
        )

        fold_rows.append({
            "fold": fold_number,
            "disease": label,
            "train_known": len(train_known),
            "train_positive": int(np.sum(y_train == 1)),
            "train_negative": int(np.sum(y_train == 0)),
            "test_known": len(test_known),
            "test_positive": int(np.sum(y_test == 1)),
            "test_negative": int(np.sum(y_test == 0)),
            "weight_resnet50": weights[0],
            "weight_densenet121": weights[1],
            "weight_efficientnet_b0": weights[2],
            "selection_method": method,
            "fixed_auroc": fixed_auc,
            "disease_specific_auroc": disease_auc,
            "fixed_ap": fixed_ap,
            "disease_specific_ap": disease_ap,
        })

    print("Completed.", flush=True)

assert np.all(fold_assignments > 0)

per_disease_rows = []
proposed_weights = []

for class_index in range(1, 14):
    label = LABELS[class_index]
    known = masks[:, class_index]

    y = targets[known, class_index].astype(int)

    fixed_auc, fixed_ap = metrics(
        y, oof_fixed[known, class_index]
    )

    disease_auc, disease_ap = metrics(
        y, oof_disease[known, class_index]
    )

    per_disease_rows.append({
        "disease": label,
        "known": int(known.sum()),
        "positive": int(np.sum(y == 1)),
        "negative": int(np.sum(y == 0)),
        "fixed_oof_auroc": fixed_auc,
        "disease_specific_oof_auroc": disease_auc,
        "auroc_difference": disease_auc - fixed_auc,
        "fixed_oof_ap": fixed_ap,
        "disease_specific_oof_ap": disease_ap,
        "ap_difference": disease_ap - fixed_ap,
    })

    # Exploratory proposed weights, fitted to all calibration rows.
    weights, method = choose_weights(
        y, scores[known, class_index, :]
    )

    proposed_weights.append({
        "disease": label,
        "class_index": class_index,
        "resnet50": float(weights[0]),
        "densenet121": float(weights[1]),
        "efficientnet_b0": float(weights[2]),
        "selection_method": method,
        "known": int(known.sum()),
        "positive": int(np.sum(y == 1)),
        "negative": int(np.sum(y == 0)),
    })

results = pd.DataFrame(per_disease_rows)
fold_results = pd.DataFrame(fold_rows)
weights_table = pd.DataFrame(proposed_weights)

summary = {
    "status": "exploratory_cross_validation",
    "seed": SEED,
    "folds": 5,
    "calibration_images": len(frame),
    "calibration_patients": int(patients.nunique()),
    "weight_grid_step": 0.1,
    "selection_metric": "training_fold_auroc",
    "fixed_weights": FIXED.tolist(),
    "macro_fixed_oof_auroc": float(
        results["fixed_oof_auroc"].mean()
    ),
    "macro_disease_specific_oof_auroc": float(
        results["disease_specific_oof_auroc"].mean()
    ),
    "macro_fixed_oof_ap": float(
        results["fixed_oof_ap"].mean()
    ),
    "macro_disease_specific_oof_ap": float(
        results["disease_specific_oof_ap"].mean()
    ),
    "calibration_csv_sha256": file_hash(CALIBRATION),
    "prediction_archive_sha256": file_hash(SOURCE),
    "limitations": [
        "Existing fixed weights were previously selected "
        "using this calibration dataset.",
        "Disease-specific weights are exploratory.",
        "Models have unequal historical training budgets.",
        "No independent final test was accessed.",
        "Uncertain and missing labels are excluded.",
    ],
}

OUTPUT.mkdir(parents=True, exist_ok=False)

results.to_csv(
    OUTPUT / "per_disease_oof.csv", index=False
)

fold_results.to_csv(
    OUTPUT / "fold_results.csv", index=False
)

weights_table.to_csv(
    OUTPUT / "proposed_weights.csv", index=False
)

pd.DataFrame({
    "Path": frame["Path"],
    "patient_id": patients,
    "fold": fold_assignments,
}).to_csv(
    OUTPUT / "fold_assignments.csv", index=False
)

np.savez_compressed(
    OUTPUT / "out_of_fold_predictions.npz",
    targets=targets,
    masks=masks,
    fixed=oof_fixed,
    disease_specific=oof_disease,
    fold=fold_assignments,
)

(OUTPUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\n=== CROSS-VALIDATED RESULTS ===")
print(
    "Fixed macro AUROC:",
    f"{summary['macro_fixed_oof_auroc']:.4f}"
)
print(
    "Disease-specific macro AUROC:",
    f"{summary['macro_disease_specific_oof_auroc']:.4f}"
)
print(
    "Fixed macro AP:",
    f"{summary['macro_fixed_oof_ap']:.4f}"
)
print(
    "Disease-specific macro AP:",
    f"{summary['macro_disease_specific_oof_ap']:.4f}"
)

print("\n=== PER-DISEASE RESULTS ===")
print(
    results[
        [
            "disease",
            "positive",
            "negative",
            "fixed_oof_auroc",
            "disease_specific_oof_auroc",
            "auroc_difference",
        ]
    ].round(4).to_string(index=False)
)

print("\n=== PROPOSED MODEL WEIGHTS ===")
print(
    weights_table[
        [
            "disease",
            "resnet50",
            "densenet121",
            "efficientnet_b0",
        ]
    ].to_string(index=False)
)

print("\nSaved to:", OUTPUT.resolve())
print("Candidate final test was NOT accessed.")
