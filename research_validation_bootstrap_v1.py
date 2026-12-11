from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

SOURCE = Path(
    "outputs/research_validation_comparison_v1/"
    "validation_ensemble_predictions.npz"
)

OUTPUT = Path(
    "outputs/research_validation_bootstrap_v1"
)

N_BOOTSTRAP = 1000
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

if OUTPUT.exists():
    raise SystemExit(
        f"STOP: Output folder already exists: {OUTPUT}"
    )

if not SOURCE.exists():
    raise SystemExit(
        f"STOP: Missing saved predictions: {SOURCE}"
    )

with np.load(SOURCE, allow_pickle=False) as archive:
    targets = archive["targets"].copy()
    masks = archive["masks"].astype(bool).copy()

    predictions = {
        "fixed": archive["fixed"].copy(),
        "unrestricted": archive["unrestricted"].copy(),
        "regularized": archive["regularized"].copy(),
    }

if targets.shape != (2000, 14):
    raise SystemExit("STOP: Unexpected target shape.")

if masks.shape != targets.shape:
    raise SystemExit("STOP: Mask shape mismatch.")

for name, scores in predictions.items():
    if scores.shape != targets.shape:
        raise SystemExit(
            f"STOP: Prediction shape mismatch: {name}"
        )

    if not np.isfinite(scores).all():
        raise SystemExit(
            f"STOP: Nonfinite predictions: {name}"
        )

rng = np.random.default_rng(SEED)
method_names = list(predictions)

# All methods are evaluated on exactly the same
# resampled patients and the same evaluable diseases.

def evaluate_indices(indices):
    per_method_auc = {
        name: [] for name in method_names
    }

    per_method_ap = {
        name: [] for name in method_names
    }

    evaluable = []

    for class_index in range(1, 14):
        selected = indices[
            masks[indices, class_index]
        ]

        y = targets[
            selected, class_index
        ].astype(int)

        if len(np.unique(y)) != 2:
            continue

        evaluable.append(class_index)

        for name in method_names:
            p = predictions[name][
                selected, class_index
            ]

            per_method_auc[name].append(
                roc_auc_score(y, p)
            )

            per_method_ap[name].append(
                average_precision_score(y, p)
            )

    if not evaluable:
        raise RuntimeError(
            "No evaluable diseases in bootstrap sample."
        )

    result = {
        "evaluable_diseases": len(evaluable)
    }

    for name in method_names:
        result[f"{name}_auroc"] = float(
            np.mean(per_method_auc[name])
        )

        result[f"{name}_ap"] = float(
            np.mean(per_method_ap[name])
        )

    for name in ["unrestricted", "regularized"]:
        result[f"{name}_auroc_difference"] = (
            result[f"{name}_auroc"]
            - result["fixed_auroc"]
        )

        result[f"{name}_ap_difference"] = (
            result[f"{name}_ap"]
            - result["fixed_ap"]
        )

    return result


print("\n=== ORIGINAL VALIDATION RESULTS ===")

original = evaluate_indices(
    np.arange(len(targets))
)

for name in method_names:
    print(
        f"{name:13s} "
        f"AUROC={original[f'{name}_auroc']:.4f} "
        f"AP={original[f'{name}_ap']:.4f}"
    )

print(
    "Evaluable diseases:",
    original["evaluable_diseases"]
)

print("\n=== PAIRED PATIENT BOOTSTRAP ===")

bootstrap_rows = []

for iteration in range(1, N_BOOTSTRAP + 1):
    indices = rng.integers(
        0,
        len(targets),
        size=len(targets),
    )

    bootstrap_rows.append(
        evaluate_indices(indices)
    )

    if iteration % 100 == 0:
        print(
            f"Completed {iteration}/{N_BOOTSTRAP}",
            flush=True,
        )

bootstrap = pd.DataFrame(bootstrap_rows)

comparison_rows = []

for name in ["unrestricted", "regularized"]:
    for metric in ["auroc", "ap"]:
        column = f"{name}_{metric}_difference"

        values = bootstrap[column].to_numpy()

        lower, upper = np.percentile(
            values,
            [2.5, 97.5],
        )

        comparison_rows.append({
            "comparison": f"{name} minus fixed",
            "metric": metric.upper(),
            "observed_difference": original[column],
            "bootstrap_ci_lower": lower,
            "bootstrap_ci_upper": upper,
            "bootstrap_mean_difference": values.mean(),
            "ci_includes_zero": bool(
                lower <= 0 <= upper
            ),
        })

comparison = pd.DataFrame(comparison_rows)

# Rare labels may be absent from some bootstrap samples.
# Record this rather than silently treating every replicate
# as an identical 13-disease macro comparison.
evaluable_counts = (
    bootstrap["evaluable_diseases"]
    .value_counts()
    .sort_index()
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=False,
)

comparison.to_csv(
    OUTPUT / "confidence_intervals.csv",
    index=False,
)

bootstrap.to_csv(
    OUTPUT / "bootstrap_replicates.csv",
    index=False,
)

summary = {
    "method": "paired_patient_bootstrap",
    "seed": SEED,
    "replicates": N_BOOTSTRAP,
    "patients": len(targets),
    "confidence_interval": "percentile_95",
    "original_metrics": original,
    "evaluable_disease_counts": {
        str(index): int(count)
        for index, count in evaluable_counts.items()
    },
    "candidate_final_test_accessed": False,
    "limitations": [
        "Methods were already compared on this validation set.",
        "Confidence intervals are exploratory and do not "
        "correct for choosing methods after inspecting results.",
        "Bootstrap samples can omit a class for rare findings.",
        "Macro metrics use diseases with both classes present "
        "in each replicate.",
    ],
}

(OUTPUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\n=== 95% CONFIDENCE INTERVALS ===")

print(
    comparison.round(5).to_string(index=False)
)

print("\n=== EVALUABLE DISEASE COUNTS ===")

print(evaluable_counts.to_string())

print("\nSaved to:", OUTPUT.resolve())
print("Existing predictions were reused.")
print("Candidate final test was NOT accessed.")
