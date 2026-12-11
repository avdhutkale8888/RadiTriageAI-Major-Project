from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path("outputs/research_validation_v1")
CALIBRATION_METHOD = Path("outputs/research_disease_weights_v1")
REGULARIZED_METHOD = Path("outputs/research_regularized_weights_v1")
VALIDATION_CSV = Path("data/research_v1/validation.csv")
OUT = Path("outputs/research_validation_comparison_v1")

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

MODEL_KEYS = [
    "resnet50",
    "densenet121",
    "efficientnet_b0",
]

FIXED = np.array([0.15, 0.15, 0.70], dtype=float)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(block)
    return digest.hexdigest()


def load_weights(path, column_names):
    table = pd.read_csv(path)

    if len(table) != 13:
        raise RuntimeError(
            f"Expected 13 disease weights in {path}"
        )

    weights = np.tile(FIXED, (14, 1))
    seen = set()

    for _, row in table.iterrows():
        label = str(row["disease"])

        if label not in LABELS[1:]:
            raise RuntimeError(
                f"Unexpected disease in {path}: {label}"
            )

        if label in seen:
            raise RuntimeError(
                f"Duplicate disease in {path}: {label}"
            )

        seen.add(label)
        index = LABELS.index(label)

        values = np.array(
            [float(row[col]) for col in column_names],
            dtype=float,
        )

        if (
            not np.isfinite(values).all()
            or np.any(values < 0)
            or not np.isclose(values.sum(), 1.0)
        ):
            raise RuntimeError(
                f"Invalid weights for {label} in {path}"
            )

        weights[index] = values

    if seen != set(LABELS[1:]):
        raise RuntimeError(
            f"Missing disease weights in {path}"
        )

    return weights


def class_metrics(y, p):
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))

    if positives == 0 or negatives == 0:
        return float("nan"), float("nan")

    return (
        float(roc_auc_score(y, p)),
        float(average_precision_score(y, p)),
    )


def main():
    if OUT.exists():
        raise SystemExit(
            f"STOP: Output folder already exists: {OUT}"
        )

    frame = pd.read_csv(
        VALIDATION_CSV
    ).reset_index(drop=True)

    if len(frame) != 2000:
        raise RuntimeError(
            "Expected 2,000 validation images."
        )

    csv_hash = sha256(VALIDATION_CSV)

    arrays = []
    reference_targets = None
    reference_masks = None
    reference_paths = None

    print("\n=== CHECKING SAVED MODEL PREDICTIONS ===")

    for model_name in MODEL_KEYS:
        prediction_file = (
            ROOT / f"{model_name}_predictions.npz"
        )
        metadata_file = (
            ROOT / f"{model_name}_metadata.json"
        )

        with metadata_file.open(
            "r", encoding="utf-8"
        ) as handle:
            metadata = json.load(handle)

        if metadata["validation_csv_sha256"] != csv_hash:
            raise RuntimeError(
                f"CSV hash mismatch: {model_name}"
            )

        if metadata["model"] != model_name:
            raise RuntimeError(
                f"Model metadata mismatch: {model_name}"
            )

        with np.load(
            prediction_file,
            allow_pickle=False,
        ) as data:
            scores = data["scores"].copy()
            targets = data["targets"].copy()
            masks = data["masks"].astype(bool).copy()
            paths = data["paths"].astype(str).copy()

        if (
            scores.shape != (2000, 14)
            or targets.shape != (2000, 14)
            or masks.shape != (2000, 14)
            or paths.shape != (2000,)
        ):
            raise RuntimeError(
                f"Invalid prediction shape: {model_name}"
            )

        if not np.isfinite(scores).all():
            raise RuntimeError(
                f"Nonfinite predictions: {model_name}"
            )

        if np.any(scores < 0) or np.any(scores > 1):
            raise RuntimeError(
                f"Probabilities outside [0,1]: {model_name}"
            )

        if reference_targets is None:
            reference_targets = targets
            reference_masks = masks
            reference_paths = paths
        else:
            if not np.array_equal(
                reference_targets, targets
            ):
                raise RuntimeError(
                    f"Target mismatch: {model_name}"
                )

            if not np.array_equal(
                reference_masks, masks
            ):
                raise RuntimeError(
                    f"Mask mismatch: {model_name}"
                )

            if not np.array_equal(
                reference_paths, paths
            ):
                raise RuntimeError(
                    f"Image-order mismatch: {model_name}"
                )

        arrays.append(scores)
        print(f"{model_name}: PASS")

    targets = reference_targets
    masks = reference_masks

    # Recheck the saved targets and masks against the CSV.
    for index, label in enumerate(LABELS):
        values = pd.to_numeric(
            frame[label],
            errors="coerce",
        ).to_numpy()

        known = np.isin(values, [0, 1])

        if not np.array_equal(
            known, masks[:, index]
        ):
            raise RuntimeError(
                f"CSV mask mismatch: {label}"
            )

        if not np.array_equal(
            values[known],
            targets[known, index],
        ):
            raise RuntimeError(
                f"CSV target mismatch: {label}"
            )

    print("CSV target and mask alignment: PASS")

    # Shape: 2000 images x 14 diseases x 3 models.
    model_scores = np.stack(arrays, axis=2)

    unrestricted_weights = load_weights(
        CALIBRATION_METHOD / "proposed_weights.csv",
        [
            "resnet50",
            "densenet121",
            "efficientnet_b0",
        ],
    )

    regularized_weights = load_weights(
        REGULARIZED_METHOD / "proposed_weights.csv",
        [
            "resnet50",
            "densenet121",
            "efficientnet_b0",
        ],
    )

    methods = {
        "ResNet50": model_scores[:, :, 0],
        "DenseNet121": model_scores[:, :, 1],
        "EfficientNet-B0": model_scores[:, :, 2],
        "Equal ensemble": model_scores.mean(axis=2),
        "Fixed 15/15/70": np.einsum(
            "ncm,m->nc",
            model_scores,
            FIXED,
        ),
        "Unrestricted disease-specific": np.einsum(
            "ncm,cm->nc",
            model_scores,
            unrestricted_weights,
        ),
        "Regularized disease-specific": np.einsum(
            "ncm,cm->nc",
            model_scores,
            regularized_weights,
        ),
    }

    per_disease = []
    summary_rows = []

    for method_name, probabilities in methods.items():
        auc_values = []
        ap_values = []

        for index in range(1, 14):
            known = masks[:, index]
            y = targets[known, index].astype(int)
            p = probabilities[known, index]

            auc, ap = class_metrics(y, p)

            if np.isfinite(auc):
                auc_values.append(auc)
                ap_values.append(ap)

            per_disease.append({
                "method": method_name,
                "disease": LABELS[index],
                "known": int(known.sum()),
                "positive": int((y == 1).sum()),
                "negative": int((y == 0).sum()),
                "auroc": auc,
                "average_precision": ap,
            })

        summary_rows.append({
            "method": method_name,
            "macro_auroc": (
                float(np.mean(auc_values))
                if auc_values else float("nan")
            ),
            "macro_ap": (
                float(np.mean(ap_values))
                if ap_values else float("nan")
            ),
            "evaluable_diseases": len(auc_values),
        })

    summary = pd.DataFrame(summary_rows)
    detail = pd.DataFrame(per_disease)

    # Direct per-disease comparison with the fixed ensemble.
    fixed_detail = detail[
        detail["method"] == "Fixed 15/15/70"
    ].set_index("disease")

    comparison = []

    for label in LABELS[1:]:
        fixed_row = fixed_detail.loc[label]
        row = {
            "disease": label,
            "positive": int(fixed_row["positive"]),
            "negative": int(fixed_row["negative"]),
            "fixed_auroc": fixed_row["auroc"],
            "fixed_ap": fixed_row["average_precision"],
        }

        for method, prefix in [
            (
                "Unrestricted disease-specific",
                "unrestricted",
            ),
            (
                "Regularized disease-specific",
                "regularized",
            ),
        ]:
            candidate = detail[
                (detail["method"] == method)
                & (detail["disease"] == label)
            ].iloc[0]

            row[f"{prefix}_auroc"] = candidate["auroc"]
            row[f"{prefix}_ap"] = (
                candidate["average_precision"]
            )
            row[f"{prefix}_auroc_difference"] = (
                candidate["auroc"] - fixed_row["auroc"]
            )

        comparison.append(row)

    comparison = pd.DataFrame(comparison)

    OUT.mkdir(parents=True, exist_ok=False)

    summary.to_csv(
        OUT / "method_summary.csv",
        index=False,
    )

    detail.to_csv(
        OUT / "all_per_disease_metrics.csv",
        index=False,
    )

    comparison.to_csv(
        OUT / "disease_specific_comparison.csv",
        index=False,
    )

    np.savez_compressed(
        OUT / "validation_ensemble_predictions.npz",
        targets=targets,
        masks=masks,
        paths=reference_paths,
        fixed=methods["Fixed 15/15/70"],
        unrestricted=methods[
            "Unrestricted disease-specific"
        ],
        regularized=methods[
            "Regularized disease-specific"
        ],
    )

    manifest = {
        "status": "separate_research_validation",
        "validation_images": len(frame),
        "validation_csv_sha256": csv_hash,
        "model_order": MODEL_KEYS,
        "fixed_weights": FIXED.tolist(),
        "unrestricted_weights_source": str(
            CALIBRATION_METHOD / "proposed_weights.csv"
        ),
        "regularized_weights_source": str(
            REGULARIZED_METHOD / "proposed_weights.csv"
        ),
        "weights_refitted_on_validation": False,
        "candidate_final_test_accessed": False,
        "note": (
            "Research validation comparison. "
            "No candidate weights were optimized on this set."
        ),
    }

    (OUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    print("\n=== SEPARATE VALIDATION RESULTS ===")
    print(
        summary.round(4).to_string(index=False)
    )

    print("\n=== DISEASE-SPECIFIC COMPARISON ===")
    print(
        comparison[
            [
                "disease",
                "positive",
                "negative",
                "fixed_auroc",
                "unrestricted_auroc",
                "regularized_auroc",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nSaved to:", OUT.resolve())
    print("No weights were fitted on validation.")
    print("Candidate final test was NOT accessed.")


if __name__ == "__main__":
    main()
