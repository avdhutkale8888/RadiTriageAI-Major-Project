from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

PROTOCOL_PATH = Path(
    "outputs/research_protocol_v1/frozen_protocol.json"
)
TEST_CSV = Path(
    "data/research_v1/candidate_final_test.csv"
)
PREDICTION_DIR = Path(
    "outputs/research_final_test_v1"
)
OUTPUT = Path(
    "outputs/research_final_evaluation_v1"
)

MODEL_NAMES = [
    "resnet50",
    "densenet121",
    "efficientnet_b0",
]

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

FIXED = np.array([0.15, 0.15, 0.70])
BOOTSTRAP_REPLICATES = 1000
SEED = 20260929


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def canonical_path(value):
    parts = str(value).replace("\\", "/").split("/")

    for i, part in enumerate(parts):
        if (
            part in ("train", "valid")
            and i + 1 < len(parts)
            and parts[i + 1].startswith("patient")
        ):
            return "/".join(parts[i:])

    raise RuntimeError(
        f"Unrecognized CheXpert path: {value}"
    )


def verify_protocol():
    protocol = json.loads(
        PROTOCOL_PATH.read_text(encoding="utf-8")
    )

    if protocol["status"] != "FROZEN_BEFORE_FINAL_TEST":
        raise RuntimeError(
            "Unexpected frozen protocol status."
        )

    if len(protocol["frozen_files"]) != 9:
        raise RuntimeError(
            "Expected nine frozen files."
        )

    print("\n=== VERIFYING FROZEN FILES ===")

    for name, record in protocol["frozen_files"].items():
        path = Path(record["path"])

        if not path.is_file():
            raise RuntimeError(
                f"Missing frozen file: {name}"
            )

        if sha256(path) != record["sha256"]:
            raise RuntimeError(
                f"Frozen file changed: {name}"
            )

        print(f"PASS: {name}")

    if (
        protocol["primary_comparison"]["metric"]
        != "macro_AUROC"
    ):
        raise RuntimeError(
            "Unexpected primary metric."
        )

    if not np.allclose(
        protocol["fixed_weights"],
        FIXED,
    ):
        raise RuntimeError(
            "Fixed weights differ from protocol."
        )

    return protocol


def load_disease_weights(path):
    table = pd.read_csv(path)

    if len(table) != 13:
        raise RuntimeError(
            f"Expected 13 rows in {path}"
        )

    weights = np.tile(FIXED, (14, 1))
    seen = set()

    for _, row in table.iterrows():
        disease = str(row["disease"])

        if disease not in LABELS[1:]:
            raise RuntimeError(
                f"Unknown disease: {disease}"
            )

        if disease in seen:
            raise RuntimeError(
                f"Duplicate disease: {disease}"
            )

        seen.add(disease)

        values = np.array(
            [
                float(row["resnet50"]),
                float(row["densenet121"]),
                float(row["efficientnet_b0"]),
            ]
        )

        if (
            not np.isfinite(values).all()
            or np.any(values < 0)
            or not np.isclose(values.sum(), 1.0)
        ):
            raise RuntimeError(
                f"Invalid weights for {disease}"
            )

        weights[LABELS.index(disease)] = values

    if seen != set(LABELS[1:]):
        raise RuntimeError(
            "Missing disease-specific weights."
        )

    return weights


def load_predictions(frame, protocol):
    expected_paths = np.array(
        [
            canonical_path(path)
            for path in frame["Path"]
        ]
    )

    checkpoint_keys = {
        "resnet50": "resnet50_checkpoint",
        "densenet121": "densenet121_checkpoint",
        "efficientnet_b0": "efficientnet_checkpoint",
    }

    all_scores = []
    reference_targets = None
    reference_masks = None
    reference_paths = None

    protocol_hash = sha256(PROTOCOL_PATH)
    test_hash = sha256(TEST_CSV)

    print("\n=== VERIFYING FINAL-TEST PREDICTIONS ===")

    for name in MODEL_NAMES:
        npz_path = (
            PREDICTION_DIR
            / f"{name}_predictions.npz"
        )

        metadata_path = (
            PREDICTION_DIR
            / f"{name}_metadata.json"
        )

        metadata = json.loads(
            metadata_path.read_text(
                encoding="utf-8"
            )
        )

        expected_checkpoint_hash = (
            protocol["frozen_files"][
                checkpoint_keys[name]
            ]["sha256"]
        )

        if (
            metadata["model"] != name
            or metadata["checkpoint_sha256"]
            != expected_checkpoint_hash
            or metadata["frozen_protocol_sha256"]
            != protocol_hash
            or metadata["test_csv_sha256"]
            != test_hash
            or metadata["validation_patient_overlap"] != 0
        ):
            raise RuntimeError(
                f"Metadata verification failed: {name}"
            )

        with np.load(
            npz_path,
            allow_pickle=False,
        ) as archive:
            scores = archive["scores"].copy()
            targets = archive["targets"].copy()
            masks = archive["masks"].astype(bool).copy()
            paths = archive["paths"].astype(str).copy()

        expected_shape = (len(frame), 14)

        if (
            scores.shape != expected_shape
            or targets.shape != expected_shape
            or masks.shape != expected_shape
            or paths.shape != (len(frame),)
        ):
            raise RuntimeError(
                f"Invalid prediction shape: {name}"
            )

        if (
            not np.isfinite(scores).all()
            or np.any(scores < 0)
            or np.any(scores > 1)
        ):
            raise RuntimeError(
                f"Invalid probabilities: {name}"
            )

        if not np.array_equal(
            paths,
            expected_paths,
        ):
            raise RuntimeError(
                f"CSV image-order mismatch: {name}"
            )

        if reference_targets is None:
            reference_targets = targets
            reference_masks = masks
            reference_paths = paths
        else:
            if not np.array_equal(
                reference_targets,
                targets,
            ):
                raise RuntimeError(
                    f"Target mismatch: {name}"
                )

            if not np.array_equal(
                reference_masks,
                masks,
            ):
                raise RuntimeError(
                    f"Mask mismatch: {name}"
                )

            if not np.array_equal(
                reference_paths,
                paths,
            ):
                raise RuntimeError(
                    f"Path mismatch: {name}"
                )

        all_scores.append(scores)
        print(f"PASS: {name}")

    for index, label in enumerate(LABELS):
        values = pd.to_numeric(
            frame[label],
            errors="coerce",
        ).to_numpy()

        known = np.isin(values, [0, 1])

        if not np.array_equal(
            known,
            reference_masks[:, index],
        ):
            raise RuntimeError(
                f"CSV mask mismatch: {label}"
            )

        if not np.array_equal(
            values[known],
            reference_targets[known, index],
        ):
            raise RuntimeError(
                f"CSV target mismatch: {label}"
            )

    print("CSV label alignment: PASS")

    return (
        np.stack(all_scores, axis=2),
        reference_targets,
        reference_masks,
        reference_paths,
    )


def evaluate(scores, targets, masks, indices):
    auc_values = []
    ap_values = []
    per_disease = []

    for class_index in range(1, 14):
        selected = indices[
            masks[indices, class_index]
        ]

        y = targets[
            selected,
            class_index,
        ].astype(int)

        p = scores[
            selected,
            class_index,
        ]

        positives = int(np.sum(y == 1))
        negatives = int(np.sum(y == 0))

        if positives and negatives:
            auc = float(
                roc_auc_score(y, p)
            )

            ap = float(
                average_precision_score(y, p)
            )

            auc_values.append(auc)
            ap_values.append(ap)
        else:
            auc = float("nan")
            ap = float("nan")

        per_disease.append({
            "disease": LABELS[class_index],
            "positive": positives,
            "negative": negatives,
            "auroc": auc,
            "average_precision": ap,
        })

    return {
        "macro_auroc": float(
            np.mean(auc_values)
        ) if auc_values else float("nan"),
        "macro_ap": float(
            np.mean(ap_values)
        ) if ap_values else float("nan"),
        "evaluable_diseases": len(auc_values),
    }, per_disease


def main():
    # Refuse to overwrite or repeat an existing
    # final evaluation.
    if OUTPUT.exists():
        raise SystemExit(
            "STOP: Final evaluation output already exists. "
            "Do not repeat or overwrite the final test."
        )

    protocol = verify_protocol()

    frame = pd.read_csv(
        TEST_CSV
    ).reset_index(drop=True)

    if len(frame) != 2000:
        raise RuntimeError(
            "Expected 2,000 final-test images."
        )

    patients = frame["Path"].str.extract(
        r"(patient\d+)",
        expand=False,
    )

    if (
        patients.isna().any()
        or patients.nunique() != len(frame)
    ):
        raise RuntimeError(
            "Expected 2,000 unique patients."
        )

    model_scores, targets, masks, paths = (
        load_predictions(frame, protocol)
    )

    frozen = protocol["frozen_files"]

    unrestricted_weights = load_disease_weights(
        Path(
            frozen["unrestricted_weights"]["path"]
        )
    )

    regularized_weights = load_disease_weights(
        Path(
            frozen["regularized_weights"]["path"]
        )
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

    indices = np.arange(len(frame))
    summary_rows = []
    disease_rows = []

    print("\n=== FINAL-TEST METRICS ===")

    for name, scores in methods.items():
        metrics, details = evaluate(
            scores,
            targets,
            masks,
            indices,
        )

        summary_rows.append({
            "method": name,
            **metrics,
        })

        for row in details:
            disease_rows.append({
                "method": name,
                **row,
            })

    summary = pd.DataFrame(summary_rows)
    disease_table = pd.DataFrame(disease_rows)

    print(
        summary.round(5).to_string(index=False)
    )

    print(
        "\n=== PAIRED BOOTSTRAP: "
        "UNRESTRICTED VS FIXED ==="
    )

    rng = np.random.default_rng(SEED)
    bootstrap_rows = []

    fixed_scores = methods["Fixed 15/15/70"]
    candidate_scores = methods[
        "Unrestricted disease-specific"
    ]

    for iteration in range(
        1,
        BOOTSTRAP_REPLICATES + 1,
    ):
        sampled = rng.integers(
            0,
            len(frame),
            size=len(frame),
        )

        fixed_metrics, _ = evaluate(
            fixed_scores,
            targets,
            masks,
            sampled,
        )

        candidate_metrics, _ = evaluate(
            candidate_scores,
            targets,
            masks,
            sampled,
        )

        bootstrap_rows.append({
            "iteration": iteration,
            "evaluable_diseases":
                fixed_metrics["evaluable_diseases"],
            "auroc_difference":
                candidate_metrics["macro_auroc"]
                - fixed_metrics["macro_auroc"],
            "ap_difference":
                candidate_metrics["macro_ap"]
                - fixed_metrics["macro_ap"],
        })

        if iteration % 100 == 0:
            print(
                f"Completed "
                f"{iteration}/{BOOTSTRAP_REPLICATES}",
                flush=True,
            )

    bootstrap = pd.DataFrame(
        bootstrap_rows
    )

    fixed_result = summary[
        summary["method"] == "Fixed 15/15/70"
    ].iloc[0]

    candidate_result = summary[
        summary["method"]
        == "Unrestricted disease-specific"
    ].iloc[0]

    ci_rows = []

    for metric, column in [
        ("AUROC", "macro_auroc"),
        ("AP", "macro_ap"),
    ]:
        differences = bootstrap[
            f"{metric.lower()}_difference"
        ].to_numpy()

        lower, upper = np.percentile(
            differences,
            [2.5, 97.5],
        )

        ci_rows.append({
            "comparison": "Unrestricted minus fixed",
            "metric": metric,
            "observed_difference": (
                candidate_result[column]
                - fixed_result[column]
            ),
            "ci_lower": lower,
            "ci_upper": upper,
            "ci_includes_zero": bool(
                lower <= 0 <= upper
            ),
        })

    ci_table = pd.DataFrame(ci_rows)

    print("\n=== PRIMARY COMPARISON AND CI ===")
    print(
        ci_table.round(5).to_string(index=False)
    )

    print("\n=== BOOTSTRAP DISEASE COUNTS ===")
    print(
        bootstrap["evaluable_diseases"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Create the output only after every verification
    # and calculation has completed successfully.
    OUTPUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    summary.to_csv(
        OUTPUT / "final_method_summary.csv",
        index=False,
    )

    disease_table.to_csv(
        OUTPUT / "final_per_disease_metrics.csv",
        index=False,
    )

    ci_table.to_csv(
        OUTPUT / "final_primary_comparison_ci.csv",
        index=False,
    )

    bootstrap.to_csv(
        OUTPUT / "final_bootstrap_replicates.csv",
        index=False,
    )

    record = {
        "status": "FINAL_TEST_EVALUATED",
        "patients": len(frame),
        "protocol_sha256": sha256(
            PROTOCOL_PATH
        ),
        "test_csv_sha256": sha256(
            TEST_CSV
        ),
        "primary_comparison": (
            "Unrestricted disease-specific "
            "minus fixed 15/15/70"
        ),
        "primary_metric": "macro_AUROC",
        "bootstrap_replicates":
            BOOTSTRAP_REPLICATES,
        "bootstrap_seed": SEED,
        "checkpoints_changed": False,
        "weights_refitted_on_test": False,
        "thresholds_tuned_on_test": False,
        "limitations": [
            "Macro metrics exclude No Finding.",
            "Unknown and uncertain labels are masked.",
            "Rare classes may be absent from "
            "individual bootstrap resamples.",
            "The three checkpoints used different "
            "training budgets.",
            "This is a retrospective research "
            "evaluation, not clinical validation.",
        ],
    }

    (OUTPUT / "final_evaluation_record.json").write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )

    print("\n=== FINAL EVALUATION SAVED ===")
    print(OUTPUT.resolve())
    print("No model or weight tuning performed.")
    print("Do not rerun or tune on this final test.")


if __name__ == "__main__":
    main()
