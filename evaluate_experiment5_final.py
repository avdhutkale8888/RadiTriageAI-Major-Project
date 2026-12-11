import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from backend.ml.dataset_exp2 import MaskedCheXpertDataset
from backend.ml.labels import CHEXPERT_LABELS
from backend.ml.train_model_comparison_exp1 import create_efficientnet_b0

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/efficientnet_b0_exp5.pth"
CONFIG = ROOT / "models/experiment5_thresholds.json"
TEST = ROOT / "data/experiment5/test.csv"
TRAIN = ROOT / "data/experiment5/train_20k.csv"
CALIBRATION = ROOT / "data/experiment5/calibration.csv"
ORIGINAL_VALID = ROOT / "data/chexpert/valid.csv"
OUTPUT = ROOT / "outputs/experiment5_final"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def patient_ids(path):
    dataframe = pd.read_csv(path)

    if "Path" not in dataframe.columns:
        raise ValueError(f"Missing Path column: {path}")

    ids = dataframe["Path"].astype(str).str.extract(
        r"(patient\d+)", flags=re.IGNORECASE
    )[0]

    if ids.isna().any():
        raise ValueError(
            f"Could not extract patient IDs from {path.name}"
        )

    return dataframe, set(ids.str.lower())


def check():
    required = [
        MODEL, CONFIG, TEST, TRAIN,
        CALIBRATION, ORIGINAL_VALID
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    with open(CONFIG, encoding="utf-8") as file:
        config = json.load(file)

    diseases = config["diseases"]

    if list(diseases) != list(CHEXPERT_LABELS[1:]):
        raise ValueError("Disease order does not match model outputs")

    calibrated = [
        name for name, settings in diseases.items()
        if settings["threshold"] is not None
    ]

    if len(calibrated) != 8:
        raise ValueError(
            f"Expected eight thresholds, found {len(calibrated)}"
        )

    test_df, test_ids = patient_ids(TEST)

    if len(test_df) != 2000 or len(test_ids) != 2000:
        raise ValueError(
            "Expected 2,000 images from 2,000 distinct test patients"
        )

    for name, path in [
        ("Experiment 5 training", TRAIN),
        ("Calibration", CALIBRATION),
        ("Original validation", ORIGINAL_VALID),
    ]:
        _, other_ids = patient_ids(path)
        overlap = test_ids & other_ids

        print(
            f"Test vs {name}: "
            f"{len(overlap)} overlapping patients"
        )

        if overlap:
            raise ValueError(
                f"Patient overlap detected with {name}"
            )

    print(f"Reserved test images: {len(test_df)}")
    print(f"Experimental thresholds: {len(calibrated)}")
    print(f"Uncalibrated diseases: {13 - len(calibrated)}")
    print("Patient separation: PASS")

    return config


def evaluate(config):
    if OUTPUT.exists():
        raise FileExistsError(
            "Final evaluation output already exists. "
            "Refusing to rerun or overwrite the reserved test evaluation."
        )

    OUTPUT.mkdir(parents=True)

    manifest = {
        "model_sha256": sha256(MODEL),
        "threshold_config_sha256": sha256(CONFIG),
        "test_csv_sha256": sha256(TEST),
        "evaluation_script_sha256": sha256(Path(__file__)),
        "test_images": 2000,
        "research_only": True,
        "uncertain_and_missing_labels": "excluded",
        "thresholds": {
            name: settings["threshold"]
            for name, settings in config["diseases"].items()
        },
    }

    with open(
        OUTPUT / "frozen_protocol.json", "w", encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=2)

    print("\nLoading frozen Experiment 5 model...")

    model = create_efficientnet_b0()
    checkpoint = torch.load(
        MODEL, map_location="cpu", weights_only=False
    )
    model.load_state_dict(
        checkpoint["model_state_dict"], strict=True
    )
    model.eval()

    dataset = MaskedCheXpertDataset(
        split="valid", max_samples=None
    )
    dataset.dataframe = pd.read_csv(TEST).reset_index(
        drop=True
    )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    all_scores = []
    all_targets = []
    all_masks = []

    print("Evaluating reserved test images...")

    with torch.inference_mode():
        for batch_number, (
            images, targets, masks, paths
        ) in enumerate(loader, start=1):

            scores = torch.sigmoid(model(images))

            all_scores.append(scores.cpu())
            all_targets.append(targets.cpu())
            all_masks.append(masks.cpu())

            if batch_number % 25 == 0:
                print(
                    f"Processed "
                    f"{min(batch_number * 8, len(dataset))}"
                    f"/{len(dataset)} images",
                    flush=True,
                )

    scores = torch.cat(all_scores).numpy()
    targets = torch.cat(all_targets).numpy()
    masks = torch.cat(all_masks).numpy()

    if scores.shape != (2000, 14):
        raise ValueError(
            f"Unexpected prediction shape: {scores.shape}"
        )

    rows = []

    for index, label in enumerate(
        CHEXPERT_LABELS[1:], start=1
    ):
        known = masks[:, index] > 0

        y = targets[known, index].astype(int)
        p = scores[known, index]

        positives = int((y == 1).sum())
        negatives = int((y == 0).sum())

        threshold = config["diseases"][label]["threshold"]

        row = {
            "disease": label,
            "positive": positives,
            "negative": negatives,
            "known_total": int(known.sum()),
            "excluded_uncertain_or_missing": int(
                len(dataset) - known.sum()
            ),
            "threshold": threshold,
            "auroc": None,
            "average_precision": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "specificity": None,
            "tp": None,
            "fp": None,
            "tn": None,
            "fn": None,
        }

        if positives and negatives:
            row["auroc"] = float(
                roc_auc_score(y, p)
            )
            row["average_precision"] = float(
                average_precision_score(y, p)
            )

        if threshold is not None and len(y):
            predicted = (p >= threshold).astype(int)

            tp = int(((predicted == 1) & (y == 1)).sum())
            fp = int(((predicted == 1) & (y == 0)).sum())
            tn = int(((predicted == 0) & (y == 0)).sum())
            fn = int(((predicted == 0) & (y == 1)).sum())

            precision, recall, f1, _ = (
                precision_recall_fscore_support(
                    y,
                    predicted,
                    average="binary",
                    zero_division=0,
                )
            )

            row.update({
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "specificity": (
                    float(tn / (tn + fp))
                    if tn + fp else None
                ),
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
            })

        rows.append(row)

    results = pd.DataFrame(rows)

    results.to_csv(
        OUTPUT / "per_disease_results.csv",
        index=False,
    )

    summary = {
        "images": len(dataset),
        "diseases": 13,
        "thresholded_diseases": 8,
        "macro_auroc": float(
            results["auroc"].mean()
        ),
        "macro_average_precision": float(
            results["average_precision"].mean()
        ),
        "macro_f1_thresholded_only": float(
            results["f1"].mean()
        ),
        "important_limitations": [
            "Research prototype; not clinically validated.",
            "Missing and uncertain labels excluded.",
            "Metrics reflect explicitly labeled subsets.",
            "Five diseases have no calibrated threshold.",
            "AUROC and AP are not classification accuracy.",
        ],
    }

    with open(
        OUTPUT / "summary.json", "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=2)

    print("\nFINAL RESERVED TEST RESULTS")
    print(
        results[
            [
                "disease", "positive", "negative",
                "auroc", "average_precision", "f1"
            ]
        ].to_string(index=False)
    )

    print("\nMacro AUROC:", round(
        summary["macro_auroc"], 4
    ))
    print("Macro AP:", round(
        summary["macro_average_precision"], 4
    ))
    print("Macro F1 (8 thresholded diseases):", round(
        summary["macro_f1_thresholded_only"], 4
    ))
    print("\nReports saved to:", OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        required=True,
        choices=["check", "run"],
    )
    args = parser.parse_args()

    frozen_config = check()

    if args.mode == "check":
        print("\nPRE-EVALUATION CHECK PASSED")
        print("No test-image predictions were generated.")
    else:
        evaluate(frozen_config)
