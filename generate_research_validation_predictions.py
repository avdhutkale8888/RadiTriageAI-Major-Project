from pathlib import Path
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from backend.ml.dataset_exp2 import MaskedCheXpertDataset
from backend.ml.train_model_comparison_exp1 import (
    create_resnet50,
    create_densenet121,
    create_efficientnet_b0,
)

CSV = Path("data/research_v1/validation.csv")
OUTPUT = Path("outputs/research_validation_v1")

MODELS = {
    "resnet50": (
        create_resnet50,
        Path("models/resnet50_exp1.pth"),
    ),
    "densenet121": (
        create_densenet121,
        Path("models/densenet121_exp1.pth"),
    ),
    "efficientnet_b0": (
        create_efficientnet_b0,
        Path("models/efficientnet_b0_exp5.pth"),
    ),
}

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


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024), b""
        ):
            digest.update(block)

    return digest.hexdigest()


def canonical_image_path(path):
    """
    Both of these become train/patient.../study.../image.jpg:

    CheXpert-v1.0-small/train/patient.../...
    data\\chexpert\\train\\patient...\\...
    """
    normalized = str(path).replace("\\", "/")
    parts = normalized.split("/")

    for index, part in enumerate(parts):
        if (
            part in ("train", "valid")
            and index + 1 < len(parts)
            and parts[index + 1].startswith("patient")
        ):
            return "/".join(parts[index:])

    raise ValueError(
        f"Cannot identify CheXpert image path: {path}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODELS),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        raise SystemExit("Batch size must be positive.")

    if not CSV.exists():
        raise SystemExit(f"Missing CSV: {CSV}")

    constructor, checkpoint_path = MODELS[args.model]

    if not checkpoint_path.exists():
        raise SystemExit(
            f"Missing checkpoint: {checkpoint_path}"
        )

    destination = (
        OUTPUT / f"{args.model}_predictions.npz"
    )

    metadata_path = (
        OUTPUT / f"{args.model}_metadata.json"
    )

    if destination.exists() or metadata_path.exists():
        raise SystemExit(
            f"STOP: Results already exist for {args.model}. "
            "Existing results will not be overwritten."
        )

    frame = pd.read_csv(CSV).reset_index(drop=True)

    if len(frame) != 2000:
        raise SystemExit(
            f"Expected 2,000 rows, found {len(frame)}."
        )

    csv_paths = [
        canonical_image_path(path)
        for path in frame["Path"]
    ]

    patient_ids = frame["Path"].str.extract(
        r"(patient\d+)", expand=False
    )

    if patient_ids.isna().any():
        raise SystemExit("Missing patient identifiers.")

    if patient_ids.nunique() != len(frame):
        raise SystemExit(
            "Expected one image per validation patient."
        )

    dataset = MaskedCheXpertDataset(
        split="valid",
        max_samples=None,
    )

    dataset.dataframe = frame

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    torch.set_num_threads(
        max(1, min(4, os.cpu_count() or 1))
    )

    print("\n=== RESEARCH VALIDATION INFERENCE ===")
    print("Model:", args.model)
    print("Images:", len(dataset))
    print("Patients:", patient_ids.nunique())
    print("Device: CPU", flush=True)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if "model_state_dict" not in checkpoint:
        raise SystemExit(
            "Checkpoint has no model_state_dict."
        )

    model = constructor()

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.cpu()
    model.eval()

    all_scores = []
    all_targets = []
    all_masks = []
    all_paths = []

    with torch.inference_mode():
        for batch_number, batch in enumerate(
            loader, start=1
        ):
            images, targets, masks, paths = batch

            probabilities = torch.sigmoid(
                model(images)
            )

            if probabilities.ndim != 2:
                raise RuntimeError(
                    "Expected a two-dimensional prediction array."
                )

            if probabilities.shape[1] != 14:
                raise RuntimeError(
                    "Expected exactly 14 output classes."
                )

            all_scores.append(
                probabilities.cpu().numpy()
            )

            all_targets.append(
                targets.cpu().numpy()
            )

            all_masks.append(
                masks.cpu().numpy()
            )

            all_paths.extend(
                str(path) for path in paths
            )

            if batch_number % 25 == 0:
                processed = min(
                    batch_number * args.batch_size,
                    len(dataset),
                )

                print(
                    f"Processed {processed}/{len(dataset)}",
                    flush=True,
                )

    scores = np.concatenate(all_scores)
    targets = np.concatenate(all_targets)
    masks = np.concatenate(all_masks).astype(bool)

    if scores.shape != (len(frame), 14):
        raise RuntimeError(
            f"Unexpected prediction shape: {scores.shape}"
        )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "Predictions contain NaN or infinity."
        )

    print("\nChecking label alignment...")

    for index, label in enumerate(LABELS):
        values = pd.to_numeric(
            frame[label],
            errors="coerce",
        ).to_numpy()

        expected_mask = np.isin(
            values,
            [0, 1],
        )

        if not np.array_equal(
            expected_mask,
            masks[:, index],
        ):
            raise RuntimeError(
                f"Mask mismatch: {label}"
            )

        if not np.array_equal(
            values[expected_mask],
            targets[expected_mask, index],
        ):
            raise RuntimeError(
                f"Target mismatch: {label}"
            )

    print("Label alignment: PASS")

    print("Checking image path order...")

    dataset_paths = [
        canonical_image_path(path)
        for path in all_paths
    ]

    if dataset_paths != csv_paths:
        for index, (csv_path, dataset_path) in enumerate(
            zip(csv_paths, dataset_paths)
        ):
            if csv_path != dataset_path:
                raise RuntimeError(
                    "Image order mismatch at row "
                    f"{index}:\n"
                    f"CSV: {csv_path}\n"
                    f"Dataset: {dataset_path}"
                )

        raise RuntimeError(
            "Image path count mismatch."
        )

    print("Image path order: PASS")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = (
        OUTPUT / f"{args.model}_temporary.npz"
    )

    np.savez_compressed(
        temporary,
        scores=scores,
        targets=targets,
        masks=masks,
        paths=np.asarray(dataset_paths),
    )

    metadata = {
        "model": args.model,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(
            checkpoint_path
        ),
        "validation_csv": str(CSV),
        "validation_csv_sha256": sha256(CSV),
        "images": len(frame),
        "patients": int(patient_ids.nunique()),
        "prediction_shape": list(scores.shape),
        "labels": LABELS,
        "path_order_check": "passed",
        "label_alignment_check": "passed",
        "candidate_final_test_accessed": False,
    }

    temporary.replace(destination)

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== SUCCESS ===")
    print("Model:", args.model)
    print("Predictions:", scores.shape)
    print("Labels: PASS")
    print("Paths: PASS")
    print("Saved:", destination.resolve())
    print("Candidate final test: NOT ACCESSED")


if __name__ == "__main__":
    main()
