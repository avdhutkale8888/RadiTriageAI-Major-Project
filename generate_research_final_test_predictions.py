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

PROTOCOL = Path(
    "outputs/research_protocol_v1/frozen_protocol.json"
)

TEST_CSV = Path(
    "data/research_v1/candidate_final_test.csv"
)

OUTPUT = Path(
    "outputs/research_final_test_v1"
)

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
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def verify_protocol():
    if not PROTOCOL.is_file():
        raise RuntimeError(
            "Frozen protocol is missing."
        )

    protocol = json.loads(
        PROTOCOL.read_text(encoding="utf-8")
    )

    if (
        protocol.get("status")
        != "FROZEN_BEFORE_FINAL_TEST"
    ):
        raise RuntimeError(
            "Unexpected frozen protocol status."
        )

    frozen_files = protocol["frozen_files"]

    if len(frozen_files) != 9:
        raise RuntimeError(
            "Expected nine frozen files."
        )

    print("\n=== VERIFYING FROZEN PROTOCOL ===")

    for name, record in frozen_files.items():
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

    return protocol


def canonical_path(path):
    normalized = str(path).replace("\\", "/")
    parts = normalized.split("/")

    for index, part in enumerate(parts):
        if (
            part in ("train", "valid")
            and index + 1 < len(parts)
            and parts[index + 1].startswith("patient")
        ):
            return "/".join(parts[index:])

    raise RuntimeError(
        f"Unrecognized CheXpert path: {path}"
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
        raise SystemExit(
            "Batch size must be positive."
        )

    # Verify the frozen configuration BEFORE
    # opening the final-test CSV.
    protocol = verify_protocol()

    constructor, checkpoint_path = MODELS[
        args.model
    ]

    checkpoint_key = {
        "resnet50": "resnet50_checkpoint",
        "densenet121": "densenet121_checkpoint",
        "efficientnet_b0": "efficientnet_checkpoint",
    }[args.model]

    frozen_checkpoint = protocol[
        "frozen_files"
    ][checkpoint_key]

    if (
        Path(frozen_checkpoint["path"])
        != checkpoint_path
    ):
        raise RuntimeError(
            "Checkpoint path differs from protocol."
        )

    destination = (
        OUTPUT
        / f"{args.model}_predictions.npz"
    )

    metadata_path = (
        OUTPUT
        / f"{args.model}_metadata.json"
    )

    temporary_path = (
        OUTPUT
        / f"{args.model}_temporary.npz"
    )

    if (
        destination.exists()
        or metadata_path.exists()
        or temporary_path.exists()
    ):
        raise SystemExit(
            f"STOP: Existing output found for "
            f"{args.model}. Nothing was overwritten."
        )

    if not TEST_CSV.is_file():
        raise RuntimeError(
            "Candidate final-test CSV is missing."
        )

    frame = pd.read_csv(
        TEST_CSV
    ).reset_index(drop=True)

    if len(frame) != 2000:
        raise RuntimeError(
            f"Expected 2,000 images; "
            f"found {len(frame)}."
        )

    if not set(
        ["Path"] + LABELS
    ).issubset(frame.columns):
        raise RuntimeError(
            "Required CSV columns are missing."
        )

    csv_paths = [
        canonical_path(path)
        for path in frame["Path"]
    ]

    patients = frame["Path"].str.extract(
        r"(patient\d+)",
        expand=False,
    )

    if (
        patients.isna().any()
        or patients.nunique() != len(frame)
    ):
        raise RuntimeError(
            "Expected one image per unique patient."
        )

    # Confirm final-test patients do not appear
    # in the frozen validation split.
    validation_path = Path(
        protocol["frozen_files"][
            "validation_split"
        ]["path"]
    )

    validation = pd.read_csv(
        validation_path,
        usecols=["Path"],
    )

    validation_patients = set(
        validation["Path"].str.extract(
            r"(patient\d+)",
            expand=False,
        ).dropna()
    )

    if set(patients) & validation_patients:
        raise RuntimeError(
            "Patient overlap with validation detected."
        )

    print(
        "\nFinal-test/validation patient overlap: 0"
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

    print(
        "\n=== FINAL-TEST INFERENCE ===",
        flush=True,
    )
    print("Model:", args.model)
    print("Images:", len(dataset))
    print("Patients:", patients.nunique())
    print("Device: CPU", flush=True)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if (
        not isinstance(checkpoint, dict)
        or "model_state_dict" not in checkpoint
    ):
        raise RuntimeError(
            "Unexpected checkpoint format."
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
            loader,
            start=1,
        ):
            images, targets, masks, paths = batch

            scores = torch.sigmoid(
                model(images)
            )

            if scores.shape != (
                len(images), 14
            ):
                raise RuntimeError(
                    "Unexpected model output shape."
                )

            all_scores.append(
                scores.cpu().numpy()
            )

            all_targets.append(
                targets.cpu().numpy()
            )

            all_masks.append(
                masks.cpu().numpy()
            )

            all_paths.extend(
                str(path)
                for path in paths
            )

            if batch_number % 25 == 0:
                processed = min(
                    batch_number * args.batch_size,
                    len(dataset),
                )

                print(
                    f"Processed "
                    f"{processed}/{len(dataset)}",
                    flush=True,
                )

    scores = np.concatenate(all_scores)
    targets = np.concatenate(all_targets)
    masks = np.concatenate(
        all_masks
    ).astype(bool)

    if (
        scores.shape != (2000, 14)
        or targets.shape != (2000, 14)
        or masks.shape != (2000, 14)
    ):
        raise RuntimeError(
            "Unexpected saved-array shape."
        )

    if (
        not np.isfinite(scores).all()
        or np.any(scores < 0)
        or np.any(scores > 1)
    ):
        raise RuntimeError(
            "Invalid prediction probabilities."
        )

    print(
        "\nChecking label alignment...",
        flush=True,
    )

    for index, label in enumerate(LABELS):
        values = pd.to_numeric(
            frame[label],
            errors="coerce",
        ).to_numpy()

        known = np.isin(
            values,
            [0, 1],
        )

        if not np.array_equal(
            known,
            masks[:, index],
        ):
            raise RuntimeError(
                f"Label-mask mismatch: {label}"
            )

        if not np.array_equal(
            values[known],
            targets[known, index],
        ):
            raise RuntimeError(
                f"Label-target mismatch: {label}"
            )

    print("Label alignment: PASS")

    print(
        "Checking image path order...",
        flush=True,
    )

    dataset_paths = [
        canonical_path(path)
        for path in all_paths
    ]

    if dataset_paths != csv_paths:
        for index, (expected, actual) in enumerate(
            zip(csv_paths, dataset_paths)
        ):
            if expected != actual:
                raise RuntimeError(
                    f"Path mismatch at row {index}: "
                    f"{expected} != {actual}"
                )

        raise RuntimeError(
            "Image path count mismatch."
        )

    print("Image path order: PASS")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        temporary_path,
        scores=scores,
        targets=targets,
        masks=masks,
        paths=np.asarray(
            dataset_paths
        ),
    )

    metadata = {
        "model": args.model,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(
            checkpoint_path
        ),
        "frozen_protocol_sha256": sha256(
            PROTOCOL
        ),
        "test_csv": str(TEST_CSV),
        "test_csv_sha256": sha256(
            TEST_CSV
        ),
        "images": len(frame),
        "patients": int(
            patients.nunique()
        ),
        "prediction_shape": list(
            scores.shape
        ),
        "label_alignment": "passed",
        "image_path_order": "passed",
        "validation_patient_overlap": 0,
        "model_weights_changed": False,
        "ensemble_weights_fitted": False,
        "performance_metrics_calculated": False,
    }

    temporary_path.replace(
        destination
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== SUCCESS ===")
    print("Model:", args.model)
    print(
        "Predictions:",
        scores.shape,
    )
    print("Label alignment: PASS")
    print("Image path order: PASS")
    print(
        "Saved:",
        destination.resolve(),
    )
    print(
        "Performance metrics: NOT CALCULATED"
    )


if __name__ == "__main__":
    main()
