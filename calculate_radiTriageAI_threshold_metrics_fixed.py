"""Calculate per-label sensitivity/specificity metrics for RadiTriageAI.
Run from the RadiTriageAI project root with the project's .venv activated.
Example: python calculate_radiTriageAI_threshold_metrics.py --threshold 0.50
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import backend.ml.evaluate_research_v2 as ev
from backend.ml.labels import CHEXPERT_LABELS
from backend.ml.train_model_comparison_exp1 import create_efficientnet_b0


def safe_div(a, b):
    return float(a / b) if b else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "experiments/research_v2_multiepoch_20261022/best_checkpoint.pth"
        ),
    )
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {args.checkpoint}. "
            "Run this script from the RadiTriageAI project root."
        )

    print("Loading research_v2 splits and checking patient separation...", flush=True)
    train = ev.load_split("train")
    validation = ev.load_split("validation")
    test = ev.load_split("test")
    ev.verify_patient_separation(train, validation, test)
    dataset = ev.TestDataset(test)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    saved_labels = checkpoint.get("labels")
    if saved_labels is not None and list(saved_labels) != list(CHEXPERT_LABELS):
        raise ValueError("Checkpoint label order does not match CHEXPERT_LABELS")
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint missing model_state_dict")

    model = create_efficientnet_b0()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    print(
        f"Checkpoint epoch: {checkpoint.get('epoch')} | "
        f"Device: {device} | Threshold: {args.threshold:.2f}",
        flush=True,
    )

    probs_list, targets_list, masks_list = [], [], []
    start = time.time()
    with torch.inference_mode():
        for i, (images, targets, masks) in enumerate(loader, 1):
            probabilities = torch.sigmoid(model(images.to(device)))
            if device.type == "mps":
                torch.mps.synchronize()
            probs_list.append(probabilities.cpu().numpy())
            targets_list.append(targets.numpy())
            masks_list.append(masks.numpy())
            if i == 1 or i % 100 == 0 or i == len(loader):
                print(
                    f"Processed {min(i * args.batch_size, len(dataset)):,}"
                    f"/{len(dataset):,} images",
                    flush=True,
                )

    probabilities = np.concatenate(probs_list)
    targets = np.concatenate(targets_list)
    masks = np.concatenate(masks_list).astype(bool)

    rows = []
    for j, label in enumerate(CHEXPERT_LABELS):
        known = masks[:, j]
        if label == "No Finding" or not known.any():
            rows.append(
                {
                    "label": label, "status": "excluded", "n_known": 0,
                    "TP": 0, "FP": 0, "TN": 0, "FN": 0,
                    "sensitivity": np.nan, "specificity": np.nan,
                    "precision": np.nan, "f1_score": np.nan, "accuracy": np.nan,
                }
            )
            continue

        y = targets[known, j].astype(int)
        pred = (probabilities[known, j] >= args.threshold).astype(int)
        tp = int(((y == 1) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())

        rows.append(
            {
                "label": label, "status": "ok", "n_known": int(len(y)),
                "TP": tp, "FP": fp, "TN": tn, "FN": fn,
                "sensitivity": safe_div(tp, tp + fn),
                "specificity": safe_div(tn, tn + fp),
                "precision": safe_div(tp, tp + fp),
                "f1_score": safe_div(2 * tp, 2 * tp + fp + fn),
                "accuracy": safe_div(tp + tn, tp + tn + fp + fn),
            }
        )

    results = pd.DataFrame(rows)
    included = results[results["status"] == "ok"]
    print("\nPER-LABEL METRICS (fractions from 0 to 1; threshold applied to sigmoid scores)")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nMACRO AVERAGES ACROSS INCLUDED DISEASE LABELS (No Finding excluded)")
    for metric in ["sensitivity", "specificity", "precision", "f1_score", "accuracy"]:
        print(f"Macro {metric}: {included[metric].mean():.4f}")

    outdir = Path("outputs/research_v2_test_evaluation")
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / (
        f"threshold_metrics_epoch{checkpoint.get('epoch', 'unknown')}_"
        f"{time.strftime('%Y%m%d_%H%M%S')}.csv"
    )
    results.to_csv(out, index=False)
    print(f"\nSaved CSV: {out}")
    print(f"Images evaluated: {len(dataset):,}; elapsed: {time.time() - start:.1f}s")
    print(
        "Note: threshold 0.50 is exploratory, not clinically validated. "
        "No model weights were changed."
    )


if __name__ == "__main__":
    main()
