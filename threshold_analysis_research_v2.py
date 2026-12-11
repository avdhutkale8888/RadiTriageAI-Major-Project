#!/usr/bin/env python3
"""
RadiTriageAI validation-selected threshold analysis.

Run from the project root with its .venv active:
  python threshold_analysis_research_v2.py --batch-size 32

Thresholds are chosen using VALIDATION data only (Youden's J), then frozen
and evaluated on the test split. Test labels are never used to choose thresholds.
Research use only; thresholds are not clinically validated.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve
from torch.utils.data import DataLoader

import backend.ml.evaluate_research_v2 as ev
from backend.ml.labels import CHEXPERT_LABELS
from backend.ml.train_model_comparison_exp1 import create_efficientnet_b0


EXCLUDED = {"No Finding"}


def inference(model, frame, batch_size, device, split_name):
    ds = ev.TestDataset(frame)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    probs_all, targets_all, masks_all = [], [], []
    with torch.inference_mode():
        for idx, (images, targets, masks) in enumerate(loader, start=1):
            p = torch.sigmoid(model(images.to(device)))
            if device.type == "mps":
                torch.mps.synchronize()
            probs_all.append(p.detach().cpu().numpy())
            targets_all.append(targets.numpy())
            masks_all.append(masks.numpy())
            if idx == 1 or idx % 100 == 0 or idx == len(loader):
                print(
                    f"{split_name}: processed {min(idx*batch_size, len(ds)):,}/"
                    f"{len(ds):,} images",
                    flush=True,
                )
    return np.concatenate(probs_all), np.concatenate(targets_all), np.concatenate(masks_all).astype(bool)


def safe_div(a, b):
    return float(a / b) if b else float("nan")


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    sens = safe_div(tp, tp + fn)
    spec = safe_div(tn, tn + fp)
    prec = safe_div(tp, tp + fp)
    f1 = safe_div(2 * tp, 2 * tp + fp + fn)
    acc = safe_div(tp + tn, tp + tn + fp + fn)
    return {
        "sensitivity": sens, "specificity": spec, "precision": prec,
        "f1_score": f1, "accuracy": acc,
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path,
                    default=Path("experiments/research_v2_multiepoch_20261022/best_checkpoint.pth"))
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    print("Loading splits and verifying patient separation...", flush=True)
    train_df = ev.load_split("train")
    val_df = ev.load_split("validation")
    test_df = ev.load_split("test")
    ev.verify_patient_separation(train_df, val_df, test_df)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available() else "cpu"
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("test_used_for_selection") is True:
        raise ValueError("Checkpoint metadata says test data were used for selection.")
    if checkpoint.get("labels") is not None and list(checkpoint["labels"]) != list(CHEXPERT_LABELS):
        raise ValueError("Checkpoint labels don't match current label order.")

    model = create_efficientnet_b0()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    print(f"Checkpoint epoch: {checkpoint.get('epoch')}; device: {device}", flush=True)

    start = time.time()
    val_p, val_y, val_m = inference(model, val_df, args.batch_size, device, "VALIDATION")
    test_p, test_y, test_m = inference(model, test_df, args.batch_size, device, "TEST")

    rows = []
    threshold_values = []
    for j, label in enumerate(CHEXPERT_LABELS):
        if label in EXCLUDED:
            continue
        vk = val_m[:, j]
        tk = test_m[:, j]
        yv, pv = val_y[vk, j].astype(int), val_p[vk, j]
        yt, pt = test_y[tk, j].astype(int), test_p[tk, j]
        if len(np.unique(yv)) < 2:
            threshold = 0.5
            threshold_method = "fallback_0.50_validation_single_class"
            val_stats = {k: np.nan for k in ["sensitivity", "specificity", "precision", "f1_score", "accuracy"]}
        else:
            fpr, tpr, thresholds = roc_curve(yv, pv)
            valid = np.isfinite(thresholds) & (thresholds >= 0.0) & (thresholds <= 1.0)
            j_stat = tpr - fpr
            valid_ix = np.where(valid)[0]
            best_ix = valid_ix[int(np.argmax(j_stat[valid_ix]))]
            threshold = float(thresholds[best_ix])
            threshold_method = "max_Youden_J_on_validation"
            val_stats = metrics(yv, pv, threshold)

        test_tuned = metrics(yt, pt, threshold)
        test_050 = metrics(yt, pt, 0.50)
        row = {
            "label": label, "threshold_method": threshold_method,
            "selected_threshold": threshold, "validation_n_known": len(yv),
            "validation_sensitivity_at_selected_threshold": val_stats["sensitivity"],
            "validation_specificity_at_selected_threshold": val_stats["specificity"],
            "test_n_known": len(yt),
        }
        for k, v in test_tuned.items():
            row[f"test_{k}_selected_threshold"] = v
        for k, v in test_050.items():
            row[f"test_{k}_threshold_0_50"] = v
        rows.append(row)
        threshold_values.append(threshold)

    results = pd.DataFrame(rows)
    print("\nPER-DISEASE TEST METRICS")
    show_cols = [
        "label", "selected_threshold",
        "test_sensitivity_selected_threshold", "test_specificity_selected_threshold",
        "test_precision_selected_threshold", "test_f1_score_selected_threshold",
        "test_sensitivity_threshold_0_50", "test_specificity_threshold_0_50"
    ]
    print(results[show_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nMACRO AVERAGES (13 disease labels; No Finding excluded)")
    for metric in ["sensitivity", "specificity", "precision", "f1_score", "accuracy"]:
        a = results[f"test_{metric}_selected_threshold"].to_numpy(dtype=float)
        b = results[f"test_{metric}_threshold_0_50"].to_numpy(dtype=float)
        print(f"Macro {metric}: selected validation thresholds={np.nanmean(a):.4f}; "
              f"uniform 0.50={np.nanmean(b):.4f}")

    outdir = Path("outputs/research_v2_threshold_analysis")
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"validation_selected_thresholds_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    results.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    print(f"Elapsed: {time.time() - start:.1f} seconds")
    print("Thresholds were selected on validation only, then evaluated on test.")
    print("These thresholds are exploratory and are NOT clinically validated.")


if __name__ == "__main__":
    main()
