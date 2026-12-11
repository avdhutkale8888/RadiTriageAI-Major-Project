from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

OUTPUT = Path("outputs/research_protocol_v1")

FILES_TO_FREEZE = {
    "resnet50_checkpoint": "models/resnet50_exp1.pth",
    "densenet121_checkpoint": "models/densenet121_exp1.pth",
    "efficientnet_checkpoint": "models/efficientnet_b0_exp5.pth",
    "unrestricted_weights":
        "outputs/research_disease_weights_v1/proposed_weights.csv",
    "regularized_weights":
        "outputs/research_regularized_weights_v1/proposed_weights.csv",
    "validation_split": "data/research_v1/validation.csv",
    "split_manifest": "data/research_v1/split_manifest.json",
    "validation_comparison_code":
        "compare_research_validation_v1.py",
    "validation_bootstrap_code":
        "research_validation_bootstrap_v1.py",
}

def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(block)

    return digest.hexdigest()


def main():
    if OUTPUT.exists():
        raise SystemExit(
            f"STOP: Protocol folder already exists: {OUTPUT}"
        )

    missing = [
        path for path in FILES_TO_FREEZE.values()
        if not Path(path).is_file()
    ]

    if missing:
        print("STOP: Missing required files:")
        for path in missing:
            print(" -", path)
        return

    file_hashes = {}

    for name, filename in FILES_TO_FREEZE.items():
        path = Path(filename)

        file_hashes[name] = {
            "path": str(path),
            "sha256": sha256(path),
        }

        print(f"Verified: {name}")

    protocol = {
        "title": (
            "Disease-Specific Weighted Ensemble Learning "
            "for Multi-Label Chest X-Ray Classification "
            "Under Label Uncertainty"
        ),
        "version": "1.0",
        "frozen_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "status": "FROZEN_BEFORE_FINAL_TEST",
        "models": [
            "ResNet50 Exp1",
            "DenseNet121 Exp1",
            "EfficientNet-B0 Exp5",
        ],
        "model_order": [
            "resnet50",
            "densenet121",
            "efficientnet_b0",
        ],
        "fixed_weights": [0.15, 0.15, 0.70],
        "primary_comparison": {
            "baseline": "fixed_15_15_70",
            "candidate": "unrestricted_disease_specific",
            "metric": "macro_AUROC",
            "disease_count": 13,
            "exclude": ["No Finding"],
        },
        "secondary_methods": [
            "regularized_disease_specific",
            "equal_ensemble",
            "efficientnet_b0",
        ],
        "secondary_metrics": [
            "macro_average_precision",
            "per_disease_AUROC",
            "per_disease_average_precision",
        ],
        "label_handling": {
            "known_labels": [0, 1],
            "excluded_labels": [
                "missing",
                "uncertain_-1",
            ],
            "undefined_AUROC": (
                "Report NA when a disease has fewer "
                "than one positive or one negative."
            ),
            "macro_aggregation": (
                "Average across diseases with "
                "defined AUROC."
            ),
        },
        "uncertainty_analysis": {
            "method": "paired_patient_bootstrap",
            "replicates": 1000,
            "seed": 20260929,
            "confidence_interval": "95_percentile",
            "report_evaluable_disease_counts": True,
        },
        "final_test_rules": [
            "Verify frozen file hashes before evaluation.",
            "Do not retrain models.",
            "Do not refit ensemble weights.",
            "Do not tune thresholds on final test.",
            "Run the final test comparison once.",
            "Report results regardless of outcome.",
            "Keep validation and final test results separate.",
        ],
        "validation_findings": {
            "fixed_macro_AUROC": 0.6920,
            "unrestricted_macro_AUROC": 0.6937,
            "regularized_macro_AUROC": 0.6928,
            "unrestricted_minus_fixed_AUROC_CI": [
                -0.00563,
                0.00881,
            ],
            "interpretation": (
                "Exploratory validation showed no "
                "clear overall improvement."
            ),
        },
        "frozen_files": file_hashes,
        "candidate_final_test_accessed_by_this_script": False,
    }

    OUTPUT.mkdir(parents=True, exist_ok=False)

    destination = OUTPUT / "frozen_protocol.json"

    destination.write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8",
    )

    print("\n=== PROTOCOL FROZEN ===")
    print("Status:", protocol["status"])
    print("Files verified:", len(file_hashes))
    print("Primary metric: Macro AUROC")
    print("Primary comparison: Unrestricted vs fixed")
    print("Saved:", destination.resolve())
    print("Final test data: NOT ACCESSED")


if __name__ == "__main__":
    main()
