from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE = Path(
    "outputs/research_final_evaluation_v1/"
    "final_per_disease_metrics.csv"
)

OUTPUT = Path(
    "outputs/research_per_disease_figures_v1"
)

FIXED = "Fixed 15/15/70"
PROPOSED = "Unrestricted disease-specific"

if not SOURCE.is_file():
    raise SystemExit(f"Missing results: {SOURCE}")

if OUTPUT.exists():
    raise SystemExit(
        f"STOP: Output folder already exists: {OUTPUT}"
    )

data = pd.read_csv(SOURCE)

required = {
    "method", "disease", "positive", "negative",
    "auroc", "average_precision"
}

if not required.issubset(data.columns):
    raise SystemExit(
        f"Missing columns: {required - set(data.columns)}"
    )

fixed = data[data["method"] == FIXED].copy()
proposed = data[data["method"] == PROPOSED].copy()

if len(fixed) != 13 or len(proposed) != 13:
    raise SystemExit(
        "Expected 13 diseases for each method."
    )

comparison = fixed.merge(
    proposed,
    on="disease",
    suffixes=("_fixed", "_proposed"),
    validate="one_to_one",
)

if not (
    comparison["positive_fixed"].to_numpy()
    == comparison["positive_proposed"].to_numpy()
).all():
    raise SystemExit("Positive counts do not match.")

if not (
    comparison["negative_fixed"].to_numpy()
    == comparison["negative_proposed"].to_numpy()
).all():
    raise SystemExit("Negative counts do not match.")

comparison["auroc_difference"] = (
    comparison["auroc_proposed"]
    - comparison["auroc_fixed"]
)

comparison["ap_difference"] = (
    comparison["average_precision_proposed"]
    - comparison["average_precision_fixed"]
)

comparison["limited_class_count"] = (
    comparison[["positive_fixed", "negative_fixed"]]
    .min(axis=1) < 30
)

OUTPUT.mkdir(parents=True, exist_ok=False)

comparison.to_csv(
    OUTPUT / "per_disease_comparison.csv",
    index=False,
)

plt.rcParams.update({
    "font.size": 10,
    "savefig.dpi": 300,
})

def save(name):
    plt.savefig(
        OUTPUT / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.savefig(
        OUTPUT / f"{name}.pdf",
        bbox_inches="tight",
    )
    plt.close()


# Figure 1: AUROC by disease.
ordered = comparison.sort_values(
    "auroc_fixed"
).reset_index(drop=True)

y = np.arange(len(ordered))
height = 0.38

fig, ax = plt.subplots(figsize=(11, 8))

ax.barh(
    y - height / 2,
    ordered["auroc_fixed"],
    height,
    label="Fixed",
)

ax.barh(
    y + height / 2,
    ordered["auroc_proposed"],
    height,
    label="Disease-specific",
)

ax.set_yticks(y)
ax.set_yticklabels(ordered["disease"])
ax.set_xlim(0, 1)
ax.set_xlabel("AUROC")
ax.set_title("Final-Test AUROC by Thoracic Finding")
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
save("01_per_disease_auroc")


# Figure 2: Change in AUROC.
ordered = comparison.sort_values(
    "auroc_difference"
).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(11, 8))

ax.barh(
    ordered["disease"],
    ordered["auroc_difference"],
)

ax.axvline(0, linestyle="--", linewidth=1)
ax.set_xlabel(
    "AUROC difference: disease-specific minus fixed"
)
ax.set_title(
    "Final-Test Disease-Specific AUROC Differences"
)
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
save("02_per_disease_auroc_difference")


# Figure 3: Number of known positive/negative labels.
ordered = comparison.sort_values(
    "negative_fixed"
).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(11, 8))

ax.barh(
    ordered["disease"],
    ordered["positive_fixed"],
    label="Positive",
)

ax.barh(
    ordered["disease"],
    ordered["negative_fixed"],
    left=ordered["positive_fixed"],
    label="Negative",
)

ax.set_xlabel("Known labels")
ax.set_title(
    "Final-Test Label Distribution by Disease"
)
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
save("03_final_test_label_distribution")


print("\n=== PER-DISEASE COMPARISON ===")

print(
    comparison[
        [
            "disease",
            "positive_fixed",
            "negative_fixed",
            "auroc_fixed",
            "auroc_proposed",
            "auroc_difference",
            "limited_class_count",
        ]
    ].round(4).to_string(index=False)
)

print("\n=== RESEARCH FIGURES COMPLETE ===")
print("Folder:", OUTPUT.resolve())
print("Figures: 3")
print("Files: 3 PNG + 3 PDF")
print("Final-test evaluation rerun: NO")
print("Models retrained: NO")
