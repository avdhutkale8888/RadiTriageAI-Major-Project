from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SOURCE = Path("outputs/research_final_evaluation_v1")
OUTPUT = Path("outputs/research_final_figures_v1")

SUMMARY = SOURCE / "final_method_summary.csv"
CI = SOURCE / "final_primary_comparison_ci.csv"

for path in [SUMMARY, CI]:
    if not path.is_file():
        raise SystemExit(f"Missing input file: {path}")

if OUTPUT.exists():
    raise SystemExit(
        f"STOP: Output folder already exists: {OUTPUT}"
    )

summary = pd.read_csv(SUMMARY)
ci = pd.read_csv(CI)

expected_methods = [
    "ResNet50",
    "DenseNet121",
    "EfficientNet-B0",
    "Equal ensemble",
    "Fixed 15/15/70",
    "Unrestricted disease-specific",
    "Regularized disease-specific",
]

if set(summary["method"]) != set(expected_methods):
    raise SystemExit("Unexpected methods in summary CSV.")

summary = summary.set_index("method").loc[
    expected_methods
].reset_index()

if not {"macro_auroc", "macro_ap"}.issubset(
    summary.columns
):
    raise SystemExit("Required metric columns are missing.")

if not {
    "metric",
    "observed_difference",
    "ci_lower",
    "ci_upper",
}.issubset(ci.columns):
    raise SystemExit("Required CI columns are missing.")

if set(ci["metric"]) != {"AUROC", "AP"}:
    raise SystemExit("Expected AUROC and AP confidence intervals.")

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})

OUTPUT.mkdir(parents=True, exist_ok=False)


def save_figure(name):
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


# Figure 1: All model and ensemble methods.
labels = [
    "ResNet50",
    "DenseNet121",
    "EfficientNet-B0",
    "Equal ensemble",
    "Fixed ensemble",
    "Unrestricted",
    "Regularized",
]

x = np.arange(len(labels))
width = 0.36

fig, ax = plt.subplots(figsize=(12, 6))

bars_auc = ax.bar(
    x - width / 2,
    summary["macro_auroc"],
    width,
    label="Macro AUROC",
)

bars_ap = ax.bar(
    x + width / 2,
    summary["macro_ap"],
    width,
    label="Macro AP",
)

ax.bar_label(
    bars_auc,
    fmt="%.3f",
    padding=3,
    fontsize=8,
)

ax.bar_label(
    bars_ap,
    fmt="%.3f",
    padding=3,
    fontsize=8,
)

ax.set_title("Final-Test Model and Ensemble Comparison")
ax.set_ylabel("Score")
ax.set_ylim(0, 0.95)
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=25, ha="right")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
save_figure("01_final_model_comparison")

print("Created: Model comparison")


# Figure 2: Three frozen ensemble methods.
selected = summary[
    summary["method"].isin([
        "Fixed 15/15/70",
        "Unrestricted disease-specific",
        "Regularized disease-specific",
    ])
].copy()

short_names = {
    "Fixed 15/15/70": "Fixed",
    "Unrestricted disease-specific": "Unrestricted",
    "Regularized disease-specific": "Regularized",
}

selected["short_name"] = selected["method"].map(
    short_names
)

x = np.arange(len(selected))

fig, ax = plt.subplots(figsize=(9, 5.5))

bars = ax.bar(
    x,
    selected["macro_auroc"],
    width=0.55,
)

ax.bar_label(
    bars,
    fmt="%.5f",
    padding=5,
)

ax.set_title(
    "Final-Test AUROC: Frozen Ensemble Strategies"
)
ax.set_ylabel("Macro AUROC")
ax.set_ylim(0, 0.85)
ax.set_xticks(x)
ax.set_xticklabels(selected["short_name"])
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
save_figure("02_frozen_ensemble_comparison")

print("Created: Ensemble comparison")


# Figure 3: Paired bootstrap confidence intervals.
ci = ci.set_index("metric").loc[
    ["AUROC", "AP"]
].reset_index()

observed = ci["observed_difference"].to_numpy()
lower = ci["ci_lower"].to_numpy()
upper = ci["ci_upper"].to_numpy()

errors = np.vstack([
    observed - lower,
    upper - observed,
])

fig, ax = plt.subplots(figsize=(8.5, 5))

y = np.arange(len(ci))

ax.errorbar(
    observed,
    y,
    xerr=errors,
    fmt="o",
    capsize=6,
    markersize=8,
)

ax.axvline(
    0,
    linestyle="--",
    linewidth=1.5,
    label="No difference",
)

ax.set_yticks(y)
ax.set_yticklabels(ci["metric"])
ax.set_xlabel(
    "Unrestricted minus fixed ensemble"
)
ax.set_title(
    "Final-Test Paired Bootstrap: 95% Confidence Intervals"
)
ax.grid(axis="x", alpha=0.2)
ax.legend()

fig.tight_layout()
save_figure("03_primary_comparison_confidence_intervals")

print("Created: Bootstrap confidence intervals")

print("\n=== RESEARCH FIGURES COMPLETE ===")
print("Folder:", OUTPUT.resolve())
print("Figures: 3")
print("Files: 3 PNG + 3 PDF")
print("Models retrained: NO")
print("Final-test metrics recalculated: NO")
