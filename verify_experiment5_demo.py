import json
from pathlib import Path

import torch
from backend.ml.labels import CHEXPERT_LABELS
from backend.ml.train_model_comparison_exp1 import create_efficientnet_b0

model_path = Path("models/efficientnet_b0_exp5.pth")
config_path = Path("models/experiment5_thresholds.json")

print("\n=== EXPERIMENT 5 VERIFICATION ===")

assert model_path.exists(), "Experiment 5 checkpoint is missing"
assert config_path.exists(), "Threshold configuration is missing"

print("Loading Experiment 5 checkpoint...")

checkpoint = torch.load(
    model_path,
    map_location="cpu",
    weights_only=False
)

model = create_efficientnet_b0()
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

print("Model loaded successfully.")

with config_path.open("r", encoding="utf-8") as file:
    config = json.load(file)

diseases = config["diseases"]
expected_labels = CHEXPERT_LABELS[1:]

assert list(diseases.keys()) == list(expected_labels), (
    "Disease labels or their order do not match"
)

calibrated = 0

for label, details in diseases.items():
    threshold = details["threshold"]

    if threshold is not None:
        assert 0 < threshold < 1
        calibrated += 1

    print(f"{label:30} threshold={threshold}")

assert calibrated == 8, "Expected exactly eight candidate thresholds"

with torch.inference_mode():
    sample = torch.zeros(1, 3, 224, 224)
    output = model(sample)

assert output.shape == (1, 14), (
    f"Unexpected model output shape: {tuple(output.shape)}"
)

print("\nModel output:", tuple(output.shape))
print("Candidate thresholds:", calibrated)
print("Not calibrated:", len(diseases) - calibrated)
print("Reserved test set: NOT ACCESSED")
print("\nVERIFICATION PASSED")
