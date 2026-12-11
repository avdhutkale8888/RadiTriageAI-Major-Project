"""Evaluate RadiTriageAI baseline and Experiment 1 on identical CheXpert validation rows.
Run from project root: python evaluate_exp1_models.py
Does not modify trained checkpoints or the original evaluate_models.py.
"""
from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torchvision import models
from torch import nn

from backend.ml.labels import CHEXPERT_LABELS
from backend.ml.preprocessing import preprocess_image

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / 'data' / 'chexpert'
VALID_CSV = DATA_ROOT / 'valid.csv'
MODELS_DIR = ROOT / 'models'
OUTPUT_DIR = ROOT / 'evaluation_results' / 'experiment1_comparison'
VALID_SAMPLES = 234
THRESHOLD = 0.5
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

CHECKPOINTS = {
    'Baseline': {
        'ResNet50': 'resnet50_transfer.pth',
        'DenseNet121': 'densenet121_transfer.pth',
        'EfficientNet-B0': 'efficientnet_b0_transfer.pth',
    },
    'Experiment1': {
        'ResNet50': 'resnet50_exp1.pth',
        'DenseNet121': 'densenet121_exp1.pth',
        'EfficientNet-B0': 'efficientnet_b0_exp1.pth',
    },
}


def resolve_path(raw_path):
    path = str(raw_path).replace('\\', '/').lstrip('/')
    if path.startswith('./'):
        path = path[2:]
    prefix = 'CheXpert-v1.0-small/'
    if path.startswith(prefix):
        path = path[len(prefix):]
    candidate = DATA_ROOT / path
    if not candidate.is_file():
        raise FileNotFoundError(f'Missing validation image: {candidate}')
    return candidate


def load_validation():
    df = pd.read_csv(VALID_CSV).iloc[:VALID_SAMPLES].copy()
    missing = [c for c in ['Path', *CHEXPERT_LABELS] if c not in df.columns]
    if missing:
        raise ValueError(f'Missing CSV columns: {missing}')
    if len(df) != VALID_SAMPLES:
        raise ValueError(f'Expected {VALID_SAMPLES} validation rows, found {len(df)}')
    paths = [resolve_path(p) for p in df['Path']]
    # Match the baseline policy: missing and uncertain (-1) labels count as 0.
    y_true = df[CHEXPERT_LABELS].apply(pd.to_numeric, errors='coerce').eq(1).to_numpy(dtype=np.int32)
    print(f'Validated {len(paths)} image paths; label shape: {y_true.shape}', flush=True)
    return paths, y_true


def make_model(name):
    if name == 'ResNet50':
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CHEXPERT_LABELS))
    elif name == 'DenseNet121':
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, len(CHEXPERT_LABELS))
    elif name == 'EfficientNet-B0':
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CHEXPERT_LABELS))
    else:
        raise ValueError(f'Unknown model: {name}')
    return model


def load_model(name, checkpoint_path):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
    # Only load checkpoints produced by your own trusted training scripts.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if isinstance(checkpoint, dict):
        state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
    else:
        raise ValueError(f'Unexpected checkpoint format: {checkpoint_path}')
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    model = make_model(name)
    model.load_state_dict(state, strict=True)
    return model.to(DEVICE).eval()


def predict(model, paths, name):
    probabilities = []
    times_ms = []
    for index, path in enumerate(paths, 1):
        image = preprocess_image(path).to(DEVICE)
        start = time.perf_counter()
        with torch.inference_mode():
            output = torch.sigmoid(model(image))
        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - start) * 1000)
        probabilities.append(output.squeeze(0).cpu().numpy())
        if index % 25 == 0 or index == len(paths):
            print(f'  {name}: {index}/{len(paths)} images', flush=True)
    return np.asarray(probabilities), float(np.mean(times_ms))


def safe_auc(y, probabilities):
    # A class needs both positive and negative examples for its AUROC to exist.
    per_class = []
    for i in range(y.shape[1]):
        if len(np.unique(y[:, i])) < 2:
            per_class.append(float('nan'))
        else:
            per_class.append(float(roc_auc_score(y[:, i], probabilities[:, i])))
    macro = float(np.nanmean(per_class)) if np.isfinite(per_class).any() else float('nan')
    micro = float(roc_auc_score(y.ravel(), probabilities.ravel())) if len(np.unique(y)) == 2 else float('nan')
    return macro, micro, per_class


def evaluate(y, probabilities, inference_ms):
    pred = (probabilities >= THRESHOLD).astype(np.int32)
    macro_auc, micro_auc, per_class_auc = safe_auc(y, probabilities)
    metrics = {
        'Exact-match accuracy': accuracy_score(y, pred),
        'Macro precision': precision_score(y, pred, average='macro', zero_division=0),
        'Macro recall': recall_score(y, pred, average='macro', zero_division=0),
        'Macro F1': f1_score(y, pred, average='macro', zero_division=0),
        'Micro precision': precision_score(y, pred, average='micro', zero_division=0),
        'Micro recall': recall_score(y, pred, average='micro', zero_division=0),
        'Micro F1': f1_score(y, pred, average='micro', zero_division=0),
        'Macro AUROC (defined classes)': macro_auc,
        'Micro AUROC': micro_auc,
        'Inference ms/image': inference_ms,
    }
    per_class = []
    for i, label in enumerate(CHEXPERT_LABELS):
        tn, fp, fn, tp = confusion_matrix(y[:, i], pred[:, i], labels=[0, 1]).ravel()
        per_class.append({
            'Class': label,
            'Positives': int(y[:, i].sum()),
            'Precision': precision_score(y[:, i], pred[:, i], zero_division=0),
            'Recall': recall_score(y[:, i], pred[:, i], zero_division=0),
            'F1': f1_score(y[:, i], pred[:, i], zero_division=0),
            'AUROC': per_class_auc[i],
            'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp),
        })
    return metrics, pd.DataFrame(per_class)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f'Device: {DEVICE} | Threshold: {THRESHOLD} | Validation: {VALID_SAMPLES}', flush=True)
    paths, y = load_validation()
    all_rows = []
    for experiment, checkpoints in CHECKPOINTS.items():
        predictions = {}
        times = {}
        for name, filename in checkpoints.items():
            print(f'\nLoading {experiment} {name}: {filename}', flush=True)
            model = load_model(name, MODELS_DIR / filename)
            probs, elapsed = predict(model, paths, f'{experiment} {name}')
            predictions[name] = probs
            times[name] = elapsed
            metrics, per_class = evaluate(y, probs, elapsed)
            per_class.to_csv(OUTPUT_DIR / f'{experiment}_{name.replace("-", "_")}_per_class.csv', index=False)
            all_rows.append({'Experiment': experiment, 'Model': name, **metrics})
            print(f'  Micro F1={metrics["Micro F1"]:.4f} | Micro AUROC={metrics["Micro AUROC"]:.4f} | {elapsed:.2f} ms/image', flush=True)
            del model
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()
        ensemble = np.mean(np.stack([predictions[n] for n in checkpoints]), axis=0)
        ensemble_time = sum(times.values())
        metrics, per_class = evaluate(y, ensemble, ensemble_time)
        per_class.to_csv(OUTPUT_DIR / f'{experiment}_Ensemble_per_class.csv', index=False)
        all_rows.append({'Experiment': experiment, 'Model': 'Ensemble', **metrics})
        print(f'\n{experiment} ensemble: Micro F1={metrics["Micro F1"]:.4f} | Micro AUROC={metrics["Micro AUROC"]:.4f}', flush=True)
        # Store identical-row probabilities for independent inspection.
        prob_df = pd.DataFrame({'Image': [str(p) for p in paths]})
        for name, probs in {**predictions, 'Ensemble': ensemble}.items():
            for i, label in enumerate(CHEXPERT_LABELS):
                prob_df[f'{name}_{label}'] = probs[:, i]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=pd.errors.PerformanceWarning)
            prob_df.to_csv(OUTPUT_DIR / f'{experiment}_probabilities.csv', index=False)
    comparison = pd.DataFrame(all_rows)
    comparison.to_csv(OUTPUT_DIR / 'baseline_vs_exp1.csv', index=False)
    with pd.option_context('display.max_columns', None, 'display.width', 220):
        print('\nBASELINE VS EXPERIMENT 1\n', comparison.round(4).to_string(index=False), flush=True)
    print(f'\nResults saved to: {OUTPUT_DIR}', flush=True)
    print('Note: this is prototype validation, not clinical validation. Macro AUROC averages only classes with both outcomes.', flush=True)


if __name__ == '__main__':
    main()
