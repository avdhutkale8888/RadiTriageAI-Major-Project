"""Exploratory threshold analysis for RadiTriageAI. Run from project root.
Uses saved probabilities; no model loading or retraining. Validation results are
NOT an independent estimate after threshold selection.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, confusion_matrix
from backend.ml.labels import CHEXPERT_LABELS

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'evaluation_results' / 'experiment1_comparison'
OUT = SOURCE / 'threshold_analysis'
VALID_CSV = ROOT / 'data' / 'chexpert' / 'valid.csv'
THRESHOLDS = np.round(np.arange(0.05, 0.551, 0.05), 2)
EXPERIMENTS = ['Baseline', 'Experiment1']
MODELS = ['ResNet50', 'DenseNet121', 'EfficientNet-B0', 'Ensemble']


def scores(y, probabilities, threshold):
    predicted = (probabilities >= threshold).astype(np.int32)
    return {
        'Threshold': float(threshold),
        'Exact-match accuracy': float(accuracy_score(y, predicted)),
        'Micro precision': float(precision_score(y, predicted, average='micro', zero_division=0)),
        'Micro recall': float(recall_score(y, predicted, average='micro', zero_division=0)),
        'Micro F1': float(f1_score(y, predicted, average='micro', zero_division=0)),
        'Macro F1': float(f1_score(y, predicted, average='macro', zero_division=0)),
        'Predicted positive labels': int(predicted.sum()),
        'True positive labels': int(np.logical_and(y == 1, predicted == 1).sum()),
        'False negative labels': int(np.logical_and(y == 1, predicted == 0).sum()),
        'False positive labels': int(np.logical_and(y == 0, predicted == 1).sum()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    valid = pd.read_csv(VALID_CSV).iloc[:234]
    if len(valid) != 234:
        raise ValueError(f'Expected 234 validation rows, got {len(valid)}')
    missing = [label for label in CHEXPERT_LABELS if label not in valid.columns]
    if missing:
        raise ValueError(f'Missing valid.csv labels: {missing}')
    y = valid[CHEXPERT_LABELS].apply(pd.to_numeric, errors='coerce').eq(1).to_numpy(dtype=np.int32)
    all_rows = []
    per_class_rows = []
    print(f'Validation: {len(valid)} images; {len(CHEXPERT_LABELS)} labels; {int(y.sum())} positive labels')

    for experiment in EXPERIMENTS:
        path = SOURCE / f'{experiment}_probabilities.csv'
        if not path.exists():
            raise FileNotFoundError(f'Cannot find {path}; run evaluate_exp1_models.py first.')
        probabilities_csv = pd.read_csv(path)
        if len(probabilities_csv) != len(y):
            raise ValueError(f'{path.name}: expected {len(y)} rows, got {len(probabilities_csv)}')
        # Both experiments were evaluated in the same validation CSV order.
        for model in MODELS:
            columns = [f'{model}_{label}' for label in CHEXPERT_LABELS]
            missing = [c for c in columns if c not in probabilities_csv.columns]
            if missing:
                raise ValueError(f'{path.name}: missing probability columns: {missing}')
            p = probabilities_csv[columns].to_numpy(dtype=float)
            if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                raise ValueError(f'{experiment} {model}: invalid probabilities')
            for threshold in THRESHOLDS:
                all_rows.append({'Experiment': experiment, 'Model': model, **scores(y, p, threshold)})
            # Disease-level false negatives at 0.5 and exploratory 0.2.
            for threshold in [0.5, 0.2]:
                pred = (p >= threshold).astype(np.int32)
                for i, label in enumerate(CHEXPERT_LABELS):
                    tn, fp, fn, tp = confusion_matrix(y[:, i], pred[:, i], labels=[0, 1]).ravel()
                    per_class_rows.append({
                        'Experiment': experiment, 'Model': model, 'Threshold': threshold,
                        'Disease': label, 'Positive samples': int(y[:, i].sum()),
                        'TP': int(tp), 'FN': int(fn), 'FP': int(fp), 'TN': int(tn),
                        'Sensitivity (recall)': float(recall_score(y[:, i], pred[:, i], zero_division=0)),
                        'Specificity': float(tn / (tn + fp)) if tn + fp else np.nan,
                    })

    sweep = pd.DataFrame(all_rows)
    sweep.to_csv(OUT / 'threshold_sweep.csv', index=False)
    pd.DataFrame(per_class_rows).to_csv(OUT / 'per_disease_0_5_vs_0_2.csv', index=False)
    baseline = sweep[np.isclose(sweep['Threshold'], 0.5)]
    print('\nAT THRESHOLD 0.5 (reproduces prior evaluation):')
    print(baseline[['Experiment', 'Model', 'Micro precision', 'Micro recall', 'Micro F1', 'Exact-match accuracy']].round(4).to_string(index=False))
    print('\nEXPLORATORY ENSEMBLE THRESHOLD SWEEP (not independent test performance):')
    ensemble = sweep[sweep['Model'] == 'Ensemble']
    print(ensemble[['Experiment', 'Threshold', 'Micro precision', 'Micro recall', 'Micro F1', 'False negative labels', 'False positive labels']].round(4).to_string(index=False))
    print('\nExploratory highest validation Micro F1 per model (optimistically selected):')
    chosen = sweep.loc[sweep.groupby(['Experiment', 'Model'])['Micro F1'].idxmax()]
    chosen[['Experiment', 'Model', 'Threshold', 'Micro precision', 'Micro recall', 'Micro F1']].to_csv(OUT / 'exploratory_f1_peaks.csv', index=False)
    print(chosen[['Experiment', 'Model', 'Threshold', 'Micro precision', 'Micro recall', 'Micro F1']].round(4).to_string(index=False))
    print(f'\nSaved CSV files to: {OUT}')
    print('IMPORTANT: Thresholds selected on these 234 validation images must be tested on an untouched patient-level test set.')
    print('Lower thresholds may increase sensitivity but also false-positive alerts; this prototype is NOT suitable for clinical use.')


if __name__ == '__main__':
    main()
