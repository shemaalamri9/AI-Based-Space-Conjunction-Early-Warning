# 
# Responsible students:
# - Joud Aljohani – 2314416
#
# Description:
# Evaluate the trained model on independent historical
# testing data and compare it with three baselines.
#
# Main tasks:
# 1. Validate prediction records.
# 2. Calculate confusion matrices and metrics.
# 3. Compare the model with baseline methods.
# 4. Save evaluation reports and charts.
#
# Input: Testing predictions and summary JSON files.
# Output: Evaluation reports, metrics and charts.
# 

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'outputs' / 'testing'
LEVELS = ['Low', 'Medium', 'High']
METHODS = ['Majority Baseline', 'Coarse Distance Baseline', 'Linear Physics Baseline', 'Physics-Based XGBoost V2']

def metrics(cm):
    
    true_positives = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    precision = np.divide(true_positives, predicted, out=np.zeros(3), where=predicted != 0)
    recall = np.divide(true_positives, support, out=np.zeros(3), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(3), where=precision + recall != 0)
    report = {}
    for index, level in enumerate(LEVELS):
        report[level] = dict(
            precision=float(precision[index]),
            recall=float(recall[index]),
            f1_score=float(f1[index]),
            support=int(support[index])
        )
    return dict(
        records=int(cm.sum()),
        correct=int(true_positives.sum()),
        incorrect=int(cm.sum() - true_positives.sum()),
        accuracy=float(true_positives.sum() / cm.sum()),
        balanced_accuracy=float(recall.mean()),
        macro_f1=float(f1.mean()),
        weighted_f1=float(f1 @ support / cm.sum()),
        confusion_matrix=cm.tolist(),
        classification_report=report,
        high_false_positives=int(predicted[2] - true_positives[2]),
        high_false_negatives=int(support[2] - true_positives[2])
    )


def labels(d):
    return np.select([d <= 1, d <= 10], [2, 1], default=0)

def validate_batch(df, date):
    
    if not df.risk_label.isin([0, 1, 2]).all() or not df.ai_risk_label.isin([0, 1, 2]).all():
        raise ValueError('Invalid labels')
    reference_labels = df.risk_label.to_numpy(dtype=int)
    predicted_labels = df.ai_risk_label.to_numpy(dtype=int)
    distances = df[['coarse_distance_km', 'linear_miss_distance_km', 'min_separation_km']].to_numpy(dtype=float)
    if not np.isfinite(distances).all() or (distances < 0).any() or (not np.array_equal(reference_labels, labels(distances[:, 2]))):
        raise ValueError('Invalid distances or reference labels')
    if not pd.to_datetime(df.prediction_start, utc=True, format='ISO8601').dt.strftime('%Y-%m-%d').eq(date).all():
        raise ValueError('Unexpected date')
    scores = df[['low_class_score', 'medium_class_score', 'high_class_score']].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any() or (not np.allclose(scores.sum(axis=1), 1, atol=1e-05)) or (not np.array_equal(scores.argmax(axis=1), predicted_labels)):
        raise ValueError('Invalid scores')
    return reference_labels, predicted_labels, distances


def save_plots(actual, comparison, dest):
    
    fig, ax = plt.subplots(figsize=(7, 5))
    normalized_matrix = actual / actual.sum(axis=1, keepdims=True)
    image = ax.imshow(normalized_matrix, vmin=0, vmax=1, cmap='Blues')
    fig.colorbar(image, ax=ax, label='Fraction of reference class')
    ax.set(xticks=range(3), yticks=range(3), xticklabels=LEVELS, yticklabels=LEVELS, xlabel='Predicted', ylabel='Reference', title='Independent testing confusion matrix')
    for row in range(3):
        for column in range(3):
            ax.text(column, row, f'{actual[row, column]:,}\n{normalized_matrix[row, column]:.2%}', ha='center', va='center', color='white' if normalized_matrix[row, column] > 0.5 else 'black')
    fig.tight_layout()
    fig.savefig(dest / 'confusion_matrix.png', dpi=180)
    plt.close(fig)
    ax = comparison.set_index('method')[['accuracy', 'balanced_accuracy', 'macro_f1', 'high_recall']].plot.bar(figsize=(11, 6), ylim=(0, 1.05), rot=15)
    ax.set_ylabel('Score')
    ax.set_title('Independent testing baseline comparison')
    ax.figure.tight_layout()
    ax.figure.savefig(dest / 'baseline_comparison.png', dpi=180)
    plt.close(ax.figure)


def save_results(matrices, daily, dates, actual):
    
    results = {k: metrics(v) for k, v in matrices.items()}
    model = results[METHODS[-1]]
    dest = OUT / 'evaluation'
    dest.mkdir(exist_ok=True)
    rows = [dict(method=k, **{n: v[n] for n in ['accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1', 'high_false_positives', 'high_false_negatives']}, high_precision=v['classification_report']['High']['precision'], high_recall=v['classification_report']['High']['recall']) for k, v in results.items()]
    comparison = pd.DataFrame(rows)
    comparison.to_csv(dest / 'baseline_comparison.csv', index=False)
    report = pd.DataFrame(model['classification_report']).T
    report.to_csv(dest / 'classification_report.csv', index_label='risk_level')
    pd.DataFrame(daily).to_csv(dest / 'daily_metrics.csv', index=False)
    pd.DataFrame(actual, index=LEVELS, columns=LEVELS).to_csv(dest / 'confusion_matrix.csv', index_label='reference')
    result = dict(model='physics_v2', class_order=LEVELS, **model, baselines=results, testing_dates=dates, reference_note='SGP4 refined distance labels; not observed collisions or collision probabilities', scope='Historical epoch-based test on selected objects and detected usable encounters; not end-to-end screening recall')
    (dest / 'model_metrics.json').write_text(json.dumps(result, indent=2))
    (dest / 'classification_report.txt').write_text(report.to_string() + '\n\n' + comparison.to_string(index=False) + '\n')
    save_plots(actual, comparison, dest)
    print('\nCLASSIFICATION REPORT\n', report.to_string())
    print('\nBASELINE COMPARISON\n', comparison.to_string(index=False))
    print('\nMODEL METRICS\n', json.dumps(model, indent=2))
    print('Saved to:', dest)

def evaluation(batch_size=50000):
    summary = json.loads((OUT / 'prediction_summary.json').read_text())
    validation = json.loads((OUT / 'classification_summary.json').read_text())
    if summary['class_order'] != LEVELS or summary['model'] != 'physics_v2' or validation['balanced']:
        raise ValueError('Unexpected test configuration')
    dates = validation['dates']
    if len(dates) != 16 or len(set(dates)) != 16:
        raise ValueError('Expected 16 unique test windows')
    matrices = {k: np.zeros((3, 3), dtype=np.int64) for k in METHODS}
    daily = []
    columns = ['risk_label', 'ai_risk_label', 'coarse_distance_km', 'linear_miss_distance_km', 'min_separation_km', 'prediction_start', 'low_class_score', 'medium_class_score', 'high_class_score']
    for date in dates:
        daily_matrix = np.zeros((3, 3), dtype=np.int64)
        for df in pd.read_csv(OUT / 'predictions' / f'risk_predictions_{date}.csv', usecols=columns, chunksize=batch_size):
            reference_labels, predicted_labels, distances = validate_batch(df, date)
            for name, method_predictions in zip(METHODS, [np.zeros_like(reference_labels), labels(distances[:, 0]), labels(distances[:, 1]), predicted_labels]):
                np.add.at(matrices[name], (reference_labels, method_predictions), 1)
            np.add.at(daily_matrix, (reference_labels, predicted_labels), 1)
        daily.append(dict(date=date, **{k: v for k, v in metrics(daily_matrix).items() if k in ['records', 'accuracy', 'balanced_accuracy', 'macro_f1', 'high_false_positives', 'high_false_negatives']}, high_support=int(daily_matrix[2].sum())))
        print(date, 'evaluated', int(daily_matrix.sum()), flush=True)
    actual = matrices[METHODS[-1]]
    if actual.tolist() != summary['confusion_matrix'] or int(actual.sum()) != summary['records'] or actual.sum(axis=1).tolist() != [validation['validated'][k] for k in LEVELS]:
        raise ValueError('Evaluation totals mismatch')
    save_results(matrices, daily, dates, actual)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['testing'], default='testing')
    parser.add_argument('--batch-size', type=int, default=50000)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    evaluation(args.batch_size)
