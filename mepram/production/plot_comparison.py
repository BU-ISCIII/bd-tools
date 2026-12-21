"""Plot full-feature versus top-20-union production comparisons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = (
    'average_precision', 'roc_auc', 'f1_macro', 'precision_macro',
    'recall_macro', 'precision_class_1', 'recall_class_1', 'accuracy',
)
METRIC_LABELS = {
    'average_precision': 'Average precision',
    'roc_auc': 'ROC AUC',
    'f1_macro': 'Macro F1',
    'precision_macro': 'Macro precision',
    'recall_macro': 'Macro recall',
    'precision_class_1': 'Positive precision',
    'recall_class_1': 'Positive recall',
    'accuracy': 'Accuracy',
}
SCOPE_LABELS = {
    'sepsis': 'Sepsis',
    'etiology_subtype': 'GNB vs non-GNB',
    'infection_gate': 'Infection gate',
    'resistance_cascade_full': 'Cefalosporin resistance',
}
# Keep the three model modules visually coherent: sepsis, etiology, and the
# adjacent infection-gate → cefalosporin-resistance cascade.
SCOPE_ORDER = ('sepsis', 'etiology_subtype', 'infection_gate', 'resistance_cascade_full')


def _save(fig: plt.Figure, path: Path, dpi: int) -> list[str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix in ('.png', '.pdf'):
        target = path.with_suffix(suffix)
        fig.savefig(target, dpi=dpi if suffix == '.png' else None,
                    bbox_inches='tight')
        outputs.append(str(target))
    plt.close(fig)
    return outputs


def _load_primary(comparison: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = json.loads(comparison.read_text())
    rows = [row for row in data.get('metrics', [])
            if row.get('comparison_class') == 'primary'
            and row.get('scope') in SCOPE_LABELS
            and row.get('metric') in METRICS]
    if not rows:
        raise ValueError('No primary comparison metrics found in ' + str(comparison))
    metrics = pd.DataFrame(rows)
    metrics['scope'] = pd.Categorical(metrics['scope'], categories=SCOPE_ORDER, ordered=True)
    metrics['metric'] = pd.Categorical(metrics['metric'], categories=METRICS, ordered=True)
    metrics = metrics.sort_values(['scope', 'metric'])
    return data, metrics


def delta_heatmap(metrics: pd.DataFrame, output: Path, dpi: int) -> list[str]:
    table = metrics.pivot(index='scope', columns='metric', values='delta')
    table = table.reindex(index=SCOPE_ORDER, columns=METRICS)
    values = table.to_numpy(dtype=float)
    maximum = max(float(np.nanmax(np.abs(values))), 0.001)
    fig, ax = plt.subplots(figsize=(15, 5.2))
    image = ax.imshow(values, cmap='RdYlGn', vmin=-maximum, vmax=maximum, aspect='auto')
    ax.set_xticks(range(len(METRICS)), [METRIC_LABELS[m] for m in METRICS], rotation=35, ha='right', fontsize=14)
    ax.set_yticks(range(len(SCOPE_ORDER)), [SCOPE_LABELS[s] for s in SCOPE_ORDER], fontsize=14)
    ax.set_title('')
    ax.set_xlabel('')
    ax.set_ylabel('')
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            if np.isfinite(value):
                color = 'white' if abs(value) > maximum * .52 else '#243247'
                ax.text(col, row, f'{value:+.3f}', ha='center', va='center',
                        color=color, fontsize=12, fontweight='bold')
    colorbar = fig.colorbar(image, ax=ax, pad=.02)
    colorbar.set_label('Delta (production − full-feature)')
    fig.tight_layout()
    return _save(fig, output / 'primary_delta_heatmap', dpi)


def metric_bars(metrics: pd.DataFrame, output: Path, dpi: int) -> list[str]:
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharey=False)
    baseline_color, production_color = '#6B7280', '#1565C0'
    x = np.arange(len(SCOPE_ORDER))
    width = .36
    for ax, metric in zip(axes.flat, METRICS):
        subset = metrics[metrics['metric'] == metric].set_index('scope').reindex(SCOPE_ORDER)
        original = subset['original'].to_numpy(dtype=float)
        production = subset['production'].to_numpy(dtype=float)
        ax.bar(x - width / 2, original, width, label='Full-feature', color=baseline_color)
        ax.bar(x + width / 2, production, width, label='Top-20 union', color=production_color)
        ax.set_title(METRIC_LABELS[metric])
        ax.set_xticks(x, [SCOPE_LABELS[s] for s in SCOPE_ORDER], rotation=35, ha='right')
        ax.set_ylim(0, min(1.05, max(1.0, np.nanmax([original, production]) * 1.16)))
        ax.grid(axis='y', color='#D9E1EA', linewidth=.7)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel('Score')
    axes[1, 0].set_ylabel('Score')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, frameon=False,
               bbox_to_anchor=(.5, 1.02))
    fig.suptitle('Full-feature versus top-20-union production models', y=1.07, fontsize=14,
                 fontweight='semibold')
    fig.tight_layout()
    return _save(fig, output / 'primary_metric_bars', dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--comparison', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    _, metrics = _load_primary(args.comparison)
    written = delta_heatmap(metrics, args.output_dir, args.dpi)
    written += metric_bars(metrics, args.output_dir, args.dpi)
    for path in written:
        print('Saved comparison plot: ' + path)


if __name__ == '__main__':
    main()
