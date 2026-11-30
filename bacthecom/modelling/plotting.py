"""Plots for feature elimination and hyperparameter-search reports."""
from __future__ import annotations


def plot_rfecv_history(history, output):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([item["n_features"] for item in history],
            [item["mean_score"] for item in history], marker="o")
    ax.set(xlabel="Selected features", ylabel=history[0]["metric"]["name"],
           title="Grouped RFECV")
    ax.invert_xaxis()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_optuna_history(study, output):
    import matplotlib.pyplot as plt

    completed = [trial for trial in study.trials if trial.value is not None]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if completed:
        trials = [trial.number + 1 for trial in completed]
        values = [trial.value for trial in completed]
        ax.scatter(trials, values, alpha=.7, label="Trial score")
        best = []
        current = float("-inf")
        for value in values:
            current = max(current, value)
            best.append(current)
        ax.step(trials, best, where="post", color="#b33b3b", label="Best so far")
        ax.legend()
    ax.set(xlabel="Optuna trial", ylabel="Grouped CV score", title="Hyperparameter search")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)

