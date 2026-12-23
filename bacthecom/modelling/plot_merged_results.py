#!/usr/bin/env python3
"""Aggregate completed full-data runs and create comparison figures."""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
PUBLICATION_DPI = 600


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def variant_from_run(run: str) -> str:
    match = re.search(r"__(calibrated|uncalibrated)$", run)
    return match.group(1) if match else "unknown"


def cohort_label(value: object) -> str:
    """Make pooled hospital-list cohorts readable in figure axis labels."""
    text = str(value)
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        parsed = None
    if isinstance(parsed, (list, tuple)):
        return "COHORT"
    return "ALL" if text.casefold() == "all" else text.upper()


def collect_runs(training_dir: Path) -> pd.DataFrame:
    rows = []
    for run_dir in sorted(p for p in training_dir.iterdir() if p.is_dir()):
        summary_path = run_dir / "summary.json"
        # Training writes metrics.json at the run root.  Keep the plots path
        # as a fallback for older runs that may have stored it there.
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.is_file():
            metrics_path = run_dir / "plots" / "metrics.json"
        if not (run_dir / "COMPLETE.json").is_file() or not summary_path.is_file() or not metrics_path.is_file():
            continue
        summary, document = read_json(summary_path), read_json(metrics_path)
        # Current metrics are partitioned by source; the training partition
        # is the out-of-fold source used for model comparison.
        metrics = document.get("metrics")
        if not isinstance(metrics, dict):
            metrics = document.get("training", {}).get("metrics", {})
        target_type = summary.get("target_type", "")
        primary_metric = "average_precision" if target_type == "binary" else "mae"
        score = metrics.get(primary_metric)
        if score is None or not np.isfinite(float(score)):
            continue
        cohort = str(summary.get("hospital", "all")).lower()
        rows.append({
            "target": summary.get("target", ""),
            "cohort": cohort,
            "cohort_label": cohort_label(cohort),
            "target_type": target_type,
            "algorithm": summary.get("algorithm", ""),
            "training_variant": variant_from_run(run_dir.name),
            "run": run_dir.name,
            "run_dir": str(run_dir),
            "evaluation_scope": document.get(
                "evaluation_scope", summary.get("evaluation_scope", "")
            ),
            "primary_metric": primary_metric,
            "primary_score": float(score),
            "average_precision": metrics.get("average_precision", np.nan),
            "roc_auc": metrics.get("roc_auc", np.nan),
            "f1": metrics.get("f1", np.nan),
            "brier_score": metrics.get("brier_score", np.nan),
            "n": metrics.get("n", np.nan),
        })
    frame = pd.DataFrame(rows)
    return frame


def add_ranks(frame: pd.DataFrame, report_dir: Path | None) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.copy()
    # Rank separately with the correct direction because binary AP is
    # maximized while continuous-target MAE is minimized.
    rank_values = []
    for _, group in result.groupby(["target", "cohort"], sort=False):
        ascending = group["primary_metric"].iloc[0] == "mae"
        rank_values.append(group["primary_score"].rank(ascending=ascending, method="min"))
    result["rank"] = pd.concat(rank_values).sort_index()
    result["is_best"] = result["rank"].eq(1)
    result["is_selected"] = False
    if report_dir is not None:
        selected_path = report_dir / "best_models" / "best_models.csv"
        if not selected_path.is_file():
            selected_path = report_dir / "best_models.csv"
        if selected_path.is_file():
            selected = pd.read_csv(selected_path)
            selected_runs = set(selected.get("run", pd.Series(dtype=str)).astype(str))
            result["is_selected"] = result["run"].isin(selected_runs)
        ranked_path = report_dir / "ranked_models" / "ranked_models.csv"
        if not ranked_path.is_file():
            ranked_path = report_dir / "ranked_models.csv"
        if ranked_path.is_file():
            ranked = pd.read_csv(ranked_path)
            metric_columns = [
                "fn", "fp", "tn", "tp", "fn_rate", "fp_rate", "sensitivity",
                "average_precision_oof", "roc_auc_oof", "brier_score_oof",
                "threshold_median", "oof_source",
            ]
            available = [column for column in metric_columns if column in ranked.columns]
            if available:
                result = result.merge(ranked[["run"] + available].drop_duplicates("run"), on="run", how="left")
    return result


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=PUBLICATION_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def performance_plot(frame: pd.DataFrame, out: Path) -> None:
    targets = list(frame["target"].drop_duplicates())
    if not targets:
        return
    fig, axes = plt.subplots(len(targets), 1, figsize=(13, max(5, 4.5 * len(targets))), squeeze=False)
    for axis, target in zip(axes.ravel(), targets):
        subset = frame.loc[frame["target"].eq(target)].copy()
        order = sorted(subset["cohort_label"].unique())
        sns.stripplot(data=subset, x="cohort_label", y="primary_score", hue="training_variant",
                      order=order, dodge=True, jitter=0.18, alpha=0.48, size=5,
                      palette={"uncalibrated": "#3976a8", "calibrated": "#c34b40", "unknown": "#777777"},
                      ax=axis)
        selected = subset.loc[subset["is_selected"]]
        if not selected.empty:
            sns.scatterplot(data=selected, x="cohort_label", y="primary_score", hue="training_variant",
                            order=order, style="training_variant", markers={"uncalibrated": "*", "calibrated": "D", "unknown": "X"},
                            s=150, edgecolor="black", linewidth=0.7, legend=False, ax=axis)
        metric = subset["primary_metric"].iloc[0]
        direction = "higher is better" if metric == "average_precision" else "lower is better"
        axis.set_title(f"{target} — {metric.replace('_', ' ').title()} ({direction})", loc="left", fontweight="bold")
        axis.set_xlabel("Cohort selection")
        axis.set_ylabel(metric.replace("_", " ").title())
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
        axis.legend(title="Training variant", frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.suptitle("Performance of completed full-data training runs", y=1.01, fontweight="bold")
    fig.tight_layout()
    save(fig, out / "performance_by_target_and_cohort.png")


def best_heatmaps(frame: pd.DataFrame, out: Path) -> None:
    panels = []
    for metric, subset in frame.groupby("primary_metric"):
        # Use the report's clinical operating-point selection when available;
        # fall back to the legacy metric rank for standalone use.
        selected = subset.loc[subset["is_selected"]].copy()
        best = selected if not selected.empty else subset.loc[subset["is_best"]].copy()
        if best.empty:
            continue
        pivot = best.assign(cohort_label=best["cohort_label"]).pivot_table(
            index="target", columns="cohort_label", values="primary_score", aggfunc="first"
        )
        panels.append((metric, pivot))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(max(8, 6 * len(panels)), 5), squeeze=False)
    for axis, (metric, pivot) in zip(axes.ravel(), panels):
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap="viridis_r" if metric == "mae" else "viridis",
                    linewidths=0.7, linecolor="white", cbar=False, ax=axis)
        axis.set_title(f"Best {metric.replace('_', ' ').title()} by target and cohort", fontweight="bold")
        axis.set_xlabel("Cohort selection")
        axis.set_ylabel("Target")
    fig.tight_layout()
    save(fig, out / "best_performance_heatmaps.png")


def calibration_plot(frame: pd.DataFrame, out: Path) -> None:
    subset = frame.loc[frame["target_type"].eq("binary") & frame["brier_score"].notna()].copy()
    if subset.empty:
        return
    fig, axis = plt.subplots(figsize=(13, max(5, 0.45 * subset["target"].nunique() + 3)))
    sns.boxplot(data=subset, x="target", y="brier_score", hue="training_variant", showfliers=False,
                palette={"uncalibrated": "#3976a8", "calibrated": "#c34b40", "unknown": "#777777"}, ax=axis)
    sns.stripplot(data=subset, x="target", y="brier_score", hue="training_variant", dodge=True,
                  palette={"uncalibrated": "#222222", "calibrated": "#222222", "unknown": "#222222"},
                  alpha=0.35, size=3, legend=False, ax=axis)
    axis.set(title="Calibration performance across completed runs", xlabel="Target", ylabel="Brier score (lower is better)")
    axis.tick_params(axis="x", rotation=25)
    axis.legend(title="Training variant", frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
    axis.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    save(fig, out / "calibration_performance.png")


def _safe_target_name(target: object) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(target)).strip("_") or "target"


def _split_run_label(run: object) -> str:
    """Keep long run labels readable while limiting them to two lines."""
    text = str(run)
    separators = [match.start() for match in re.finditer(r"__", text)]
    if not separators:
        return text
    midpoint = len(text) / 2
    split_at = min(separators, key=lambda position: abs(position - midpoint))
    return text[:split_at] + "\n" + text[split_at + 2:]


def _style_maps(subset: pd.DataFrame) -> tuple[dict[str, tuple[float, float, float]], dict[str, str]]:
    algorithms = sorted(subset["algorithm"].dropna().astype(str).unique())
    colors = dict(zip(algorithms, sns.color_palette("tab10", n_colors=max(1, len(algorithms)))))
    markers = {"uncalibrated": "o", "calibrated": "D", "unknown": "X"}
    return colors, markers


def _metric_grid(
    subset: pd.DataFrame,
    metrics: list[tuple[str, str]],
    output: Path,
    title: str,
    hospital: str | None = None,
) -> None:
    available = [(column, label) for column, label in metrics if column in subset.columns and subset[column].notna().any()]
    if not available:
        return
    columns = 2
    rows = int(np.ceil(len(available) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4.8 * rows), squeeze=False)
    colors, markers = _style_maps(subset)
    # A hospital-specific figure uses model/configuration on the x-axis.  The
    # combined figure keeps hospitals on the x-axis so it remains useful as a
    # quick overview.
    x_column = "algorithm" if hospital is not None else "cohort_label"
    x_label = "Model / training configuration" if hospital is not None else "Hospital / cohort"
    for axis, (column, label) in zip(axes.ravel(), available):
        data = subset.copy()
        data[column] = pd.to_numeric(data[column], errors="coerce")
        data = data.dropna(subset=[column])
        order = sorted(data[x_column].astype(str).unique())
        sns.stripplot(data=data, x=x_column, y=column, order=order, hue="algorithm",
                      palette=colors, dodge=False, jitter=0.18, alpha=0.58, size=5,
                      ax=axis)
        if axis.legend_ is not None:
            axis.legend_.remove()
        # Overlay the same observations with calibration encoded by marker
        # shape.  Color remains the model/configuration throughout.
        for algorithm in order if hospital is not None else sorted(data["algorithm"].unique()):
            for variant, marker in markers.items():
                points = data.loc[data["algorithm"].eq(algorithm) & data["training_variant"].eq(variant)]
                if points.empty:
                    continue
                x_values = points[x_column].astype(str).map({value: index for index, value in enumerate(order)})
                if hospital is None:
                    x_values = x_values + np.random.default_rng(42).uniform(-0.09, 0.09, len(points))
                axis.scatter(x_values, points[column], color=[colors[algorithm]], marker=marker,
                             s=42, alpha=0.9, edgecolor="black", linewidth=0.35)
        axis.set_title(label, loc="left", fontweight="bold")
        axis.set_xlabel(x_label)
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=90)
        axis.grid(axis="y", alpha=0.22)
        axis.set_axisbelow(True)
    # The error grid has an unused (2,2) panel: use it as an explicit legend.
    legend_axis = axes.ravel()[len(available)] if len(available) < len(axes.ravel()) else None
    if legend_axis is not None:
        legend_axis.axis("off")
        model_handles = [plt.Line2D([0], [0], marker="o", color="w", label=name,
                                    markerfacecolor=color, markeredgecolor="black", markersize=7)
                         for name, color in colors.items()]
        variant_handles = [plt.Line2D([0], [0], marker=marker, color="black", label=variant,
                                      linestyle="None", markersize=7)
                           for variant, marker in markers.items() if variant in subset["training_variant"].unique()]
        legend_axis.legend(handles=model_handles + variant_handles,
                           frameon=False,
                           loc="center", fontsize=9)
    else:
        fig.legend(handles=[plt.Line2D([0], [0], marker="o", color="w", label=name,
                                       markerfacecolor=color, markeredgecolor="black", markersize=7)
                            for name, color in colors.items()] +
                           [plt.Line2D([0], [0], marker=marker, color="black", label=variant,
                                       linestyle="None", markersize=7)
                            for variant, marker in markers.items() if variant in subset["training_variant"].unique()],
                   frameon=False,
                   loc="center right", bbox_to_anchor=(1.02, 0.5))
    for axis in axes.ravel()[len(available):]:
        axis.axis("off")
    fig.suptitle(title, y=1.01, fontweight="bold")
    fig.tight_layout()
    fig.subplots_adjust(right=0.82 if legend_axis is None else 0.98, hspace=0.4)
    save(fig, output)


def _rank_heatmap(subset: pd.DataFrame, output: Path, title: str) -> None:
    metrics = [
        ("average_precision_oof", "Average precision"),
        ("roc_auc_oof", "ROC-AUC"),
        ("f1", "F1"),
        ("brier_score_oof", "Brier score"),
    ]
    available = [(column, label) for column, label in metrics if column in subset and subset[column].notna().any()]
    if not available:
        return
    values = subset[["run", *[column for column, _ in available]]].copy().set_index("run")
    values = values.rename(columns=dict(available))
    display_values = values[[label for _, label in available]]
    # In the combined target heatmap, keep each hospital/cohort together and
    # insert one blank row between blocks. Hospital-specific heatmaps contain
    # only one block and therefore remain uninterrupted.
    original_runs = list(display_values.index)
    cohort_by_run = subset.set_index("run")["cohort_label"].reindex(original_runs)
    cohort_order = {"COHORT": 0, "HURS": 1, "HURYC": 2, "HUVH": 3, "HUVR": 4, "ALL": 5}
    cohorts = sorted(
        cohort_by_run.dropna().unique(),
        key=lambda cohort: (cohort_order.get(str(cohort).upper(), 99), str(cohort)),
    )
    ordered_runs = []
    for cohort_index, cohort in enumerate(cohorts):
        ordered_runs.extend(run for run in original_runs if cohort_by_run.loc[run] == cohort)
        if cohort_index < len(cohorts) - 1:
            ordered_runs.append(None)
    display_values = display_values.reindex(ordered_runs)
    display_values.index = ["" if run is None else _split_run_label(run) for run in ordered_runs]
    # Each metric is deliberately drawn in its own panel.  A single seaborn
    # heatmap normalizes the entire table with one vmin/vmax, which makes the
    # colors incomparable to the actual values when metrics have unrelated
    # ranges (for example AP versus Brier score).
    n_metrics = len(display_values.columns)
    fig, axes = plt.subplots(
        1, n_metrics,
        figsize=(max(11, 3.0 * n_metrics + 2.0), max(7, 0.22 * len(display_values) + 2.5)),
        squeeze=False,
        sharey=True,
    )
    axes = axes.ravel()
    for metric_index, (axis, metric_label) in enumerate(zip(axes, display_values.columns)):
        metric_values = pd.to_numeric(display_values[metric_label], errors="coerce")
        finite = metric_values[np.isfinite(metric_values)]
        vmin = float(finite.min())
        vmax = float(finite.max())
        # Normalize constant columns safely while retaining a useful color range.
        if vmin == vmax:
            padding = max(abs(vmin) * 0.05, 0.01)
            vmin -= padding
            vmax += padding
        norm = Normalize(vmin=vmin, vmax=vmax)
        metric_frame = metric_values.to_frame(metric_label)
        # Brier score is a loss: low values are good (blue) and high values
        # are bad (red). The other metrics retain the reversed direction.
        cmap = "coolwarm" if metric_label == "Brier score" else "coolwarm_r"
        sns.heatmap(
            metric_frame,
            cmap=cmap,
            norm=norm,
            annot=True,
            fmt=".3f",
            annot_kws={"fontweight": "bold"},
            linewidths=0.6,
            linecolor="white",
            cbar=False,
            ax=axis,
        )
        axis.set_title(metric_label, fontweight="bold", fontsize=10)
        axis.set_xlabel("")
        axis.set_ylabel("")
        axis.set_xticks([])
        axis.tick_params(axis="y", labelsize=8.5, labelleft=metric_index == 0)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    save(fig, output)


def aggregate_target_plots(frame: pd.DataFrame, output: Path) -> None:
    """Write cohort-comparison plots for every target across all full runs."""
    for target in frame["target"].drop_duplicates().tolist():
        subset = frame.loc[frame["target"].eq(target)].copy()
        target_dir = output / _safe_target_name(target)
        target_dir.mkdir(parents=True, exist_ok=True)
        if subset["target_type"].eq("binary").all():
            metrics = [
                ("average_precision_oof", "Nested OOF average precision"),
                ("roc_auc_oof", "Nested OOF ROC-AUC"),
                ("f1", "F1"),
                ("brier_score_oof", "Nested OOF Brier score (lower is better)"),
            ]
            errors = [
                ("fn_rate", "False-negative rate (lower is better)"),
                ("fp_rate", "False-positive rate (lower is better)"),
                ("sensitivity", "Sensitivity / recall"),
            ]
        else:
            metrics = [("primary_score", "Primary score"), ("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R²")]
            errors = []
        # Keep a combined overview at the historical filenames.
        _metric_grid(subset, metrics, target_dir / "metrics_by_cohort.png", f"{target} — model metrics by hospital/cohort")
        _metric_grid(subset, errors, target_dir / "error_rates_by_cohort.png", f"{target} — error rates by hospital/cohort")

        # COHORT is the explicit merged-hospital run (the pooled list of
        # hospitals) and should be reported like another hospital.  ALL is
        # the generic aggregate and remains excluded from this directory.
        hospitals = [value for value in sorted(subset["cohort_label"].unique())
                     if value != "ALL"]
        hospital_dir = target_dir / "by_hospital"
        for hospital in hospitals:
            hospital_subset = subset.loc[subset["cohort_label"].eq(hospital)].copy()
            hospital_dir.mkdir(parents=True, exist_ok=True)
            _metric_grid(hospital_subset, metrics, hospital_dir / f"metrics_by_cohort_{_safe_target_name(hospital)}.png",
                         f"{target} — model metrics — {hospital}", hospital=hospital)
            _metric_grid(hospital_subset, errors, hospital_dir / f"error_rates_by_cohort_{_safe_target_name(hospital)}.png",
                         f"{target} — error rates — {hospital}", hospital=hospital)
            _rank_heatmap(hospital_subset, hospital_dir / f"rank_heatmap_{_safe_target_name(hospital)}.png",
                          target)

        # The main heatmap is the complete target overview: include both
        # individual-hospital runs and pooled ALL/COHORT runs.  The
        # hospital-specific copies above remain filtered to one hospital.
        heatmap_subset = subset.copy()
        _rank_heatmap(heatmap_subset, target_dir / "rank_heatmap.png",
                      target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    training_dir = args.training_dir.resolve()
    output = (args.output or training_dir.parent / "02-results" / "ranked_models" / "aggregated_plots").resolve()
    output.mkdir(parents=True, exist_ok=True)
    frame = add_ranks(collect_runs(training_dir), args.report_dir.resolve() if args.report_dir else None)
    frame.to_csv(output / "merged_performance.csv", index=False)
    if frame.empty:
        print(f"No completed scored runs found under {training_dir}")
        return
    aggregate_target_plots(frame, output)
    print(f"Wrote merged plots for {len(frame)} completed runs to {output}")


if __name__ == "__main__":
    main()

