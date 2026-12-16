"""
Shared helper functions for comparing the models (feedforward network, FT-Transformer, LLM and
logistic regression).

Every model delivers the same two inputs: a predictions file (one row per participant: SEQN,
depressed, probability) and a file with its threshold, chosen on that model's own validation data
(highest F1). The functions below only use these files, so they work the same for every model,
and adding a model only takes one extra entry in the MODELS dictionary of the notebook.

The metrics are computed with compute_metrics() from training_utils.py, the same function the
networks use in their own notebooks, so the metrics are defined in exactly the same way for every model.

    load_inputs(models, split)                        every model's predictions, threshold and saved metrics
    select_common(predictions)                        the participants in every model's file, in one table
    metrics_table(compared, thresholds)               AUC, sensitivity, precision and F1 per model
    check_saved_metrics(predictions, thresholds, ...) recomputed metrics equal the saved metrics (val or test)
    bootstrap(compared, thresholds, n_draws, seed)    the metrics on resampled participants (paired)
    confidence_intervals(boot, point, level)          95% intervals per model and per difference
    plot_roc_pr(compared, thresholds, ...)            ROC and precision-recall curves, side by side
"""

import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from training_utils import compute_metrics   # the same metric function the networks use


# Which saved metrics in a model's _results.json belong to which prediction files
SAVED_METRICS_KEY = {"val": "validation_metrics", "test": "test_metrics"}
SPLIT_NAME = {"val": "validation", "test": "test"}


def load_inputs(models: dict, split: str = "val"):
    """Read every model's predictions and threshold file once.

    Args:
        models:  {model name: {"predictions": path to the predictions CSV,
                               "threshold":   path to the JSON file with "threshold"}}.
        split:   which data the prediction files contain: "val" (validation) or "test" (2013–2014).
                 Decides which saved metrics are read for the check in check_saved_metrics().
                 The threshold is the same either way: always the one chosen on validation.

    Returns:
        predictions:    {model name: table with SEQN, depressed, probability}.
        thresholds:     {model name: threshold chosen on that model's validation data}.
        saved_metrics:  {model name: the metrics of this split saved in its JSON file, or None if it has none
                         (the LLM's threshold file has no saved metrics)}.
    """
    assert split in SAVED_METRICS_KEY, f"split must be 'val' or 'test', not {split!r}"
    predictions, thresholds, saved_metrics = {}, {}, {}
    for name, files in models.items():
        predictions[name] = pd.read_csv(Path(files["predictions"]))
        with open(Path(files["threshold"])) as f:
            saved = json.load(f)
        thresholds[name] = saved["threshold"]
        saved_metrics[name] = saved.get(SAVED_METRICS_KEY[split])
    return predictions, thresholds, saved_metrics


def select_common(predictions: dict) -> pd.DataFrame:
    """The participants that are in every model's predictions, in one table.

    Args:
        predictions:  {model name: table with SEQN, depressed, probability}.

    Returns:
        One row per participant: SEQN, depressed, and one probability column per model (named after the model).
    """
    common = None
    for name, pred in predictions.items():
        table = pred[["SEQN", "depressed", "probability"]].dropna(subset=["probability"]).copy()  # usable predictions only
        table["SEQN"] = table["SEQN"].astype(int)                                                 # e.g. 69566.0 -> 69566
        assert table["SEQN"].is_unique, f"{name}: a SEQN occurs twice"

        # One probability column and one label column per model, e.g. "FT" and "depressed_FT"
        table = table.rename(columns={"probability": name, "depressed": f"depressed_{name}"})
        common = table if common is None else common.merge(table, on="SEQN", how="inner")       # keep people in both

    # The true label must be the same in every file
    label_cols = [f"depressed_{name}" for name in predictions]
    assert (common[label_cols].nunique(axis=1) == 1).all(), "the labels differ between the files"
    common["depressed"] = common[label_cols[0]].astype(int)

    return common[["SEQN", "depressed", *predictions]]


def metrics_table(compared: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """The four metrics for every model, each with its own threshold.

    Args:
        compared:    one row per participant: depressed + one probability column per model (from select_common()).
        thresholds:  {model name: threshold chosen on that model's validation data}.

    Returns:
        One row per model, with the columns AUC, sensitivity, precision and F1.
    """
    rows = {name: compute_metrics(compared["depressed"], compared[name], thresholds[name])
            for name in thresholds}
    return pd.DataFrame(rows).T


def check_saved_metrics(predictions: dict, thresholds: dict, saved_metrics: dict, compared: pd.DataFrame,
                        split: str = "val") -> None:
    """Check that the metrics on a model's whole predictions file equal the metrics it saved for that split.

    If they do, the predictions, the threshold and compute_metrics() are used correctly. Models without
    saved metrics (the LLM) are skipped.

    AUC must be exactly equal. Sensitivity, precision and F1 may only differ if a participant lies (almost)
    exactly at the threshold: the threshold is one participant's probability, and tiny rounding differences
    (e.g. predictions recomputed on a CPU, threshold chosen on a GPU) can put that participant just on the
    other side. The check then reports that participant, and whether they are among the compared participants.

    Args:
        predictions:    {model name: table with SEQN, depressed, probability} (from load_inputs()).
        thresholds:     {model name: threshold} (from load_inputs()).
        saved_metrics:  {model name: saved metrics of this split, or None} (from load_inputs()).
        compared:       the compared participants (from select_common()).
        split:          "val" or "test": the same split as given to load_inputs() (only used in the messages).
    """
    split_name = SPLIT_NAME[split]
    for name, saved in saved_metrics.items():
        if saved is None:
            print(f"{name}: no saved {split_name} metrics, not checked")
            continue
        pred = predictions[name]
        recomputed = compute_metrics(pred["depressed"], pred["probability"], thresholds[name])

        assert abs(recomputed["AUC"] - saved["AUC"]) < 1e-6, \
            f"{name}: AUC {recomputed['AUC']} differs from saved {split_name} AUC {saved['AUC']}"
        if all(abs(recomputed[m] - saved[m]) < 1e-6 for m in saved):
            print(f"{name}: metrics on all {len(pred):,} participants equal the saved {split_name} metrics")
        else:
            at_threshold = pred[(pred["probability"] - thresholds[name]).abs() < 1e-6]
            assert len(at_threshold) > 0, f"{name}: recomputed {recomputed} differ from saved {split_name} {saved}"
            print(f"{name}: AUC equals the saved {split_name} AUC; sensitivity, precision and F1 differ slightly, "
                  f"because {len(at_threshold)} participant(s) lie at the threshold "
                  f"(SEQN {', '.join(map(str, at_threshold['SEQN']))}; rounding). "
                  f"In the compared sample: {at_threshold['SEQN'].isin(compared['SEQN']).sum()}")


def bootstrap(compared: pd.DataFrame, thresholds: dict, n_draws: int = 2000, seed: int = 0) -> pd.DataFrame:
    """The four metrics of every model on n_draws bootstrap samples (the same samples for every model).

    Args:
        compared:    one row per participant: depressed + one probability column per model (from select_common()).
        thresholds:  {model name: threshold chosen on that model's validation data}.
        n_draws:     how many bootstrap samples to draw.
        seed:        fixes the draws, so the result is reproducible.

    Returns:
        One row per draw and model: draw, model, AUC, sensitivity, precision, F1.
    """
    rng = np.random.default_rng(seed)
    n = len(compared)
    tables, skipped = [], 0
    for draw in range(n_draws):
        sample = compared.iloc[rng.integers(0, n, size=n)]   # n participants, drawn with replacement
        if sample["depressed"].nunique() < 2:                 # no depressed (or no non-depressed) people: no AUC
            skipped += 1
            continue
        table = metrics_table(sample, thresholds).rename_axis("model").reset_index()
        table.insert(0, "draw", draw)
        tables.append(table)
    if skipped:
        print(f"Skipped {skipped} draw(s) with only one class")
    return pd.concat(tables, ignore_index=True)


def confidence_intervals(boot: pd.DataFrame, point: pd.DataFrame, level: float = 0.95):
    """95% intervals per model and per difference between two models.

    Args:
        boot:   the output of bootstrap().
        point:  the metrics on the actual sample (the output of metrics_table()).
        level:  the confidence level.

    Returns:
        per_model:  one row per model, each metric as "value (lower–upper)".
        per_pair:   one row per pair of models, each difference as "value (lower to upper)", with "*" if the
                    interval does not include 0.
    """
    low, high = (1 - level) / 2, 1 - (1 - level) / 2
    metrics = list(point.columns)
    wide = boot.pivot(index="draw", columns="model")   # one row per draw; columns (metric, model)

    # Per model: the value on the actual sample, with the middle 95% of the bootstrap values
    per_model = {}
    for model in point.index:
        per_model[model] = {}
        for m in metrics:
            values = wide[(m, model)]
            per_model[model][m] = (f"{point.loc[model, m]:.3f} "
                                   f"({values.quantile(low):.3f}–{values.quantile(high):.3f})")

    # Per pair of models (e.g. FT − LLM): the difference within every draw
    per_pair = {}
    for a, b in combinations(point.index, 2):
        per_pair[f"{a} − {b}"] = {}
        for m in metrics:
            difference = wide[(m, a)] - wide[(m, b)]
            lower, upper = difference.quantile(low), difference.quantile(high)
            per_pair[f"{a} − {b}"][m] = (f"{point.loc[a, m] - point.loc[b, m]:+.3f} ({lower:+.3f} to {upper:+.3f})"
                                         + ("" if lower <= 0 <= upper else " *"))

    return pd.DataFrame(per_model).T, pd.DataFrame(per_pair).T


# Fixed colour and line style per model, so a model looks the same in every figure (the colour follows the
# model, not its position). Colours: the first four slots of a colour-blind-checked categorical palette.
# Each model also has its own line style, so the curves can be told apart without colour (e.g. in print).
MODEL_STYLES = {
    "FF":  {"color": "#257de0", "linestyle": "-"},     # blue, solid
    "FT":  {"color": "#f47230", "linestyle": "--"},    # orange, dashed
    "LLM": {"color": "#00b894", "linestyle": "-."},    # aqua, dash-dot
    "LR":  {"color": "#f2a600", "linestyle": ":"},     # yellow, dotted
}
_EXTRA_STYLES = [{"color": "#ee7fac", "linestyle": "-"}, {"color": "#008a17", "linestyle": "--"}]   # other models

_INK, _INK_SECONDARY, _GRID, _AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def plot_roc_pr(compared: pd.DataFrame, thresholds: dict, title: str = None, save_path=None):
    """ROC curve (left) and precision-recall curve (right) for every model, in one figure.

    Both panels use the same participants (the compared participants from select_common()), so the curves
    belong exactly to the metrics in metrics_table(). Each model's own threshold is marked as a dot on its
    curves: the yes/no decision behind its sensitivity, precision and F1. A participant counts as flagged if
    their probability is at least the threshold, as in compute_metrics().

    Args:
        compared:    one row per participant: depressed + one probability column per model (from select_common()).
        thresholds:  {model name: threshold chosen on that model's validation data}.
        title:       figure title; say which data it shows (e.g. validation or test set).
        save_path:   if given, the figure is also saved there (e.g. as .png), for the report.

    Returns:
        The matplotlib figure.
    """
    y = compared["depressed"].to_numpy()
    share_depressed = y.mean()

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.6))

    for i, name in enumerate(thresholds):
        style = MODEL_STYLES.get(name, _EXTRA_STYLES[i % len(_EXTRA_STYLES)])
        p = compared[name].to_numpy()

        # The yes/no decision at the model's own threshold (as in compute_metrics)
        flagged = p >= thresholds[name]
        sensitivity = (flagged & (y == 1)).sum() / (y == 1).sum()
        false_positive_rate = (flagged & (y == 0)).sum() / (y == 0).sum()
        precision = (flagged & (y == 1)).sum() / max(flagged.sum(), 1)

        # Left: ROC curve (sensitivity against 1 - specificity) and its AUC
        fpr, tpr, _ = roc_curve(y, p)
        ax_roc.plot(fpr, tpr, lw=2, **style, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        ax_roc.plot(false_positive_rate, sensitivity, "o", ms=8, color=style["color"],
                    markeredgecolor="white", markeredgewidth=2, zorder=3)

        # Right: precision-recall curve and its average precision (the area under it)
        prec, rec, _ = precision_recall_curve(y, p)
        ax_pr.plot(rec, prec, lw=2, **style, label=f"{name} (AP {average_precision_score(y, p):.3f})",
                   drawstyle="steps-post")
        ax_pr.plot(sensitivity, precision, "o", ms=8, color=style["color"],
                   markeredgecolor="white", markeredgewidth=2, zorder=3)

    # Random guessing: the diagonal (ROC), and the share of depressed participants (precision-recall)
    ax_roc.plot([0, 1], [0, 1], color=_AXIS, lw=1, linestyle="--", label="Random guessing")
    ax_pr.axhline(share_depressed, color=_AXIS, lw=1, linestyle="--",
                  label=f"Random guessing ({share_depressed:.1%})")

    ax_roc.set(xlabel="1 − specificity (false positive rate)", ylabel="Sensitivity (true positive rate)",
               title="ROC curve")
    ax_pr.set(xlabel="Sensitivity (recall)", ylabel="Precision", title="Precision–recall curve")

    for ax in (ax_roc, ax_pr):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(color=_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(_AXIS)
        ax.tick_params(colors=_INK_SECONDARY, labelsize=9)
        ax.xaxis.label.set_color(_INK_SECONDARY)
        ax.yaxis.label.set_color(_INK_SECONDARY)
        ax.title.set_color(_INK)
        # ROC: the empty lower right; precision-recall: the empty upper right (above the curves)
        ax.legend(loc="lower right" if ax is ax_roc else "upper right", fontsize=9, frameon=False,
                  labelcolor=_INK, handlelength=3)

    n, n_dep = len(y), int(y.sum())
    fig.suptitle(title or "ROC and precision–recall curves", color=_INK, fontsize=12)
    fig.text(0.5, 0.01, f"{n:,} participants, of whom {n_dep} depressed. Dots: each model's own threshold "
             "(chosen on its validation data).", ha="center", color=_INK_SECONDARY, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))

    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
