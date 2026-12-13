"""
Permutation SHAP for both our networks (feedforward replication and FT-Transformer),
and functions to compare the two models' explanations.

No preprocessing happens here. The functions take the preprocessed inputs exactly as each
model receives them, plus the name of every input column. Columns are grouped into the
original NHANES variables by name (e.g. BMXBMI + BMXBMI_missing, or DMDEDUC2_1 + DMDEDUC2_2
for one-hot columns), so both models get one SHAP value per original variable (145),
whatever their input layout.

Computing SHAP values
    run_permutation_shap(model, explain, background, column_names, variables, out_dir, ...)
    save_explanation(explanation, ids, path) / load_explanation(path)

Comparing two models (both explanations on the SAME participants)
    top_variables_table(shap_a, shap_b)          the most important variables of each model
    plot_beeswarm_pair(shap_a, shap_b)           main figure: which variables, which direction
    ranking_agreement(shap_a, shap_b)            Spearman rank correlation + top-k overlap
    stability_check(explanation)                 is the ranking stable with fewer participants?
    compare_interaction_strength(shap_a, shap_b) does one model use interactions more?
    plot_strongest_interaction(shap_a, shap_b)   optional illustration of the strongest pair

Output scale: logits (the raw model output, before the sigmoid), for both models.
base value + sum of SHAP values = the model's logit for that participant.
"""

import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

Arrays = Dict[str, Union[np.ndarray, torch.Tensor]]


# =============================================================================
# 1. Which column belongs to which variable
# =============================================================================
def _to_numpy(a) -> np.ndarray:
    """Tensors (possibly on the GPU) -> NumPy; NumPy arrays and DataFrames pass through."""
    return a.detach().cpu().numpy() if torch.is_tensor(a) else np.asarray(a)


def make_column_groups(column_names: Dict[str, List[str]], variables: Sequence[str]) -> Dict[str, np.ndarray]:
    """For every column of every input: the position (in `variables`) of the variable it belongs to.

    A column belongs to a variable if its name IS the variable's name, or starts with the
    variable's name followed by "_" (e.g. "BMXBMI_missing" or "DMDEDUC2_3" -> "DMDEDUC2").
    If several variables match, the longest name wins.

    Raises an error if a column matches no variable, or if a variable has no column, so a
    mismatch between the model's inputs and the variable list is never silent.
    """
    variables = list(variables)
    by_length = sorted(variables, key=len, reverse=True)       # longest names first
    position = {v: i for i, v in enumerate(variables)}

    groups, unmatched, used = {}, [], set()
    for key, names in column_names.items():
        idx = []
        for col in names:
            var = next((v for v in by_length if col == v or col.startswith(v + "_")), None)
            if var is None:
                unmatched.append(col)
                idx.append(-1)
            else:
                idx.append(position[var])
                used.add(var)
        groups[key] = np.array(idx)

    if unmatched:
        raise ValueError(f"{len(unmatched)} column(s) match no variable: {unmatched[:10]}")
    missing = [v for v in variables if v not in used]
    if missing:
        raise ValueError(f"{len(missing)} variable(s) have no input column: {missing[:10]}")
    return groups


def _fingerprint(model: torch.nn.Module) -> float:
    """One number that changes whenever the model's weights change (used when resuming)."""
    with torch.no_grad():
        return float(sum(p.double().abs().sum().item() for p in model.parameters()))


# =============================================================================
# 2. Computing SHAP values
# =============================================================================
def run_permutation_shap(
    model: torch.nn.Module,
    explain: Arrays,
    background: Arrays,
    column_names: Dict[str, List[str]],
    variables: Sequence[str],
    out_dir: Union[str, Path],
    forward: Optional[Callable] = None,
    ids: Optional[np.ndarray] = None,
    display_data: Optional[pd.DataFrame] = None,
    chunk_size: int = 50,
    max_evals: int = 500,
    seed: int = 0,
    batch_rows: int = 512,
    device: Optional[torch.device] = None,
) -> shap.Explanation:
    """Permutation SHAP values (logit scale), one per original variable, for any model input layout.

    Args:
        model:         the trained network (FT-Transformer or feedforward).
        explain:       preprocessed inputs of the participants to explain, as the model gets them,
                       e.g. {"x_cont": ..., "x_cat": ...} (FT) or {"x": ...} (feedforward).
                       NumPy arrays or tensors; only the input keys, no "y".
        background:    preprocessed inputs of the background participants (same keys).
                       Use the same participants for both models.
        column_names:  the name of every column of every input (same keys), in the model's order.
        variables:     the original variables (e.g. the 145 NHANES variables). Every column is
                       assigned to one of them by name (see make_column_groups). The SHAP values
                       come out in this order, so pass the same list for both models.
        out_dir:       folder for the saved chunks, one per model (e.g. "shap_ffn" / "shap_ft").
        forward:       how to call the model with a dict of tensors. Default:
                       {"x_cont", "x_cat"} -> model(x_cont, x_cat); a single key -> model(x).
        ids:           participant IDs (SEQN) of the explained rows; checked when resuming.
        display_data:  optional table with one column per variable, one row per explained
                       participant (same order), used for plot colours and the interaction test.
                       Pass the raw, unimputed values, so missing values stay visible as NaN.
                       Default: each variable's first preprocessed column.
        chunk_size:    participants per saved chunk; an interrupted run resumes from the last chunk.
        max_evals:     model calls per participant; at least 2 x n_variables + 1 (291 for 145).
        seed:          fixes the random variable orders, so results are reproducible.
        batch_rows:    rows per forward pass; lower it if the GPU runs out of memory.
        device:        defaults to the device the model is on.

    Returns:
        shap.Explanation with .values (participants x variables), .base_values, .data and
        .feature_names (= variables). Works with shap.plots.bar / beeswarm / scatter.
    """
    keys = list(column_names)
    if set(explain) != set(keys) or set(background) != set(keys):
        raise ValueError(f"explain, background and column_names must have the same keys: {keys}")

    # --- Variables (groups of columns) ---------------------------------------------
    variables = list(variables)
    col_to_var = make_column_groups(column_names, variables)
    n_vars, n_exp = len(variables), len(_to_numpy(explain[keys[0]]))
    if max_evals < 2 * n_vars + 1:
        raise ValueError(f"max_evals must be at least {2 * n_vars + 1} for {n_vars} variables.")

    # --- Lookup table: explained rows first, then background rows --------------------
    table = {}
    for key in keys:
        e, b = _to_numpy(explain[key]), _to_numpy(background[key])
        if e.shape[1] != len(column_names[key]) or b.shape[1] != len(column_names[key]):
            raise ValueError(f"'{key}' has {e.shape[1]} columns but {len(column_names[key])} names.")
        table[key] = np.concatenate([e, b])
    n_bg = len(table[keys[0]]) - n_exp

    # What SHAP sees: for every variable, the row number it is taken from
    X_exp = np.repeat(np.arange(n_exp, dtype=np.float64)[:, None], n_vars, axis=1)
    X_bg = np.repeat(np.arange(n_exp, n_exp + n_bg, dtype=np.float64)[:, None], n_vars, axis=1)

    # --- Model call -----------------------------------------------------------------
    model.eval()                                    # dropout off
    device = device or next(model.parameters()).device
    if forward is None:
        if set(keys) == {"x_cont", "x_cat"}:
            forward = lambda t: model(t["x_cont"], t["x_cat"])     # FT-Transformer
        elif len(keys) == 1:
            forward = lambda t: model(t[keys[0]])                  # feedforward: one flat input
        else:
            raise ValueError("Pass forward=... to say how the model takes these inputs.")

    @torch.inference_mode()                          # prediction only: no gradients
    def predict(Z: np.ndarray) -> np.ndarray:
        rows = np.rint(Z).astype(np.int64)           # row numbers (whole numbers; rint is a safeguard)
        logits = []
        for start in range(0, len(rows), batch_rows):   # batches keep large SHAP calls in memory
            r = rows[start:start + batch_rows]
            # Assemble preprocessed inputs: each column comes from its variable's source row
            batch = {}
            for key in keys:
                cols = np.arange(table[key].shape[1])
                batch[key] = torch.as_tensor(table[key][r[:, col_to_var[key]], cols], device=device)
            logits.append(forward(batch).reshape(-1).float().cpu())
        return torch.cat(logits).numpy().astype(np.float64)

    masker = shap.maskers.Independent(X_bg, max_samples=n_bg)    # use every background row

    # --- Explain in chunks, saved to disk (resume after a Colab disconnect) ----------
    ids = np.arange(n_exp) if ids is None else np.asarray(ids)
    if len(ids) != n_exp:
        raise ValueError(f"ids has {len(ids)} entries, but {n_exp} participants are explained.")
    fingerprint = _fingerprint(model)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_chunks = int(np.ceil(n_exp / chunk_size))
    n_cols = sum(len(c) for c in column_names.values())
    print(f"{n_exp} participants, {n_bg} background rows, {n_vars} variables "
          f"({n_cols} model columns), {n_chunks} chunks of {chunk_size} -> {out_dir}")

    values, base_values = [], []
    start_all = time.perf_counter()
    for i in range(n_chunks):
        sl = slice(i * chunk_size, (i + 1) * chunk_size)
        path = out_dir / f"chunk_{i:03d}.npz"

        if path.exists():                               # done in an earlier run
            saved = np.load(path)
            if not np.array_equal(saved["ids"], ids[sl]):
                raise ValueError(f"{path} belongs to different participants. Use a new out_dir "
                                 "or delete the old chunks.")
            if not np.isclose(float(saved["fingerprint"]), fingerprint, rtol=1e-6):
                raise ValueError(f"{path} was computed with a different model (weights changed). "
                                 "Use a new out_dir or delete the old chunks.")
            print(f"  chunk {i + 1}/{n_chunks}: loaded from disk")
        else:
            start = time.perf_counter()
            # A fresh explainer with its own seed per chunk: same result in one go or after resuming
            explainer = shap.PermutationExplainer(predict, masker, seed=seed + i)
            expl = explainer(X_exp[sl], max_evals=max_evals, silent=True)
            np.savez(path, values=expl.values, base_values=expl.base_values, ids=ids[sl],
                     fingerprint=fingerprint)
            saved = np.load(path)
            print(f"  chunk {i + 1}/{n_chunks}: {time.perf_counter() - start:.0f} s")

        values.append(saved["values"])
        base_values.append(saved["base_values"])

    values = np.concatenate(values)
    base_values = np.concatenate(base_values).reshape(-1)
    print(f"Total: {(time.perf_counter() - start_all) / 60:.1f} min")

    # --- Check: base value + sum of SHAP values should equal the model's logit -------
    gap = np.abs(base_values + values.sum(axis=1) - predict(X_exp)).max()
    print(f"Additivity check: largest gap = {gap:.2e} (should be close to 0)")

    # --- Values for plot colours ----------------------------------------------------
    if display_data is not None:
        if len(display_data) != n_exp:
            raise ValueError("display_data must have one row per explained participant.")
        data = display_data[variables].to_numpy(dtype=np.float64)
    else:                                               # each variable's first column
        data = np.empty((n_exp, n_vars))
        for key in reversed(keys):                      # reversed: earlier keys win
            for j in reversed(range(len(column_names[key]))):
                data[:, col_to_var[key][j]] = table[key][:n_exp, j]

    return shap.Explanation(values=values, base_values=base_values,
                            data=data, feature_names=variables)


def save_explanation(explanation: shap.Explanation, ids: np.ndarray, path: Union[str, Path],
                     model: Optional[torch.nn.Module] = None) -> None:
    """Save SHAP results (and the participant IDs) so later sections can rerun without recomputing.

    Pass the model to store its fingerprint: load_explanation() can then refuse results that were
    computed with different weights (e.g. after retraining).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, values=explanation.values, base_values=explanation.base_values,
             data=explanation.data, feature_names=np.array(explanation.feature_names),
             ids=np.asarray(ids),
             fingerprint=np.nan if model is None else _fingerprint(model))


def load_explanation(path: Union[str, Path],
                     model: Optional[torch.nn.Module] = None) -> Tuple[shap.Explanation, np.ndarray]:
    """Load SHAP results saved by save_explanation(). Returns (explanation, ids).

    If a model is passed and a fingerprint was saved, checks that the results belong to this model.
    """
    saved = np.load(path, allow_pickle=False)
    stored = float(saved["fingerprint"]) if "fingerprint" in saved.files else np.nan
    if model is not None and not np.isnan(stored) and not np.isclose(stored, _fingerprint(model), rtol=1e-6):
        raise ValueError(f"{path} was computed with a different model (weights changed). "
                         "Delete it (and its chunk folder) to recompute.")
    explanation = shap.Explanation(values=saved["values"], base_values=saved["base_values"],
                                   data=saved["data"], feature_names=list(saved["feature_names"]))
    return explanation, saved["ids"]


def check_same_participants(ids_a: np.ndarray, ids_b: np.ndarray) -> None:
    """Both explanations must cover the same participants, in the same order."""
    if not np.array_equal(np.asarray(ids_a), np.asarray(ids_b)):
        raise ValueError("The two explanations cover different participants (or a different order).")


# =============================================================================
# 3. Helpers for the comparison
# =============================================================================
def _check_pair(shap_a: shap.Explanation, shap_b: shap.Explanation) -> None:
    """Both explanations must cover the same number of participants and the same variables."""
    if shap_a.values.shape[0] != shap_b.values.shape[0]:
        raise ValueError("The two explanations have a different number of participants.")
    if set(shap_a.feature_names) != set(shap_b.feature_names):
        raise ValueError("The two explanations have different variables.")


def _subset(expl: shap.Explanation, variables: Sequence[str]) -> shap.Explanation:
    """The same explanation, with only these variables, in this order."""
    idx = [list(expl.feature_names).index(v) for v in variables]
    return shap.Explanation(values=expl.values[:, idx], base_values=expl.base_values,
                            data=expl.data[:, idx], feature_names=list(variables))


def importance_share(expl: shap.Explanation) -> pd.Series:
    """Mean |SHAP| per variable as a share of the model's total (sums to 1), largest first.

    Shares make two models comparable even if one has larger logits overall.
    """
    imp = pd.Series(np.abs(expl.values).mean(axis=0), index=expl.feature_names)
    return (imp / imp.sum()).sort_values(ascending=False)


def _bin_codes(x: np.ndarray, n_bins: int, max_categories: int = 12) -> np.ndarray:
    """Group participants with (about) the same value of one variable.

    Missing (NaN) gets its own group. Variables with few distinct values (categorical)
    get one group per value; others are cut into n_bins groups of equal size.
    """
    x = np.asarray(x, dtype=np.float64)
    codes = np.full(len(x), -1, dtype=np.int64)
    observed = ~np.isnan(x)
    unique = np.unique(x[observed])
    if len(unique) <= max_categories:
        codes[observed] = np.searchsorted(unique, x[observed])
    else:
        codes[observed] = pd.qcut(x[observed], q=n_bins, labels=False, duplicates="drop")
    codes[~observed] = codes.max() + 1 if observed.any() else 0     # missing = its own group
    return codes


def _explained_share(y: np.ndarray, codes: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    """Share of the variance of y explained by the group means (R² of a 'one mean per group' model)."""
    w = np.ones(len(y)) if weights is None else weights
    total = np.sum(w * (y - np.average(y, weights=w)) ** 2)
    if total <= 0:
        return np.nan
    group_w = np.bincount(codes, weights=w)
    group_mean = np.bincount(codes, weights=w * y) / np.maximum(group_w, 1e-12)
    within = np.sum(w * (y - group_mean[codes]) ** 2)
    return 1.0 - within / total


def _warn_if_no_missing(expl: shap.Explanation) -> None:
    if not np.isnan(np.asarray(expl.data, dtype=np.float64)).any():
        print("Note: no missing values in .data. Pass display_data=raw[...] to run_permutation_shap, "
              "otherwise imputed values are grouped with real ones and look like interactions.")


# =============================================================================
# 4. Which variables matter most?
# =============================================================================
def top_variables_table(
    shap_a: shap.Explanation,
    shap_b: shap.Explanation,
    names: Tuple[str, str] = ("Feedforward", "FT-Transformer"),
    k: int = 15,
    labels: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """The top-k variables of each model side by side, with their importance share.

    Args:
        labels: optional {variable code: readable description}, e.g. from the metadata files.
    """
    _check_pair(shap_a, shap_b)
    table = {}
    for name, expl in zip(names, (shap_a, shap_b)):
        share = importance_share(expl).head(k)
        table[f"{name}: variable"] = share.index
        if labels is not None:
            table[f"{name}: description"] = [labels.get(v, "") for v in share.index]
        table[f"{name}: share"] = share.to_numpy().round(3)
    out = pd.DataFrame(table)
    out.index = np.arange(1, len(out) + 1)
    out.index.name = "rank"
    return out


def plot_beeswarm_pair(
    shap_a: shap.Explanation,
    shap_b: shap.Explanation,
    names: Tuple[str, str] = ("Feedforward network", "FT-Transformer"),
    n_vars: int = 15,
    variables: Optional[Sequence[str]] = None,
    same_x_axis: bool = True,
    save_path: Optional[str] = None,
):
    """Two beeswarm plots side by side, with the same variables in the same order.

    Args:
        shap_a, shap_b: explanations of the two models (same participants).
        names:          panel titles.
        n_vars:         number of variables shown. They are chosen and ordered by the average
                        importance share of both models, so neither model decides alone.
        variables:      optional fixed list of variables (overrides n_vars).
        same_x_axis:    same SHAP (logit) range in both panels, so spreads are comparable.
        save_path:      optional file name, e.g. "beeswarm_pair.png".
    """
    _check_pair(shap_a, shap_b)
    if variables is None:
        combined = (importance_share(shap_a) + importance_share(shap_b)) / 2
        variables = list(combined.sort_values(ascending=False).index[:n_vars])
    variables = list(variables)
    k = len(variables)

    fig, axes = plt.subplots(1, 2, figsize=(16, 0.42 * k + 1.8))
    for ax, expl, title in zip(axes, (shap_a, shap_b), names):
        shap.plots.beeswarm(_subset(expl, variables), max_display=k, order=np.arange(k),
                            ax=ax, show=False, plot_size=None, group_remaining_features=False)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("SHAP value (logit; > 0 pushes towards 'depressed')")
    if same_x_axis:
        lo = min(ax.get_xlim()[0] for ax in axes)
        hi = max(ax.get_xlim()[1] for ax in axes)
        for ax in axes:
            ax.set_xlim(lo, hi)
    axes[1].set_yticklabels([])                   # same variables: names only on the left
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


# =============================================================================
# 5. Do the rankings agree, and are they stable?
# =============================================================================
def ranking_agreement(shap_a: shap.Explanation, shap_b: shap.Explanation, k: int = 10) -> dict:
    """How similar are the two models' importance rankings?

    spearman:      rank correlation over all variables (1 = identical order, 0 = unrelated)
    top_k_overlap: share of the top-k variables both models have in common (1 = same set)
    """
    _check_pair(shap_a, shap_b)
    ia, ib = importance_share(shap_a), importance_share(shap_b)
    spearman = ia.corr(ib.reindex(ia.index), method="spearman")
    overlap = len(set(ia.index[:k]) & set(ib.index[:k])) / k
    print(f"Spearman rank correlation: {spearman:.2f} | top-{k} overlap: {overlap:.0%}")
    return {"spearman": spearman, f"top_{k}_overlap": overlap}


def stability_check(expl: shap.Explanation, n_first: int = 250, k: int = 10) -> float:
    """Top-k overlap between the first n_first participants and all participants.

    The explained participants are a random sample, so the first n_first are a random subsample.
    Close to 1 = the ranking is stable, and more participants would not change the conclusion.
    """
    first = shap.Explanation(values=expl.values[:n_first], base_values=expl.base_values[:n_first],
                             data=expl.data[:n_first], feature_names=expl.feature_names)
    a, b = importance_share(first), importance_share(expl)
    overlap = len(set(a.index[:k]) & set(b.index[:k])) / k
    print(f"Top-{k} overlap, first {n_first} vs all {len(expl.values)} participants: {overlap:.0%}")
    return overlap


# =============================================================================
# 6. Interaction test
# =============================================================================
def interaction_strength(expl: shap.Explanation, n_bins: int = 20) -> pd.DataFrame:
    """Per variable: how much of its SHAP variation is NOT explained by its own value.

    Columns:
        importance_share:  mean |SHAP| as a share of the model's total
        main_effect_R2:    share of the variable's SHAP variance explained by its own value
        interaction_share: 1 - main_effect_R2 (0 = no interactions; higher = more interactions)
        interaction_var:   SHAP variance due to interactions (for weighting across variables)
    Sorted by importance.
    """
    _warn_if_no_missing(expl)
    rows = []
    for j, var in enumerate(expl.feature_names):
        y = expl.values[:, j]
        r2 = _explained_share(y, _bin_codes(expl.data[:, j], n_bins))
        rows.append({"variable": var, "main_effect_R2": r2,
                     "interaction_share": 1 - r2 if not np.isnan(r2) else np.nan,
                     "interaction_var": np.var(y) * (1 - r2) if not np.isnan(r2) else 0.0})
    out = pd.DataFrame(rows).set_index("variable")
    out.insert(0, "importance_share", importance_share(expl))
    return out.sort_values("importance_share", ascending=False)


def _model_interaction_share(values: np.ndarray, codes: List[np.ndarray], w: np.ndarray) -> float:
    """Model-level: share of all SHAP variance (summed over variables) due to interactions."""
    total, inter = 0.0, 0.0
    for j, c in enumerate(codes):
        y = values[:, j]
        var = np.sum(w * (y - np.average(y, weights=w)) ** 2)
        if var <= 0:
            continue
        r2 = _explained_share(y, c, w)
        total += var
        inter += var * (1 - r2)
    return inter / total


def compare_interaction_strength(
    shap_a: shap.Explanation,
    shap_b: shap.Explanation,
    names: Tuple[str, str] = ("Feedforward", "FT-Transformer"),
    n_bins: int = 20,
    n_boot: int = 1000,
    seed: int = 0,
    n_vars_table: int = 15,
):
    """General interaction test: does one model rely more on interactions than the other?

    Model-level interaction share = share of all SHAP variance (over all variables) that the
    variables' own values do not explain. The difference between the models gets a 95% CI from a
    paired bootstrap over participants (same people resampled for both models). If the CI excludes
    0, the difference is unlikely to be chance from the participant sample.

    Both explanations must use the same display data (the raw values), because participants are
    grouped by shap_a.data for both models.

    Returns:
        summary: dict with both shares, the difference (b - a) and its 95% CI
        table:   per-variable comparison for the most important variables (average of both models)
    """
    _check_pair(shap_a, shap_b)
    b_aligned = _subset(shap_b, shap_a.feature_names)            # same variable order as a
    data = np.asarray(shap_a.data, dtype=np.float64)
    codes = [_bin_codes(data[:, j], n_bins) for j in range(data.shape[1])]
    n = data.shape[0]
    ones = np.ones(n)

    share_a = _model_interaction_share(shap_a.values, codes, ones)
    share_b = _model_interaction_share(b_aligned.values, codes, ones)

    # Paired bootstrap: resampling = weighting each participant by how often they are drawn
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        diffs[i] = (_model_interaction_share(b_aligned.values, codes, w)
                    - _model_interaction_share(shap_a.values, codes, w))
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    summary = {f"interaction_share_{names[0]}": share_a,
               f"interaction_share_{names[1]}": share_b,
               "difference (b - a)": share_b - share_a,
               "95% CI": (lo, hi)}
    print(f"Model-level interaction share: {names[0]} {share_a:.3f} | {names[1]} {share_b:.3f}")
    print(f"Difference ({names[1]} - {names[0]}): {share_b - share_a:+.3f}, "
          f"95% CI [{lo:+.3f}, {hi:+.3f}] ({n_boot} paired bootstrap samples)")

    ta = interaction_strength(shap_a, n_bins)
    tb = interaction_strength(shap_b, n_bins)
    table = pd.DataFrame({
        f"importance_{names[0]}": ta["importance_share"],
        f"importance_{names[1]}": tb["importance_share"],
        f"interaction_share_{names[0]}": ta["interaction_share"],
        f"interaction_share_{names[1]}": tb["interaction_share"],
    })
    order = (table.iloc[:, 0] + table.iloc[:, 1]).sort_values(ascending=False).index
    return summary, table.loc[order[:n_vars_table]].round(3)


def top_interaction_partners(expl: shap.Explanation, variable: str, k: int = 5,
                             n_bins: int = 10) -> pd.Series:
    """Which other variables explain the part of `variable`'s SHAP values its own value does not?

    Within each group of people with (about) the same value of `variable`, the SHAP values should
    all be equal if there were no interactions. For every other variable, this measures how much of
    the remaining spread it explains through a straight-line relation WITHIN each group (share,
    0 to 1). Working within groups matters: in an interaction like A x B, B's effect on A's SHAP
    value can flip direction between low and high A, and would cancel out over everyone.
    Missing values of the other variable are set to its median. Data-driven, so treat it as exploratory.
    """
    names = list(expl.feature_names)
    j = names.index(variable)
    data = np.asarray(expl.data, dtype=np.float64)
    y = expl.values[:, j]
    own = _bin_codes(data[:, j], n_bins)
    n_groups = own.max() + 1
    counts = np.bincount(own, minlength=n_groups).astype(np.float64)

    def centred(v):                                  # v minus its own-group mean
        return v - (np.bincount(own, weights=v, minlength=n_groups) / np.maximum(counts, 1))[own]

    r = centred(y)                                   # the interaction part of the SHAP values
    total = np.sum(r ** 2)
    if total <= 0:
        return pd.Series(dtype=float)
    scores = {}
    for m, other in enumerate(names):
        if m == j:
            continue
        x = data[:, m].copy()
        x[np.isnan(x)] = np.nanmedian(x) if (~np.isnan(x)).any() else 0.0
        xc = centred(x)
        # Per group: the variance a straight line on x explains = (sum r*x)^2 / sum x^2
        sxy = np.bincount(own, weights=r * xc, minlength=n_groups)
        sxx = np.bincount(own, weights=xc * xc, minlength=n_groups)
        explained = np.sum(np.where(sxx > 0, sxy ** 2 / np.maximum(sxx, 1e-12), 0.0))
        scores[other] = explained / total
    return pd.Series(scores).sort_values(ascending=False).head(k)


def plot_dependence_pair(
    shap_a: shap.Explanation,
    shap_b: shap.Explanation,
    variable: str,
    color_variable: str,
    names: Tuple[str, str] = ("Feedforward network", "FT-Transformer"),
    save_path: Optional[str] = None,
):
    """`variable`'s value against its SHAP value, coloured by `color_variable`, for both models.

    Same y-axis in both panels. If dots with the same x-value separate by colour, the model's
    use of `variable` depends on `color_variable` (an interaction).
    """
    _check_pair(shap_a, shap_b)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, expl, title in zip(axes, (shap_a, shap_b), names):
        shap.plots.scatter(expl[:, variable], color=expl[:, color_variable], ax=ax, show=False)
        ax.set_title(f"{title}: {variable}, coloured by {color_variable}", fontsize=11)
    lo = min(ax.get_ylim()[0] for ax in axes)
    hi = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(lo, hi)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_strongest_interaction(
    shap_a: shap.Explanation,
    shap_b: shap.Explanation,
    names: Tuple[str, str] = ("Feedforward network", "FT-Transformer"),
    n_bins: int = 20,
    save_path: Optional[str] = None,
) -> Optional[Tuple[str, str]]:
    """Find the single strongest interaction in EITHER model and plot it for BOTH models.

    The variable with the most interaction variance (over both models) is paired with its
    strongest partner in that model. Showing the same pair for both models keeps the comparison
    fair. The pair is found by searching, so present it as an illustration, not as a test.
    Returns (variable, partner), or None if neither model has a variable with an interaction
    share of at least 0.05.
    """
    best = None                                       # (interaction variance, variable, model)
    for expl in (shap_a, shap_b):
        strength = interaction_strength(expl, n_bins)
        strength = strength[strength["interaction_share"] >= 0.05]
        if len(strength):
            var = strength["interaction_var"].idxmax()
            if best is None or strength.loc[var, "interaction_var"] > best[0]:
                best = (strength.loc[var, "interaction_var"], var, expl)
    if best is None:
        print("No variable with an interaction share of at least 0.05 in either model: no plot.")
        return None
    _, var, expl = best
    partner = top_interaction_partners(expl, var, k=1).index[0]
    print(f"Strongest interaction: {var} x {partner}")
    plot_dependence_pair(shap_a, shap_b, var, partner, names, save_path=save_path)
    return var, partner
