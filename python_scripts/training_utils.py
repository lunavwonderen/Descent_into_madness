"""
Shared helper functions for training and using our models.

Used by both the feedforward replication and the FT-Transformer, so both models are
trained, evaluated, saved and loaded in exactly the same way.

It holds saving and loading, the cross-validation splits, batching and prediction, training,
the evaluation (decision threshold and metrics), and the summary of the cross-validation.

The cross-validation loop itself is written in each model notebook: per fold it preprocesses
the data and builds a new model, and both steps differ per model. Everything else in the loop
uses the shared functions below (get_fold, train_model, final_evaluation, make_cv_row).

The models differ in how they are called: the feedforward network takes one input table
(batch["x"]), the FT-Transformer takes two (batch["x_cont"], batch["x_cat"]). get_logits()
handles both, so all other functions work for either model.

    save_model(model, path, model_args, info)       weights + rebuild settings (.pt), results (.json)
    make_run_info(model_description, data, ...)     the results and settings to save, same layout per model
    save_predictions(model, data, raw, path, ...)   each participant's probability (SEQN), val (+ test)
    load_model(path, model_class, device)           rebuild the model and load its weights
    make_cv_splits(train_df, val_df, ...)           create the CV folds once, for all models
    get_fold(df, splits, fold)                      the training, validation and test part of one fold
    choose_threshold(y_true, y_prob)                he decision threshold with the highest F1
    compute_metrics(y_true, y_prob, threshold)      AUC, sensitivity, precision and F1
    train_val_auc(y_train, p_train, y_val, p_val)   over/underfitting check: training vs validation AUC
    iter_batches(data, batch_size, shuffle)         cut a split into matching mini-batches
    get_logits(model, batch)                        one logit per person, for either model
    predict_proba(model, data, part)                predicted probability of depression per person
    early_stopping_auc(model, data, part)           AUC on one split; every epoch, during training
    final_evaluation(model, data, evaluate_test)    threshold + all metrics; once, after training
    train_model(model, optimizer, data, ...)        train with early stopping, return the best model
    make_cv_row(fold, best, results)                the results of one fold as one table row
    summarize_cv(cv_rows)                           per-fold table + mean ± SD over the folds
"""

import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple, Type, Union

import numpy as np
import pandas as pd
import scipy.special
import sklearn.metrics
import torch
import torch.nn.functional as F
from torch import Tensor
from sklearn.model_selection import StratifiedKFold, train_test_split


def _info_path(model_path: Path) -> Path:
    """'outputs/ft_transformer_8020.pt' -> 'outputs/ft_transformer_8020_results.json'."""
    return model_path.with_name(model_path.stem + "_results.json")


def save_model(
    model: torch.nn.Module,
    path: Union[str, Path],
    model_args: dict,
    info: Optional[dict] = None,
) -> None:
    """Save a trained model so it can be rebuilt later without the training notebook.

    Writes two files:
        <name>.pt            the learned weights + model_args (everything needed to rebuild
                             the model's shape)
        <name>_results.json  info, as readable text (optional): settings, best epoch,
                             threshold, validation metrics, column names, ...

    Args:
        model:       the trained network.
        path:        where to save the weights, e.g. "outputs/ft_transformer_8020.pt".
        model_args:  the arguments the model class needs to rebuild the same shape. They are
                     passed to the class again by load_model(). A nested "model_kwargs"
                     dictionary is unpacked as well. Examples:
                       FT-Transformer: {"n_cont_features": 55, "cat_cardinalities": [...],
                                        "d_out": 1,
                                        "model_kwargs": FTTransformer.get_default_kwargs()}
                       Feedforward:    {"n_inputs": len(feature_cols), "n_hidden": 500,
                                        "n_layers": 5, "init": "xavier"}
        info:        optional dictionary with results and settings. Include
                     "threshold" (chosen on validation) and "columns" (the name of every
                     input column, per input), because the test and the SHAP analysis need them.

    The .pt file has the same layout as the FT-Transformer checkpoint saved before this function
    existed ({"state_dict": ..., plus the model arguments}), so older files still load.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if "state_dict" in model_args:
        raise ValueError("model_args must not contain the key 'state_dict'.")

    checkpoint = {"state_dict": model.state_dict(), **model_args}
    torch.save(checkpoint, path)

    if info is not None:
        with open(_info_path(path), "w") as f:
            json.dump(info, f, indent=2)

    print(f"Saved {path}" + (f" and {_info_path(path).name}" if info is not None else ""))


def make_run_info(
    model_description: str,
    data: dict,
    best: dict,
    history: list,
    results: dict,
    optimizer: torch.optim.Optimizer,
    columns,
    test_evaluated: bool,
    seed: int = 0,
    batch_size: int = 256,
    patience: int = 16,
    extra: Optional[dict] = None,
) -> dict:
    """The results and settings of one trained model, in the same layout for every model.

    Pass the result to save_model(..., info=run_info); it is saved as <name>_results.json.
    Most values are read from the training outputs themselves, so they cannot be mistyped.

    Args:
        model_description:  short text, e.g. "FT-Transformer (rtdl_revisiting_models), default settings".
        data:               the data dictionary the model was trained on ({"train": {..., "y"}, "val": ...}).
        best, history:      the outputs of train_model().
        results:            the output of final_evaluation().
        optimizer:          the optimizer used in training (name, lr and weight decay are read from it).
        columns:            the name of every input column, in model order (needed for SHAP):
                              Feedforward:    one list, e.g. list(X_train.columns)
                              FT-Transformer: {"x_cont": [...], "x_cat": [...]}
        test_evaluated:     True if the test set was evaluated (RUN_TEST).
        seed:               the torch.manual_seed() set right before building the model.
        batch_size, patience: the values given to train_model() (its defaults: 256 and 16).
        extra:              model-specific information, added as extra entries,
                            e.g. {"preprocessing": {...}} for the FT-Transformer.

    Returns:
        run_info: {"model", "data", "training", "environment", "threshold",
                   "validation_metrics", ("test_metrics",) "columns", + the entries of extra}
    """
    settings = optimizer.param_groups[0]          # lr and weight decay as actually used in training

    run_info = {
        "model": model_description,
        "data": {
            "n_train": len(data["train"]["y"]),
            "n_val": len(data["val"]["y"]),
            "test_evaluated": test_evaluated,
        },
        "training": {
            "seed": seed,
            "batch_size": batch_size,
            "patience": patience,
            "optimizer": type(optimizer).__name__,    # e.g. "AdamW"
            "lr": settings["lr"],
            "weight_decay": settings["weight_decay"],
            "best_epoch": best["epoch"],
            "best_val_auc": float(best["val"]),
            "stopped_after_epoch": history[-1]["epoch"],   # the last epoch that actually ran
        },
        "environment": {                              # to check later that results came from the same setup
            "device": data["train"]["y"].device.type, # "cuda" (GPU) or "cpu"
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "threshold": results["threshold"],            # max F1 on validation; reuse it for the test set
        "validation_metrics": results["val"],         # AUC, sensitivity, precision, F1
    }
    if test_evaluated:
        run_info["test_metrics"] = results["test"]
    run_info["columns"] = columns

    # Model-specific entries; they may not replace a shared entry
    if extra:
        overlap = set(extra) & set(run_info)
        assert not overlap, f"extra would overwrite shared entries: {overlap}"
        run_info.update(extra)

    return run_info


def save_predictions(
    model: torch.nn.Module,
    data: dict,
    raw: Dict[str, pd.DataFrame],
    model_path: Union[str, Path],
    evaluate_test: bool = False,
) -> None:
    """Save each participant's predicted probability of depression, next to the saved model.

    Writes <name>_val_predictions.csv, and <name>_test_predictions.csv only when
    evaluate_test=True (the single final run). Columns: SEQN, depressed, probability.
    These files are used to compare the models on exactly the same participants (by SEQN).

    Args:
        model:          the trained network (feedforward or FT-Transformer).
        data:           the data dictionary the model was evaluated on (same row order as raw).
        raw:            the unimputed tables {"val": ..., "test": ...}, with SEQN and depressed.
        model_path:     where the model was saved, e.g. "outputs/ft_transformer_8020.pt";
                        the prediction files get the same name and folder.
        evaluate_test:  RUN_TEST. False -> validation only, so the test set stays unseen.
    """
    model_path = Path(model_path)
    parts = ["val", "test"] if evaluate_test else ["val"]

    for part in parts:
        seqn = raw[part]["SEQN"].to_numpy().astype(np.int64)        # e.g. 69566.0 -> 69566
        labels = raw[part]["depressed"].to_numpy().astype(np.int64)
        # As 64-bit numbers, so the CSV keeps the exact value (the threshold is saved with full precision too):
        # a participant exactly at the threshold then stays on the same side of it when the file is read back
        probability = predict_proba(model, data, part).astype(np.float64)

        # Checks: one prediction per participant, in the same row order as raw
        assert len(seqn) == len(probability), f"{part}: {len(seqn)} SEQNs but {len(probability)} predictions"
        assert len(np.unique(seqn)) == len(seqn), f"{part}: duplicate SEQNs"
        assert np.array_equal(labels, data[part]["y"].cpu().numpy().astype(np.int64)), \
            f"{part}: labels in data and raw differ (rows not in the same order?)"

        path = model_path.with_name(f"{model_path.stem}_{part}_predictions.csv")
        pd.DataFrame({"SEQN": seqn, "depressed": labels, "probability": probability}).to_csv(path, index=False)
        print(f"Saved {path.name} ({len(seqn):,} participants)")


def load_model(
    path: Union[str, Path],
    model_class: Type[torch.nn.Module],
    device: Optional[torch.device] = None,
) -> Tuple[torch.nn.Module, Optional[dict]]:
    """Rebuild a saved model and load its weights.

    Args:
        path:         the .pt file written by save_model() (or by the FT-Transformer's
                      original save cell, which uses the same layout).
        model_class:  the class to rebuild, e.g. FTTransformer or FeedForward. It is called
                      with the saved model arguments.
        device:       where to put the model. Default: GPU if available, else CPU.

    Returns:
        model: in evaluation mode (dropout off), on `device`.
        info:  the contents of <name>_results.json, or None if that file does not exist.
    """
    path = Path(path)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(path, map_location=device)
    model_args = {k: v for k, v in checkpoint.items() if k != "state_dict"}
    model_args.update(model_args.pop("model_kwargs", {}))   # unpack nested settings (FT-Transformer)

    model = model_class(**model_args).to(device)               # empty model with the same shape
    model.load_state_dict(checkpoint["state_dict"])           # pour the saved weights in
    model.eval()                                               # prediction mode: dropout off

    info = None
    if _info_path(path).exists():
        with open(_info_path(path)) as f:
            info = json.load(f)

    return model, info


def make_cv_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    n_folds: int = 10,
    val_share: float = 0.2,
    seed: int = 42,
) -> pd.DataFrame:
    """Create the cross-validation splits once, for all models.

    Uses all of 2005–2012 (training part + validation set, in that order); the 2013–2014
    test set is never part of the CV. Each fold has a test part (1 of the n_folds stratified
    folds) and, from the other folds, a training part and a validation part (val_share).

    Args:
        train_df, val_df:  the training part and validation set (need "SEQN" and "depressed").
        n_folds:           number of folds.
        val_share:         share of each fold's remaining data used for validation.
        seed:              random seed for both the folds and the train/validation split.

    Returns:
        A table with one row per participant: "SEQN", and per fold a column ("fold_0",
        "fold_1", ...) with that person's role in that fold: "train", "val" or "test".
        Save it once (e.g. metadata/cv_splits.csv) and load it in every model notebook.
    """
    cv_df = pd.concat([train_df, val_df], ignore_index=True)     # fixed order: train first, then val
    splits = pd.DataFrame({"SEQN": cv_df["SEQN"].to_numpy()})

    # Stratified: every fold keeps the same share of depressed participants
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    for fold, (trainval_idx, test_idx) in enumerate(skf.split(cv_df, cv_df["depressed"])):
        # Split the other folds into a training and a validation part
        trainval = cv_df.iloc[trainval_idx]
        fold_train, fold_val = train_test_split(
            trainval, test_size=val_share, stratify=trainval["depressed"], random_state=seed,
        )

        # Record each person's role in this fold
        role = pd.Series("", index=cv_df.index)
        role.iloc[test_idx] = "test"
        role.loc[fold_train.index] = "train"
        role.loc[fold_val.index] = "val"
        splits[f"fold_{fold}"] = role.to_numpy()

    return splits


def get_fold(
    df: pd.DataFrame,
    splits: pd.DataFrame,
    fold: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return the training, validation and test part of one fold.

    Matches participants by SEQN, not by row position, so the row order of df does not matter.

    Args:
        df:      the CV data (training part + validation set), with a "SEQN" column.
        splits:  the table from make_cv_splits() (or loaded from its saved .csv file).
        fold:    the fold number, 0 to n_folds - 1.

    Returns:
        (fold_train, fold_val, fold_test)
    """
    roles = df["SEQN"].map(splits.set_index("SEQN")[f"fold_{fold}"])   # each person's role in this fold
    if roles.isna().any():                                              # someone not in the splits file
        raise ValueError(f"{int(roles.isna().sum())} participants in df are not in the splits file.")
    return df[roles == "train"], df[roles == "val"], df[roles == "test"]


def choose_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """The decision threshold with the highest F1. Always chosen on a validation set.

    With only ~9% depressed participants, the default threshold of 0.5 is too high: the model
    would flag almost nobody. The same threshold is then applied, unchanged, to the test data.

    Args:
        y_true:  the true labels (0/1).
        y_prob:  the predicted probabilities of depression.

    Returns:
        The threshold: predict "depressed" if the probability is at least this value.
    """
    precision, recall, thresholds = sklearn.metrics.precision_recall_curve(y_true, y_prob)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)   # clip avoids dividing by 0
    return float(thresholds[np.argmax(f1[:-1])])   # the last F1 value has no matching threshold


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """AUC (no threshold needed) plus the three metrics that depend on the threshold.

    Args:
        y_true:     the true labels (0/1).
        y_prob:     the predicted probabilities of depression.
        threshold:  from choose_threshold(), chosen on the validation set.

    Returns:
        {"AUC", "sensitivity", "precision", "F1"} as plain floats (so they can be saved as JSON).
    """
    y_hat = (y_prob >= threshold).astype(int)      # 1 = predicted depressed, 0 = not
    return {
        "AUC": float(sklearn.metrics.roc_auc_score(y_true, y_prob)),                           # ranking, uses probabilities
        "sensitivity": float(sklearn.metrics.recall_score(y_true, y_hat, zero_division=0)),    # depressed people flagged
        "precision": float(sklearn.metrics.precision_score(y_true, y_hat, zero_division=0)),   # flagged people depressed
        "F1": float(sklearn.metrics.f1_score(y_true, y_hat, zero_division=0)),                 # balance of the two
    }


def train_val_auc(
    y_train: np.ndarray,
    p_train: np.ndarray,
    y_val: np.ndarray,
    p_val: np.ndarray,
) -> dict:
    """Over- and underfitting check: the AUC on the training part next to the AUC on the validation set.

    Works for every model, because it only needs labels and predicted probabilities:
        Networks:             p_train = predict_proba(model, data, "train"), p_val = predict_proba(model, data, "val")
        Logistic regression:  p_train = log_reg.predict_proba(X_train)[:, 1], p_val = log_reg.predict_proba(X_val)[:, 1]

    A training AUC far above the validation AUC (large gap) points to overfitting: patterns learned
    that only hold for the training participants. Both AUCs similar but low points to underfitting.
    Only train vs validation is used for this check; the test set is never used to make choices.

    Args:
        y_train, p_train:  true labels (0/1) and predicted probabilities on the training part.
        y_val, p_val:      the same on the validation set.

    Returns:
        {"train_auc", "val_auc", "gap"} as plain floats (so they can be saved as JSON),
        with gap = train_auc - val_auc.
    """
    train_auc = float(sklearn.metrics.roc_auc_score(y_train, p_train))
    val_auc = float(sklearn.metrics.roc_auc_score(y_val, p_val))
    return {"train_auc": train_auc, "val_auc": val_auc, "gap": train_auc - val_auc}


def iter_batches(
    data: Dict[str, Tensor],
    batch_size: int,
    shuffle: bool = False,
) -> Iterator[Dict[str, Tensor]]:
    """Cut every tensor of one split into matching chunks of batch_size rows.

    Works for any set of inputs, e.g. {"x", "y"} or {"x_cont", "x_cat", "y"}: row i of every
    tensor belongs to the same person, and stays together in the same batch.

    Args:
        data:        one split, e.g. data["train"]: a dictionary of tensors with the same number of rows.
        batch_size:  number of rows per batch (the last batch can be smaller).
        shuffle:     True for training (a new random order every epoch), False for prediction.

    Yields:
        One batch at a time, with the same keys as data.
    """
    n_rows = len(next(iter(data.values())))
    order = torch.randperm(n_rows) if shuffle else torch.arange(n_rows)
    for start in range(0, n_rows, batch_size):
        idx = order[start:start + batch_size]
        yield {key: tensor[idx] for key, tensor in data.items()}


def get_logits(model: torch.nn.Module, batch: Dict[str, Tensor]) -> Tensor:
    """One logit per person, for either model.

    The feedforward network takes one input table, the FT-Transformer takes two. The batch
    shows which model it is for: a batch for the feedforward network has "x".
    """
    if "x" in batch:
        # Feedforward network: one input table
        logits = model(batch["x"])
    else:
        # FT-Transformer: two inputs, continuous values and categories
        logits = model(batch["x_cont"], batch["x_cat"])

    # Same shape for both models: a flat list with one logit per person
    # (the FT-Transformer returns a column of shape (n, 1), the feedforward network (n,))
    return logits.reshape(-1)


@torch.no_grad()  # prediction only: no gradients, the model does not learn here
def predict_proba(
    model: torch.nn.Module,
    data: Dict[str, Dict[str, Tensor]],
    part: str,
    batch_size: int = 1024,
) -> np.ndarray:
    """Predicted probability of depression for every person in one split.

    Args:
        model:       the trained network.
        data:        all splits, e.g. {"train": {...}, "val": {...}, "test": {...}}.
        part:        which split to predict, e.g. "val".
        batch_size:  rows per batch; only affects memory use, not the result.

    Returns:
        A NumPy array of probabilities between 0 and 1, in the same row order as data[part].
    """
    model.eval()                                   # prediction mode (switches off dropout)
    logits = torch.cat([get_logits(model, batch) for batch in iter_batches(data[part], batch_size)])
    return scipy.special.expit(logits.cpu().numpy())   # logits -> probabilities


def early_stopping_auc(
    model: torch.nn.Module,
    data: Dict[str, Dict[str, Tensor]],
    part: str,
) -> float:
    """AUC on one split (higher = better). Used every epoch during training, for early stopping.

    Only the AUC: it measures how well the model ranks depressed above non-depressed people,
    so it needs no decision threshold.

    Args:
        model:  the network being trained.
        data:   all splits, e.g. {"train": {...}, "val": {...}}.
        part:   the split to score, normally "val".

    Returns:
        The AUC, as a plain float.
    """
    y_true = data[part]["y"].cpu().numpy()
    return float(sklearn.metrics.roc_auc_score(y_true, predict_proba(model, data, part)))


def final_evaluation(
    model: torch.nn.Module,
    data: Dict[str, Dict[str, Tensor]],
    evaluate_test: bool,
) -> dict:
    """Evaluate a trained model once, after training.

    Chooses the decision threshold on data["val"] (highest F1), then reports the metrics on the
    validation set and, if evaluate_test, on data["test"] with the same threshold. The threshold
    is never chosen again on the test data.

    Args:
        model:          the trained network.
        data:           all splits; needs "val", and "test" if evaluate_test.
        evaluate_test:  False during development; True only for the final evaluation
                        (and in the cross-validation, where "test" is the fold's test part).

    Returns:
        {"threshold": ..., "val": {metrics}, and "test": {metrics} if evaluate_test},
        with the metrics from compute_metrics().
    """
    y_val = data["val"]["y"].cpu().numpy()
    p_val = predict_proba(model, data, "val")
    threshold = choose_threshold(y_val, p_val)

    results = {"threshold": threshold, "val": compute_metrics(y_val, p_val, threshold)}

    if evaluate_test:                              # same threshold, never re-chosen on test
        y_test = data["test"]["y"].cpu().numpy()
        p_test = predict_proba(model, data, "test")
        results["test"] = compute_metrics(y_test, p_test, threshold)

    return results


def train_model(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    data: Dict[str, Dict[str, Tensor]],
    batch_size: int = 256,
    patience: int = 16,
    max_epochs: int = 1_000_000_000,
    verbose: bool = True,
) -> Tuple[torch.nn.Module, dict, list]:
    """Train a model with early stopping on data["val"]; return it with the best weights.

    The training procedure is the same for every model: mini-batches shuffled every epoch,
    binary cross-entropy on the logits without class weighting (the class imbalance is handled
    by the decision threshold), and early stopping on the validation AUC.

    Pass a NEW, untrained model. For reproducible runs, set torch.manual_seed() just before
    building it: that fixes both the starting weights and the shuffling of the batches.

    Args:
        model:       a new, untrained network.
        optimizer:   its optimizer.
        data:        all splits; needs "train" and "val", each with "y" and the model's inputs.
        batch_size:  rows per mini-batch.
        patience:    stop after this many epochs without a better validation AUC.
        max_epochs:  upper limit; in practice early stopping decides.
        verbose:     print the training loss and validation AUC every epoch.

    Returns:
        model:    the model with the weights of its best epoch.
        best:     {"val": best validation AUC, "epoch": best epoch}.
        history:  one dictionary per epoch: {"epoch", "train_loss", "val_auc"}, e.g. to plot
                  learning curves and detect overfitting.
    """
    best = {"val": -math.inf, "epoch": -1}
    best_state = None
    epochs_without_improvement = 0
    history = []
    start_time = time.perf_counter()

    for epoch in range(max_epochs):
        # --- train on all mini-batches ---
        model.train()                              # training mode (dropout on)
        total_loss = 0.0
        for batch in iter_batches(data["train"], batch_size, shuffle=True):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(get_logits(model, batch), batch["y"])
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch["y"])
        train_loss = total_loss / len(data["train"]["y"])

        # --- check on the validation set ---
        val_auc = early_stopping_auc(model, data, "val")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc})
        if verbose:
            elapsed = time.perf_counter() - start_time
            print(f"Epoch {epoch:3d} | train loss {train_loss:.4f} | val AUC {val_auc:.4f} | {elapsed:.0f}s")

        # --- early stopping ---
        if val_auc > best["val"]:
            best = {"val": val_auc, "epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())   # keep the best weights
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)              # go back to the best epoch
    return model, best, history


def make_cv_row(fold: int, best: dict, results: dict) -> dict:
    """The results of one cross-validation fold as one flat table row.

    Args:
        fold:     the fold number.
        best:     from train_model(): {"val": best validation AUC, "epoch": best epoch}.
        results:  from final_evaluation(..., evaluate_test=True), where "test" is the
                  fold's test part.

    Returns:
        {"fold", "best_epoch", "threshold", "val_AUC", ..., "test_AUC", ..., "test_F1"}
    """
    row = {"fold": fold, "best_epoch": best["epoch"], "threshold": results["threshold"]}
    for split in ["val", "test"]:
        for metric, value in results[split].items():
            row[f"{split}_{metric}"] = value       # e.g. "test_AUC"
    return row


def summarize_cv(cv_rows: list) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Turn the per-fold rows into a table, and summarise the folds' test parts.

    Args:
        cv_rows:  one row per fold, from make_cv_row().

    Returns:
        cv_results:  one row per fold (all columns of make_cv_row()).
        summary:     mean and SD over the folds of the test metrics (AUC, sensitivity,
                     precision, F1). These are the reported cross-validation results.
    """
    cv_results = pd.DataFrame(cv_rows)
    metrics = ["AUC", "sensitivity", "precision", "F1"]
    test_cols = [f"test_{m}" for m in metrics]
    summary = pd.DataFrame({
        "mean": cv_results[test_cols].mean().to_numpy(),
        "SD": cv_results[test_cols].std().to_numpy(),   # sample SD (n - 1) over the folds
    }, index=metrics)
    return cv_results, summary
