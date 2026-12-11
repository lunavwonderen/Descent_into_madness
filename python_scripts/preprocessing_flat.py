"""
Preprocessing for models that take one flat table of numbers as input:
the logistic regression and the feedforward network.

Starts from the unimputed files written by the data cleaning notebook
(python_scripts/01_download_nhanes.ipynb) and turns them into a table without missing values,
on a comparable scale. Everything is learned from the training part only and then applied
unchanged to the validation and test data, so no information from those people leaks into
the model. In the cross-validation the preprocessing is fitted again on every fold's
training part.

Two versions, chosen with one setting:
    add_indicators=False   V1, the replication of Oh et al. (2019): median/mode imputation
                           and standardisation (145 input variables)
    add_indicators=True    V2: the same, plus a 0/1 missing indicator per variable with
                           missing values in training (145 + 128 = 273 input variables)

The FT-Transformer uses its own preprocessing (categorical variables as embeddings), defined in
FT-Transformer/ft_transformer_from_repo.ipynb.

    fit_preprocessing(train_df, add_indicators)   learn all values from the training part
    apply_preprocessing(df, params)               apply them to any part (train, val or test)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# --- Variable lists, written by the data cleaning notebook --------------------------------------
# The path is relative to this file (python_scripts/ -> repository root -> metadata/), so it
# works from any notebook folder.
_META_DIR = Path(__file__).resolve().parent.parent / "metadata"
with open(_META_DIR / "variable_types.json") as f:
    _var_types = json.load(f)

cont_cols = _var_types["numeric_vars"]       # 55 continuous variables
cat_cols = _var_types["categorical_vars"]    # 90 categorical variables

# Blood metals: in 2013–2014 measured in a random half-sample only, so their missingness
# is unrelated to depression and far more common in the test set. They get no indicator.
INDICATOR_EXCLUDE = ["LBXBCD", "LBXBPB", "LBXTHG"]


def fit_preprocessing(train_df: pd.DataFrame, add_indicators: bool = True) -> dict:
    """Learn everything from the training part only.

    Args:
        train_df:        the training part, unimputed (NaN for missing values).
        add_indicators:  False -> V1 (replication), True -> V2 (with missing indicators).

    Returns:
        params: a dictionary with the learned values, passed to apply_preprocessing():
            "add_indicators"  the chosen version
            "seen_codes"      per categorical variable, the answer codes that occur in training
            "indicator_cols"  the variables that get a missing indicator (empty for V1)
            "fill_values"     median (continuous) or mode (categorical) per variable
            "means", "sds"    mean and SD per variable, for standardisation
    """
    params = {"add_indicators": add_indicators}

    # 1. Which answer codes occur in training, per categorical variable, e.g. {1.0, 2.0}
    params["seen_codes"] = {col: set(train_df[col].dropna().unique()) for col in cat_cols}

    # 2. Which variables get a missing indicator: at least one missing value in training
    if add_indicators:
        params["indicator_cols"] = (
            [c for c in cont_cols if train_df[c].isna().any() and c not in INDICATOR_EXCLUDE]
            + [c for c in cat_cols if train_df[c].isna().any()]
        )
    else:
        params["indicator_cols"] = []

    # 3. The values used to fill in missing values: median (continuous), mode (categorical)
    params["fill_values"] = {
        **{c: train_df[c].median() for c in cont_cols},
        **{c: train_df[c].mode()[0] for c in cat_cols},   # [0]: if there's a tie, take the smallest
    }

    # 4. Mean and SD for standardisation, computed on the IMPUTED training data
    imputed = train_df[cont_cols + cat_cols].fillna(params["fill_values"])
    params["means"] = imputed.mean()
    sds = imputed.std(ddof=0)                  # ddof=0: divide by n (population SD)
    params["sds"] = sds.where(sds > 0, 1.0)    # constant columns (SD 0): use 1 to avoid dividing by 0

    return params


def apply_preprocessing(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Apply the learned values to any part (train, val or test).

    Args:
        df:      the part to preprocess, unimputed (NaN for missing values).
        params:  the dictionary returned by fit_preprocessing() on the training part.

    Returns:
        X: a table without missing values; the 145 variables first (55 continuous, then 90
        categorical, all standardised), then the missing indicators "<variable>_missing"
        (V2 only, left as 0/1). The label "depressed" and "SEQN" are not included.
    """
    df = df.copy()                             # work on a copy, so the original table stays unchanged

    # 1. Unseen categorical codes -> missing (NaN). where() keeps values where the condition is True
    for col in cat_cols:
        df[col] = df[col].where(df[col].isin(params["seen_codes"][col]))

    # 2. Missing indicators, BEFORE imputing: 1 = was missing (or unseen), 0 = observed
    indicators = pd.DataFrame(
        {f"{c}_missing": df[c].isna().astype(np.float32) for c in params["indicator_cols"]},
        index=df.index,
    )

    # 3. Impute with the training median/mode
    X = df[cont_cols + cat_cols].fillna(params["fill_values"])

    # 4. Standardise with the training mean and SD
    X = (X - params["means"]) / params["sds"]

    # 5. Original variables first, then the indicators (left as 0/1)
    return pd.concat([X, indicators], axis=1)
