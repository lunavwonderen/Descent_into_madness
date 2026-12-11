"""
Preprocessing for the FT-Transformer: continuous variables as numbers (x_cont) and categorical
variables as row numbers for their embedding tables (x_cat).

Starts from the unimputed files written by the data cleaning notebook
(python_scripts/01_download_nhanes.ipynb). Everything is learned from the training part only and
then applied unchanged to the validation and test data, so no information from those people leaks
into the model. In the cross-validation it is fitted again on every fold's training part.
It involves no randomness: fitting it on the same training data always gives the same inputs.

    prepare_data(train_df, val_df, test_df)   fit on train_df, return the inputs of all three parts
    column_names(train_df)                    the name of every input column, in the model's order
    indicator_columns(train_df)               the continuous variables that get a missing indicator
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --- Variable lists, written by the data cleaning notebook --------------------------------------
# The path is relative to this file (python_scripts/ -> repository root -> metadata/), so it
# works from any notebook folder.
_META_DIR = Path(__file__).resolve().parent.parent / "metadata"
with open(_META_DIR / "variable_types.json") as f:
    _var_types = json.load(f)

cont_cols = _var_types["numeric_vars"]       # 55 continuous variables
cat_cols = _var_types["categorical_vars"]    # 90 categorical variables

# Continuous variables that never get a missing indicator, whatever their missingness.
# Blood metals: measured in a random half-sample in 2013–2014, so their missingness
# says nothing about depression and is far more common in the test set than in training.
INDICATOR_EXCLUDE = ["LBXBCD", "LBXBPB", "LBXTHG"]


def indicator_columns(train_df: pd.DataFrame) -> list:
    """The continuous variables that get a 0/1 "was missing" indicator.

    Median imputation hides WHO was missing. Every continuous variable with at least one missing
    value in the training data gets an indicator, so the model can still use that information
    (e.g. skip patterns). Variables with no missing values get none: it would be 0 for everyone.
    Categorical variables need no indicator: "missing" already has its own embedding row.

    Args:
        train_df:  the training part, unimputed (NaN for missing values).
    """
    return [col for col in cont_cols
            if train_df[col].isna().any() and col not in INDICATOR_EXCLUDE]


def prepare_data(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
                 verbose: bool = True):
    """Fit all preprocessing on train_df only, apply it to all three tables.

    Args:
        train_df, val_df, test_df:  the three parts, unimputed (NaN for missing values).
        verbose:                    print which variables get a missing indicator.

    Returns:
        data_numpy: {"train"/"val"/"test": {"x_cont": ..., "x_cat": ..., "y": ...}}
        cat_cardinalities: embedding table size of each categorical token
            (the 90 categorical variables, then one entry per missing indicator)
    """
    # Continuous: median imputation, then standardisation (z-score)
    cont_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cont_pipeline.fit(train_df[cont_cols])  # learns medians, means and SDs from train_df only

    # Missing indicators: which continuous variables get one is decided on train_df only
    indicator_cols = indicator_columns(train_df)

    # Categorical: one translation table per variable, NHANES code -> row number
    # e.g. cat_maps["SMQ020"] = {1.0: 0, 2.0: 1}  (yes = row 0, no = row 1; row 2 = missing)
    cat_maps = {}
    for col in cat_cols:
        train_codes = sorted(train_df[col].dropna().unique())            # codes seen in train, e.g. [1.0, 2.0]
        cat_maps[col] = {code: i for i, code in enumerate(train_codes)}  # e.g. {1.0: 0, 2.0: 1}

    def encode_cats(df: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(df), len(cat_cols)), dtype=np.int64)  # one row per person, one column per variable
        for j, col in enumerate(cat_cols):
            missing_idx = len(cat_maps[col])                      # one past the last option
            # known code -> its row number; NaN or code unseen in train -> missing_idx
            out[:, j] = df[col].map(cat_maps[col]).fillna(missing_idx).to_numpy()
        return out

    def encode_indicators(df: pd.DataFrame) -> np.ndarray:
        # 1 = value was missing (and median-imputed), 0 = value was observed.
        # Read from the RAW data, before imputation fills the gaps.
        return df[indicator_cols].isna().to_numpy(dtype=np.int64)

    # The indicators are added to x_cat as extra categorical tokens with two rows (0 / 1),
    # placed after the 90 categorical variables. n_cont_features stays 55.
    data_numpy = {
        name: {
            "x_cont": cont_pipeline.transform(df[cont_cols]).astype(np.float32),  # decimals: value x w + b
            "x_cat": np.hstack([encode_cats(df), encode_indicators(df)]),         # whole numbers: row numbers
            "y": df["depressed"].to_numpy(dtype=np.int64),                        # 1 = depressed, 0 = not
        }
        for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]
    }

    # Embedding table size per categorical token:
    # categorical variables: answer options + 1 for "missing"; indicators: 2 (observed / missing)
    cat_cardinalities = [len(cat_maps[c]) + 1 for c in cat_cols] + [2] * len(indicator_cols)

    if verbose:
        print(f"Missing indicators ({len(indicator_cols)}, any missing in training): "
              f"{', '.join(indicator_cols) if indicator_cols else 'none'}")

    return data_numpy, cat_cardinalities


def column_names(train_df: pd.DataFrame) -> dict:
    """The name of every input column, in the order the model sees them.

    Needed to save the model (stored in its _results.json) and to label the SHAP results.
    Indicator names are "<variable>_missing", so SHAP can group each one with its variable.

    Args:
        train_df:  the same training part that prepare_data() was fitted on.

    Returns:
        {"x_cont": the 55 continuous variables,
         "x_cat":  the 90 categorical variables, then "<variable>_missing" per indicator}
    """
    return {
        "x_cont": list(cont_cols),
        "x_cat": cat_cols + [col + "_missing" for col in indicator_columns(train_df)],
    }
