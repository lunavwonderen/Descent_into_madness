"""
Variable definitions shared by all models.

Defines in one place which input variables are continuous or categorical, and which variables
get no missing indicator, so every model's preprocessing uses exactly the same definitions.

    cont_cols           the continuous variables (median imputation)
    cat_cols            the categorical variables (mode imputation)
    INDICATOR_EXCLUDE   variables that get no missing indicator

The continuous/categorical split is decided by the data cleaning notebook
(python_scripts/01_download_nhanes.ipynb) and saved in metadata/variable_types.json;
this file only loads it.

Use in a notebook:
    from variable_definitions import cont_cols, cat_cols, INDICATOR_EXCLUDE
"""

import json
from pathlib import Path

# The path is relative to this file (python_scripts/ -> repository root -> metadata/), so it
# works from any notebook folder.
_META_DIR = Path(__file__).resolve().parent.parent / "metadata"
with open(_META_DIR / "variable_types.json") as f:
    _var_types = json.load(f)

cont_cols = _var_types["numeric_vars"]       # 55 continuous variables
cat_cols = _var_types["categorical_vars"]    # 90 categorical variables

# Blood metals (cadmium, lead, mercury): in 2013–2014 measured in a random half-sample only,
# so their missingness is unrelated to depression and far more common in the test set.
# They get no missing indicator.
INDICATOR_EXCLUDE = ["LBXBCD", "LBXBPB", "LBXTHG"]
