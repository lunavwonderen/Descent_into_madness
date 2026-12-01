"""Build a rough NHANES 2005-2006 dataset for prototyping the models.

This is a first, quick dataset so the replication network and the FT-Transformer
can be built while the full 2005-2014 dataset is being cleaned. It does NOT yet
use the paper's 157 variables: it takes a handful of NHANES files, merges them,
and keeps the numeric columns that are mostly complete.

Run from the repository root:

    python python_scripts/make_rough_dataset.py

Output: data/processed/nhanes_2005_2006_rough.csv
(the data/ folder is ignored by Git, so the data is never committed)
"""

from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

CYCLE = "2005-2006"
BEGIN_YEAR = 2005
SUFFIX = "D"  # NHANES file suffix: D = 2005-06, E = 2007-08, F = 2009-10, G = 2011-12, H = 2013-14

# NHANES files to merge. DPQ is required (it holds the PHQ-9 label).
# The rest are a rough selection of predictors; swap freely for now.
FILES = {
    "DEMO": "Demographics",
    "DPQ": "Depression screener (PHQ-9), used only for the label",
    "BMX": "Body measures",
    "BPX": "Blood pressure",
    "SLQ": "Sleep disorders",
    "SMQ": "Smoking",
    "PAQ": "Physical activity",
    "TCHOL": "Total cholesterol (lab)",
}

# If a link stops working, open the file's documentation page on the CDC site
# (same address ending in .htm) and copy the "Data [XPT]" link instead.
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"

RAW_DIR = Path("data/raw") / CYCLE
OUT_PATH = Path("data/processed/nhanes_2005_2006_rough.csv")

MIN_AGE = 18                # adults only
MAX_MISSING_SHARE = 0.25    # drop feature columns with more than 25% missing values

PHQ9_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]  # DPQ010 ... DPQ090
PHQ9_CUTOFF = 10

# Columns that are IDs, survey-design variables or duplicates, not predictors.
NON_FEATURES = {
    "SEQN",       # participant ID
    "SDDSRVYR",   # data release cycle
    "RIDSTATR",   # interview/exam status
    "RIDAGEMN",   # age in months (duplicate of age in years)
    "RIDAGEEX",   # exam age in months (duplicate)
    "SDMVPSU",    # survey design: primary sampling unit
    "SDMVSTRA",   # survey design: stratum
}
NON_FEATURE_PREFIXES = ("WT",)  # survey weights, e.g. WTINT2YR, WTMEC2YR


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------

def download(name: str) -> Path:
    """Download one NHANES .xpt file into data/raw/<cycle>/ (skipped if already there)."""
    file_name = f"{name}_{SUFFIX}"
    path = RAW_DIR / f"{file_name}.xpt"
    if path.exists():
        return path

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    url = BASE_URL.format(year=BEGIN_YEAR, name=file_name)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()

    # A real XPT file starts with this header; anything else is usually an error page.
    if not content.startswith(b"HEADER RECORD"):
        raise ValueError(
            f"{url} did not return an XPT file. Check the link on the file's "
            f"documentation page ({url[:-4]}.htm)."
        )
    path.write_bytes(content)
    print(f"Downloaded {file_name} ({len(content) / 1e6:.1f} MB)")
    return path


def read_xpt(path: Path) -> pd.DataFrame:
    """Read an NHANES .xpt file and fix pandas' tiny-number artifact for zeros."""
    df = pd.read_sas(path, format="xport")
    # pandas reads exact zeros in XPT files as tiny numbers like 5.4e-79.
    # Without this fix, PHQ-9 answers of 0 ("not at all") would not equal 0.
    numeric = df.select_dtypes("number").columns
    df[numeric] = df[numeric].mask(df[numeric].abs() < 1e-30, 0.0)
    df["SEQN"] = df["SEQN"].astype(int)
    return df


def build_label(dpq: pd.DataFrame) -> pd.DataFrame:
    """PHQ-9 score and binary depression label, for people with all nine items answered."""
    items = dpq[PHQ9_ITEMS].replace({7: np.nan, 9: np.nan})  # 7 = refused, 9 = don't know
    complete = items.notna().all(axis=1)
    label = pd.DataFrame({
        "SEQN": dpq.loc[complete, "SEQN"],
        "phq9_score": items.loc[complete].sum(axis=1).astype(int),
    })
    label["depressed"] = (label["phq9_score"] >= PHQ9_CUTOFF).astype(int)
    return label


def merge_files(label: pd.DataFrame, tables: dict) -> pd.DataFrame:
    """Start from people with a label, add demographics, then the other files."""
    df = label.merge(tables["DEMO"], on="SEQN", how="inner")
    for name, table in tables.items():
        if name in ("DEMO", "DPQ"):
            continue
        df = df.merge(table, on="SEQN", how="left")
    return df[df["RIDAGEYR"] >= MIN_AGE].reset_index(drop=True)


def select_features(df: pd.DataFrame, dpq_columns) -> list:
    """Numeric, mostly complete, non-constant columns that are real predictors."""
    excluded = set(dpq_columns) | NON_FEATURES | {"phq9_score", "depressed"}
    candidates = [
        col for col in df.columns
        if col not in excluded
        and not col.startswith(NON_FEATURE_PREFIXES)
        and pd.api.types.is_numeric_dtype(df[col])
    ]
    missing_share = df[candidates].isna().mean()
    mostly_complete = [col for col in candidates if missing_share[col] <= MAX_MISSING_SHARE]
    return [col for col in mostly_complete if df[col].nunique(dropna=True) > 1]


def main() -> None:
    tables = {name: read_xpt(download(name)) for name in FILES}

    label = build_label(tables["DPQ"])
    df = merge_files(label, tables)
    features = select_features(df, tables["DPQ"].columns)

    out = df[["SEQN", "phq9_score", "depressed"] + features].copy()
    out.insert(1, "cycle", CYCLE)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_PATH, index=False)

    print(f"\nSaved {OUT_PATH}")
    print(f"Participants: {len(out):,}")
    print(f"Features:     {len(features)}")
    print(f"Depressed:    {out['depressed'].mean():.1%} (PHQ-9 >= {PHQ9_CUTOFF})")
    print(f"Missing values left in features: {out[features].isna().mean().mean():.1%} "
          f"(impute them in the model pipeline, fitted on training data only)")


if __name__ == "__main__":
    main()
