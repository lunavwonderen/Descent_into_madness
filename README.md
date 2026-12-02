# Descent into Madness

A Python project repository for our deep learning project: replicating and extending Oh et al. (2019), who used a deep neural network to identify depression in NHANES data.

## Getting started

✚ We use Python 3.9.6 (check with `python --version`), so everyone works with the same package versions.

Create and activate a virtual environment from the repository root:

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

✚ **macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then install the project's dependencies:

```bash
pip install -r requirements.txt
```

✚ To run Jupyter notebooks in VS Code, select `.venv` as the kernel (Select Kernel → Python Environments → `.venv`).

## Repository contents

- `requirements.txt` lists the Python libraries the project needs, so everyone can install them with one command. When you start using a new library, add it to this file.
- `python_scripts/` holds the project's Python scripts and notebooks:
  - `make_rough_dataset.py` downloads NHANES 2005–2006 data and builds a rough dataset for prototyping the models.
  - ✚ `01_download_nhanes.ipynb` is the full data cleaning pipeline: it downloads NHANES 2005–2014, merges all cycles, builds the depression label, and creates the final train/validation/test datasets.
- ✚ `metadata/` holds small reference files used by the data cleaning: the paper's variable list, the lookup of which NHANES file contains each variable per cycle, the dropped variables with reasons, and the lists of continuous/categorical variables.
- ✚ `DATA_CLEANING.md` documents all data cleaning decisions and how to use the final datasets. **Read this before building the models.**
- `.gitignore` excludes Python cache files, virtual environments, and the `data/` directory.
- `data/` is intended for local project data. Its contents are ignored by Git and will not be included in commits.

## Running the project

Run scripts from the repository root, so the `data/` folder is created in the right place. For example, to build the rough dataset:

```powershell
python python_scripts\make_rough_dataset.py
```

This saves the dataset to `data/processed/nhanes_2005_2006_rough.csv`.

✚ ### Full dataset (data cleaning notebook)

Open `python_scripts/01_download_nhanes.ipynb` in VS Code and run **Restart → Run All**. The notebook uses paths relative to its own folder, so it also writes to the `data/` folder in the repository root. It needs an internet connection (it downloads the NHANES files from the CDC website) and takes several minutes.

It saves the final datasets to `data/processed/`:
- `train_preprocessed.pkl`, `val_preprocessed.pkl`, `test_preprocessed.pkl`: imputed + standardised, ready for modelling
- `train_unimputed.pkl`, `val_unimputed.pkl`, `test_unimputed.pkl`: before imputation and standardisation
- `preprocessor.joblib`: the fitted preprocessing

See `DATA_CLEANING.md` for what each file contains and how to load it.