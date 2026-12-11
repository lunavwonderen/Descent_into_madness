# Descent into Madness

A Python project repository for our deep learning project: replicating and extending Oh et al. (2019), who used a deep neural network to identify depression in NHANES data.

## Getting started

We use Python 3.9.6 (check with `python --version`), so everyone works with the same package versions.

Create and activate a virtual environment from the repository root:

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Then install the project's dependencies:

```bash
pip install -r requirements.txt
```

To run Jupyter notebooks in VS Code, select `.venv` as the kernel (Select Kernel → Python Environments → `.venv`).

## Repository contents

- `requirements.txt` lists the Python libraries the project needs, so everyone can install them with one command. When you start using a new library, add it to this file.
- `python_scripts/` holds the shared notebooks and code:
  - `01_download_nhanes.ipynb` is the full data cleaning pipeline: it downloads NHANES 2005–2014, merges all cycles, builds the depression label, and creates the final train/validation/test datasets.
  - `02_make_cv_splits.ipynb` creates the 10 cross-validation folds once and saves them in `metadata/cv_splits.csv`, so all models use the same folds.
  - `preprocessing_flat.py` is the preprocessing for the models that take one flat table (logistic regression and feedforward network): filling in missing values and standardisation, optionally with 0/1 missing-indicator columns. It is fitted on the training part only (again in every CV fold) and applied unchanged to validation and test.
  - `models.py` defines the network architectures once (currently the feedforward network of Oh et al., 2019), so all notebooks use exactly the same design. It is also used to rebuild a saved model, e.g. for SHAP.
  - `training_utils.py` holds the helper functions shared by the feedforward network and the FT-Transformer: saving and loading models, the CV folds, training, the evaluation (decision threshold and metrics) and the CV summary.
- `metadata/` holds small reference files used by the data cleaning: the paper's variable list, the lookup of which NHANES file contains each variable per cycle, the dropped variables with reasons, and the lists of continuous/categorical variables.
- `DATA_CLEANING.md` documents all data cleaning decisions and how to use the final datasets. **Read this before building the models.**
- `.gitignore` excludes Python cache files, virtual environments, the `data/` directory, the `.env` file with the API key, model outputs (except the small results files), and system files.
- `data/` is intended for local project data. Its contents are ignored by Git and will not be included in commits.

## Running the project

Open `python_scripts/01_download_nhanes.ipynb` in VS Code and run **Restart → Run All**. The notebook uses paths relative to its own folder, so it writes to the `data/` folder in the repository root. It needs an internet connection (it downloads the NHANES files from the CDC website) and takes several minutes.

It saves the final datasets to `data/processed/`:
- `train_unimputed.pkl`, `val_unimputed.pkl`, `test_unimputed.pkl`: the cleaned data, with missing values still as NaN. Each model does its own imputation and standardisation.

It also saves `metadata/variable_types.json`, the lists of continuous and categorical variables.

See `DATA_CLEANING.md` for what each file contains and how to load it.