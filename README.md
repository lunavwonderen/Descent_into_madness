# Descent into Madness

A Python project repository for our deep learning project: replicating and extending Oh et al. (2019), who used a deep neural network to identify depression in NHANES data.

## Getting started

The final results were run on Google Colab (GPU, Python 3.x). For local development, use Python 3.12 (check with `python --version`). The data files are saved with pandas 3, which needs Python 3.11 or newer.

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

On Intel Macs, torch 2.2.2 (the last version available for Intel Macs) only works with NumPy 1, so install with `pip install "numpy<2" -r requirements.txt --only-binary=:all:` instead.

To run Jupyter notebooks in VS Code, select `.venv` as the kernel (Select Kernel → Python Environments → `.venv`).

## Repository contents

- `requirements.txt` lists the Python libraries the project needs, so everyone can install them with one command. When you start using a new library, add it to this file.
- `python_scripts/` holds the shared notebooks and code:
  - `01_download_nhanes.ipynb` is the full data cleaning pipeline: it downloads NHANES 2005–2014, merges all cycles, builds the depression label, and creates the final train/validation/test datasets.
  - `02_make_cv_splits.ipynb` creates the 10 cross-validation folds once and saves them in `metadata/cv_splits.csv`, so all models use the same folds.
  - `variable_definitions.py` defines in one place which variables are continuous or categorical (loaded from `metadata/variable_types.json`) and which variables get no missing indicator, so every model's preprocessing uses the same definitions.
  - `preprocessing_flat.py` is the preprocessing for the models that take one flat table (logistic regression and feedforward network): filling in missing values and standardisation, optionally with 0/1 missing-indicator columns. It is fitted on the training part only (again in every CV fold) and applied unchanged to validation and test.
  - `preprocessing_ft.py` is the preprocessing for the FT-Transformer: continuous variables as numbers (with missing indicators) and categorical variables as row numbers for their embedding tables. It is also fitted on the training part only.
  - `models.py` defines the network architectures once (currently the feedforward network of Oh et al., 2019), so all notebooks use exactly the same design. It is also used to rebuild a saved model, e.g. for SHAP.
  - `training_utils.py` holds the helper functions shared by all models: saving and loading models, the CV folds, training with early stopping, the evaluation (decision threshold and metrics), the over/underfitting check (training vs validation AUC), saving predictions and the CV summary. The threshold, metric and over/underfitting functions only need labels and probabilities, so the logistic regression uses them too.
  - `shap_utils.py` holds the functions for the SHAP analysis: permutation SHAP for both networks, and functions to compare their explanations.
- `Feed_Forward_Replication/` holds the replication of the feedforward network of Oh et al. (2019):
  - `feed_forward_replication_development.ipynb` tests the training choices against the paper's settings: Gaussian N(0, 1) vs Xavier initialisation, full-batch L-BFGS (closest available to the paper's scaled conjugate gradient) vs AdamW with mini-batches (as the FT-Transformer), a saturation check and an over/underfitting check. Its conclusion lists the chosen settings and why.
  - `feed_forward_replication_final.ipynb` trains the network with the chosen settings on the cross-temporal split (trained on 2005–2012, test set 2013–2014, evaluated only once at the very end) and runs the 10-fold cross-validation.
  - `outputs/` holds the saved model (`.pt`), its settings and validation results (`_results.json`, including the decision threshold), the predicted probability per participant (`_val_predictions.csv`, used by the model comparison) and the CV results.
- `logistic_regression/` holds the logistic regression baseline:
  - `logistic_regression_baseline.ipynb` fits a logistic regression without regularisation, with the same preprocessing as the feedforward network (`preprocessing_flat.py`, with missing indicators), the same CV folds, and the same threshold rule and metrics (`training_utils.py`).
  - `outputs/` holds its results file (`_results.json`, including the decision threshold), the predicted probability per participant (`_val_predictions.csv`) and the CV results.
- `FT-Transformer/` holds our extension of the paper, the FT-Transformer (Gorishniy et al., 2021):
  - `ft_transformer_from_repo.ipynb` trains and evaluates the FT-Transformer on the cross-temporal split and with the 10-fold cross-validation. The model and training loop are adapted from the official repository (rtdl-revisiting-models). It needs a GPU (e.g. Colab).
  - `timing_gpu.ipynb` estimates the training time on a Colab GPU, to check that the full experiment is feasible.
  - `outputs/` holds its results file (`_results.json`) and predictions.
- `SHAP_analysis/` holds `shap_analysis.ipynb`, which explains what the feedforward network and the FT-Transformer rely on (SHAP; Lundberg & Lee, 2017) and compares the two models' explanations.
- `figures/` holds the scripts that draw the architecture figure of the FT-Transformer.
- `metadata/` holds small reference files: the paper's variable list, the lookup of which NHANES file contains each variable per cycle, the dropped variables with reasons, the lists of continuous/categorical variables (`variable_types.json`), and the cross-validation folds (`cv_splits.csv`).
- `DATA_CLEANING.md` documents all data cleaning decisions and how to use the final datasets. **Read this before building the models.**
- `.gitignore` excludes Python cache files, virtual environments, the `data/` directory, the `.env` file with the API key, and system files.
- `data/` is intended for local project data. Its contents are ignored by Git and will not be included in commits.

## Running the project

Open `python_scripts/01_download_nhanes.ipynb` in VS Code and run **Restart → Run All**. The notebook uses paths relative to its own folder, so it writes to the `data/` folder in the repository root. It needs an internet connection (it downloads the NHANES files from the CDC website) and takes several minutes.

It saves the final datasets to `data/processed/`:
- `train_unimputed.pkl`, `val_unimputed.pkl`, `test_unimputed.pkl`: the cleaned data, with missing values still as NaN. Each model does its own imputation and standardisation.

It also saves `metadata/variable_types.json`, the lists of continuous and categorical variables.

See `DATA_CLEANING.md` for what each file contains and how to load it.

The cross-validation folds are already in `metadata/cv_splits.csv`. Only run `python_scripts/02_make_cv_splits.ipynb` again if the datasets change. Then run the model notebooks: `Feed_Forward_Replication/feed_forward_replication_final.ipynb`, `logistic_regression/logistic_regression_baseline.ipynb` and `FT-Transformer/ft_transformer_from_repo.ipynb`.
