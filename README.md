# Descent into Madness

A Python project repository for our deep learning project: replicating and extending Oh et al. (2019), who used a deep neural network to identify depression in NHANES data.

## Running the final notebook

### On Google Colab (main route)

The final results were run on Google Colab (Python 3.13), and `requirements.txt` pins the package versions installed there.

1. Open [Google Colab](https://colab.research.google.com) and upload `final_notebook.ipynb` (File → Upload notebook).
2. Click **Runtime → Run all**. The default CPU runtime is enough: the notebook trains no models, so it needs no GPU.

The first code cell downloads (clones) this repository and installs the packages from `requirements.txt`. If the cleaned data is missing, which is the case in every new Colab session, the notebook runs the data cleaning itself (several minutes, it downloads the NHANES files from the CDC website). The warning that `google-colab` requires pandas 2.2.3 can be ignored: the data files need pandas 3.

### Locally (alternative)

1. Download (clone) the repository and go to its folder:

   ```bash
   git clone https://github.com/lunavwonderen/Descent_into_madness.git
   cd Descent_into_madness
   ```

2. Check that you have Python 3.12 or 3.13 (`python --version`). The data files are saved with pandas 3, which needs Python 3.11 or newer.
3. Create and activate a virtual environment in the repository folder:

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

4. Install the packages:

   ```bash
   pip install -r requirements.txt
   ```

5. Open `final_notebook.ipynb` in VS Code, select `.venv` as the kernel (Select Kernel → Python Environments → `.venv`) and run **Restart → Run All**. The Colab cell is skipped automatically on a laptop.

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
  - `model_comparison_utils.py` holds the functions for comparing the models on the test set: loading the saved predictions, the metrics per model, the bootstrap with 95% confidence intervals (per model and for the differences between models) and the ROC/precision–recall plots. The final notebook uses them in 3.1 and 3.2.
- `Feed_Forward_Replication/` holds the replication of the feedforward network of Oh et al. (2019):
  - `feed_forward_replication_development.ipynb` tests the training choices against the paper's settings: Gaussian N(0, 1) vs Xavier initialisation, full-batch L-BFGS (closest available to the paper's scaled conjugate gradient) vs AdamW with mini-batches (as the FT-Transformer), a saturation check and an over/underfitting check. Its conclusion lists the chosen settings and why.
  - `feed_forward_replication_final.ipynb` runs the 10-fold cross-validation with the chosen settings, and then trains the network on the cross-temporal split (trained on 2005–2012, test set 2013–2014, evaluated only once at the very end), including the over/underfitting check. Its saved results were run on Google Colab with a GPU runtime (Tesla T4), so reproduce them there: running it locally gives slightly different numbers.
  - `outputs/` holds the saved model (`.pt`), its settings and results (`_results.json`, including the decision threshold, the validation and test metrics and the over/underfitting check), the predicted probability per participant (`_val_predictions.csv` and `_test_predictions.csv`, used by the model comparison), the CV results and the results of the development checks (`development_checks.json`).
- `logistic_regression/` holds the logistic regression baseline:
  - `logistic_regression_baseline.ipynb` fits a logistic regression without regularisation, with the same preprocessing as the feedforward network (`preprocessing_flat.py`, with missing indicators), the same CV folds, and the same threshold rule, metrics and over/underfitting check (`training_utils.py`). It runs the 10-fold cross-validation first and then the cross-temporal split. Its saved results were run on Google Colab with a GPU runtime (Tesla T4), so reproduce them there: running it locally gives slightly different numbers.
  - `outputs/` holds its results file (`_results.json`, including the decision threshold, the validation and test metrics and the over/underfitting check), the predicted probability per participant (`_val_predictions.csv` and `_test_predictions.csv`) and the CV results.
- `FT-Transformer/` holds our extension of the paper, the FT-Transformer (Gorishniy et al., 2021):
  - `ft_transformer_from_repo.ipynb` trains and evaluates the FT-Transformer on the cross-temporal split and with the 10-fold cross-validation. The model and training loop are adapted from the official repository (rtdl-revisiting-models). Its saved results were run on Google Colab with a GPU runtime (Tesla T4), so reproduce them there: running it locally gives slightly different numbers.
  - `outputs/` holds the saved model (`.pt`), its results file (`_results.json`), the predicted probability per participant (`_val_predictions.csv` and `_test_predictions.csv`) and the CV results.
- `SHAP_analysis/` holds `shap_analysis.ipynb`, which explains what the feedforward network and the FT-Transformer rely on (SHAP, Lundberg & Lee, 2017) and compares the two models' explanations. Its saved results were run on Google Colab with a GPU runtime (Tesla T4), so reproduce them there: running it locally gives slightly different numbers. `results/` holds its saved SHAP values, tables and figures, which the final notebook loads instead of recomputing them.
- `LLM_Comparison/` holds `llm_comparison.ipynb`, which compares a general-purpose LLM (Claude Haiku 5.5, without task-specific training) with the trained models: it turns each participant's data into a text profile, asks the LLM for the probability of depression, chooses the threshold on validation participants and evaluates it on 1,000 test participants. It needs an API key in a `.env` file. `outputs/` holds its results file and test predictions, so the LLM does not need to be called again.
- `Model_Comparison/` holds `model_comparison.ipynb`, which compares the feedforward network, the FT-Transformer, the logistic regression and the LLM on the same test participants, using `model_comparison_utils.py`.
- `figures/` holds the architecture figures of the feedforward network (`feedforward_architecture.png`, with the script that draws it, `feedforward_architecture.py`) and of the FT-Transformer (`ft_transformer_architecture.png`). The final notebook shows them from GitHub.
- `final_notebook.ipynb` is the final report: introduction, methods, results, conclusion, references and division of labour. It trains nothing itself. It reads the saved results and predictions of the model notebooks above and computes the comparisons and confidence intervals with the shared functions in `python_scripts/`.
- `metadata/` holds small reference files: the paper's variable list, the lookup of which NHANES file contains each variable per cycle, the dropped variables with reasons, the lists of continuous/categorical variables (`variable_types.json`), and the cross-validation folds (`cv_splits.csv`).
- `DATA_CLEANING.md` documents all data cleaning decisions and how to use the final datasets. **Read this before building the models.**
- `.gitignore` excludes Python cache files, virtual environments, the `data/` directory, the `.env` file with the API key, and system files.
- `data/` is intended for local project data. Its contents are ignored by Git and will not be included in commits.

## Reproducing the model results

The final notebook only reads the saved results, so the steps below are only needed to reproduce them. All model notebooks (and the SHAP analysis) were run on Google Colab with a GPU runtime (Runtime → Change runtime type → T4 GPU), so run them there to get the same results. Running them locally on a CPU gives slightly different numbers.

The data cleaning notebook `python_scripts/01_download_nhanes.ipynb` creates the cleaned data. The final notebook runs it automatically if the data is missing, but it can also be run on its own with **Restart → Run All**. It uses paths relative to its own folder, so it writes to the `data/` folder in the repository root. It needs an internet connection (it downloads the NHANES files from the CDC website) and takes several minutes.

It saves the final datasets to `data/processed/`:
- `train_unimputed.pkl`, `val_unimputed.pkl`, `test_unimputed.pkl`: the cleaned data, with missing values still as NaN. Each model does its own imputation and standardisation.

It also saves `metadata/variable_types.json`, the lists of continuous and categorical variables.

See `DATA_CLEANING.md` for what each file contains and how to load it.

The cross-validation folds are already in `metadata/cv_splits.csv`. Only run `python_scripts/02_make_cv_splits.ipynb` again if the datasets change. Then run the model notebooks: `Feed_Forward_Replication/feed_forward_replication_final.ipynb`, `logistic_regression/logistic_regression_baseline.ipynb` and `FT-Transformer/ft_transformer_from_repo.ipynb`. On Colab, each of them needs the files listed in its first cells uploaded to `/content`. Their results are saved in the `outputs/` folders, which the final notebook reads.
