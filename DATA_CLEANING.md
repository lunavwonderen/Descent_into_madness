# Data cleaning: NHANES 2005–2014

Notebook: `python_scripts/01_download_nhanes.ipynb` (run with Restart → Run All; it downloads all NHANES files and rebuilds every dataset).

## Output files

Data files are in `data/processed/` (not on GitHub; regenerate with the notebook or get them from the shared drive):

- `train_unimputed.pkl`, `val_unimputed.pkl`, `test_unimputed.pkl`: the cleaned data, with missing values still as NaN and not standardised. Columns: `SEQN`, `cycle`, `depressed` + the 145 input variables (148 in total).

In `metadata/` (on GitHub): `variable_types.json` (continuous/categorical variables), `dropped_variables.csv`, `lookup_all_cycles.csv`, `availability_all_cycles.csv`, `oh2019_157_variables.csv`.

Loading:

```python
train = pd.read_pickle("../data/processed/train_unimputed.pkl")
X_train = train.drop(columns=["SEQN", "cycle", "depressed"])
y_train = train["depressed"]
```

## Splits

- Training part: 16,548 participants (cycles D–G, 2005–2012), 8.6% depressed
- Validation: 4,137 participants (D–G), 8.6% depressed; stratified split, `random_state=42`
- Test: 5,372 participants (cycle H, 2013–2014), 9.5% depressed; use **only once**, for the final evaluation
- **10-fold cross-validation (2005–2012):** like the paper, the models use 10-fold CV. The training part and the validation set are put back together (all 20,685 people) and split into 10 stratified chunks. The folds are created **once** in `python_scripts/02_make_cv_splits.ipynb` and saved in `metadata/cv_splits.csv`, so all models use exactly the same folds. Each chunk is left out once: the model is trained on the other 9 chunks (with a 20% slice of them used for early stopping and the threshold, and preprocessing fitted on the rest), and then tested on the left-out chunk. The 10 results are averaged.
- **Final test (2013–2014):** the final models are tested only once on 2013–2014 and compared with the paper's cross-temporal AUC of 0.92. How the final model is trained before this test is described in the model notebooks.
- **LLM comparison:** the LLM is not trained, so it does not use the training part. 1,050 people from the validation set are used (50 to try out the prompt, 1,000 to choose the threshold); the comparison itself is done on 1,000 test participants.
- **No architecture search:** we take the paper's chosen architecture (5 layers × 500 nodes).
- Choices like early stopping and the decision threshold are never made on the test set.

## Label and sample

- `depressed` = 1 if PHQ-9 score ≥ 10 (all 9 items valid), otherwise 0. PHQ-9 items and score are removed from the data.
- 26,057 participants (paper: 26,064), 2,294 positive (8.8%) vs the paper's 2,094 (8.0%). Not explained by the cutoff; we follow the paper's stated definition.
- Adults only (18+, via the public PHQ-9 files); 18-year-olds are kept.
- Depression share is lower in cycle D (6.2%), a real difference confirmed by CDC reports. As a result, the test set has a slightly higher share than the training data: this may affect **calibration** of predicted probabilities, not AUC.

## Variables

- **145 instead of the paper's 157 variables:** 12 are not publicly available in 2013–2014 and were dropped from all cycles (see `dropped_variables.csv`), including `HSQ480` (days of poor mental health), the strongest predictor in the paper's logistic regression.
- The paper lists `KIQ042` only for deep learning and `PFQ059` only for logistic regression; we followed the **deep-learning list**.
- **Administrative variables** are kept as in the paper (e.g. `SMAQUEX2`, `HSAQUEX`, `PAAQUEX`, `BMDSTATS`, the language variables). They describe how data were collected, not health; do not interpret them as risk factors.
- **Variables without variation:** `HSAQUEX` and `PAAQUEX` are **constant** in all sets (no information). `SMAQUEX2` is constant **in the test set only** (2013–2014), but varies in training; whatever a model learns from it cannot help on the test set. A constant column has SD 0: scikit-learn's `StandardScaler` then leaves it at 0 instead of dividing by zero.
- **Nominal categories** (e.g. race `RIDRETH1`, marital status `DMDMARTL`, occupation `OCD390G`) have codes without order; how they are encoded depends on the model (see the model notebooks).
- **Near-label variable** for the leakage ablation: `HUQ090` (seen a mental health professional in the past year).

## Missing data and preprocessing

- Refused/don't know codes were recoded to NaN per variable and per cycle, using the NHANES codebooks.
- **No imputation or standardisation in the data cleaning notebook.** Each model does its own preprocessing on the unimputed files, fitted on its own training data only (the training part, or the training chunks within every CV fold) and applied unchanged to validation and test, so nothing leaks. The models handle missing values differently; see each model's notebook for details. Lists of continuous (55) and categorical (90) variables are in `variable_types.json`.
- **Blood metals** (`LBXBCD`, `LBXBPB`, `LBXTHG`): about half of the test set is missing (random half-sample in 2013–2014), so about half of these values are filled in by the models.
- `BPQ060` was **filled in logically** in cycles G and H (skip pattern via `BPQ080`).
- Several variables are missing because of **skip patterns** (e.g. `ALQ120Q`), so missingness carries information. Simple imputation partly loses it; methods that mark missing values explicitly can partly keep it.
- **Survey weights are ignored**, as in the paper.

## Setup

- Python version: see `README.md`; all packages are listed in `requirements.txt`.
- `.pkl` files may fail to load with a different pandas version; use the same package versions.