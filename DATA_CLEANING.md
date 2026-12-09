# Data cleaning: NHANES 2005–2014

Notebook: `python_scripts/01_download_nhanes.ipynb` (run with Restart → Run All; it downloads all NHANES files and rebuilds every dataset).

## Output files

Data files are in `data/processed/` (not on GitHub; regenerate with the notebook or get them from the shared drive):

- `train_preprocessed.pkl` → `X_train` + `y_train`
- `val_preprocessed.pkl` → `X_val` + `y_val`
- `test_preprocessed.pkl` → `X_test` + `y_test`
  Imputed + standardised; columns: `SEQN` + 145 input variables (X) + `depressed` (y). Ready for the replication network and logistic regression.
- `train_unimputed.pkl`, `val_unimputed.pkl`, `test_unimputed.pkl`: the same participants before imputation and standardisation (NaN still present), with `SEQN`, `cycle`, `depressed`. For models with their own preprocessing.
- `preprocessor.joblib`: the fitted preprocessing (learned on the training part).

In `metadata/` (on GitHub): `variable_types.json` (continuous/categorical variables), `dropped_variables.csv`, `lookup_all_cycles.csv`, `availability_all_cycles.csv`, `oh2019_157_variables.csv`.

Loading:

```python
train = pd.read_pickle("../data/processed/train_preprocessed.pkl")
X_train = train.drop(columns=["SEQN", "depressed"])
y_train = train["depressed"]
```

## Splits

- Training part: 16,548 participants (cycles D–G, 2005–2012), 8.6% depressed
- Validation: 4,137 participants (D–G), 8.6% depressed; stratified split, `random_state=42`
- Test: 5,372 participants (cycle H, 2013–2014), 9.5% depressed; use **only once**, for the final evaluation
- **10-fold cross-validation (2005–2012):** like the paper, the models use 10-fold CV. The training part and the validation set are put back together (all 20,685 people) and split into 10 chunks (`StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`). Each chunk is left out once: the model is trained on the other 9 chunks (with a new 20% slice of them used for early stopping and the threshold, and preprocessing fitted on the rest), and then tested on the left-out chunk. The 10 results are averaged. Same folds for all models.
- **Final test (2013–2014): still to decide.** Either the model is trained on the training part, with the epoch and threshold chosen on the validation set (option A), or it is trained on 100% of 2005–2012 and stopped at a fixed epoch (option B). Either way, the final model is tested only once on 2013–2014 and compared with the paper's cross-temporal AUC of 0.92.
- **LLM comparison:** the LLM is not trained, so it does not use the training part. A small part of the validation set is used to try out the prompt and choose the threshold; the comparison itself is done on 1,000 test participants.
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
- **Administrative variables** are kept as in the paper (e.g. `SMAQUEX2`, `HSAQUEX`, `PAAQUEX`, `BMDSTATS`, the language variables). They describe how data were collected, not health; do not interpret them as risk factors. `HSAQUEX` and `PAAQUEX` are **constant** in our data (no information); leave them out of the LLM text profiles.
- **Nominal categories** (e.g. race `RIDRETH1`, marital status `DMDMARTL`, occupation `OCD390G`) are treated as numbers in the replication, although their codes have no order.
- **Near-label variable** for the leakage ablation: `HUQ090` (seen a mental health professional in the past year).

## Missing data and preprocessing

- Refused/don't know codes were recoded to NaN per variable and per cycle, using the NHANES codebooks.
- Median imputation (55 continuous variables), mode imputation (90 categorical variables), then standardisation; all **fitted on the training part only**.
- **Categorical variables are standardised too** (as in the paper). For the FT-Transformer's categorical embeddings, use the **unimputed data**: categorical variables as indices 0, 1, 2, … (not the NHANES codes, not standardised); continuous variables imputed and standardised. Lists in `variable_types.json`.
- In the preprocessed data, columns are ordered **continuous first, then categorical**; always select columns by name.
- **Blood metals** (`LBXBCD`, `LBXBPB`, `LBXTHG`): about half of the test set is imputed (random half-sample in 2013–2014).
- `BPQ060` was **filled in logically** in cycles G and H (skip pattern via `BPQ080`).
- Several variables are missing because of **skip patterns** (e.g. `ALQ120Q`), so missingness carries information that imputation partly loses; a possible angle for the twist.
- **Survey weights are ignored**, as in the paper.
- The **preprocessed files** follow the replication network's preprocessing (median/mode imputation + standardisation). The FT-Transformer uses its **own preprocessing** (with a "missing" category for categorical variables), fitted from the unimputed files; see the FT-Transformer notebook.

## Setup

- Python 3.9.6; packages in `requirements.txt` (including `lxml`, `ipykernel`, `scikit-learn`).
- `.pkl` files may fail to load with a different pandas version; use the same package versions.