# Credit Card Fraud Detection

Binary classification on the Kaggle Credit Card Fraud Detection dataset. PR-AUC
(average precision) is the primary model-selection and evaluation metric. The
reported confusion-matrix metrics use a probability threshold of 0.5.

## Setup and run

Requires Python 3.11 or later.

On macOS, install the OpenMP runtime required by XGBoost:

```bash
brew install libomp
```

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make all
```

The runner prefers the project-root `creditcard_clean.csv`, then checks
`data/raw/creditcard_clean.csv`. If neither cleaned file exists, it reads
`data/raw/creditcard.csv` or attempts the Kaggle API when credentials are
configured. Otherwise, download the dataset from
<https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>, extract
`creditcard.csv`, and place it in `data/raw/`.

`make all` runs the tests and then trains and evaluates all four models. It
performs a stratified 80/20 split, five-fold stratified cross-validation,
undersampling within training folds, and scaling fitted inside each training
fold. Models are selected by cross-validated PR-AUC.

## Results

Measured on the supplied 80/20 stratified split after duplicate removal. PR-AUC
is primary; the confusion-matrix threshold is 0.5.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.7421 | 0.9764 | 0.0985 | 0.8526 | 0.1767 |
| Random Forest | 0.7003 | 0.9725 | 0.2540 | 0.8421 | 0.3902 |
| Logistic Regression | 0.5537 | 0.9642 | 0.0968 | 0.8526 | 0.1738 |
| Decision Tree | 0.2110 | 0.9376 | 0.0499 | 0.8632 | 0.0944 |

`make train` refreshes the CSV table at `reports/results/model_metrics.csv`
and JSON metadata at `reports/results/model_metrics.json`.

## Local frontend and API

Train the models with `make all`, then start the app:

```bash
make app
```

Open <http://127.0.0.1:8001>. The frontend is in `frontend/` and the API is in
`backend/`. Upload a CSV containing `Time`, `V1` through `V28`, and `Amount`,
without `Class`. The local API accepts up to 500 rows per request:
`POST /api/predict`. Uploaded rows are processed in memory and are not saved.
Interactive API documentation is available at <http://127.0.0.1:8001/docs>.

## Folder map

- `data/raw/`: downloaded input data, excluded from Git
- `data/processed/`: deduplicated data, excluded from Git
- `frontend/`: local browser UI for CSV scoring and model comparison
- `backend/`: local FastAPI inference service
- `notebooks/`: EDA, cleaning, and modeling notebooks
- `src/`: data, preprocessing, models, evaluation, plots, and training
- `reports/figures/`: EDA and evaluation figures
- `reports/results/`: CSV and JSON metrics
- `models/`: fitted local model files
- `tests/`: preprocessing, leakage, stratification, and model smoke tests

## Group ownership

| Member | Ownership recorded in the project brief |
|---|---|
| Binu Gayak (R1) | Coordinator and research lead |
| Sayushma Khadka (R2) | Exploration, preprocessing and plots |
| Aashish Chand (R3) | Modeling lead and data cleaning |
| Tanisha Maharjan (R4) | Testing and quality |

Features `V1` to `V28` are anonymized. Results depend on the dataset file and
the pinned software versions; the probability threshold is fixed at 0.5 rather
than tuned for a particular operational cost.
