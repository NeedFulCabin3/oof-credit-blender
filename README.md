# OFF Credit Blender

Out-of-fold stacking ensemble for binary financial credit risk forecasting using scikit-learn.

## Overview

Single-family classifiers often miss complementary signal in tabular credit risk data: decision trees partition features along axis-aligned splits, gradient boosted trees refine residuals sequentially, and radial-basis support vector machines model non-linear margins in scaled feature space. Training a second-stage combiner on in-sample predictions creates data leakage and overstates confidence on risky accounts.

`oof-credit-blender` wraps a `StackingClassifier` inside a `ColumnTransformer` and `Pipeline` so preprocessing happens cleanly per split and base model probabilities are generated via `StratifiedKFold` out-of-fold cross-validation before fitting a `LogisticRegression` meta-estimator. You can run it against your own CSV dataset or fall back to a synthetic default-risk generator directly from terminal prompts.

## How It Works

1. **Dataset & Parameter Collection:** Prompts in the terminal for a CSV path (or generates a 2,500-row synthetic credit risk dataset with ~22% default rate), target column name, test split fraction, stratified cross-validation fold count, probability decision threshold, and random seed.
2. **Validation & Label Normalization:** Confirms file existence, non-empty tabular data, binary target cardinality, and numeric/categorical feature availability, mapping two-class targets to `{0, 1}` when needed.
3. **Stratified Split & Preprocessing:** Splits data with `train_test_split(..., stratify=y)` and constructs a `ColumnTransformer` applying `SimpleImputer(strategy="median")` + `StandardScaler()` to numeric columns and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` to categorical columns.
4. **Out-of-Fold Stacking:** Fits `RandomForestClassifier`, `GradientBoostingClassifier`, and `SVC(probability=True)` across `StratifiedKFold` splits via `StackingClassifier(..., stack_method="predict_proba")`, passing out-of-fold class-1 probabilities into `LogisticRegression`.
5. **Evaluation & Weight Inspection:** Computes held-out test ROC-AUC and a classification report at the chosen decision threshold, prints individual base-estimator test ROC-AUC scores, and reports the meta-learner coefficients assigned to each base model.

## Key Features

* **Heterogeneous Base Ensemble:** Pairs `RandomForestClassifier`, `GradientBoostingClassifier`, and probability-calibrated `SVC` (`kernel="rbf"`) under a `LogisticRegression` meta-learner.
* **Leak-Free Out-of-Fold Meta-Training:** Uses `StratifiedKFold` inside `StackingClassifier` so the meta-estimator trains on out-of-fold probability estimates rather than in-sample fits.
* **Type-Aware Preprocessing Pipeline:** Automatically separates numeric and categorical columns with imputation, scaling, and unknown-category-safe one-hot encoding.
* **Built-In Synthetic Fallback & Threshold Tuning:** Generates realistic credit-style features when no CSV is supplied and lets you adjust the classification threshold and CV fold count per run.
* **Input Bounds & Error Handling:** Validates paths, column names, integer/float ranges, and binary target counts with clear error messages instead of silent failures or `eval`.

## Tech Stack & Core Dependencies Breakdown

* **Python Target:** Python 3.10+ (uses built-in generic collection type hints like `tuple[pd.DataFrame, str]` and `pathlib.Path`).
* **Standard Library:** `pathlib.Path` for cross-platform file path handling and existence checks.
* **`scikit-learn` (`sklearn`):** Supplies `StackingClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, `SVC`, `LogisticRegression`, `ColumnTransformer`, `Pipeline`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `StratifiedKFold`, `train_test_split`, `roc_auc_score`, `classification_report`, and `make_classification`. Chosen as a cohesive, well-maintained estimator and pipeline ecosystem.
* **`pandas`:** Manages DataFrames, column type selection (`select_dtypes`), missing-value checks, and CSV ingestion via `read_csv`.
* **`numpy`:** Handles numeric array clipping, random number generation (`default_rng`), and probability thresholding.

## Environment & Web-Based Quick Start

Everything can be created and run in the browser using **GitHub Codespaces** (no local terminal required):

1. Open the repository on GitHub, click **Code** -> **Create codespace on main**, and wait for the browser editor and terminal to initialize.
2. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install numpy pandas scikit-learn
```

3. Optionally create a .env file in the repository root if your team wants to track local environment notes (the current script reads inputs directly from input() prompts rather than environment variables):

```bash
# Optional local notes for browser workspace runs
OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1
```

4. Run the script from the Codespace terminal:

```bash
python financial_risk_stacking.py
```

When prompted, press Enter to test with the synthetic credit risk dataset and accept defaults, or enter a path to a CSV file and customize the split, CV folds, threshold, and seed.

## Repository Structure

```bash
oof-credit-blender/
├── .github/
│   └── workflows/
│       └── ci.yml                  # Automated syntax, lint, and smoke-test check on pushes/PRs
├── .gitignore                      # Ignores virtualenvs, caches, artifacts, and local CSV/env files
├── financial_risk_stacking.py      # Main CLI script with data loading, stacking pipeline, and evaluation
└── README.md                       # Project documentation, setup guide, architecture, and roadmap
```

## Roadmap

** [ ] Add Unit & Integration Tests (pytest):** Add tests covering synthetic data generation, binary label normalization, out-of-range CLI input rejection, and held-out ROC-AUC output without requiring manual typing.

** [ ] Add Structured Logging & Model Persistence:** Replace plain print statements with Python's logging module and add an optional joblib export/load flow so fitted pipelines can be inspected or reused later.

** [ ] Add Type Checking & Linting Config:** Introduce pyproject.toml with ruff and mypy rules to enforce consistent formatting and static type checks across future modules.