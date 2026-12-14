from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC


def generate_financial_risk_dataset(n_samples: int = 2500, random_state: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic financial credit/default risk dataset when no CSV is given."""
    # Overlapping classes and moderate label noise mirror real-world credit risk modeling.
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=7,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        weights=[0.78, 0.22],
        class_sep=0.85,
        flip_y=0.04,
        random_state=random_state,
    )

    rng = np.random.default_rng(random_state)
    feature_names = [
        "debt_to_income_ratio",
        "credit_utilization",
        "annual_income_log",
        "revol_balance_log",
        "delinquencies_24m",
        "credit_history_years",
        "recent_inquiries_6m",
        "loan_to_value",
        "cash_buffer_ratio",
        "payment_stress_index",
    ]
    df = pd.DataFrame(X, columns=feature_names)
    df["debt_to_income_ratio"] = np.clip(np.abs(df["debt_to_income_ratio"]) * 0.22 + 0.08, 0.02, 0.95)
    df["credit_utilization"] = np.clip(np.abs(df["credit_utilization"]) * 0.35 + 0.05, 0.0, 1.0)
    df["credit_history_years"] = np.clip(np.abs(df["credit_history_years"]) * 5.0 + 1.0, 0.5, 40.0)
    df["employment_type"] = rng.choice(
        ["salaried", "self_employed", "contract"],
        size=n_samples,
        p=[0.62, 0.23, 0.15],
    )
    df["default_risk"] = y
    return df


def load_dataset_from_user() -> tuple[pd.DataFrame, str]:
    """Prompt the user for a CSV path and target column, or fall back to synthetic data."""
    raw_path = input("Enter path to financial CSV dataset (press Enter for synthetic risk data): ").strip()
    if not raw_path:
        print("Using synthetic financial risk dataset (2,500 rows, ~22% high-risk/default rate).")
        return generate_financial_risk_dataset(), "default_risk"

    csv_path = Path(raw_path).expanduser()
    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(f"File not found: {csv_path}")

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV '{csv_path}': {exc}") from exc

    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    print(f"Available columns: {', '.join(df.columns)}")
    target_col = input("Enter target binary column name (default 'default_risk'): ").strip() or "default_risk"
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in dataset.")

    return df, target_col


def prompt_int_in_range(prompt: str, default: int, min_val: int, max_val: int) -> int:
    """Read an integer from stdin with bounds validation and a default value."""
    raw = input(f"{prompt} [default {default}, range {min_val}-{max_val}]: ").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Expected an integer, got '{raw}'.") from exc
    if not (min_val <= value <= max_val):
        raise ValueError(f"Value {value} out of allowed range [{min_val}, {max_val}].")
    return value


def prompt_float_in_range(prompt: str, default: float, min_val: float, max_val: float) -> float:
    """Read a float from stdin with bounds validation and a default value."""
    raw = input(f"{prompt} [default {default}, range {min_val}-{max_val}]: ").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Expected a number, got '{raw}'.") from exc
    if not (min_val <= value <= max_val):
        raise ValueError(f"Value {value} out of allowed range [{min_val}, {max_val}].")
    return value


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build separate preprocessing pipelines for numeric and categorical features."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    if not numeric_cols and not categorical_cols:
        raise ValueError("No usable feature columns found.")

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipe, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers)


def build_stacking_classifier(preprocessor: ColumnTransformer, cv_folds: int, random_state: int) -> Pipeline:
    """Assemble heterogeneous base estimators under a LogisticRegression meta-learner."""
    base_estimators = [
        (
            "rf",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=-1,
                random_state=random_state,
            ),
        ),
        (
            "gb",
            GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                random_state=random_state,
            ),
        ),
        (
            "svm",
            SVC(
                C=1.0,
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=random_state,
            ),
        ),
    ]

    # Calibrated/regularized logistic regression combines out-of-fold base probabilities
    # without overfitting to individual base models.
    meta_estimator = LogisticRegression(C=1.0, max_iter=1000, random_state=random_state)

    cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    stacking_clf = StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_estimator,
        stack_method="predict_proba",
        cv=cv_splitter,
        passthrough=False,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("stack", stacking_clf),
        ]
    )


def evaluate_models(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, threshold: float) -> None:
    """Print ROC-AUC, classification report, and base-model vs. meta-learner comparison."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    print("\n--- Stacked Ensemble Evaluation ---")
    print(f"Decision Threshold : {threshold:.2f}")
    print(f"Test ROC-AUC       : {roc_auc_score(y_test, y_proba):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    # Inspect individual fitted base estimators on the held-out test split.
    prep = model.named_steps["prep"]
    stack = model.named_steps["stack"]
    X_test_trans = prep.transform(X_test)

    print("--- Base Estimator ROC-AUC on Test Split ---")
    for name, est in zip(stack.named_estimators_.keys(), stack.estimators_):
        est_proba = est.predict_proba(X_test_trans)[:, 1]
        print(f"  {name:<6}: {roc_auc_score(y_test, est_proba):.4f}")

    meta = stack.final_estimator_
    weights = ", ".join(f"{name}={coef:.3f}" for name, coef in zip(stack.named_estimators_.keys(), meta.coef_[0]))
    print(f"\nMeta-Learner (LogisticRegression) weights: {weights}")


def main() -> None:
    try:
        df, target_col = load_dataset_from_user()
        test_size = prompt_float_in_range("Enter test split fraction", default=0.2, min_val=0.1, max_val=0.5)
        cv_folds = prompt_int_in_range("Enter out-of-fold CV splits", default=5, min_val=2, max_val=10)
        threshold = prompt_float_in_range("Enter risk decision threshold", default=0.5, min_val=0.05, max_val=0.95)
        random_state = prompt_int_in_range("Enter random seed", default=42, min_val=0, max_val=100_000)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"Input error: {exc}")
        return

    y = df[target_col]
    if y.nunique() != 2:
        print(f"Error: Target '{target_col}' must be binary (found {y.nunique()} unique classes).")
        return

    # Normalize binary labels to {0, 1} if needed.
    unique_vals = sorted(y.dropna().unique().tolist())
    if unique_vals != [0, 1]:
        mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
        y = y.map(mapping)
        print(f"Mapped target values {mapping[0]} -> 0 and {mapping[1]} -> 1.")

    X = df.drop(columns=[target_col])

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )
        preprocessor = build_preprocessor(X_train)
        model = build_stacking_classifier(preprocessor, cv_folds=cv_folds, random_state=random_state)
        model.fit(X_train, y_train)
    except Exception as exc:
        print(f"Model training failed: {exc}")
        return

    evaluate_models(model, X_test, y_test, threshold=threshold)


if __name__ == "__main__":
    main()