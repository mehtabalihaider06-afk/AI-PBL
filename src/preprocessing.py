"""Leakage-aware preprocessing for the credit-card anomaly study.

What this module does
----------------------
1. Load the Kaggle / ULB credit-card file.
2. Report its size, missing values, duplicate rows, and class counts.
3. Remove exact duplicate rows before any split, so the same transaction
   cannot appear in both training and testing.
4. Separate features (X) from the fraud label (y).
5. Build three disjoint subsets:
      fit        -> used later to train unsupervised models and to fit the scaler
      validation -> used later only to choose an anomaly threshold
      test       -> untouched until the final evaluation
6. Fit RobustScaler on Time and Amount from the fit subset only.

What the fraud label is allowed to do
--------------------------------------
The label is used to describe the data and to stratify the splits, so the
rare fraud rows are not all pushed into one subset by chance. It is not a
column of X, and it is not used to fit the scaler.

Confirmed experiment choices
----------------------------
- Drop exact extra copies, and report both the original counts and the
  counts after removal.
- Choose the later anomaly threshold on the validation slice by maximising
  F1. Fitting stays unsupervised. That threshold step is not done here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "Data" / "creditcard.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.20
# Share of the training portion held out for threshold selection.
VALIDATION_SIZE = 0.20
LABEL_COLUMN = "Class"
SCALE_COLUMNS = ["Time", "Amount"]


@dataclass
class PreparedData:
    """Scaled features and labels for the three subsets, plus the fitted scaler."""

    X_fit: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_fit: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    scaler: RobustScaler
    feature_columns: list[str]
    report: dict


def load_raw_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the transaction file. The label column is still present."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    return pd.read_csv(path)


def describe_frame(df: pd.DataFrame) -> dict:
    """Summarise shape, missing values, duplicates, and the Class balance."""
    class_counts = df[LABEL_COLUMN].value_counts().sort_index()
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": [str(column) for column in df.columns],
        "missing_values": int(df.isna().sum().sum()),
        "extra_duplicate_rows": int(df.duplicated().sum()),
        "legitimate_transactions": int(class_counts.get(0, 0)),
        "fraudulent_transactions": int(class_counts.get(1, 0)),
    }


def remove_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep the first copy of each identical row and reset the index.

    ``DataFrame.duplicated()`` counts the extra copies only. Dropping those
    copies is what ``drop_duplicates(keep='first')`` does.
    """
    return df.drop_duplicates(keep="first").reset_index(drop=True)


def separate_features_and_label(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Return X without Class, the label series, and the feature order."""
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Expected a '{LABEL_COLUMN}' column.")
    feature_columns = [column for column in df.columns if column != LABEL_COLUMN]
    features = df.loc[:, feature_columns].copy()
    labels = df[LABEL_COLUMN].astype(int).copy()
    return features, labels, feature_columns


def split_fit_validation_test(
    features: pd.DataFrame,
    labels: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create disjoint fit, validation, and test subsets.

    The first split holds out 20% as the final test set. The second split
    holds out 20% of the remaining training rows as validation. Both splits
    are stratified and use the same random seed.

    Stratification looks at the label, but only to preserve the fraud rate
    inside each subset. The label is not given to any anomaly detector.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=TEST_SIZE,
        stratify=labels,
        random_state=RANDOM_STATE,
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VALIDATION_SIZE,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )
    return X_fit, X_val, X_test, y_fit, y_val, y_test


def scale_time_and_amount(
    X_fit: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, RobustScaler]:
    """Fit RobustScaler on the fit subset, then transform all three subsets.

    V1-V28 are already principal components supplied by the dataset authors,
    so they are left unchanged. Only Time and Amount are scaled.

    RobustScaler subtracts the median and divides by the interquartile range.
    Those two statistics are estimated from the fit rows only. Validation and
    test amounts cannot move the median or the scale.
    """
    missing = [column for column in SCALE_COLUMNS if column not in X_fit.columns]
    if missing:
        raise ValueError(f"Cannot scale missing columns: {missing}")

    scaler = RobustScaler()
    scaler.fit(X_fit.loc[:, SCALE_COLUMNS])

    def _transform(frame: pd.DataFrame) -> pd.DataFrame:
        scaled = frame.copy()
        scaled.loc[:, SCALE_COLUMNS] = scaler.transform(frame.loc[:, SCALE_COLUMNS])
        return scaled

    return _transform(X_fit), _transform(X_val), _transform(X_test), scaler


def _subset_counts(labels: pd.Series) -> dict:
    return {
        "rows": int(labels.shape[0]),
        "legitimate": int((labels == 0).sum()),
        "fraud": int((labels == 1).sum()),
        "fraud_share": float(labels.mean()),
    }


def prepare_dataset(path: Path = DATA_PATH) -> PreparedData:
    """Run the full preprocessing pipeline and return the three subsets."""
    raw = load_raw_dataset(path)
    original_summary = describe_frame(raw)
    deduplicated = remove_exact_duplicates(raw)
    deduplicated_summary = describe_frame(deduplicated)

    features, labels, feature_columns = separate_features_and_label(deduplicated)
    X_fit, X_val, X_test, y_fit, y_val, y_test = split_fit_validation_test(features, labels)
    X_fit, X_val, X_test, scaler = scale_time_and_amount(X_fit, X_val, X_test)

    report = {
        "dataset_path": str(path),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "validation_size_within_training": VALIDATION_SIZE,
        "scaled_columns": SCALE_COLUMNS,
        "unscaled_columns": [column for column in feature_columns if column not in SCALE_COLUMNS],
        "feature_columns": feature_columns,
        "original_file": original_summary,
        "after_duplicate_removal": deduplicated_summary,
        "duplicates_removed": int(
            original_summary["rows"] - deduplicated_summary["rows"]
        ),
        "fraud_rows_removed_as_duplicates": int(
            original_summary["fraudulent_transactions"]
            - deduplicated_summary["fraudulent_transactions"]
        ),
        "splits": {
            "fit": _subset_counts(y_fit),
            "validation": _subset_counts(y_val),
            "test": _subset_counts(y_test),
        },
        "scaler": {
            "type": "RobustScaler",
            "fitted_on": "fit split only",
            "columns": SCALE_COLUMNS,
            "center_median": [float(value) for value in scaler.center_],
            "scale_iqr": [float(value) for value in scaler.scale_],
        },
        "label_policy": (
            "Class is excluded from X. It is used only to describe the dataset "
            "and to stratify the fit, validation, and test splits. The anomaly "
            "threshold will later be chosen on validation labels and then frozen. "
            "Test labels stay unused until final metrics are calculated."
        ),
    }
    return PreparedData(
        X_fit=X_fit,
        X_val=X_val,
        X_test=X_test,
        y_fit=y_fit,
        y_val=y_val,
        y_test=y_test,
        scaler=scaler,
        feature_columns=feature_columns,
        report=report,
    )


def assert_pipeline_invariants(prepared: PreparedData, raw: pd.DataFrame) -> list[str]:
    """Check the rules that protect the experiment from leakage. Raise on failure.

    The scaler checks use the original unscaled values, recovered by row index
    from the deduplicated file. They do not use the scaler's own inverse
    transform, because that would only prove the scaler is internally consistent.
    """
    checks: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise AssertionError(message)
        checks.append(message)

    require(LABEL_COLUMN not in prepared.X_fit.columns, "Class is absent from the fit features")
    require(LABEL_COLUMN not in prepared.X_val.columns, "Class is absent from the validation features")
    require(LABEL_COLUMN not in prepared.X_test.columns, "Class is absent from the test features")
    require(
        list(prepared.X_fit.columns) == prepared.feature_columns,
        "Feature order matches the source file, with Class removed",
    )

    fit_index = set(prepared.X_fit.index)
    val_index = set(prepared.X_val.index)
    test_index = set(prepared.X_test.index)
    require(fit_index.isdisjoint(val_index), "Fit and validation rows do not overlap")
    require(fit_index.isdisjoint(test_index), "Fit and test rows do not overlap")
    require(val_index.isdisjoint(test_index), "Validation and test rows do not overlap")
    require(
        len(fit_index) + len(val_index) + len(test_index) == len(raw.drop_duplicates()),
        "The three subsets together contain every deduplicated row exactly once",
    )

    dedup_fraud = int(raw.drop_duplicates()[LABEL_COLUMN].sum())
    split_fraud = int(prepared.y_fit.sum() + prepared.y_val.sum() + prepared.y_test.sum())
    require(split_fraud == dedup_fraud, "Every remaining fraud row is in exactly one subset")
    require(int(prepared.y_fit.sum()) > 0, "The fit subset contains fraud rows")
    require(int(prepared.y_val.sum()) > 0, "The validation subset contains fraud rows")
    require(int(prepared.y_test.sum()) > 0, "The test subset contains fraud rows")

    # The saved scaler must match the fit-subset median and IQR, and it must
    # differ from a scaler that was allowed to see the validation rows.
    deduplicated = remove_exact_duplicates(raw)
    unscaled_fit = deduplicated.loc[prepared.X_fit.index, SCALE_COLUMNS]
    unscaled_val = deduplicated.loc[prepared.X_val.index, SCALE_COLUMNS]
    reference = RobustScaler().fit(unscaled_fit)
    require(
        abs(float(prepared.scaler.center_[0]) - float(reference.center_[0])) < 1e-9,
        "Scaler Time centre equals a RobustScaler fitted on the fit rows only",
    )
    require(
        abs(float(prepared.scaler.center_[1]) - float(reference.center_[1])) < 1e-9,
        "Scaler Amount centre equals a RobustScaler fitted on the fit rows only",
    )
    require(
        abs(float(prepared.scaler.scale_[0]) - float(reference.scale_[0])) < 1e-9,
        "Scaler Time scale equals a RobustScaler fitted on the fit rows only",
    )
    require(
        abs(float(prepared.scaler.scale_[1]) - float(reference.scale_[1])) < 1e-9,
        "Scaler Amount scale equals a RobustScaler fitted on the fit rows only",
    )

    leaked = RobustScaler().fit(pd.concat([unscaled_fit, unscaled_val], ignore_index=True))
    require(
        abs(float(leaked.center_[0]) - float(prepared.scaler.center_[0])) > 1e-6
        or abs(float(leaked.scale_[0]) - float(prepared.scaler.scale_[0])) > 1e-6,
        "Fitting on fit+validation would change the scaler, so validation rows were not included",
    )
    require(prepared.report["original_file"]["missing_values"] == 0, "The raw file has no missing values")
    require(
        prepared.report["after_duplicate_removal"]["extra_duplicate_rows"] == 0,
        "No exact duplicate rows remain after removal",
    )
    return checks


def write_outputs(prepared: PreparedData) -> tuple[Path, Path, Path]:
    """Save the scaler, a JSON config, and a plain-language report."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    scaler_path = MODELS_DIR / "robust_scaler.pkl"
    config_path = MODELS_DIR / "preprocessing_config.json"
    report_path = OUTPUTS_DIR / "preprocessing_report.txt"

    joblib.dump(prepared.scaler, scaler_path)
    config_path.write_text(json.dumps(prepared.report, indent=2), encoding="utf-8")
    report_path.write_text(_render_report(prepared.report), encoding="utf-8")
    return scaler_path, config_path, report_path


def _render_report(report: dict) -> str:
    original = report["original_file"]
    cleaned = report["after_duplicate_removal"]
    fit_counts = report["splits"]["fit"]
    val_counts = report["splits"]["validation"]
    test_counts = report["splits"]["test"]
    scaler = report["scaler"]
    lines = [
        "Preprocessing report",
        "====================",
        "",
        "This report was produced by src/preprocessing.py.",
        "No anomaly-detection model was trained.",
        "",
        "Original file",
        "-------------",
        f"Path: {report['dataset_path']}",
        f"Rows: {original['rows']}",
        f"Columns: {original['columns']}",
        f"Column order: {', '.join(original['column_names'])}",
        f"Missing values: {original['missing_values']}",
        f"Legitimate transactions (Class 0): {original['legitimate_transactions']}",
        f"Fraudulent transactions (Class 1): {original['fraudulent_transactions']}",
        f"Extra exact-duplicate rows: {original['extra_duplicate_rows']}",
        "",
        "After removing exact duplicate rows",
        "------------------------------------",
        f"Rows removed: {report['duplicates_removed']}",
        f"Fraud rows among those removed copies: {report['fraud_rows_removed_as_duplicates']}",
        f"Rows remaining: {cleaned['rows']}",
        f"Legitimate transactions remaining: {cleaned['legitimate_transactions']}",
        f"Fraudulent transactions remaining: {cleaned['fraudulent_transactions']}",
        f"Extra duplicate rows remaining: {cleaned['extra_duplicate_rows']}",
        "",
        "The published dataset description stays 284,807 transactions and 492 fraud labels.",
        "The modelling splits below use the table after duplicate removal.",
        "",
        "Splits",
        "------",
        f"Random seed: {report['random_state']}",
        "First split: 80% training and 20% test, stratified on Class.",
        "Second split: the training portion is divided again into 80% fit and 20% validation, also stratified.",
        "The label is used only so each subset keeps a similar fraud rate.",
        "",
        f"Fit rows: {fit_counts['rows']} (legitimate {fit_counts['legitimate']}, fraud {fit_counts['fraud']})",
        f"Validation rows: {val_counts['rows']} (legitimate {val_counts['legitimate']}, fraud {val_counts['fraud']})",
        f"Test rows: {test_counts['rows']} (legitimate {test_counts['legitimate']}, fraud {test_counts['fraud']})",
        "",
        "Scaler",
        "------",
        "RobustScaler was fitted on Time and Amount from the fit rows only.",
        "V1-V28 were not scaled.",
        f"Time median (centre): {scaler['center_median'][0]}",
        f"Time interquartile range (scale): {scaler['scale_iqr'][0]}",
        f"Amount median (centre): {scaler['center_median'][1]}",
        f"Amount interquartile range (scale): {scaler['scale_iqr'][1]}",
        "",
        "Label policy",
        "------------",
        report["label_policy"],
        "",
        "The test subset has not been used to fit a model or to choose a threshold.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    raw = load_raw_dataset()
    prepared = prepare_dataset()
    checks = assert_pipeline_invariants(prepared, raw)
    scaler_path, config_path, report_path = write_outputs(prepared)
    print(f"Scaler: {scaler_path}")
    print(f"Config: {config_path}")
    print(f"Report: {report_path}")
    print(f"Checks passed: {len(checks)}")
    for check in checks:
        print(f"PASS: {check}")


if __name__ == "__main__":
    main()
