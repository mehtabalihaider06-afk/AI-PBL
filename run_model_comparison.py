"""Re-run the full 4-model anomaly comparison and refresh the artifacts.

Trains Isolation Forest, Mini-Batch K-Means, Local Outlier Factor, and
One-Class SVM on the fit split (unsupervised). Chooses one F1-optimal
operating threshold per model on the validation split, then evaluates each
model exactly once on the held-out test split with its frozen threshold.

Speed / subsample policy (documented):
  - Isolation Forest and Mini-Batch K-Means are fit on the FULL fit split
    (both scale linearly and are fast; IF took ~0.4s in Phase 4).
  - Local Outlier Factor and One-Class SVM are quadratic/cubic in the number
    of fitted rows, so they are fit on a *stratified 25,000-row subsample* of
    the fit split. Labels are used ONLY to stratify that subsample (preserve
    the rare-fraud rate); the detectors themselves remain unsupervised and
    never see the fraud label. On a dual-core CPU this keeps LOF + OCSVM well
    under 30 seconds.
  - Threshold selection and final evaluation always use the FULL validation /
    test splits, so reported metrics are comparable across all 4 models.

Outputs:
  - artifacts/fitted_models.pkl   -> dict {model_name: fitted_model}
  - models/model_config.json      -> thresholds for all 4 models added
  - outputs/model_comparison_results.csv -> one row per model (4 rows)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocessing import prepare_dataset  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

RANDOM_STATE = 42

# --- Speed policy ---------------------------------------------------------
# LOF / OCSVM are fit on this many (stratified) fit-split rows so the whole
# comparison finishes in under ~30 s on a dual-core CPU.
SUBSAMPLE_ROWS = 25_000

IF_PARAMS = dict(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
MBK_PARAMS = dict(n_clusters=2, batch_size=4096, random_state=42, n_init="auto")
LOF_PARAMS = dict(n_neighbors=20, novelty=True, n_jobs=-1)
OCSVM_PARAMS = dict(nu=0.002, kernel="rbf", gamma="scale")

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def anomaly_scores(name, model, X):
    """Return a numpy array where higher = more anomalous."""
    if name == "MiniBatchKMeans":
        return np.min(model.transform(X), axis=1)
    raw = model.decision_function(X)
    return -np.asarray(raw, dtype=float)  # higher = more anomalous


def predict_from_scores(scores, threshold):
    return (scores >= threshold).astype(int)


def choose_threshold(val_scores, y_val):
    """Pick the validation threshold that maximises F1."""
    y_val = np.asarray(y_val).astype(int)
    candidates = np.unique(
        np.quantile(val_scores, np.linspace(0.95, 0.9995, 41))
    )
    best = {"threshold": float(candidates[0]), "f1": -1.0, "y_pred": None}
    for thr in candidates:
        y_pred = predict_from_scores(val_scores, thr)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        if f1 > best["f1"]:
            best = {"threshold": float(thr), "f1": float(f1), "y_pred": y_pred}
    return best


def metrics_for(name, y_test, test_scores, threshold, fit_time, pred_time):
    y_pred = predict_from_scores(test_scores, threshold)
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "model": name,
        "fit_time_sec": round(float(fit_time), 4),
        "pred_time_sec": round(float(pred_time), 4),
        "threshold": round(float(threshold), 6),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_scores)), 4),
        "pr_auc": round(float(average_precision_score(y_test, test_scores)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def stratified_subsample(X, y, n_rows, random_state):
    """Return a stratified subsample of ``n_rows`` rows (labels only for the split)."""
    n_rows = min(int(n_rows), len(X))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=n_rows, random_state=random_state)
    for _, sub_idx in sss.split(X, y):
        return X.iloc[sub_idx], y.iloc[sub_idx]

def fit_with_subsample(model, X_fit, y_fit, name):
    """Fit ``model`` on the full fit split, or on a 25k stratified subsample
    for the slow quadratic detectors (LOF / OCSVM). Returns (model, fit_time, subsample_info)."""
    if name in ("LocalOutlierFactor", "OneClassSVM"):
        X_sub, _ = stratified_subsample(X_fit, y_fit, SUBSAMPLE_ROWS, RANDOM_STATE)
        t0 = time.perf_counter()
        model.fit(X_sub)
        fit_time = time.perf_counter() - t0
        info = f"subsampled_to_{len(X_sub)}_rows"
    else:
        t0 = time.perf_counter()
        model.fit(X_fit)
        fit_time = time.perf_counter() - t0
        info = f"full_fit_{len(X_fit)}_rows"
    return model, fit_time, info


def main() -> None:
    prepared = prepare_dataset()
    X_fit, X_val, X_test = prepared.X_fit, prepared.X_val, prepared.X_test
    y_fit, y_val, y_test = prepared.y_fit, prepared.y_val, prepared.y_test
    feature_columns = prepared.feature_columns
    scaler = prepared.scaler

    models = {
        "IsolationForest": IsolationForest(**IF_PARAMS),
        "MiniBatchKMeans": MiniBatchKMeans(**MBK_PARAMS),
        "LocalOutlierFactor": LocalOutlierFactor(**LOF_PARAMS),
        "OneClassSVM": OneClassSVM(**OCSVM_PARAMS),
    }

    results = []
    fitted = {}
    thresholds = {}
    scores_on_test = {}

    for name, model in models.items():
        model, fit_time, info = fit_with_subsample(model, X_fit, y_fit, name)

        t0 = time.perf_counter()
        val_scores = anomaly_scores(name, model, X_val)
        pred_time = time.perf_counter() - t0

        best = choose_threshold(val_scores, y_val)
        threshold = best["threshold"]
        val_f1 = best["f1"]  # Validation F1 -- the ONLY signal used for model selection

        t0 = time.perf_counter()
        test_scores = anomaly_scores(name, model, X_test)
        pred_time += time.perf_counter() - t0

        m = metrics_for(name, y_test, test_scores, threshold, fit_time, pred_time)
        m["val_f1"] = round(val_f1, 4)  # Record validation F1; test F1 is for reporting only
        m["fit_note"] = info
        results.append(m)
        fitted[name] = model
        thresholds[name] = threshold
        scores_on_test[name] = test_scores
        print(
            f"{name}: {info} fit={fit_time:.2f}s F1(val)={best['f1']:.4f} "
            f"thr={threshold:.6f} F1(test)={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        by=["val_f1", "pr_auc"], ascending=False
    )
    print("\n=== Results (ranked by validation F1; test F1 is final evaluation only) ===")
    print(results_df.drop(columns=["fit_note"]).to_string(index=False))

    # --- Model selection: strictly by Validation F1 (never Test F1) ---
    best_name = results_df.iloc[0]["model"]

    # Persist all 4 fitted models side-by-side.
    joblib.dump(fitted, ARTIFACTS_DIR / "fitted_models.pkl")

    # Persist the single best model (validation-F1 winner) for app.py.
    joblib.dump(fitted[best_name], ARTIFACTS_DIR / "best_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "robust_scaler.pkl")

    # Extend config with thresholds for all 4 models and set best_model to the
    # validation-F1 winner (never the test-F1 winner).
    config_path = MODELS_DIR / "model_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["best_model"] = best_name
    config.setdefault("thresholds", {})
    for name, thr in thresholds.items():
        config["thresholds"][name] = float(thr)
    config["feature_columns"] = feature_columns
    config["random_state"] = RANDOM_STATE
    config["label_policy"] = (
        "Fit unsupervised on fit split. Threshold chosen on validation F1. "
        "Test labels used once for final metrics. Model selected by validation F1 only."
    )
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Refresh the comparison CSV with all 4 models side-by-side (includes val_f1).
    csv_cols = [
        "model", "fit_time_sec", "pred_time_sec", "threshold",
        "precision", "recall", "f1", "roc_auc", "pr_auc", "val_f1",
        "tn", "fp", "fn", "tp",
    ]
    results_df[csv_cols].to_csv(OUTPUTS_DIR / "model_comparison_results.csv", index=False)
    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps({"best_model": best_name, "results": results}, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved best model ('{best_name}', validation-F1 winner) -> artifacts/best_model.pkl")
    print(f"Saved all 4 fitted models -> artifacts/fitted_models.pkl")
    print(f"Saved scaler -> models/robust_scaler.pkl")
    print(f"Updated config (best_model={best_name}) -> models/model_config.json")
    print(f"Saved comparison -> outputs/model_comparison_results.csv")


if __name__ == "__main__":
    main()
