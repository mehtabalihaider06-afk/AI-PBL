"""Phase 4: train anomaly models on the fit split only.

Trains Isolation Forest, Local Outlier Factor, Mini-Batch K-Means, and
One-Class SVM on the fit split (unsupervised, no fraud labels in fit).
Chooses one operating threshold per model on the validation split by
maximising F1. Evaluates each model exactly once on the held-out test split
with its frozen threshold. Saves the best model plus scaler, threshold,
feature order, config, and metrics.

Label policy:
  - Fit: unsupervised. Class is excluded from X and never passed to fit().
  - Validation: labels are used ONLY to pick the F1-optimal threshold.
  - Test: labels are used ONLY for the final evaluation, once.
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

# Proposal hyperparameters.
IF_PARAMS = dict(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
LOF_PARAMS = dict(n_neighbors=20, novelty=True, n_jobs=-1)
MBK_PARAMS = dict(n_clusters=2, batch_size=4096, random_state=42, n_init="auto")
OCSVM_PARAMS = dict(nu=0.002, kernel="rbf", gamma="scale")

# One-Class SVM subsample fallback size (used only if the full fit split fails).
OCSVM_SUBSAMPLE = 10_000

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
    """Pick the validation threshold that maximises F1.

    Candidate thresholds are percentiles of the validation scores from 95% to
    99.95%. Returns (best_threshold, best_f1, best_y_pred).
    """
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


def build_models():
    return {
        "IsolationForest": IsolationForest(**IF_PARAMS),
        "LocalOutlierFactor": LocalOutlierFactor(**LOF_PARAMS),
        "MiniBatchKMeans": MiniBatchKMeans(**MBK_PARAMS),
        "OneClassSVM": None,  # built below (may be subsampled)
    }


def train_one_class_svm(X_fit, X_val):
    """Fit One-Class SVM on the full fit split; fall back to a stratified
    subsample if the full fit is too slow / memory-heavy."""
    from sklearn.model_selection import StratifiedShuffleSplit

    model = OneClassSVM(**OCSVM_PARAMS)
    used_full = True
    try:
        t0 = time.perf_counter()
        model.fit(X_fit)
        fit_time = time.perf_counter() - t0
    except Exception as exc:  # noqa: BLE001
        print(f"  One-Class SVM full fit failed ({type(exc).__name__}: {exc})")
        print(f"  Falling back to stratified subsample of {OCSVM_SUBSAMPLE} rows.")
        used_full = False
        y_fit_for_split = pd.Series([0] * len(X_fit))  # subsample without labels
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=OCSVM_SUBSAMPLE, random_state=RANDOM_STATE
        )
        # StratifiedShuffleSplit needs y; use a constant so it just samples.
        for _, sub_idx in sss.split(X_fit, y_fit_for_split):
            X_sub = X_fit.iloc[sub_idx]
        t0 = time.perf_counter()
        model.fit(X_sub)
        fit_time = time.perf_counter() - t0
    return model, used_full, fit_time


def main() -> None:
    prepared = prepare_dataset()
    X_fit, X_val, X_test = prepared.X_fit, prepared.X_val, prepared.X_test
    y_fit, y_val, y_test = prepared.y_fit, prepared.y_val, prepared.y_test
    feature_columns = prepared.feature_columns
    scaler = prepared.scaler

    results = []
    fitted = {}       # name -> model
    thresholds = {}   # name -> threshold
    scores_on_test = {}  # name -> test anomaly scores

    models = build_models()

    # --- Isolation Forest, LOF, MiniBatchKMeans (full fit split) ---
    for name in ["IsolationForest", "LocalOutlierFactor", "MiniBatchKMeans"]:
        model = models[name]
        t0 = time.perf_counter()
        model.fit(X_fit)
        fit_time = time.perf_counter() - t0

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
        results.append(m)
        fitted[name] = model
        thresholds[name] = threshold
        scores_on_test[name] = test_scores
        print(f"{name}: fit={fit_time:.2f}s F1(val)={val_f1:.4f} "
              f"thr={threshold:.6f} F1(test)={m['f1']:.4f} "
              f"PR-AUC={m['pr_auc']:.4f}")

    # --- One-Class SVM ---
    t0 = time.perf_counter()
    ocsvm, used_full, ocsvm_fit_time = train_one_class_svm(X_fit, X_val)
    ocsvm_total_fit = time.perf_counter() - t0
    name = "OneClassSVM"

    t0 = time.perf_counter()
    val_scores = anomaly_scores(name, ocsvm, X_val)
    pred_time = time.perf_counter() - t0

    best = choose_threshold(val_scores, y_val)
    threshold = best["threshold"]
    val_f1 = best["f1"]  # Validation F1 -- the ONLY signal used for model selection

    t0 = time.perf_counter()
    test_scores = anomaly_scores(name, ocsvm, X_test)
    pred_time += time.perf_counter() - t0

    m = metrics_for(name, y_test, test_scores, threshold, ocsvm_total_fit, pred_time)
    m["ocsvm_full_fit"] = used_full
    m["val_f1"] = round(val_f1, 4)  # Record validation F1; test F1 is for reporting only
    results.append(m)
    fitted[name] = ocsvm
    thresholds[name] = threshold
    scores_on_test[name] = test_scores
    print(f"{name}: full_fit={used_full} fit={ocsvm_total_fit:.2f}s "
          f"F1(val)={best['f1']:.4f} thr={threshold:.6f} "
          f"F1(test)={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f}")

    # --- Select best by validation F1 (ranking signal) then report test ---
    results_df = pd.DataFrame(results).sort_values(
        by=["val_f1", "pr_auc"], ascending=False
    )
    print("\n=== Results (ranked by validation F1; test F1 is final evaluation only) ===")
    print(results_df.to_string(index=False))

    best_row = results_df.iloc[0]
    best_name = best_row["model"]
    joblib.dump(fitted[best_name], ARTIFACTS_DIR / "best_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "robust_scaler.pkl")

    config = {
        "best_model": best_name,
        "feature_columns": feature_columns,
        "scaler": "RobustScaler (fit on fit split only)",
        "thresholds": thresholds,
        "random_state": RANDOM_STATE,
        "label_policy": (
            "Fit unsupervised on fit split. Threshold chosen on validation F1. "
            "Test labels used once for final metrics."
        ),
    }
    (MODELS_DIR / "model_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps({"best_model": best_name, "results": results}, indent=2),
        encoding="utf-8",
    )
    results_df.to_csv(OUTPUTS_DIR / "model_comparison_results.csv", index=False)

    print(f"\nSaved best model '{best_name}' -> artifacts/best_model.pkl")
    print(f"Saved scaler -> models/robust_scaler.pkl")
    print(f"Saved config -> models/model_config.json")
    print(f"Saved metrics -> artifacts/metrics.json")
    print(f"Saved comparison -> outputs/model_comparison_results.csv")


if __name__ == "__main__":
    main()
