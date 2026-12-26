import json
from pathlib import Path
import time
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
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

DATA_PATH = Path("Data/creditcard.csv")
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
CONTAMINATION = 0.002  # Fixed prior anomaly rate (~0.2%), not tuned on test labels


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].copy()
    y = df["Class"].astype(int).copy()

    # 1. Stratified train/test split BEFORE any scaling or fitting
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Save two real sample rows (one normal, one fraud) for lightweight UI demos
    normal_sample = X_test_raw[y_test == 0].iloc[[0]]
    fraud_sample = X_test_raw[y_test == 1].iloc[[0]]
    samples_df = pd.concat(
        [
            normal_sample.assign(label_name="Normal Transaction"),
            fraud_sample.assign(label_name="Fraud Transaction"),
        ],
        ignore_index=True,
    )
    samples_df.to_csv(ARTIFACTS_DIR / "sample_transactions.csv", index=False)

    # 2. Fit RobustScaler ONLY on X_train_raw
    scaler = RobustScaler()
    X_train = X_train_raw.copy()
    X_test = X_test_raw.copy()
    X_train[["Time", "Amount"]] = scaler.fit_transform(X_train_raw[["Time", "Amount"]])
    X_test[["Time", "Amount"]] = scaler.transform(X_test_raw[["Time", "Amount"]])

    joblib.dump(scaler, ARTIFACTS_DIR / "robust_scaler.pkl")

    # 3. Define unsupervised models (novelty=True allows scoring unseen test data)
    models = {
        "IsolationForest": IsolationForest(
            n_estimators=200,
            contamination=CONTAMINATION,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LocalOutlierFactor": LocalOutlierFactor(
            n_neighbors=20,
            contamination=CONTAMINATION,
            novelty=True,
            n_jobs=-1,
        ),
        "MiniBatchKMeans": MiniBatchKMeans(
            n_clusters=8,
            batch_size=2048,
            random_state=RANDOM_STATE,
            n_init="auto",
        ),
    }

    results = []
    fitted_models = {}

    for name, model in models.items():
        t0 = time.perf_counter()
        model.fit(X_train)
        fit_time = time.perf_counter() - t0

        if name == "MiniBatchKMeans":
            train_dist = np.min(model.transform(X_train), axis=1)
            test_scores = np.min(model.transform(X_test), axis=1)
            threshold = np.quantile(train_dist, 1.0 - CONTAMINATION)
            y_pred = (test_scores >= threshold).astype(int)
        else:
            raw_scores = model.decision_function(X_test)
            test_scores = -raw_scores  # Higher = more anomalous
            raw_pred = model.predict(X_test)  # -1 = anomaly, 1 = normal
            y_pred = (raw_pred == -1).astype(int)

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        metrics = {
            "model": name,
            "fit_time_sec": round(fit_time, 2),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, test_scores)), 4),
            "pr_auc": round(float(average_precision_score(y_test, test_scores)), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }
        results.append(metrics)
        fitted_models[name] = model

        print(f"\n=== {name} ===")
        print(f"Fit time: {metrics['fit_time_sec']}s")
        print(f"Confusion Matrix [TN={tn}, FP={fp}, FN={fn}, TP={tp}]:\n{cm}")
        print(
            f"Precision: {metrics['precision']} | Recall: {metrics['recall']} | "
            f"F1: {metrics['f1']} | ROC-AUC: {metrics['roc_auc']} | PR-AUC: {metrics['pr_auc']}"
        )

    results_df = pd.DataFrame(results).sort_values(by="pr_auc", ascending=False)
    print("\n=== Summary Ranked by PR-AUC ===")
    print(results_df.to_string(index=False))

    best_model_name = results_df.iloc[0]["model"]
    joblib.dump(fitted_models[best_model_name], ARTIFACTS_DIR / "best_model.pkl")
    (ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps({"best_model": best_model_name, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved best model ('{best_model_name}') to artifacts/best_model.pkl")


if __name__ == "__main__":
    main()