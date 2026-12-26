"""Regenerate IsolationForest-based charts for app.py.

Creates:
  - pca_anomaly_clusters.png   (PCA scatter of IF anomaly flags)
  - model_performance_comparison.png   (bar chart of model metrics)
  - algorithm_comparison_chart.png     (alias copy of the bar chart)

Writes each PNG to both the project root and outputs/ so app.py and any
root-level references always show IsolationForest charts, never stale LOF ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from src.preprocessing import prepare_dataset

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

sns.set_style("whitegrid")

# ---------------------------------------------------------------------------
# Load trained model, scaler, config
# ---------------------------------------------------------------------------
model = joblib.load(PROJECT_ROOT / "artifacts" / "best_model.pkl")
scaler = joblib.load(PROJECT_ROOT / "models" / "robust_scaler.pkl")
config = json.loads((PROJECT_ROOT / "models" / "model_config.json").read_text(encoding="utf-8"))
feature_columns = config["feature_columns"]
best_model_name = config["best_model"]
threshold = float(config["thresholds"][best_model_name])

prepared = prepare_dataset()
X_test = prepared.X_test
y_test = prepared.y_test.values

# Scale test features the same way app.py does
X_test_scaled = X_test.copy()
X_test_scaled[["Time", "Amount"]] = scaler.transform(X_test_scaled[["Time", "Amount"]])

# Anomaly scores (higher = more anomalous)
if hasattr(model, "decision_function"):
    scores = -model.decision_function(X_test_scaled[feature_columns].values)
else:
    scores = np.min(model.transform(X_test_scaled[feature_columns].values), axis=1)

y_pred = (scores >= threshold).astype(int)

# ---------------------------------------------------------------------------
# Chart 1: PCA anomaly clusters (Isolation Forest flags)
# ---------------------------------------------------------------------------
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_test_scaled[feature_columns].values)

fig, ax = plt.subplots(figsize=(8, 6))
normal_mask = y_pred == 0
anom_mask = y_pred == 1
ax.scatter(X_pca[normal_mask, 0], X_pca[normal_mask, 1], c="#2ca02c", s=12,
           alpha=0.5, label="Normal (predicted)", edgecolors="none")
ax.scatter(X_pca[anom_mask, 0], X_pca[anom_mask, 1], c="#d62728", s=30,
           alpha=0.9, label="Potential Anomaly (IF flag)", edgecolors="black", linewidths=0.4)
ax.set_xlabel("PCA Component 1")
ax.set_ylabel("PCA Component 2")
ax.set_title(f"PCA Projection — {best_model_name} Anomaly Flags (Test Split)")
ax.legend(loc="best", fontsize=8)
ax.set_xlim(X_pca[:, 0].min() - 0.5, X_pca[:, 0].max() + 0.5)
ax.set_ylim(X_pca[:, 1].min() - 0.5, X_pca[:, 1].max() + 0.5)
fig.tight_layout()

for out_path in [PROJECT_ROOT / "pca_anomaly_clusters.png",
                 OUTPUTS_DIR / "pca_anomaly_clusters.png"]:
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# Chart 2: Model performance comparison (bar chart)
# ---------------------------------------------------------------------------
comparison_path = OUTPUTS_DIR / "model_comparison_results.csv"
df = pd.read_csv(comparison_path)

# Melt to long format for grouped bar chart
metric_cols = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
df_long = df.melt(id_vars=["model"], value_vars=metric_cols,
                  var_name="metric", value_name="value")

fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=df_long, x="metric", y="value", hue="model",
            palette="muted", ax=ax, edgecolor="black", linewidth=0.5)
ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison — Test Set (Isolation Forest selected by Validation F1)")
ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
ax.set_xlabel("")
fig.tight_layout()

for out_path in [PROJECT_ROOT / "model_performance_comparison.png",
                 OUTPUTS_DIR / "model_performance_comparison.png",
                 PROJECT_ROOT / "algorithm_comparison_chart.png"]:
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close(fig)

print("Charts regenerated for IsolationForest:")
print(f"  {PROJECT_ROOT / 'pca_anomaly_clusters.png'}")
print(f"  {OUTPUTS_DIR / 'pca_anomaly_clusters.png'}")
print(f"  {PROJECT_ROOT / 'model_performance_comparison.png'}")
print(f"  {OUTPUTS_DIR / 'model_performance_comparison.png'}")
print(f"  {PROJECT_ROOT / 'algorithm_comparison_chart.png'}")